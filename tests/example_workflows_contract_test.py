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
from _source_map import read_logical_source  # noqa: E402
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
    # v0.0.27 7 new model families (16 workflows)
    "QuantFunc-Fibo2-t2i.json",
    "QuantFunc-Fibo2-edit-turbo.json",
    "QuantFunc-Fibo2-edit-multi-reference.json",
    "QuantFunc-QwenImage-t2i.json",
    "QuantFunc-QwenImage-edit.json",
    "QuantFunc-Wan22-t2v-14B.json",
    "QuantFunc-Wan22-i2v-14B.json",
    "QuantFunc-Wan22-ti2v-5B.json",
    "QuantFunc-Flux2-Klein-t2i.json",
    "QuantFunc-Flux2-Klein-edit.json",
    "QuantFunc-Flux3-t2i.json",
    "QuantFunc-Flux3-edit.json",
    "QuantFunc-Ideogram46-t2i.json",
    "QuantFunc-Ideogram46-edit.json",
    "QuantFunc-ZImage-Turbo-t2i.json",
    "QuantFunc-ZImage-Omni-edit.json",
    # v0.0.31 SCAIL-2 (2 workflows)
    "QuantFunc-SCAIL2-Animation.json",
    "QuantFunc-SCAIL2-CharacterReplacement.json",
    # Standalone FaceRefine post-processing workflows (2 workflows)
    "QuantFunc-FaceRefine-Video.json",
    "QuantFunc-FaceRefine-Image.json",
}

VSR_WORKFLOWS = {
    "QuantFunc-PSSR-VideoUpscale.json",
    "QuantFunc-OpenH3-Regenerate-2K-IC.json",
    "QuantFunc-OpenH3-Regenerate-4K.json",
    "QuantFunc-Upscale-SeedVR2-4K.json",
    "QuantFunc-Upscale-RelayVSR-4K.json",
    "QuantFunc-Upscale-FlashVSR-4K.json",
    "QuantFunc-Kandinsky-ImageSR-2.0.json",
    "QuantFunc-Kandinsky-ImageSR-2.0-Flash.json",
    "QuantFunc-Kandinsky-6.0-VSR-2.0.json",
}

ALL_SHIPPED_WORKFLOWS = EXPECTED_WORKFLOWS | VSR_WORKFLOWS

H3_FLEX_SCHEDULER_TYPE = "QuantFuncH3FlexScheduler"
H3_FLEX_DEFAULT_STEPS = "6"
H3_PROGRESSIVE_SAMPLER_TYPE = "QuantFuncH3ProgressiveSampler"
H3_PROGRESSIVE_SAMPLER_TITLE = "QuantFunc MiniMax-H3 Progressive Sampler"
H3_NEURAL_UPSCALER_FILE = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
H3_NEURAL_UPSCALER_DIR = "latent_upscale_models"
H3_NEURAL_UPSCALER_URL = (
    "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/"
    "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
)
H3_NEURAL_UPSCALER_TITLE = "QuantFunc MiniMax-H3 Latent Upscale (Neural Model / Resolution)"
H3_NEURAL_UPSCALER_MODEL_ENTRY = {
    "name": H3_NEURAL_UPSCALER_FILE,
    "url": H3_NEURAL_UPSCALER_URL,
    "directory": H3_NEURAL_UPSCALER_DIR,
}
H3_NEURAL_UPSCALER_SHARPNESS = 1
FORBIDDEN_CAS_NODE_TYPE = "QuantFuncImageCAS"
FACE_DETECT_NODE_TYPE = "QuantFuncFaceDetect"
FACE_DETECT_TITLE = "QuantFunc Face Detect (Region Track)"
FACE_DETECT_DEFAULT_DETECTOR = "2.5g_bnkps.onnx"
FACE_DETECT_MODEL_URL = (
    "https://huggingface.co/RuteNL/SCRFD-face-detection-ONNX/resolve/main/2.5g_bnkps.onnx"
)
FACE_DETECT_MODEL_ENTRY = {
    "name": FACE_DETECT_DEFAULT_DETECTOR,
    "url": FACE_DETECT_MODEL_URL,
    "directory": "facedetection",
}
FACE_DETECT_WIDGET_KEYS = (
    "detector",
    "max_faces",
    "detect_stride",
    "confidence",
    "crop_factor",
    "align_face",
    "min_face_px",
    "max_face_ratio",
    "shot_cut_detect",
)
FACE_DETECT_DEFAULT_WIDGETS = [FACE_DETECT_DEFAULT_DETECTOR, 4, 4, 0.35, 2.0, True, 24, 1.0, True]
FACE_DETECT_IMAGE_DEFAULT_WIDGETS = [FACE_DETECT_DEFAULT_DETECTOR, 4, 1, 0.35, 2.0, True, 24, 1.0, True]
REGION_REFINE_NODE_TYPE = "QuantFuncRegionRefine"
REGION_REFINE_TITLE = "QuantFunc Region Refine (Face / Region)"
REGION_REFINE_WIDGET_KEYS = (
    "canvas_size",
    "steps",
    "denoise",
    "de_shine",
    "color_match",
    "mask_mode",
    "cfg",
    "seed",
    "control_after_generate",
    "adaptive_denoise",
    "identity_anchor",
    "chunk_frames",
    "overlap_frames",
    "refine_mode",
    "face_id_model",
)
REGION_REFINE_DEFAULT_WIDGETS = [
    512, 2, 0.35, 0.0, 0.85, "face_ellipse", 1.0, 0, "randomize", True, True, 260, 9, "auto", "auto",
]
FACE_REFINE_WORKFLOW_SPECS = {
    "QuantFunc-FaceRefine-Video.json": {
        "kind": "video",
        "src_type": "GetVideoComponents",
        "sink_type": "CreateVideo",
        "save_type": "QuantFuncSaveVideo",
        "save_prefix": "video/QuantFunc_FaceRefine_Video",
        "model_src_type": "QuantFuncH3Loader",
        "vae_src_type": "QuantFuncFastVAE",
        "vae_file": "minimax_h3_video_vae_36L_quantfunc_int4.safetensors",
        "vae_nvfp4_file": "minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors",
        "vae_title": "QuantFunc Universal Fast VAE (video)",
        "loader_transformer": "minimax_h3_ref2va_4step_quantfunc_int4.safetensors",
        "loader_transformer_nvfp4": "minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors",
        "loader_sparse_attn": "fast",
        "pos_src_type": "CLIPTextEncode",
        "has_neg": True,
        "fd_widgets": FACE_DETECT_DEFAULT_WIDGETS,
    },
    "QuantFunc-FaceRefine-Image.json": {
        "kind": "image",
        "src_type": "LoadImage",
        "sink_type": "SaveImage",
        "save_prefix": "QuantFunc_FaceRefine_Image",
        "model_src_type": "QuantFuncH3ImageLoader",
        "vae_src_type": "QuantFuncFastVAE",
        "vae_file": "minimax_h3_image_vae_fp16.safetensors",
        "loader_transformer": "minimax_h3_image_pruned_int8_convrot.safetensors",
        "loader_sparse_attn": "off",
        "pos_src_type": "CLIPTextEncode",
        "has_neg": True,
        "fd_widgets": FACE_DETECT_IMAGE_DEFAULT_WIDGETS,
    },
}
EMBEDDED_FACE_REFINE_GROUP_TITLE = (
    "Optional Face Refine — Muted by Default (Right-Click Group → Set Group Nodes to Always / Ctrl+M)"
)
EMBEDDED_MUTED_FACE_REFINE_WORKFLOW_SPECS = {
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "pos_src_type": "MiniMaxH3ImageToVideo",
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "pos_src_type": "QuantFuncH3ImageToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "pos_src_type": "MiniMaxH3ImageToVideo",
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": {
        "pos_src_type": "QuantFuncH3ImageToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "pos_src_type": "MiniMaxH3ReferenceToVideo",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "pos_src_type": "QuantFuncH3ReferenceToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "pos_src_type": "MiniMaxH3ReferenceToVideo",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "pos_src_type": "QuantFuncH3ReferenceToVideoStage2",
    },
}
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
COND_SELECT_AUDIO_WIDGET_KEYS = (
    "audio_mode",
    "audio_residual_threshold",
    "audio_max_drop_ratio",
)
COND_SELECT_ALL_WIDGET_KEYS = COND_SELECT_WIDGET_KEYS + COND_SELECT_AUDIO_WIDGET_KEYS
COND_SELECT_AUDIO_WIDGET_DEFAULTS = ("threshold", 0.65, 0.35)
COND_SELECT_MAX_REF_SLOTS = 16
COND_SELECT_PIXEL_SLOTS = ("reference_pixels",) + tuple(
    f"reference_pixels_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_MASK_SLOTS = ("custom_keep_mask",) + tuple(
    f"custom_keep_mask_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_AUDIO_SLOTS = ("reference_audio",) + tuple(
    f"reference_audio_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_AUDIO_MASK_SLOTS = ("custom_audio_keep_mask",) + tuple(
    f"custom_audio_keep_mask_{i}" for i in range(2, COND_SELECT_MAX_REF_SLOTS + 1)
)
COND_SELECT_ALLOWED_INPUT_NAMES = frozenset(
    ("model",)
    + COND_SELECT_PIXEL_SLOTS
    + COND_SELECT_MASK_SLOTS
    + COND_SELECT_AUDIO_SLOTS
    + COND_SELECT_AUDIO_MASK_SLOTS
)
COND_SELECT_IMAGE_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "static", 0, False, "native_mb"]
COND_SELECT_H3_4STEP_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "prefix_sparse_tail_full", 1, False, "native_mb"]
COND_SELECT_H3_6STEP_WIDGETS = [True, "threshold", 0.7, 1.5, 5.0, "prefix_sparse_tail_full", 2, False, "native_mb"]

COND_SELECT_WORKFLOW_SPECS = {
    "QuantFunc-QwenImage21-edit.json": {
        "upstream_type": "QuantFuncQwenImage21Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-QwenImage21-edit-remove-background.json": {
        "upstream_type": "QuantFuncQwenImage21Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MOSS-Image-edit.json": {
        "upstream_type": "QuantFuncMOSSImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeMOSSImageEdit", ("images.image_0",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-Image-edit.json": {
        "upstream_type": "QuantFuncH3ImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("MiniMaxH3ImageConditioning", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-QwenImage21-edit-multi-reference.json": {
        "upstream_type": "QuantFuncQwenImage21Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImage21", ("images.image_1", "images.image_2")),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (
            ("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),
            ("QuantFuncH3ImageToVideoStage2", ("first_frame", "last_frame")),
        ),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (
            ("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
            ("QuantFuncH3ReferenceToVideoStage2", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
        ),
        "expected_widgets": COND_SELECT_H3_4STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (
            ("MiniMaxH3ReferenceToVideo", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
            ("QuantFuncH3ReferenceToVideoStage2", ("ref_images.ref_image_0", "ref_images.ref_image_1")),
        ),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": {
        "upstream_type": "QuantFuncH3Loader",
        "consumer_types": ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE),
        "cond_slots": (
            ("MiniMaxH3ImageToVideo", ("first_frame", "last_frame")),
            ("QuantFuncH3ImageToVideoStage2", ("first_frame", "last_frame")),
        ),
        "expected_widgets": COND_SELECT_H3_6STEP_WIDGETS,
    },
    # v0.0.27 7 new reference-conditioned workflows
    "QuantFunc-Fibo2-edit-turbo.json": {
        "upstream_type": "QuantFuncFibo2Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeFibo2", ("images.image_1",)),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-Fibo2-edit-multi-reference.json": {
        "upstream_type": "QuantFuncFibo2Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeFibo2", ("images.image_1", "images.image_2")),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-QwenImage-edit.json": {
        "upstream_type": "QuantFuncQwenImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeQwenImageEditPlus", ("image1", "image2")),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-Flux2-Klein-edit.json": {
        "upstream_type": "QuantFuncFlux2Loader",
        "consumer_types": ("CFGGuider",),
        "cond_slots": (("VAEEncode", ("pixels",)),),
        "aggregate_nodes": True,
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-Flux3-edit.json": {
        "upstream_type": "QuantFuncFlux3Loader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("VAEEncode", ("pixels",)),),
        "aggregate_nodes": True,
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-Ideogram46-edit.json": {
        "upstream_type": "QuantFuncIdeogram46Loader",
        "consumer_types": ("BasicGuider",),
        "cond_slots": (("VAEEncode", ("pixels",)),),
        "aggregate_nodes": True,
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
    "QuantFunc-ZImage-Omni-edit.json": {
        "upstream_type": "QuantFuncZImageLoader",
        "consumer_types": ("KSampler",),
        "cond_slots": (("TextEncodeZImageOmni", ("image1", "image2")),),
        "expected_widgets": COND_SELECT_IMAGE_WIDGETS,
    },
}

REFS_SPEEDUP_NOTE_WORKFLOWS = frozenset(COND_SELECT_WORKFLOW_SPECS) | {
    "QuantFunc-FaceRefine-Video.json",
}
REFS_SPEEDUP_TRUE_WORKFLOWS = REFS_SPEEDUP_NOTE_WORKFLOWS | frozenset({
    "QuantFunc-MiniMaxH3-Image-t2i.json",
    "QuantFunc-MOSS-Image-t2i.json",
    "QuantFunc-QwenImage21-t2i.json",
    "QuantFunc-QwenImage21-t2i-transparent.json",
    "QuantFunc-Fibo2-t2i.json",
    "QuantFunc-QwenImage-t2i.json",
    "QuantFunc-Flux2-Klein-t2i.json",
    "QuantFunc-Flux3-t2i.json",
    "QuantFunc-Ideogram46-t2i.json",
    "QuantFunc-ZImage-Turbo-t2i.json",
    "QuantFunc-FaceRefine-Image.json",
    "QuantFunc-LTX25-t2v.json",
})

H3_LIGHTX2V_4STEP_SPECS = {
    "QuantFunc-MiniMaxH3-fl2va-4step.json": {
        "transformer": "minimax_h3_fl2va_4step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_fl2va_4step_quantfunc_nvfp4.safetensors",
        "lora": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "steps": "4",
        "sampler": "lcm",
        "schedule": "standard",
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
        "canvas": (640, 640, 124),
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "refs_speedup": True,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_fl2va_4step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": {
        "transformer": "minimax_h3_fl2va_4step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_fl2va_4step_quantfunc_nvfp4.safetensors",
        "lora": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "double_sampling": True,
        "split_step": 2,
        "steps": "4",
        "sampler": "lcm",
        "schedule": "standard",
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": "QuantFuncH3ImageToVideoStage2",
        "canvas": (672, 384, 124),
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "refs_speedup": True,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_fl2va_4step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "transformer": "minimax_h3_ref2va_4step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors",
        "lora": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "steps": "4",
        "sampler": "lcm",
        "schedule": "standard",
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": None,
        "canvas": (640, 640, 124),
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "refs_speedup": True,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_ref2va_4step",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": {
        "transformer": "minimax_h3_ref2va_4step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_ref2va_4step_quantfunc_nvfp4.safetensors",
        "lora": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "lora_url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        "double_sampling": True,
        "split_step": 2,
        "steps": "4",
        "sampler": "lcm",
        "schedule": "standard",
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
        "canvas": (672, 384, 124),
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "audio_enhance": False,
        "refs_speedup": True,
        "pinned_memory": False,
        "save_prefix": "video/QuantFunc_H3_ref2va_4step_two_stage",
        "expected_note_attn": "attention int8.",
        "expected_note_mode": "sparse_attn fast",
        "expected_note_qe": "quality_enhance on",
    },
}

H3_FLEX_6STEP_SPECS = {
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "transformer": "minimax_h3_fl2va_6step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_fl2va_6step_quantfunc_nvfp4.safetensors",
        "lora": "flex_fl2av_adapter-qf-bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "sampler": "lcm",
        "schedule": "standard",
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
        "transformer": "minimax_h3_fl2va_6step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_fl2va_6step_quantfunc_nvfp4.safetensors",
        "lora": "flex_fl2av_adapter-qf-bf16.safetensors",
        "double_sampling": True,
        "split_step": 3,
        "sampler": "lcm",
        "schedule": "standard",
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
        "transformer": "minimax_h3_ref2va_6step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_ref2va_6step_quantfunc_nvfp4.safetensors",
        "lora": "flex_ref2av_adapter-qf-bf16.safetensors",
        "double_sampling": False,
        "split_step": None,
        "sampler": "lcm",
        "schedule": "standard",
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
        "transformer": "minimax_h3_ref2va_6step_quantfunc_int4.safetensors",
        "transformer_nvfp4": "minimax_h3_ref2va_6step_quantfunc_nvfp4.safetensors",
        "lora": "flex_ref2av_adapter-qf-bf16.safetensors",
        "double_sampling": True,
        "split_step": 3,
        "sampler": "lcm",
        "schedule": "standard",
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
        "canvas": (672, 384, 124),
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
        "expected_widgets": ["480p", "1:1 (Square)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ImageToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-ref2va-4step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": None,
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": {
        "kind": "h3_single",
        "expected_widgets": ["480p", "1:1 (Square)", 2.0, "nearest-exact"],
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
        "expected_widgets": ["768p", "16:9 (Widescreen)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
    },
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": {
        "kind": "h3_double",
        "expected_widgets": ["768p", "16:9 (Widescreen)", 2.0, "nearest-exact"],
        "stage1_type": "MiniMaxH3ReferenceToVideo",
        "stage2_type": "QuantFuncH3ReferenceToVideoStage2",
    },
}


def _expected_sampler_name(name):
    if name in H3_FLEX_6STEP_SPECS:
        return H3_FLEX_6STEP_SPECS[name]["sampler"]
    if name in H3_LIGHTX2V_4STEP_SPECS:
        return H3_LIGHTX2V_4STEP_SPECS[name]["sampler"]
    if name.startswith("QuantFunc-MiniMaxH3-Image-") or name.startswith("QuantFunc-LTX25-"):
        return "euler"
    return "res_multistep"

QI21_LORA_FILE = "qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors"
QI21_VAE_FILE = "qwen_image_2.1_vae_bf16.safetensors"
KREA2_VAE_FILE = "qwen_image_vae.safetensors"
H3_VIDEO_VAE_FILE = "minimax_h3_video_vae_36L_quantfunc_int4.safetensors"
H3_VIDEO_VAE_NVFP4_FILE = "minimax_h3_video_vae_36L_quantfunc_nvfp4.safetensors"
H3_FAST_VIDEO_VAE_FILE = "minimax_h3_fast_vae_24L_quantfunc_int4.safetensors"
H3_FAST_VIDEO_VAE_NVFP4_FILE = "minimax_h3_fast_vae_24L_quantfunc_nvfp4.safetensors"
H3_FAST_VAE_REPO = "QuantFunc/Minimax-H3-Quantfunc-4bit"
H3_AUDIO_VAE_FILE = "minimax_h3_audio_vae_fp32.safetensors"
H3_TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_STALE_TEXT_ENCODER_FILE = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
_PATH_WIDGET_NODES = {
    "CLIPLoader": 0,
    "QuantFuncFastCLIP": 0,
    "VAELoader": 0,
    "QuantFuncH3VAE": 0,
    "QuantFuncFastVAE": 0,
    "QuantFuncNativeLoRA": 0,
    "QuantFuncH3LatentUpscale": 2,
    "QuantFuncH3ProgressiveSampler": 4,
    "QuantFuncFaceDetect": 0,
    "LatentUpscaleModelLoader": 0,
    "LoadImage": 0,
    "LoadVideo": 0,
    "SaveImage": 0,
    "SaveVideo": 0,
    "QuantFuncSaveVideo": 0,
}
_PATH_NAMED_KEYS = {
    "transformer", "model_config", "vae_name", "clip_name",
    "lora_name", "model_name", "upscale_model", "detector", "image", "file", "filename_prefix",
}
_ASSET_EXT_RE = re.compile(r"\.(?:safetensors|ckpt|gguf|pth?|bin|onnx|png|jpe?g|webp|mp4|mov|mkv|webm)$", re.I)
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
    if isinstance(node, ast.Attribute) and node.attr in constants:
        return constants[node.attr]
    if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
        fn = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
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
        if fn in ("_gpu_devices_input", "gpu_devices_input"):
            return (["auto"], {"default": "auto"})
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
    tree = ast.parse(read_logical_source(PLUGIN, "__init__.py"))
    family_presets, hints = _load_presets_by_family()

    # Collect module-level and top-level `if _IMPORT_OK:` constant bindings needed by INPUT_TYPES.
    constants = {}
    stmts = list(tree.body)
    for top in tree.body:
        if isinstance(top, ast.If) and (
            (isinstance(top.test, ast.Name) and top.test.id == "_IMPORT_OK")
            or (isinstance(top.test, ast.Attribute) and top.test.attr == "_IMPORT_OK")
        ):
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
                    if wname == "parallel_config":
                        continue
                    wspec = _normalize_widget_spec(_eval_ast_spec(v_node, constants, family_presets))
                    if wspec.get("kind") == "QF_PARALLEL_CONFIG":
                        continue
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
    if "ComfyUI_temp_" in raw_text:
        raise ValueError(f"{name}: forbidden temporary ComfyUI_temp_ filename detected")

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
            ntype = node.get("type") or ""
            wv = node.get("widgets_values")
            is_paired_muted_nvfp4 = (
                node.get("mode", 0) == 2
                and (ntype == "QuantFuncFastVAE" or (ntype.startswith("QuantFunc") and ntype.endswith("Loader")))
                and isinstance(wv, list)
                and len(wv) >= 1
                and isinstance(wv[0], str)
                and wv[0].endswith("_nvfp4.safetensors")
                and sum(
                    1
                    for other in nodes_by_id.values()
                    if other.get("type") == ntype and other.get("mode", 0) == 0 and other["id"] in connected
                ) >= 1
                and sum(
                    1
                    for other in nodes_by_id.values()
                    if other.get("type") == ntype and other.get("mode", 0) == 2 and other["id"] not in connected
                ) == 1
            )
            is_muted_optional_lora = (
                node.get("mode", 0) == 2
                and ntype == "QuantFuncNativeLoRA"
                and name in H3_FLEX_6STEP_SPECS
            )
            is_unwired_optional_ref_loadimage = (
                node.get("mode", 0) == 4
                and ntype == "LoadImage"
                and name in ("QuantFunc-FaceRefine-Image.json", "QuantFunc-FaceRefine-Video.json")
            )
            if not (is_paired_muted_nvfp4 or is_muted_optional_lora or is_unwired_optional_ref_loadimage):
                raise ValueError(f"{name}: orphan node id={nid} type={node.get('type')!r}")


class _ContractSampling:
    @staticmethod
    def percent_to_sigma(p):
        return 2.0 / (1.0 + 3.0 * float(p))


def _expected_attention_backend(name):
    if name in H3_FLEX_6STEP_SPECS:
        return H3_FLEX_6STEP_SPECS[name]["attention_backend"]
    if name in H3_LIGHTX2V_4STEP_SPECS:
        return H3_LIGHTX2V_4STEP_SPECS[name]["attention_backend"]
    if name.startswith("QuantFunc-Ideogram46-"):
        return "auto"
    return "int8"


_H3_DOUBLE_SAMPLING_WFS = frozenset({
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
})
_LTX25_STAGE2_SIGMAS = "0.909375, 0.725, 0.421875, 0.0"
_QI21_TRANSPARENT_PROMPT = (
    "This is an RGBA image with transparency. A cute cartoon fox mascot sticker, "
    "full body, clean vector style. The image has an alpha channel and the background is transparent."
)
_IDEOGRAM46_T2I_PROMPT = (
    "Vintage screenprint poster for an autumn jazz festival reading AUTUMN JAZZ 2026 in bold retro serif typography, "
    "warm ochre and deep teal ink, full-bleed edge-to-edge poster filling the entire frame, no border, no checkerboard background"
)


def _expected_loader_refine(name, _nid=None):
    if name.startswith("QuantFunc-MOSS-Image-"):
        return (0, "first")
    if name in _H3_DOUBLE_SAMPLING_WFS:
        return (2, "auto")
    return (0, "auto")


def _validate_loader_node(name, node, loader_schemas):
    nid = node["id"]
    ntype = node["type"]
    if ntype not in loader_schemas:
        raise ValueError(f"{name}: unknown QuantFunc loader class {ntype!r} on node {nid}")
    schema = loader_schemas[ntype]
    props = node.get("properties")
    if not isinstance(props, dict):
        raise ValueError(f"{name}: node {nid} ({ntype}) missing properties dict")
    if props.get("qf_layout") != 12 or isinstance(props.get("qf_layout"), bool):
        raise ValueError(f"{name}: node {nid} ({ntype}) properties.qf_layout={props.get('qf_layout')!r} != 12")
    if props.get("qf_sol_version") != 3 or isinstance(props.get("qf_sol_version"), bool):
        raise ValueError(f"{name}: node {nid} ({ntype}) properties.qf_sol_version={props.get('qf_sol_version')!r} != 3")
    if props.get("Node name for S&R") != ntype:
        raise ValueError(f"{name}: node {nid} ({ntype}) S&R={props.get('Node name for S&R')!r} != {ntype!r}")
    for inp in node.get("inputs") or []:
        if inp.get("name") in ("sol_start_percent", "sol_end_percent", "refine_algo", "refine_step_pct"):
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
    exp_ref_steps, exp_ref_anc = _expected_loader_refine(name, nid)
    if (
        by_name.get("refine_steps") != exp_ref_steps
        or isinstance(by_name.get("refine_steps"), bool)
        or by_name.get("refine_step_anchor") != exp_ref_anc
    ):
        raise ValueError(
            f"{name}: node {nid} ({ntype}) refine_step_* mismatch: "
            f"steps={by_name.get('refine_steps')!r} (expected {exp_ref_steps!r}) "
            f"anchor={by_name.get('refine_step_anchor')!r} (expected {exp_ref_anc!r})"
        )
    if name in REFS_SPEEDUP_TRUE_WORKFLOWS:
        if by_name.get("refs_speedup") is not True:
            raise ValueError(
                f"{name}: node {nid} ({ntype}).refs_speedup={by_name.get('refs_speedup')!r} is not True"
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
        if vals.get("transformer") != "qwen_image_21_4step_quantfunc_int4.safetensors":
            raise ValueError(
                f"{name}: QI-2.1 loader transformer={vals.get('transformer')!r} != "
                "'qwen_image_21_4step_quantfunc_int4.safetensors'"
            )

    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: QI-2.1 workflow must use QuantFuncFastVAE instead of stock VAELoader/QuantFuncH3VAE")
    qi_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    if len(qi_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncFastVAE node, got {len(qi_vaes)}")
    _validate_quantfunc_fast_vae_node(name, doc, qi_vaes[0], QI21_VAE_FILE)

    samplers = [n for n in doc["nodes"] if n.get("type") == "KSampler" and n.get("mode", 0) == 0]
    if not samplers:
        raise ValueError(f"{name}: QI-2.1 workflow missing active KSampler")
    loader_ids = {n["id"] for n, _ in qi_loaders if n.get("mode", 0) == 0}
    model_edges = {(lnk[1], lnk[3]) for lnk in doc["links"] if lnk[5] == "MODEL"}

    # All v0.0.30 QI-2.1 workflows use the built-in 4-step checkpoint; stacking an external LoRA is forbidden.
    forbidden_loras = [n for n in doc["nodes"] if n.get("type") in QI21_FORBIDDEN_ALPHA_LORA_TYPES]
    if forbidden_loras:
        bad_types = sorted({n.get("type") for n in forbidden_loras})
        raise ValueError(
            f"{name}: built-in 4-step QI-2.1 workflow must not attach LoRA nodes {bad_types!r}"
        )
    for ks in samplers:
        kwv = ks.get("widgets_values")
        if not isinstance(kwv, list) or len(kwv) < 7:
            raise ValueError(f"{name}: malformed KSampler widgets_values {kwv!r}")
        if not _is_strict_int(kwv[2]) or kwv[2] != 4:
            raise ValueError(f"{name}: QI-2.1 KSampler steps={kwv[2]!r} != 4")
        if kwv[4] != "res_multistep":
            raise ValueError(f"{name}: QI-2.1 KSampler sampler_name={kwv[4]!r} != 'res_multistep'")
        wvn = ks.get("widgets_values_named")
        if isinstance(wvn, dict) and "steps" in wvn:
            wvn_steps = wvn["steps"]
            if not _is_strict_int(wvn_steps) or wvn_steps != kwv[2]:
                raise ValueError(
                    f"{name}: QI-2.1 KSampler widgets_values_named['steps']="
                    f"{wvn_steps!r} invalid or disagrees with widgets_values[2]={kwv[2]!r}"
                )
        sid = ks["id"]
        incoming_models = [src for src, dst in model_edges if dst == sid]
        if not incoming_models or not all(src in loader_ids for src in incoming_models):
            raise ValueError(
                f"{name}: QI-2.1 workflow KSampler id={sid} must wire Loader -> KSampler directly"
            )
    if name in COND_SELECT_WORKFLOW_SPECS:
        _validate_visual_ref_slots(name, doc, COND_SELECT_WORKFLOW_SPECS[name]["cond_slots"])
    if name == "QuantFunc-QwenImage21-t2i-transparent.json":
        pnode = next((n for n in doc["nodes"] if n.get("id") == 5 and n.get("type") == "TextEncodeQwenImage21"), None)
        if pnode is None or (pnode.get("widgets_values") or [None])[0] != _QI21_TRANSPARENT_PROMPT:
            raise ValueError(
                f"{name}: TextEncodeQwenImage21 id=5 prompt mismatch (got {pnode and pnode.get('widgets_values')!r})"
            )


def _validate_scail2(name, doc, loaders):
    scail_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncScail2Loader"]
    if not scail_loaders:
        raise ValueError(f"{name}: missing QuantFuncScail2Loader")
    for _n, vals in scail_loaders:
        if vals.get("sparse_attn") != "balanced":
            raise ValueError(f"{name}: SCAIL-2 loader sparse_attn={vals.get('sparse_attn')!r} != 'balanced'")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    for tok in ("saved as `balanced`", "本工作流预置 **`balanced`**"):
        if tok not in note_text:
            raise ValueError(f"{name}: SCAIL-2 MarkdownNote id=1 missing preset token {tok!r}")
    for stale in ("saved as `fast`", "本工作流预置 **`fast`**"):
        if stale in note_text:
            raise ValueError(f"{name}: SCAIL-2 MarkdownNote id=1 contains stale default {stale!r}")


def _validate_ideogram46(name, doc, loaders):
    if name == "QuantFunc-Ideogram46-t2i.json":
        pnode = next((n for n in doc["nodes"] if n.get("id") == 5 and n.get("type") == "CLIPTextEncode"), None)
        wv_txt = (pnode.get("widgets_values") or [None])[0] if pnode is not None else None
        wvn_txt = (pnode.get("widgets_values_named") or {}).get("text") if pnode is not None else None
        if pnode is None or wv_txt != _IDEOGRAM46_T2I_PROMPT or wvn_txt != _IDEOGRAM46_T2I_PROMPT:
            raise ValueError(
                f"{name}: Ideogram46-t2i prompt mismatch wv={wv_txt!r} wvn={wvn_txt!r}"
            )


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
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}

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

        if any(n.get("type") == "QuantFuncH3LatentUpscale" for n in doc["nodes"]):
            raise ValueError(
                f"{name}: double-sampling MiniMax-H3 wires {H3_PROGRESSIVE_SAMPLER_TYPE} (not standalone QuantFuncH3LatentUpscale)"
            )
        prog_nodes = [n for n in doc["nodes"] if n.get("type") == H3_PROGRESSIVE_SAMPLER_TYPE and n.get("mode", 0) == 0]
        if len(prog_nodes) != 1:
            raise ValueError(f"{name}: expected unique active {H3_PROGRESSIVE_SAMPLER_TYPE}")
        ps = prog_nodes[0]
        pwv = ps.get("widgets_values")
        pwvn = ps.get("widgets_values_named")
        expected_split = (
            H3_FLEX_6STEP_SPECS[name]["split_step"]
            if name in H3_FLEX_6STEP_SPECS
            else H3_LIGHTX2V_4STEP_SPECS[name]["split_step"]
        )
        if (
            not isinstance(pwv, list)
            or len(pwv) != 6
            or not _is_strict_int(pwv[0])
            or pwv[1] != "randomize"
            or not _is_strict_int(pwv[2])
            or pwv[2] != expected_split
            or pwv[3] != "nearest-exact"
            or pwv[4] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(pwv[5])
            or pwv[5] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} widgets_values={pwv!r} != "
                f"[<int>, 'randomize', {expected_split}, 'nearest-exact', {H3_NEURAL_UPSCALER_FILE!r}, {H3_NEURAL_UPSCALER_SHARPNESS}]"
            )
        if (
            not isinstance(pwvn, dict)
            or set(pwvn) != {"noise_seed", "control_after_generate", "split_step", "upscale_method", "upscale_model", "sharpness"}
            or not _is_strict_int(pwvn["noise_seed"])
            or pwvn["noise_seed"] != pwv[0]
            or pwvn["control_after_generate"] != "randomize"
            or not _is_strict_int(pwvn["split_step"])
            or pwvn["split_step"] != expected_split
            or pwvn["upscale_method"] != "nearest-exact"
            or pwvn["upscale_model"] != H3_NEURAL_UPSCALER_FILE
            or not _is_strict_int(pwvn["sharpness"])
            or pwvn["sharpness"] != H3_NEURAL_UPSCALER_SHARPNESS
        ):
            raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} widgets_values_named={pwvn!r} out of sync")

        if ps.get("title") != H3_PROGRESSIVE_SAMPLER_TITLE:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} title={ps.get('title')!r} != {H3_PROGRESSIVE_SAMPLER_TITLE!r}"
            )
        ps_props = ps.get("properties")
        ps_models = ps_props.get("models") if isinstance(ps_props, dict) else None
        if not isinstance(ps_models, list) or ps_models != [H3_NEURAL_UPSCALER_MODEL_ENTRY]:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} properties.models={ps_models!r} != {[H3_NEURAL_UPSCALER_MODEL_ENTRY]!r}"
            )

        um_inp = _assert_wire(vr, 4, ps, "upscale_method", expected_type="COMBO")
        if (um_inp.get("widget") or {}).get("name") != "upscale_method":
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.upscale_method must retain widget binding"
            )

        s2_nodes = [n for n in doc["nodes"] if n.get("type") == spec["stage2_type"] and n.get("mode", 0) == 0]
        if len(s2_nodes) != 1:
            raise ValueError(f"{name}: expected unique active Stage 2 node {spec['stage2_type']}")
        s2 = s2_nodes[0]
        _assert_wire(vr, 2, s2, "width")
        _assert_wire(vr, 3, s2, "height")
        s2_wv = s2.get("widgets_values") or []
        s2_wvn = s2.get("widgets_values_named") or {}
        if len(s2_wv) < 2 or s2_wv[0] != exp_w or s2_wv[1] != exp_h:
            raise ValueError(
                f"{name}: Stage 2 fallback size={s2_wv[:2]!r} != [{exp_w}, {exp_h}]"
            )
        if s2_wvn.get("width") != exp_w or s2_wvn.get("height") != exp_h:
            raise ValueError(f"{name}: Stage 2 widgets_values_named width/height out of sync")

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
    if kind in ("h3_single", "h3_double"):
        stale_tokens.extend(["2d_conv_v1", "1.5x", "1.5\u00d7"])
    if kind == "h3_double":
        stale_tokens.extend(["640x640", "960x960", "640\u00d7640", "960\u00d7960", FORBIDDEN_CAS_NODE_TYPE])
        stage1_str = f"{exp_s1w}x{exp_s1h}"
        ratio_str = f"{float(spec['expected_widgets'][2]):.1f}"
        if float(spec["expected_widgets"][2]) == 2.0:
            stale_tokens.extend(["896x512", "896\u00d7512"])
        elif float(spec["expected_widgets"][2]) == 1.5:
            stale_tokens.extend(["672x384", "672\u00d7384"])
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
            "sharpness = 1",
            H3_PROGRESSIVE_SAMPLER_TYPE,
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
                H3_PROGRESSIVE_SAMPLER_TITLE,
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
        "sparse_attn": "off",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "pinned_memory": False,
    }
    for n, vals in ltx_loaders:
        if vals.get("transformer") != "ltx-2.5-22b-distilled-quantfunc-int4.safetensors":
            raise ValueError(
                f"{name}: LTX-2.5 loader transformer={vals.get('transformer')!r} != "
                "'ltx-2.5-22b-distilled-quantfunc-int4.safetensors'"
            )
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
        if opt.enabled or opt.native() is not None:
            raise ValueError(f"{name}: LTX-2.5 loader sparse_attn='off' must disable sparse payload (got {opt.native()!r})")
    # Stage 2 ManualSigmas id=21 and distinct Stage 2 RandomNoise id=31 (seed=43)
    s2_sig = next((n for n in doc["nodes"] if n.get("id") == 21 and n.get("type") == "ManualSigmas"), None)
    if s2_sig is None or (s2_sig.get("widgets_values") or [None])[0] != _LTX25_STAGE2_SIGMAS:
        raise ValueError(f"{name}: LTX-2.5 Stage 2 ManualSigmas id=21 mismatch: {s2_sig and s2_sig.get('widgets_values')!r}")
    if (s2_sig.get("widgets_values_named") or {}).get("sigmas") != _LTX25_STAGE2_SIGMAS:
        raise ValueError(f"{name}: LTX-2.5 Stage 2 ManualSigmas id=21 widgets_values_named drift")
    n12 = next((n for n in doc["nodes"] if n.get("id") == 12 and n.get("type") == "RandomNoise"), None)
    n31 = next((n for n in doc["nodes"] if n.get("id") == 31 and n.get("type") == "RandomNoise"), None)
    if n12 is None or n31 is None:
        raise ValueError(f"{name}: LTX-2.5 must have distinct Stage 1 (id=12) and Stage 2 (id=31) RandomNoise nodes")
    for rn, exp_seed in ((n12, 42), (n31, 43)):
        wv = rn.get("widgets_values") or []
        wvn = rn.get("widgets_values_named") or {}
        if wv != [exp_seed, "randomize"] or wvn != {"noise_seed": exp_seed, "control_after_generate": "randomize"}:
            raise ValueError(f"{name}: LTX-2.5 RandomNoise id={rn['id']} mismatch wv={wv!r} wvn={wvn!r}")
    links_by_id = {lk[0]: lk for lk in doc.get("links", []) if isinstance(lk, list) and len(lk) >= 6}
    if links_by_id.get(11) != [11, 12, 0, 16, 0, "NOISE"]:
        raise ValueError(f"{name}: LTX-2.5 Stage 1 noise link 11 mismatch: {links_by_id.get(11)!r}")
    if links_by_id.get(22) != [22, 31, 0, 22, 0, "NOISE"]:
        raise ValueError(f"{name}: LTX-2.5 Stage 2 noise link 22 must wire id=31 -> id=22: {links_by_id.get(22)!r}")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    for tok in ("saved as `int8`", "saved as `off`", "本工作流预置 **`int8`**", "本工作流预置 **`off`**", "block_cache = 0.0", "`euler` + `ManualSigmas`"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing preset token {tok!r}")
    for tok in ("enabled (`ON`) by default", "本工作流默认已**开启**（`ON`）"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing quality_enhance default ON token {tok!r}")
    for stale in (
        "default `auto`",
        "default `balanced`",
        "默认 `auto`",
        "默认 **`balanced`**",
        "saved as `fast`",
        "本工作流预置 **`fast`**",
        "0.03",
        "preserving Stage 1 audio",
        "无损保留一阶段音频",
        "res_multistep",
    ):
        if stale in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 contains stale default {stale!r}")
    for tok in ("`pinned_memory` is OFF by default.", "`pinned_memory` 默认关闭。"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing pinned_memory default OFF token {tok!r}")
    for stale in ("`pinned_memory` is ON by default.", "`pinned_memory` 默认开启。"):
        if stale in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 contains stale pinned_memory default ON {stale!r}")
    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: LTX-2.5 workflow must use QuantFuncFastVAE instead of stock VAELoader/QuantFuncH3VAE")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    if len(qf_vaes) != 2:
        raise ValueError(f"{name}: LTX-2.5 workflow expected 2 QuantFuncFastVAE nodes (video + audio), got {len(qf_vaes)}")
    vae_files = []
    for vn in qf_vaes:
        _validate_quantfunc_fast_vae_node(name, doc, vn)
        vae_files.append(vn["widgets_values"][0])
    if set(vae_files) != {"ltx-2.5-video-vae-bf16.safetensors", "ltx-2.5-audio-vae-bf16.safetensors"}:
        raise ValueError(f"{name}: LTX-2.5 QuantFuncFastVAE files mismatch: {vae_files!r}")
    for tok in ("QuantFuncFastVAE", "ltx-2.5-video-vae-bf16.safetensors", "ltx-2.5-audio-vae-bf16.safetensors"):
        if tok not in note_text:
            raise ValueError(f"{name}: LTX-2.5 MarkdownNote id=1 missing FastVAE token {tok!r}")
    _validate_video_resolution_wiring(name, doc)


def _validate_wan22(name, doc, loaders):
    wan_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncWan22Loader"]
    if not wan_loaders:
        raise ValueError(f"{name}: missing QuantFuncWan22Loader")
    expected_dials = {
        "attention_backend": "int8",
        "sparse_attn": "fast",
        "quality_enhance": True,
        "step_cache": 0.0,
        "block_cache": 0.0,
        "pinned_memory": False,
    }
    for _n, vals in wan_loaders:
        for field, expected in expected_dials.items():
            actual = vals.get(field)
            if isinstance(expected, bool):
                if actual is not expected:
                    raise ValueError(f"{name}: Wan 2.2 loader {field}={actual!r} is not {expected!r}")
            elif isinstance(expected, float):
                if not _is_finite_number(actual) or actual != expected:
                    raise ValueError(f"{name}: Wan 2.2 loader {field}={actual!r} != {expected!r}")
            elif actual != expected:
                raise ValueError(f"{name}: Wan 2.2 loader {field}={actual!r} != {expected!r}")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    for tok in ("saved as `int8`", "saved as `fast`", "本工作流预置 **`int8`**", "本工作流预置 **`fast`**"):
        if tok not in note_text:
            raise ValueError(f"{name}: Wan 2.2 MarkdownNote id=1 missing preset token {tok!r}")


def _validate_krea2(name, doc, loaders):
    krea_loaders = [(n, vals) for n, vals in loaders if n.get("type") == "QuantFuncKrea2Loader"]
    if not krea_loaders:
        raise ValueError(f"{name}: missing QuantFuncKrea2Loader")
    for _n, vals in krea_loaders:
        if vals.get("transformer") != "krea2_turbo_quantfunc_int4.safetensors":
            raise ValueError(
                f"{name}: Krea-2 loader transformer={vals.get('transformer')!r} != "
                "'krea2_turbo_quantfunc_int4.safetensors'"
            )
    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: Krea-2 workflow must use QuantFuncFastVAE instead of stock VAELoader/QuantFuncH3VAE")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    if len(qf_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncFastVAE node, got {len(qf_vaes)}")
    _validate_quantfunc_fast_vae_node(name, doc, qf_vaes[0], KREA2_VAE_FILE)


def _validate_quantfunc_fast_vae_node(name, doc, node, expected_file=None):
    nid = node.get("id")
    if node.get("mode", 0) != 0:
        raise ValueError(f"{name}: QuantFuncFastVAE node {nid} must be active (mode=0)")
    if node.get("type") != "QuantFuncFastVAE":
        raise ValueError(f"{name}: node {nid} must have type 'QuantFuncFastVAE', got {node.get('type')!r}")
    props = node.get("properties") or {}
    if props.get("Node name for S&R") != "QuantFuncFastVAE":
        raise ValueError(
            f"{name}: QuantFuncFastVAE node {nid} S&R={props.get('Node name for S&R')!r} != 'QuantFuncFastVAE'"
        )
    size = node.get("size")
    if not isinstance(size, list) or len(size) != 2 or not all(_is_finite_number(x) for x in size):
        raise ValueError(f"{name}: QuantFuncFastVAE node {nid} invalid size {size!r}")
    if size[1] != 58:
        raise ValueError(
            f"{name}: QuantFuncFastVAE node {nid} height={size[1]!r} != 58 (single vae_name dropdown)"
        )
    wv = node.get("widgets_values")
    if not isinstance(wv, list) or len(wv) != 1 or not isinstance(wv[0], str) or not wv[0]:
        raise ValueError(
            f"{name}: QuantFuncFastVAE node {nid} widgets_values={wv!r} must be single-slot [vae_name]"
        )
    vae_file = wv[0]
    if expected_file is not None and vae_file != expected_file:
        raise ValueError(
            f"{name}: QuantFuncFastVAE node {nid} widgets_values={wv!r} != [{expected_file!r}]"
        )
    expected_wvn = {"vae_name": vae_file}
    wvn = node.get("widgets_values_named")
    if wvn != expected_wvn:
        raise ValueError(
            f"{name}: QuantFuncFastVAE node {nid} widgets_values_named={wvn!r} != {expected_wvn!r}"
        )
    inp_names = [inp.get("name") for inp in (node.get("inputs") or [])]
    if inp_names:
        raise ValueError(f"{name}: QuantFuncFastVAE node {nid} unexpected inputs {inp_names!r}")
    outs = node.get("outputs") or []
    if not outs or outs[0].get("type") != "VAE" or not (outs[0].get("links") or []):
        raise ValueError(f"{name}: QuantFuncFastVAE node {nid} missing wired VAE output")
    _check_node_no_overlap(name, doc, node)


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
    extra_consumers=(),
):
    loras = [n for n in doc["nodes"] if n.get("type") == "QuantFuncNativeLoRA"]
    model_edges = [(lnk[1], lnk[3]) for lnk in doc["links"] if lnk[5] == "MODEL"]
    is_4step = expected_lora_url is not None
    lora = None
    if is_4step:
        if loras:
            raise ValueError(
                f"{name}: pre-fused 4-step workflow must not include redundant QuantFuncNativeLoRA, got {len(loras)}"
            )
    else:
        if len(loras) != 1:
            raise ValueError(f"{name}: expected unique optional muted QuantFuncNativeLoRA, got {len(loras)}")
        lora = loras[0]
        if lora.get("mode", 0) != 2:
            raise ValueError(
                f"{name}: QuantFuncNativeLoRA id={lora['id']} must be muted (mode=2) as an unconnected "
                f"optional template node for pre-fused QuantFunc checkpoints, got mode={lora.get('mode', 0)!r}"
            )
        lwv = lora.get("widgets_values")
        if not isinstance(lwv, list) or len(lwv) != 3:
            raise ValueError(f"{name}: malformed QuantFuncNativeLoRA widgets_values {lwv!r}")
        if lwv[0] != expected_lora:
            raise ValueError(f"{name}: QuantFuncNativeLoRA lora_name={lwv[0]!r} != {expected_lora!r}")
        if not _is_finite_number(lwv[1]) or lwv[1] != 1.0:
            raise ValueError(f"{name}: QuantFuncNativeLoRA strength={lwv[1]!r} != 1.0")
        if lwv[2] != "auto":
            raise ValueError(f"{name}: QuantFuncNativeLoRA scope={lwv[2]!r} != 'auto'")
        lwvn = lora.get("widgets_values_named")
        if (
            not isinstance(lwvn, dict)
            or set(lwvn) != {"lora_name", "strength", "scope"}
            or lwvn["lora_name"] != lwv[0]
            or not _is_finite_number(lwvn["strength"])
            or lwvn["strength"] != lwv[1]
            or lwvn["scope"] != lwv[2]
        ):
            raise ValueError(f"{name}: QuantFuncNativeLoRA widgets_values_named={lwvn!r} out of sync with {lwv!r}")

        props = lora.get("properties")
        if not isinstance(props, dict) or props.get("Node name for S&R") != "QuantFuncNativeLoRA":
            raise ValueError(f"{name}: QuantFuncNativeLoRA id={lora['id']} S&R property mismatch")
        lora_id = lora["id"]
        lora_in = [src for src, dst in model_edges if dst == lora_id]
        lora_out = [dst for src, dst in model_edges if src == lora_id]
        if lora_in or lora_out:
            raise ValueError(
                f"{name}: optional muted QuantFuncNativeLoRA id={lora_id} must stay unconnected "
                f"(no bypass/muted LoRA in MODEL chain), got in={lora_in!r} out={lora_out!r}"
            )
        _check_node_no_overlap(name, doc, lora)

    all_guiders = [n for n in doc["nodes"] if n.get("type") == "BasicGuider"]
    active_guiders = [n for n in all_guiders if n.get("mode", 0) == 0]
    if len(all_guiders) != expected_guiders or len(active_guiders) != expected_guiders:
        raise ValueError(
            f"{name}: expected {expected_guiders} active BasicGuider nodes, got {len(active_guiders)}/{len(all_guiders)}"
        )

    loader_id = loader_node["id"]
    consumers = active_guiders + ([sched_node] if sched_node is not None else []) + list(extra_consumers)
    consumer_ids = {c["id"] for c in consumers}
    loader_out = [dst for src, dst in model_edges if src == loader_id]
    if len(loader_out) != len(consumers) or set(loader_out) != consumer_ids:
        raise ValueError(
            f"{name}: QuantFuncH3Loader MODEL output must wire directly to {sorted(consumer_ids)!r} "
            f"(no QuantFuncNativeLoRA bypass), got {loader_out!r}"
        )
    for consumer in consumers:
        cid = consumer["id"]
        in_srcs = [src for src, dst in model_edges if dst == cid]
        if in_srcs != [loader_id]:
            raise ValueError(
                f"{name}: {consumer['type']} id={cid} MODEL input must wire directly from QuantFuncH3Loader "
                f"id={loader_id} (no bypass), got {in_srcs!r}"
            )

    return lora


_DUAL_LOADER_FORBIDDEN_FILENAME_TOKENS = ("pika", "hybrid", "r128", "r64_base")


def _validate_muted_nvfp4_sibling(name, doc, muted_nodes, *, expected_nvfp4, expected_dir, expected_type):
    """Enforce exact 1-to-1 muted (mode=2) SM120 NVFP4 sibling node with complete properties.models & zero overlap."""
    if len(muted_nodes) != 1 or muted_nodes[0].get("mode", 0) != 2:
        raise ValueError(
            f"{name}: expected unique muted (mode=2) SM120 NVFP4 {expected_type}, got {len(muted_nodes)}"
        )
    node = muted_nodes[0]
    nid = node.get("id")
    if node.get("type") != expected_type:
        raise ValueError(f"{name}: muted NVFP4 node {nid} type={node.get('type')!r} != {expected_type!r}")
    wv = node.get("widgets_values")
    if not isinstance(wv, list) or not wv or wv[0] != expected_nvfp4:
        raise ValueError(
            f"{name}: muted NVFP4 {expected_type} id={nid} widgets_values[0]={wv[0] if isinstance(wv, list) and wv else None!r} != {expected_nvfp4!r}"
        )
    lower_fn = wv[0].lower()
    for bad_tok in _DUAL_LOADER_FORBIDDEN_FILENAME_TOKENS:
        if bad_tok in lower_fn:
            raise ValueError(f"{name}: muted NVFP4 {expected_type} id={nid} forbidden filename token {bad_tok!r}")
    props = node.get("properties") or {}
    if props.get("Node name for S&R") != expected_type:
        raise ValueError(f"{name}: muted NVFP4 {expected_type} id={nid} S&R mismatch")
    models = props.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{name}: muted NVFP4 {expected_type} id={nid} missing properties.models")
    entry = next((m for m in models if isinstance(m, dict) and m.get("name") == expected_nvfp4), None)
    if entry is None or entry.get("directory") != expected_dir or not str(entry.get("url") or "").startswith("https://"):
        raise ValueError(
            f"{name}: muted NVFP4 {expected_type} id={nid} invalid properties.models entry for {expected_nvfp4!r}: {models!r}"
        )
    if expected_type == "QuantFuncFastVAE":
        size = node.get("size")
        if not isinstance(size, list) or len(size) != 2 or size[1] != 58:
            raise ValueError(f"{name}: muted NVFP4 QuantFuncFastVAE id={nid} height != 58: {size!r}")
        if wv != [expected_nvfp4]:
            raise ValueError(f"{name}: muted NVFP4 QuantFuncFastVAE id={nid} must be single-slot [{expected_nvfp4!r}]")
        if node.get("widgets_values_named") != {"vae_name": expected_nvfp4}:
            raise ValueError(f"{name}: muted NVFP4 QuantFuncFastVAE id={nid} widgets_values_named mismatch")
        if node.get("inputs"):
            raise ValueError(f"{name}: muted NVFP4 QuantFuncFastVAE id={nid} unexpected inputs")
    _check_node_no_overlap(name, doc, node)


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
    legacy_h3_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3VAE"]
    if legacy_h3_vaes:
        raise ValueError(
            f"{name}: MiniMax-H3 workflow must use QuantFuncFastVAE instead of legacy QuantFuncH3VAE"
        )
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    active_qf_vaes = [n for n in qf_vaes if n.get("mode", 0) == 0]
    muted_qf_vaes = [n for n in qf_vaes if n.get("mode", 0) == 2]
    stock_vaes = [n for n in doc["nodes"] if n.get("type") == "VAELoader"]
    if len(active_qf_vaes) != 1 or len(qf_vaes) != 2:
        raise ValueError(
            f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 QuantFuncFastVAE video node, "
            f"got active={len(active_qf_vaes)} muted={len(muted_qf_vaes)} total={len(qf_vaes)}"
        )
    _validate_quantfunc_fast_vae_node(name, doc, active_qf_vaes[0], H3_VIDEO_VAE_FILE)
    _validate_muted_nvfp4_sibling(
        name, doc, muted_qf_vaes,
        expected_nvfp4=H3_VIDEO_VAE_NVFP4_FILE, expected_dir="vae", expected_type="QuantFuncFastVAE",
    )
    if active_qf_vaes[0].get("title") != "QuantFunc Universal Fast VAE (video)":
        raise ValueError(
            f"{name}: QuantFuncFastVAE video node title={active_qf_vaes[0].get('title')!r} != 'QuantFunc Universal Fast VAE (video)'"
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

    clip_nodes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP"]
    if len(clip_nodes) != 1 or clip_nodes[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: expected 1 active QuantFuncFastCLIP node")
    clip_wv = clip_nodes[0].get("widgets_values") or []
    if clip_wv != [H3_TEXT_ENCODER_FILE, "minimax", "int8", "off", "default"]:
        raise ValueError(
            f"{name}: QuantFuncFastCLIP must use {H3_TEXT_ENCODER_FILE!r} with type 'minimax', got {clip_wv!r}"
        )
    clip_wvn = clip_nodes[0].get("widgets_values_named")
    if isinstance(clip_wvn, dict) and clip_wvn.get("clip_name") != H3_TEXT_ENCODER_FILE:
        raise ValueError(
            f"{name}: QuantFuncFastCLIP widgets_values_named['clip_name']={clip_wvn.get('clip_name')!r} != {H3_TEXT_ENCODER_FILE!r}"
        )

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
    if H3_VIDEO_VAE_NVFP4_FILE not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention {H3_VIDEO_VAE_NVFP4_FILE!r}")
    if H3_FAST_VIDEO_VAE_FILE not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention optional {H3_FAST_VIDEO_VAE_FILE!r}")
    if H3_FAST_VAE_REPO not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention {H3_FAST_VAE_REPO!r}")
    if H3_TEXT_ENCODER_FILE not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must mention {H3_TEXT_ENCODER_FILE!r}")
    if H3_STALE_TEXT_ENCODER_FILE in text:
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale {H3_STALE_TEXT_ENCODER_FILE!r}")
    if "QuantFuncFastVAE" not in text:
        raise ValueError(f"{name}: MarkdownNote id=1 must document 'QuantFuncFastVAE'")
    if "attention_mode = sparse" in text:
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale 'attention_mode = sparse' dropdown reference")
    if "QuantFuncH3VAE" in text:
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale 'QuantFuncH3VAE' reference")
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
        _validate_minimax_h3_lightx2v_4step(name, doc, h3_loaders, text)
    elif name in H3_FLEX_6STEP_SPECS:
        _validate_minimax_h3_flex_6step(name, doc, h3_loaders, text)
    else:
        raise ValueError(f"{name}: unsupported MiniMax-H3 video workflow")
    if name in COND_SELECT_WORKFLOW_SPECS:
        _validate_visual_ref_slots(name, doc, COND_SELECT_WORKFLOW_SPECS[name]["cond_slots"], require_parity=True)
    for stale_off in _H3_QE_STALE_DEFAULT_OFF_TOKENS:
        if stale_off in text:
            raise ValueError(f"{name}: MiniMax-H3 MarkdownNote id=1 contains stale default-off wording {stale_off!r}")
    _validate_video_resolution_wiring(name, doc)

    # Direct VAEDecode -> CreateVideo.images wiring (FaceRefine is decoupled into standalone workflow)
    vdecs = [n for n in doc["nodes"] if n.get("type") == "VAEDecode" and n.get("mode", 0) == 0]
    cvs = [n for n in doc["nodes"] if n.get("type") == "CreateVideo" and n.get("mode", 0) == 0]
    if len(vdecs) != 1 or len(cvs) != 1:
        raise ValueError(f"{name}: expected unique active VAEDecode and CreateVideo nodes")
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
    cv_img_inp = next((i for i in (cvs[0].get("inputs") or []) if i.get("name") == "images"), None)
    cv_img_lid = cv_img_inp.get("link") if cv_img_inp else None
    if cv_img_lid not in links_by_id or links_by_id[cv_img_lid][1] != vdecs[0]["id"] or links_by_id[cv_img_lid][5] != "IMAGE":
        raise ValueError(f"{name}: CreateVideo.images must wire directly from active VAEDecode id={vdecs[0]['id']}")


def _validate_double_sampling_ksampler_select(name, doc, ps):
    ksels = [n for n in doc["nodes"] if n.get("type") == "KSamplerSelect" and n.get("mode", 0) == 0]
    if len(ksels) != 1:
        raise ValueError(
            f"{name}: double-sampling workflow expected unique active KSamplerSelect, got {len(ksels)}"
        )
    ksel = ksels[0]
    kwv = ksel.get("widgets_values")
    kwvn = ksel.get("widgets_values_named")
    expected_sampler = _expected_sampler_name(name)
    if not isinstance(kwv, list) or kwv != [expected_sampler]:
        raise ValueError(f"{name}: KSamplerSelect widgets_values={kwv!r} != [{expected_sampler!r}]")
    if isinstance(kwvn, dict) and kwvn != {"sampler_name": expected_sampler}:
        raise ValueError(
            f"{name}: KSamplerSelect widgets_values_named={kwvn!r} != {{'sampler_name': {expected_sampler!r}}}"
        )
    _check_node_no_overlap(name, doc, ksel)
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
    ps_in = {inp.get("name"): inp.get("link") for inp in (ps.get("inputs") or [])}
    slid = ps_in.get("sampler")
    if slid not in links_by_id:
        raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.sampler must be wired from KSamplerSelect")
    lnk = links_by_id[slid]
    if lnk[1] != ksel["id"] or lnk[2] != 0 or lnk[3] != ps["id"] or lnk[5] != "SAMPLER":
        raise ValueError(
            f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.sampler must wire from KSamplerSelect {ksel['id']}:0 (SAMPLER), got {lnk!r}"
        )


def _validate_minimax_h3_lightx2v_4step(name, doc, h3_loaders, note_text):
    sspec = H3_LIGHTX2V_4STEP_SPECS[name]
    active_h3 = [(n, v) for n, v in h3_loaders if n.get("mode", 0) == 0]
    muted_h3_entries = [(n, v) for n, v in h3_loaders if n.get("mode", 0) == 2]
    muted_h3 = [n for n, _v in muted_h3_entries]
    if len(active_h3) != 1 or len(h3_loaders) != 2:
        raise ValueError(
            f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 QuantFuncH3Loader, "
            f"got active={len(active_h3)} muted={len(muted_h3)} total={len(h3_loaders)}"
        )
    loader_node, lvals = active_h3[0]
    _validate_muted_nvfp4_sibling(
        name, doc, muted_h3,
        expected_nvfp4=sspec["transformer_nvfp4"], expected_dir="diffusion_models", expected_type="QuantFuncH3Loader",
    )
    if muted_h3_entries[0][1].get("quality_enhance") is not sspec["quality_enhance"]:
        raise ValueError(
            f"{name}: muted QuantFuncH3Loader.quality_enhance="
            f"{muted_h3_entries[0][1].get('quality_enhance')!r} is not {sspec['quality_enhance']!r}"
        )
    if lvals.get("transformer") != sspec["transformer"]:
        raise ValueError(
            f"{name}: QuantFuncH3Loader.transformer={lvals.get('transformer')!r} != {sspec['transformer']!r}"
        )
    exp_ref_steps = 2 if name in _H3_DOUBLE_SAMPLING_WFS else 0
    for _hn, _hv in h3_loaders:
        if (
            "refine_algo" in _hv
            or "refine_step_pct" in _hv
            or _hv.get("refine_steps") != exp_ref_steps
            or isinstance(_hv.get("refine_steps"), bool)
            or _hv.get("refine_step_anchor") != "auto"
        ):
            raise ValueError(f"{name}: QuantFuncH3Loader refine defaults mismatch: {_hv!r}")
    for field in ("attention_backend", "sparse_attn", "quality_enhance",
                  "step_cache", "block_cache", "audio_enhance", "refs_speedup", "pinned_memory"):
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

    stale_scheds = [n for n in doc["nodes"] if n.get("type") in ("BasicScheduler", "ManualSigmas")]
    if stale_scheds:
        raise ValueError(
            f"{name}: LightX2V 4-step workflow must use {H3_FLEX_SCHEDULER_TYPE}, not "
            f"{sorted({n.get('type') for n in stale_scheds})!r}"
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
    swv = sig_node.get("widgets_values")
    swvn = sig_node.get("widgets_values_named")
    expected_swv = [sspec["steps"], sspec["schedule"]]
    expected_swvn = {"steps": sspec["steps"], "schedule": sspec["schedule"]}
    if not isinstance(swv, list) or swv != expected_swv:
        raise ValueError(f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values={swv!r} != {expected_swv!r}")
    if not isinstance(swvn, dict) or swvn != expected_swvn:
        raise ValueError(f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values_named={swvn!r} != {expected_swvn!r}")
    expected_title = f"Flex Steps ({sspec['steps']}-step {sspec['schedule']})"
    if sig_node.get("title") != expected_title:
        raise ValueError(f"{name}: {H3_FLEX_SCHEDULER_TYPE} title={sig_node.get('title')!r} != {expected_title!r}")

    rr_nodes = [n for n in doc["nodes"] if n.get("type") == REGION_REFINE_NODE_TYPE]
    prog_nodes = [n for n in doc["nodes"] if n.get("type") == H3_PROGRESSIVE_SAMPLER_TYPE]
    extra_consumers = list(rr_nodes)
    if sspec["double_sampling"]:
        if len(prog_nodes) != 1 or prog_nodes[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: expected unique active {H3_PROGRESSIVE_SAMPLER_TYPE}")
        extra_consumers = [prog_nodes[0]] + extra_consumers

    _validate_h3_lora_and_model_chain(
        name,
        doc,
        loader_node,
        sspec["lora"],
        expected_lora_url=sspec["lora_url"],
        expected_guiders=2 if sspec["double_sampling"] else 1,
        sched_node=sig_node,
        extra_consumers=extra_consumers,
    )

    splits = [n for n in doc["nodes"] if n.get("type") == "SplitSigmas"]
    upscales = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3LatentUpscale"]
    sigmas_edges = {(lnk[1], lnk[2], lnk[3]) for lnk in doc["links"] if lnk[5] == "SIGMAS"}
    if not sspec["double_sampling"]:
        if splits or upscales or prog_nodes:
            raise ValueError(
                f"{name}: single-sampling workflow must not contain SplitSigmas, "
                f"QuantFuncH3LatentUpscale, or {H3_PROGRESSIVE_SAMPLER_TYPE} "
                f"(got {[n.get('type') for n in splits + upscales + prog_nodes]!r})"
            )
        scas = [n for n in doc["nodes"] if n.get("type") == "SamplerCustomAdvanced"]
        if len(scas) != 1 or sigmas_edges != {(sig_node["id"], 0, scas[0]["id"])}:
            raise ValueError(
                f"{name}: single-sampling {H3_FLEX_SCHEDULER_TYPE} SIGMAS wiring mismatch (got {sorted(sigmas_edges)!r})"
            )
    else:
        legacy_double_nodes = [
            n for n in doc["nodes"]
            if n.get("type") in ("SplitSigmas", "SamplerCustomAdvanced", "RandomNoise", "QuantFuncH3LatentUpscale")
        ]
        if legacy_double_nodes:
            raise ValueError(
                f"{name}: progressive double-sampling 4-step workflow must use {H3_PROGRESSIVE_SAMPLER_TYPE}, not "
                f"{sorted({n.get('type') for n in legacy_double_nodes})!r}"
            )
        ps = prog_nodes[0]
        if sigmas_edges != {(sig_node["id"], 0, ps["id"])}:
            raise ValueError(
                f"{name}: double-sampling {H3_FLEX_SCHEDULER_TYPE} -> {H3_PROGRESSIVE_SAMPLER_TYPE} SIGMAS wiring mismatch "
                f"(got {sorted(sigmas_edges)!r})"
            )
        _check_node_no_overlap(name, doc, ps)
        _validate_double_sampling_ksampler_select(name, doc, ps)

        s1 = next(n for n in doc["nodes"] if n.get("type") == sspec["stage1_type"] and n.get("mode", 0) == 0)
        s2 = next(n for n in doc["nodes"] if n.get("type") == sspec["stage2_type"] and n.get("mode", 0) == 0)
        links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
        nodes_by_id = {n["id"]: n for n in doc["nodes"]}
        ps_in = {inp.get("name"): inp.get("link") for inp in (ps.get("inputs") or [])}
        for req_slot, exp_src_id, exp_src_slot, exp_ltype in (
            ("latent_low", s1["id"], 1, "LATENT"),
            ("latent_high_template", s2["id"], 1, "LATENT"),
        ):
            lid = ps_in.get(req_slot)
            if lid not in links_by_id:
                raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.{req_slot} is unwired")
            lnk = links_by_id[lid]
            if lnk[1] != exp_src_id or lnk[2] != exp_src_slot or lnk[5] != exp_ltype:
                raise ValueError(
                    f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.{req_slot} must wire from node {exp_src_id}:{exp_src_slot} ({exp_ltype}), got {lnk!r}"
                )
        gl_lid, gh_lid = ps_in.get("guider_low"), ps_in.get("guider_high")
        if gl_lid not in links_by_id or gh_lid not in links_by_id:
            raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} guider_low/guider_high must both be wired")
        gl_node = nodes_by_id[links_by_id[gl_lid][1]]
        gh_node = nodes_by_id[links_by_id[gh_lid][1]]
        if gl_node.get("type") != "BasicGuider" or gh_node.get("type") != "BasicGuider" or gl_node["id"] == gh_node["id"]:
            raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} must wire 2 distinct BasicGuider nodes")
        gl_cond = next((links_by_id[i["link"]][1] for i in gl_node.get("inputs", []) if i.get("name") == "conditioning" and i.get("link") in links_by_id), None)
        gh_cond = next((links_by_id[i["link"]][1] for i in gh_node.get("inputs", []) if i.get("name") == "conditioning" and i.get("link") in links_by_id), None)
        if gl_cond != s1["id"] or gh_cond != s2["id"]:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} guider_low/guider_high conditioning mismatch (got {gl_cond}/{gh_cond})"
            )
        ps_out_links = (ps.get("outputs") or [{}])[0].get("links") or []
        ps_out_dsts = {nodes_by_id[links_by_id[lid][3]].get("type") for lid in ps_out_links if lid in links_by_id}
        if ps_out_dsts != {"VAEDecode", "VAEDecodeAudio"}:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.output must wire to VAEDecode and VAEDecodeAudio, got {sorted(ps_out_dsts)!r}"
            )

    saves = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 0]
    if len(saves) != 1:
        raise ValueError(f"{name}: expected unique active QuantFuncSaveVideo node")
    sv = saves[0]
    svwv = sv.get("widgets_values")
    svwvn = sv.get("widgets_values_named")
    if not isinstance(svwv, list) or not svwv or svwv[0] != sspec["save_prefix"]:
        raise ValueError(f"{name}: QuantFuncSaveVideo filename_prefix={svwv!r} != {sspec['save_prefix']!r}")
    if isinstance(svwvn, dict) and svwvn.get("filename_prefix") != sspec["save_prefix"]:
        raise ValueError(f"{name}: QuantFuncSaveVideo widgets_values_named['filename_prefix']={svwvn!r} != {sspec['save_prefix']!r}")

    required_4step_note = [
        sspec["transformer"],
        sspec["lora"],
        "Comfy-Org/MiniMax-H3",
        "lightx2v/Minimax-h3-Turbo",
        "v1.0",
        "v0.1",
        "pre-fused into the default QuantFunc 4-step checkpoint",
        "已预融合 4 步加速 LoRA",
        H3_FLEX_SCHEDULER_TYPE,
        sspec["schedule"],
        sspec["sampler"],
        "4 total steps",
        "4 步",
        "block_cache = 0.0",
        "pinned_memory",
        sspec["expected_note_mode"],
        sspec["expected_note_qe"],
        "refs_speedup on",
        "saved as `int8`",
        "saved as `fast`",
        "本工作流预置 **`int8`**",
        "本工作流预置 **`fast`**",
        "QuantFunc-FaceRefine-Video.json",
    ]
    if sspec["double_sampling"]:
        required_4step_note.extend([
            "2+2",
            "2 steps at",
            "remaining 2 steps",
            "跑 2 步",
            "剩余 2 步",
            H3_PROGRESSIVE_SAMPLER_TYPE,
            "KSamplerSelect",
            "sharpness = 1",
            "zero-restart",
        ])
    for tok in required_4step_note:
        if tok not in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 missing {tok!r}")
    for wrong_sp in ("off", "balanced", "quality", "fast"):
        if wrong_sp != sspec["sparse_attn"] and f"sparse_attn {wrong_sp}" in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 contains wrong mode 'sparse_attn {wrong_sp}'")
    wrong_4step_sampler = "res_multistep" if sspec["sampler"] == "lcm" else "lcm"
    stale_4step_note = [
        "BasicScheduler",
        "curved_4step",
        wrong_4step_sampler,
        "euler",
        "two_stage_sharp",
        "`simple`",
        'schedule = "simple"',
        "2d_conv_v1",
        "1.5x",
        "1.5\u00d7",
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
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "_mix.safetensors",
        "quality_enhance off",
        "default `auto`",
        "kept `off` by default",
        "saved as `balanced`",
        "默认 `auto`",
        "默认关闭（**`off`**）",
        "本工作流预置 **`balanced`**",
        "1+3",
        "1 step at",
        "remaining 3 steps",
        "跑 1 步",
        "剩余 3 步",
        "enabled = false",
    ]
    if not sspec["double_sampling"]:
        stale_4step_note.extend(["2+2", "2 steps at", "remaining 2 steps", "跑 2 步", "剩余 2 步"])
    stale_check_note = (
        note_text.replace("`refine_mode` 默认 `auto`", "`refine_mode` [auto-exempt]")
        .replace("`face_id_model` 默认 `auto`", "`face_id_model` [auto-exempt]")
    )
    for stale_tok in stale_4step_note:
        if stale_tok in stale_check_note:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale {stale_tok!r}")


def _validate_minimax_h3_flex_6step(name, doc, h3_loaders, note_text):
    spec = H3_FLEX_6STEP_SPECS[name]
    active_h3 = [(n, v) for n, v in h3_loaders if n.get("mode", 0) == 0]
    muted_h3_entries = [(n, v) for n, v in h3_loaders if n.get("mode", 0) == 2]
    muted_h3 = [n for n, _v in muted_h3_entries]
    if len(active_h3) != 1 or len(h3_loaders) != 2:
        raise ValueError(
            f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 QuantFuncH3Loader, "
            f"got active={len(active_h3)} muted={len(muted_h3)} total={len(h3_loaders)}"
        )
    loader_node, lvals = active_h3[0]
    _validate_muted_nvfp4_sibling(
        name, doc, muted_h3,
        expected_nvfp4=spec["transformer_nvfp4"], expected_dir="diffusion_models", expected_type="QuantFuncH3Loader",
    )
    if muted_h3_entries[0][1].get("quality_enhance") is not spec["quality_enhance"]:
        raise ValueError(
            f"{name}: muted QuantFuncH3Loader.quality_enhance="
            f"{muted_h3_entries[0][1].get('quality_enhance')!r} is not {spec['quality_enhance']!r}"
        )
    if lvals.get("transformer") != spec["transformer"]:
        raise ValueError(
            f"{name}: QuantFuncH3Loader.transformer={lvals.get('transformer')!r} != {spec['transformer']!r}"
        )
    exp_ref_steps = 2 if name in _H3_DOUBLE_SAMPLING_WFS else 0
    for _hn, _hv in h3_loaders:
        if (
            "refine_algo" in _hv
            or "refine_step_pct" in _hv
            or _hv.get("refine_steps") != exp_ref_steps
            or isinstance(_hv.get("refine_steps"), bool)
            or _hv.get("refine_step_anchor") != "auto"
        ):
            raise ValueError(f"{name}: QuantFuncH3Loader refine defaults mismatch: {_hv!r}")
    expected_dials = {
        "model_config": "minimax-h3-fl2va",
        "attention_backend": spec["attention_backend"],
        "sparse_attn": spec["sparse_attn"],
        "step_cache": 0.0,
        "block_cache": 0.0,
        "quality_enhance": spec["quality_enhance"],
        "audio_enhance": False,
        "refs_speedup": True,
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

    rr_nodes = [n for n in doc["nodes"] if n.get("type") == REGION_REFINE_NODE_TYPE]
    prog_nodes = [n for n in doc["nodes"] if n.get("type") == H3_PROGRESSIVE_SAMPLER_TYPE]
    extra_consumers = list(rr_nodes)
    if spec["double_sampling"]:
        if len(prog_nodes) != 1 or prog_nodes[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: expected unique active {H3_PROGRESSIVE_SAMPLER_TYPE}")
        extra_consumers = [prog_nodes[0]] + extra_consumers

    _validate_h3_lora_and_model_chain(
        name,
        doc,
        loader_node,
        spec["lora"],
        expected_lora_url=None,
        expected_guiders=2 if spec["double_sampling"] else 1,
        sched_node=sig_node,
        extra_consumers=extra_consumers,
    )

    swv = sig_node.get("widgets_values")
    swvn = sig_node.get("widgets_values_named")
    expected_swv = [H3_FLEX_DEFAULT_STEPS, spec["schedule"]]
    expected_swvn = {"steps": H3_FLEX_DEFAULT_STEPS, "schedule": spec["schedule"]}
    if not isinstance(swv, list) or swv != expected_swv:
        raise ValueError(
            f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values={swv!r} != {expected_swv!r}"
        )
    if not isinstance(swvn, dict) or swvn != expected_swvn:
        raise ValueError(
            f"{name}: {H3_FLEX_SCHEDULER_TYPE} widgets_values_named={swvn!r} != {expected_swvn!r}"
        )
    sig_title = str(sig_node.get("title") or "")
    for stale_sched in ("simple", "curved_4step", "two_stage_sharp"):
        if stale_sched in sig_title.lower():
            raise ValueError(
                f"{name}: {H3_FLEX_SCHEDULER_TYPE} title={sig_title!r} contains stale schedule {stale_sched!r}"
            )

    splits = [n for n in doc["nodes"] if n.get("type") == "SplitSigmas"]
    upscales = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3LatentUpscale"]
    sigmas_edges = {(lnk[1], lnk[2], lnk[3]) for lnk in doc["links"] if lnk[5] == "SIGMAS"}
    if not spec["double_sampling"]:
        if splits or upscales or prog_nodes:
            raise ValueError(
                f"{name}: single-sampling Flex workflow must not contain SplitSigmas, "
                f"QuantFuncH3LatentUpscale, or {H3_PROGRESSIVE_SAMPLER_TYPE} "
                f"(got {[n.get('type') for n in splits + upscales + prog_nodes]!r})"
            )
        scas = [n for n in doc["nodes"] if n.get("type") == "SamplerCustomAdvanced"]
        if len(scas) != 1 or sigmas_edges != {(sig_node["id"], 0, scas[0]["id"])}:
            raise ValueError(
                f"{name}: single-sampling {H3_FLEX_SCHEDULER_TYPE} SIGMAS wiring mismatch (got {sorted(sigmas_edges)!r})"
            )
    else:
        legacy_double_nodes = [
            n for n in doc["nodes"]
            if n.get("type") in ("SplitSigmas", "SamplerCustomAdvanced", "RandomNoise", "QuantFuncH3LatentUpscale")
        ]
        if legacy_double_nodes:
            raise ValueError(
                f"{name}: progressive double-sampling Flex workflow must use {H3_PROGRESSIVE_SAMPLER_TYPE}, not "
                f"{sorted({n.get('type') for n in legacy_double_nodes})!r}"
            )
        ps = prog_nodes[0]
        if sigmas_edges != {(sig_node["id"], 0, ps["id"])}:
            raise ValueError(
                f"{name}: double-sampling {H3_FLEX_SCHEDULER_TYPE} -> {H3_PROGRESSIVE_SAMPLER_TYPE} SIGMAS wiring mismatch "
                f"(got {sorted(sigmas_edges)!r})"
            )
        _check_node_no_overlap(name, doc, ps)
        _validate_double_sampling_ksampler_select(name, doc, ps)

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

        links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
        nodes_by_id = {n["id"]: n for n in doc["nodes"]}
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

        # Verify QuantFuncH3ProgressiveSampler latent/guider/decoder wiring (single-stream zero-restart audio)
        ps = prog_nodes[0]
        ps_in = {inp.get("name"): inp.get("link") for inp in (ps.get("inputs") or [])}
        for req_slot, exp_src_id, exp_src_slot, exp_ltype in (
            ("latent_low", s1["id"], 1, "LATENT"),
            ("latent_high_template", s2["id"], 1, "LATENT"),
        ):
            lid = ps_in.get(req_slot)
            if lid not in links_by_id:
                raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.{req_slot} is unwired")
            lnk = links_by_id[lid]
            if lnk[1] != exp_src_id or lnk[2] != exp_src_slot or lnk[5] != exp_ltype:
                raise ValueError(
                    f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.{req_slot} must wire from node {exp_src_id}:{exp_src_slot} ({exp_ltype}), got {lnk!r}"
                )
        gl_lid, gh_lid = ps_in.get("guider_low"), ps_in.get("guider_high")
        if gl_lid not in links_by_id or gh_lid not in links_by_id:
            raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} guider_low/guider_high must both be wired")
        gl_node = nodes_by_id[links_by_id[gl_lid][1]]
        gh_node = nodes_by_id[links_by_id[gh_lid][1]]
        if gl_node.get("type") != "BasicGuider" or gh_node.get("type") != "BasicGuider" or gl_node["id"] == gh_node["id"]:
            raise ValueError(f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} must wire 2 distinct BasicGuider nodes to guider_low and guider_high")
        gl_cond = next((links_by_id[i["link"]][1] for i in gl_node.get("inputs", []) if i.get("name") == "conditioning" and i.get("link") in links_by_id), None)
        gh_cond = next((links_by_id[i["link"]][1] for i in gh_node.get("inputs", []) if i.get("name") == "conditioning" and i.get("link") in links_by_id), None)
        if gl_cond != s1["id"] or gh_cond != s2["id"]:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} guider_low/guider_high conditioning mismatch (got {gl_cond}/{gh_cond}, expected {s1['id']}/{s2['id']})"
            )
        ps_out_links = (ps.get("outputs") or [{}])[0].get("links") or []
        ps_out_dsts = {nodes_by_id[links_by_id[lid][3]].get("type") for lid in ps_out_links if lid in links_by_id}
        if ps_out_dsts != {"VAEDecode", "VAEDecodeAudio"}:
            raise ValueError(
                f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE}.output must wire to VAEDecode and VAEDecodeAudio, got {sorted(ps_out_dsts)!r}"
            )

    saves = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 0]
    if len(saves) != 1:
        raise ValueError(f"{name}: expected unique active QuantFuncSaveVideo node")
    sv = saves[0]
    svwv = sv.get("widgets_values")
    svwvn = sv.get("widgets_values_named")
    if not isinstance(svwv, list) or not svwv or svwv[0] != spec["save_prefix"]:
        raise ValueError(f"{name}: QuantFuncSaveVideo filename_prefix={svwv!r} != {spec['save_prefix']!r}")
    if not isinstance(svwvn, dict) or svwvn.get("filename_prefix") != spec["save_prefix"]:
        raise ValueError(f"{name}: QuantFuncSaveVideo widgets_values_named['filename_prefix']={svwvn!r} != {spec['save_prefix']!r}")

    required_note = [
        spec["transformer"],
        spec["lora"],
        "Comfy-Org/MiniMax-H3",
        "QuantFunc INT4",
        "Muted (`mode: 2`) and unconnected by default",
        "默认静音（`mode: 2` / 未连线）",
        "6 total steps",
        spec["sampler"],
        spec["schedule"],
        H3_FLEX_SCHEDULER_TYPE,
        "4 / 6 / 7 / 8 / 9 / 10",
        spec["expected_note_mode"],
        spec["expected_note_qe"],
        "refs_speedup on",
        "QuantFunc-FaceRefine-Video.json",
    ]
    if spec["double_sampling"]:
        required_note.extend([
            "3+3",
            "Stage 1 runs 3 steps",
            "remaining 3 steps",
            "跑 3 步",
            "剩余 3 步",
            H3_PROGRESSIVE_SAMPLER_TYPE,
            "KSamplerSelect",
            "sharpness = 1",
            "zero-restart",
        ])
    for token in required_note:
        if token not in note_text:
            raise ValueError(f"{name}: MarkdownNote id=1 missing {token!r}")
    stale_note = [
        "8 total steps",
        "8-step",
        "8 步",
        "quantfunc_int4_r64_base",
        "r64_base",
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "_mix.safetensors",
        "2+4",
        "Stage 1 runs 2 steps",
        "remaining 4 steps",
        "remaining 5 steps",
        "跑 2 步",
        "剩余 4 步",
        "res_multistep",
        "two_stage_sharp",
        "curved_4step",
        "`simple`",
        'schedule = "simple"',
        "2d_conv_v1",
        "1.5x",
        "1.5\u00d7",
        "BasicScheduler",
        "ManualSigmas",
        "quality_enhance off",
        "enabled = false",
        "independent Stage 2 RandomNoise",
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
    stale_check_note = (
        note_text.replace("`refine_mode` 默认 `auto`", "`refine_mode` [auto-exempt]")
        .replace("`face_id_model` 默认 `auto`", "`face_id_model` [auto-exempt]")
    )
    for stale in ("default `auto`", "kept `off` by default", "saved as `balanced`", "默认 `auto`", "默认关闭（**`off`**）", "本工作流预置 **`balanced`**"):
        if stale in stale_check_note:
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
        elif ntype == "KSamplerAdvanced":
            sampler_hits += 1
            if node.get("mode", 0) != 0:
                raise ValueError(f"{name}: KSamplerAdvanced node {nid} must be active (mode=0, got {node.get('mode')!r})")
            if not isinstance(wv, list) or len(wv) < 6:
                raise ValueError(f"{name}: KSamplerAdvanced node {nid} malformed/truncated widgets_values {wv!r}")
            if wv[5] != expected_sampler:
                raise ValueError(f"{name}: KSamplerAdvanced node {nid} sampler_name={wv[5]!r} != {expected_sampler!r}")
            if isinstance(wvn, dict) and "sampler_name" in wvn and wvn["sampler_name"] != expected_sampler:
                raise ValueError(
                    f"{name}: KSamplerAdvanced node {nid} widgets_values_named['sampler_name']="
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
        elif ntype == H3_PROGRESSIVE_SAMPLER_TYPE:
            sampler_hits += 1
            if node.get("mode", 0) != 0:
                raise ValueError(
                    f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} node {nid} must be active (mode=0, got {node.get('mode')!r})"
                )
            if expected_sampler != "lcm":
                raise ValueError(
                    f"{name}: {H3_PROGRESSIVE_SAMPLER_TYPE} node {nid} expects 'lcm', got {expected_sampler!r}"
                )
        elif ntype == "MarkdownNote" and not (
            name.startswith("QuantFunc-MiniMaxH3-Image-")
            or name.startswith("QuantFunc-LTX25-")
            or name in H3_FLEX_6STEP_SPECS
            or name in FACE_REFINE_WORKFLOW_SPECS
        ):
            note_text = json.dumps(wv) + json.dumps(wvn)
            if "euler" in note_text.lower():
                raise ValueError(f"{name}: MarkdownNote node {nid} contains stale 'euler' reference")
    if sampler_hits < 1 and name not in FACE_REFINE_WORKFLOW_SPECS:
        raise ValueError(f"{name}: workflow contains zero KSampler/KSamplerSelect nodes")


def _validate_all_seeds_randomize(name, doc):
    seed_hits = 0
    for node in doc["nodes"]:
        ntype = node.get("type") or ""
        nid = node.get("id")
        wv = node.get("widgets_values")
        wvn = node.get("widgets_values_named")
        if ntype in ("KSampler", "RandomNoise", H3_PROGRESSIVE_SAMPLER_TYPE):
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
        elif ntype == REGION_REFINE_NODE_TYPE:
            seed_hits += 1
            if not isinstance(wv, list) or len(wv) < len(REGION_REFINE_WIDGET_KEYS):
                raise ValueError(f"{name}: {ntype} node {nid} malformed widgets_values {wv!r}")
            if wv[8] != "randomize":
                raise ValueError(
                    f"{name}: {ntype} node {nid} control_after_generate={wv[8]!r} != 'randomize'"
                )
            if isinstance(wvn, dict) and "control_after_generate" in wvn and wvn["control_after_generate"] != "randomize":
                raise ValueError(
                    f"{name}: {ntype} node {nid} widgets_values_named['control_after_generate']="
                    f"{wvn['control_after_generate']!r} != 'randomize'"
                )
        elif ntype == "KSamplerAdvanced":
            seed_hits += 1
            if not isinstance(wv, list) or len(wv) < 3:
                raise ValueError(f"{name}: KSamplerAdvanced node {nid} malformed widgets_values {wv!r}")
            if wv[2] != "randomize":
                raise ValueError(
                    f"{name}: KSamplerAdvanced node {nid} control_after_generate={wv[2]!r} != 'randomize'"
                )
            if isinstance(wvn, dict) and "control_after_generate" in wvn and wvn["control_after_generate"] != "randomize":
                raise ValueError(
                    f"{name}: KSamplerAdvanced node {nid} widgets_values_named['control_after_generate']="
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
_H3_QE_STALE_DEFAULT_OFF_TOKENS = ("disabled (`OFF`) by default", "本工作流默认关闭（`OFF`）")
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
    FACE_DETECT_NODE_TYPE,
    REGION_REFINE_NODE_TYPE,
    FACE_DETECT_DEFAULT_DETECTOR,
    H3_PROGRESSIVE_SAMPLER_TYPE,
    "sharpness = 1",
)
_DOCS_STALE_QE_OFF_TOKENS = ("disable `quality_enhance` by default", "默认关闭 `quality_enhance`")
_DOCS_PLAIN_RE = re.compile(r"(?<![\d.])0\.(?!0\b)\d+\b(?!\.)|\d\s*%|\bquality`? option", re.I)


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
                raise ValueError(f"{name}: MarkdownNote id=1 missing cache token {cache_tok!r}")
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


_STALE_DOC_PHRASES = (
    "keeping all 36 generation workflows cleanly decoupled",
    "36 份纯净生成",
    "保持全部 36 份生成工作流零绑定",
    "与 FaceRefine 彻底解耦",
    "while keeping **`QuantFunc Fast VAE`** (`QuantFuncH3VAE`) for MiniMax-H3",
)


def _validate_doc_no_stale_v027_wording(doc_name, text):
    """Reject stale pre-UX wording across README / README_zh / CHANGELOG / USER_GUIDE."""
    for bad in _STALE_DOC_PHRASES:
        if bad in text:
            raise ValueError(f"{doc_name}: contains stale v0.0.27 doc wording {bad!r}")


def _validate_doc_upscaler_guidance(doc_name, text):
    """Validate direct H3 neural upscaler and standalone FaceDetect/RegionRefine guidance across shipped docs."""
    for req_upscaler_tok in (
        H3_NEURAL_UPSCALER_FILE,
        H3_NEURAL_UPSCALER_URL,
        "ComfyUI/models/latent_upscale_models/",
        "sharpness = 1",
        H3_PROGRESSIVE_SAMPLER_TYPE,
        FACE_DETECT_NODE_TYPE,
        REGION_REFINE_NODE_TYPE,
        FACE_DETECT_DEFAULT_DETECTOR,
        "ComfyUI/models/facedetection/",
        "QuantFunc-FaceRefine-Video.json",
        "QuantFunc-FaceRefine-Image.json",
    ):
        if req_upscaler_tok not in text:
            raise ValueError(f"{doc_name}: missing neural upscaler / region refine guidance token {req_upscaler_tok!r}")
    if "enabled = false" in text:
        raise ValueError(f"{doc_name}: contains stale removed RegionRefine 'enabled = false' guidance")
    _validate_doc_no_stale_v027_wording(doc_name, text)


def _validate_docs_bilingual_and_guidance(doc_name, text):
    """Validate README.md / docs/USER_GUIDE.md bilingual guidance, all-14-loader cache tips, and clean wording."""
    for tok in _DOCS_REQUIRED_TOKENS:
        if tok not in text:
            raise ValueError(f"{doc_name}: missing required guidance token {tok!r}")
    for stale_off in _DOCS_STALE_QE_OFF_TOKENS:
        if stale_off in text:
            raise ValueError(f"{doc_name}: contains stale quality_enhance default-off wording {stale_off!r}")
    qe_paras = [p for p in re.split(r"\n\s*\n", text) if "quality_enhance" in p]
    all_loaders_cache = any(
        ("block_cache" in p and "step_cache" in p and "0.0" in p
         and "LTX-2.5" in p and "MiniMax-H3" in p
         and "all 14 loaders" in p.lower() and "全部 14 款加载器" in p)
        for p in qe_paras
    )
    if not all_loaders_cache:
        raise ValueError(
            f"{doc_name}: block_cache/step_cache guidance must cover all 14 loaders (EN+ZH) with 0.0 default"
        )
    all_h3_wfs = sorted(set(H3_LIGHTX2V_4STEP_SPECS) | set(H3_FLEX_6STEP_SPECS))
    for h3_wf in all_h3_wfs:
        needle = f"`{h3_wf}`" if doc_name == "docs/USER_GUIDE.md" else h3_wf
        row = next((ln for ln in text.splitlines() if needle in ln), "")
        expected_sp = "fast"
        expected_xfm = (
            H3_LIGHTX2V_4STEP_SPECS[h3_wf]["transformer"]
            if h3_wf in H3_LIGHTX2V_4STEP_SPECS
            else H3_FLEX_6STEP_SPECS[h3_wf]["transformer"]
        )
        if f"`attention_backend` int8, `sparse_attn` {expected_sp}, `quality_enhance` on, `refs_speedup` on" not in row:
            raise ValueError(
                f"{doc_name}: {h3_wf} row must document int8 + {expected_sp} + quality_enhance on + refs_speedup on"
            )
        if "r64_base" in row:
            raise ValueError(f"{doc_name}: {h3_wf} row contains stale 'r64_base'")
        expected_lora_doc = (
            "direct-wired `QuantFuncH3Loader` (pre-fused)"
            if h3_wf in H3_LIGHTX2V_4STEP_SPECS
            else "direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`"
        )
        if (
            "QuantFunc 4-bit `INT4`" not in row
            or expected_xfm not in row
            or expected_lora_doc not in row
            or "`QuantFuncFastVAE`" not in row
            or "attention_mode = sparse" in row
            or "QuantFuncH3VAE" in row
        ):
            raise ValueError(
                f"{doc_name}: {h3_wf} row must document QuantFunc 4-bit `INT4` ({expected_xfm}) + {expected_lora_doc} + single-dropdown `QuantFuncFastVAE` (without stale attention_mode/QuantFuncH3VAE)"
            )
        if h3_wf in H3_LIGHTX2V_4STEP_SPECS:
            exp_sched = H3_LIGHTX2V_4STEP_SPECS[h3_wf]["schedule"]
            wrong_sched = "standard" if exp_sched == "simple" else "simple"
            exp_sampler = H3_LIGHTX2V_4STEP_SPECS[h3_wf]["sampler"]
            wrong_sampler = "res_multistep" if exp_sampler == "lcm" else "lcm"
            if (
                f"`{exp_sampler}`" not in row
                or "`QuantFuncH3FlexScheduler`" not in row
                or f"`{exp_sched}`" not in row
                or any(
                    bad in row
                    for bad in (
                        f"`{wrong_sampler}`",
                        "`euler`",
                        "`curved_4step`",
                        f"`{wrong_sched}`",
                        "ManualSigmas",
                        "BasicScheduler",
                        "two_stage_sharp",
                        "8-step",
                        "8 steps",
                        "3+5",
                        "5 steps",
                        "1+3",
                        "1 step at",
                    )
                )
            ):
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document `{exp_sampler}` + `QuantFuncH3FlexScheduler` `{exp_sched}` "
                    f"(not stale {wrong_sampler}/euler/curved_4step/{wrong_sched}/BasicScheduler/1+3)"
                )
            if H3_LIGHTX2V_4STEP_SPECS[h3_wf]["double_sampling"]:
                exp_s1_str = "672x384"
                if "2+2" not in row or f"2 steps at {exp_s1_str}" not in row or "2 steps at 1344x768" not in row:
                    raise ValueError(
                        f"{doc_name}: {h3_wf} row must document 2+2 split with 2 steps at {exp_s1_str} and 2 steps at 1344x768"
                    )
        if h3_wf in H3_FLEX_6STEP_SPECS:
            exp_flex_sched = H3_FLEX_6STEP_SPECS[h3_wf]["schedule"]
            if (
                "`lcm`" not in row
                or "`QuantFuncH3FlexScheduler`" not in row
                or f"`{exp_flex_sched}`" not in row
                or any(
                    bad in row
                    for bad in ("ManualSigmas", "`euler`", "`res_multistep`", "two_stage_sharp", "curved_4step", "`simple`")
                )
            ):
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document `lcm` + `QuantFuncH3FlexScheduler` `{exp_flex_sched}` (not stale ManualSigmas/euler/res_multistep/two_stage_sharp/simple)"
                )
            if "`QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown" not in row:
                raise ValueError(
                    f"{doc_name}: {h3_wf} row must document `QuantFuncH3FlexScheduler` 4/6/7/8/9/10 dropdown"
                )
            if H3_FLEX_6STEP_SPECS[h3_wf]["double_sampling"]:
                exp_s1_str = "672x384"
                if "3+3" not in row or "2+4" in row:
                    raise ValueError(f"{doc_name}: {h3_wf} row must document 3+3 split (not stale 2+4)")
                if (
                    f"3 steps at {exp_s1_str}" not in row
                    or "3 steps at 1344x768" not in row
                    or "2 steps at " in row
                    or "4 steps at " in row
                ):
                    raise ValueError(
                        f"{doc_name}: {h3_wf} row must document 3 steps at {exp_s1_str} and 3 steps at 1344x768 (not stale 2/4 steps or 640x640/960x960)"
                    )
        if "double-sampling" in h3_wf:
            exp_s1_str = "672x384"
            exp_ratio_tok = "2.0x"
            for req_d in (
                "768p 16:9",
                exp_s1_str,
                "1344x768",
                exp_ratio_tok,
                "nearest-exact",
                H3_PROGRESSIVE_SAMPLER_TYPE,
                "QuantFuncH3LatentUpscale",
                "sharpness = 1",
            ):
                if req_d not in row:
                    raise ValueError(f"{doc_name}: {h3_wf} row missing {req_d!r}")
            for bad_d in ("720p 1:1", "640x640", "960x960", "896x512", "1.5x", "2d_conv_v1", FORBIDDEN_CAS_NODE_TYPE):
                if bad_d in row:
                    raise ValueError(f"{doc_name}: {h3_wf} row contains stale {bad_d!r}")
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
        if "`attention_backend` int8, `sparse_attn` off" not in ltx_row:
            raise ValueError(f"{doc_name}: QuantFunc-LTX25-t2v.json row must document int8 + off preset")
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
        ("QuantFuncH3ImageLoader", "diffusion_models", "minimax_h3_image_6step_quantfunc_int4.safetensors"),
        ("QuantFuncFastCLIP", "text_encoders", H3_TEXT_ENCODER_FILE),
        ("QuantFuncFastVAE", "vae", "minimax_h3_image_vae_fp16.safetensors"),
    ))
    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: H3-Image workflow must use QuantFuncFastVAE instead of stock VAELoader/QuantFuncH3VAE")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    if len(qf_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncFastVAE node, got {len(qf_vaes)}")
    _validate_quantfunc_fast_vae_node(name, doc, qf_vaes[0], "minimax_h3_image_vae_fp16.safetensors")
    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    note_text = note["widgets_values"][0]
    nwvn = note.get("widgets_values_named")
    if isinstance(nwvn, dict) and nwvn.get("text") != note_text:
        raise ValueError(f"{name}: H3-Image MarkdownNote id=1 widgets_values_named['text'] out of sync")
    if "QuantFuncFastVAE" not in note_text or "QuantFuncH3VAE" in note_text or "VAELoader" in note_text:
        raise ValueError(f"{name}: H3-Image MarkdownNote id=1 must reference QuantFuncFastVAE (not QuantFuncH3VAE/VAELoader)")
    if "QuantFunc Universal Fast VAE" not in note_text or "QuantFunc MiniMax-H3 VAE" in note_text:
        raise ValueError(
            f"{name}: H3-Image MarkdownNote id=1 must reference 'QuantFunc Universal Fast VAE' (not 'QuantFunc MiniMax-H3 VAE')"
        )
    clip_node = next(n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP")
    if clip_node.get("widgets_values", [None, None])[1] != "minimax":
        raise ValueError(f"{name}: H3-Image QuantFuncFastCLIP type != 'minimax'")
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
    active_moss = [(n, vals) for n, vals in moss_loaders if n.get("mode", 0) == 0]
    muted_moss = [n for n, _vals in moss_loaders if n.get("mode", 0) == 2]
    if len(active_moss) != 1 or len(moss_loaders) != 2:
        raise ValueError(
            f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 QuantFuncMOSSImageLoader, "
            f"got active={len(active_moss)} muted={len(muted_moss)} total={len(moss_loaders)}"
        )
    expected_int4 = (
        "moss_edit_4steps_quantfunc_int4.safetensors"
        if "-edit" in name
        else "moss_t2i_4steps_quantfunc_int4.safetensors"
    )
    expected_nvfp4 = expected_int4.replace("_int4.safetensors", "_nvfp4.safetensors")
    if active_moss[0][1].get("transformer") != expected_int4:
        raise ValueError(
            f"{name}: MOSS-Image active transformer={active_moss[0][1].get('transformer')!r} != {expected_int4!r}"
        )
    _validate_muted_nvfp4_sibling(
        name, doc, muted_moss,
        expected_nvfp4=expected_nvfp4, expected_dir="diffusion_models", expected_type="QuantFuncMOSSImageLoader",
    )
    for _n, vals in moss_loaders:
        if vals.get("sparse_attn") != "off":
            raise ValueError(f"{name}: MOSS-Image loader sparse_attn={vals.get('sparse_attn')!r} != 'off'")
        if vals.get("quality_enhance") is not True:
            raise ValueError(f"{name}: MOSS-Image loader quality_enhance={vals.get('quality_enhance')!r} is not True")
        if vals.get("pinned_memory") is not False:
            raise ValueError(f"{name}: MOSS-Image loader pinned_memory={vals.get('pinned_memory')!r} is not False")
        if (
            "refine_algo" in vals
            or "refine_step_pct" in vals
            or vals.get("refine_steps") != 0
            or isinstance(vals.get("refine_steps"), bool)
            or vals.get("refine_step_anchor") != "first"
        ):
            raise ValueError(
                f"{name}: MOSS-Image loader refine_step_* mismatch: "
                f"steps={vals.get('refine_steps')!r} anchor={vals.get('refine_step_anchor')!r}"
            )

    _check_loader_clip_vae_models(name, doc, (
        ("QuantFuncMOSSImageLoader", "diffusion_models", expected_int4),
        ("CLIPLoader", "text_encoders", "qwen3.5_9b_w4a8_gptq.safetensors"),
        ("QuantFuncFastVAE", "vae", "flux2-vae.safetensors"),
    ))
    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: MOSS-Image workflow must use QuantFuncFastVAE instead of stock VAELoader/QuantFuncH3VAE")
    moss_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    if len(moss_vaes) != 1:
        raise ValueError(f"{name}: expected 1 QuantFuncFastVAE node, got {len(moss_vaes)}")
    _validate_quantfunc_fast_vae_node(name, doc, moss_vaes[0], "flux2-vae.safetensors")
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
            img_inp = next((i for i in (enc.get("inputs") or []) if i.get("name") == "images.image_0"), None)
            if img_inp is None or img_inp.get("link") is None:
                raise ValueError(f"{name}: TextEncodeMOSSImageEdit.images.image_0 must be wired")
    samplers = [n for n in doc["nodes"] if n.get("type") == "KSampler" and n.get("mode", 0) == 0]
    if not samplers:
        raise ValueError(f"{name}: MOSS-Image workflow missing active KSampler")
    for ks in samplers:
        kwv = ks.get("widgets_values") or []
        if len(kwv) < 7 or kwv[2] != 4 or float(kwv[3]) != 1.0 or kwv[4] != "res_multistep" or kwv[5] != "simple":
            raise ValueError(f"{name}: MOSS-Image KSampler mismatch: {kwv!r}")
    if not any(n.get("type") == "SaveImage" and n.get("mode", 0) == 0 for n in doc["nodes"]):
        raise ValueError(f"{name}: MOSS-Image workflow missing SaveImage")


def _validate_visual_ref_slots(name, doc, cond_slots, *, require_parity=False, aggregate_nodes=False):
    """Verify conditioning node visual reference slots wire to LoadImage and (for double-sampling) Stage 2 matches Stage 1."""
    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
    stage_ref_srcs = []
    for cond_type, slot_names in cond_slots:
        cond_nodes = [n for n in doc["nodes"] if n.get("type") == cond_type and n.get("mode", 0) == 0]
        if not cond_nodes:
            raise ValueError(f"{name}: missing active conditioning node {cond_type} for visual reference parity")
        if aggregate_nodes:
            agg_srcs = []
            for cnode in sorted(cond_nodes, key=lambda n: n["id"]):
                cin_by_name = {inp.get("name"): inp for inp in (cnode.get("inputs") or [])}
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
                    agg_srcs.append(src_id)
            stage_ref_srcs.append((cond_type, cond_nodes[0]["id"], agg_srcs))
            continue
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
    if not isinstance(wv, list) or len(wv) not in (len(COND_SELECT_WIDGET_KEYS), len(COND_SELECT_ALL_WIDGET_KEYS)):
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
    has_audio_widgets = (len(wv) == len(COND_SELECT_ALL_WIDGET_KEYS))
    if has_audio_widgets:
        a_mode, a_tau, a_drop = wv[len(COND_SELECT_WIDGET_KEYS) :]
        if a_mode not in ("threshold", "priority", "hybrid"):
            raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.audio_mode={a_mode!r} invalid")
        if not _is_finite_number(a_tau) or not (0.05 <= float(a_tau) <= 5.0):
            raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.audio_residual_threshold={a_tau!r} out of range")
        if not _is_finite_number(a_drop) or not (0.0 <= float(a_drop) <= 0.60):
            raise ValueError(f"{name}: {COND_SELECT_NODE_TYPE}.audio_max_drop_ratio={a_drop!r} out of range")

    wvn = cs.get("widgets_values_named")
    active_keys = COND_SELECT_ALL_WIDGET_KEYS if has_audio_widgets else COND_SELECT_WIDGET_KEYS
    expected_wvn = dict(zip(active_keys, wv))
    expected_wvn.update(dict(zip(COND_SELECT_WIDGET_KEYS, expected_wv)))
    if not isinstance(wvn, dict) or set(wvn) != set(active_keys):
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
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
    model_edges = [(lnk[1], lnk[3]) for lnk in doc["links"] if lnk[5] == "MODEL"]
    cs_id = cs["id"]

    exp_up_mode = spec.get("upstream_mode", 0)
    upstreams = [n for n in doc["nodes"] if n.get("type") == spec["upstream_type"] and n.get("mode", 0) == exp_up_mode]
    if len(upstreams) != 1:
        raise ValueError(
            f"{name}: expected unique {spec['upstream_type']} (mode={exp_up_mode}) upstream of {COND_SELECT_NODE_TYPE}"
        )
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

    for cond_px_srcs in _validate_visual_ref_slots(
        name, doc, spec["cond_slots"], aggregate_nodes=bool(spec.get("aggregate_nodes"))
    ):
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
    if name not in REFS_SPEEDUP_NOTE_WORKFLOWS:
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


def _validate_fd_rr_nodes(name, doc, fd, rr, expected_fd_wv):
    """Validate QuantFuncFaceDetect (9 widgets) & QuantFuncRegionRefine (15 widgets, no enabled) parity + zero overlap."""
    for node, ntype, expected_title, keys, expected_wv in (
        (fd, FACE_DETECT_NODE_TYPE, FACE_DETECT_TITLE, FACE_DETECT_WIDGET_KEYS, expected_fd_wv),
        (rr, REGION_REFINE_NODE_TYPE, REGION_REFINE_TITLE, REGION_REFINE_WIDGET_KEYS, REGION_REFINE_DEFAULT_WIDGETS),
    ):
        props = node.get("properties")
        if not isinstance(props, dict) or props.get("Node name for S&R") != ntype:
            raise ValueError(f"{name}: {ntype} id={node['id']} S&R property mismatch")
        if ntype == FACE_DETECT_NODE_TYPE:
            fd_models = props.get("models")
            if not isinstance(fd_models, list) or fd_models != [FACE_DETECT_MODEL_ENTRY]:
                raise ValueError(
                    f"{name}: {FACE_DETECT_NODE_TYPE} properties.models={fd_models!r} != {[FACE_DETECT_MODEL_ENTRY]!r}"
                )
        if node.get("title") != expected_title:
            raise ValueError(f"{name}: {ntype} title={node.get('title')!r} != {expected_title!r}")
        wv = node.get("widgets_values")
        if not isinstance(wv, list) or len(wv) != len(keys):
            raise ValueError(f"{name}: malformed {ntype} widgets_values {wv!r}")
        for idx, (k, exp) in enumerate(zip(keys, expected_wv)):
            got = wv[idx]
            if isinstance(exp, bool):
                ok = got is exp
            elif isinstance(exp, int):
                ok = _is_strict_int(got) and got == exp
            elif isinstance(exp, float):
                ok = _is_finite_number(got) and float(got) == exp
            else:
                ok = got == exp
            if not ok:
                raise ValueError(f"{name}: {ntype}.{k}={got!r} != {exp!r}")
        wvn = node.get("widgets_values_named")
        if not isinstance(wvn, dict) or set(wvn) != set(keys):
            raise ValueError(f"{name}: {ntype} widgets_values_named keys invalid: {wvn!r}")
        if "enabled" in wvn:
            raise ValueError(f"{name}: {ntype} must not carry removed 'enabled' widget")
        for idx, (k, exp) in enumerate(zip(keys, expected_wv)):
            got = wvn[k]
            if isinstance(exp, bool):
                ok = got is exp
            elif isinstance(exp, int):
                ok = _is_strict_int(got) and got == exp
            elif isinstance(exp, float):
                ok = _is_finite_number(got) and float(got) == exp
            else:
                ok = got == exp
            if not ok:
                raise ValueError(f"{name}: {ntype} widgets_values_named[{k!r}]={got!r} != {exp!r}")
        _check_node_no_overlap(name, doc, node)

    if rr["widgets_values"][12] >= rr["widgets_values"][11]:
        raise ValueError(f"{name}: {REGION_REFINE_NODE_TYPE}.overlap_frames must be < chunk_frames")

    rr_inp_by_name = {i.get("name"): i for i in (rr.get("inputs") or [])}
    if "ref_images" not in rr_inp_by_name or rr_inp_by_name["ref_images"].get("type") != "IMAGE":
        raise ValueError(f"{name}: {REGION_REFINE_NODE_TYPE} missing optional IMAGE input 'ref_images'")


def _validate_embedded_muted_face_refine(name, doc, loaders, fd_nodes, rr_nodes):
    """Validate default-muted (mode=2) single-chain FaceRefine group fused into all 8 MiniMax-H3 video workflows."""
    spec = EMBEDDED_MUTED_FACE_REFINE_WORKFLOW_SPECS[name]
    if len(fd_nodes) != 1 or fd_nodes[0].get("mode", 0) != 2:
        raise ValueError(
            f"{name}: expected unique muted (mode=2) {FACE_DETECT_NODE_TYPE}, "
            f"got {[(n.get('id'), n.get('mode', 0)) for n in fd_nodes]!r}"
        )
    if len(rr_nodes) != 1 or rr_nodes[0].get("mode", 0) != 2:
        raise ValueError(
            f"{name}: expected unique muted (mode=2) {REGION_REFINE_NODE_TYPE}, "
            f"got {[(n.get('id'), n.get('mode', 0)) for n in rr_nodes]!r}"
        )
    fd, rr = fd_nodes[0], rr_nodes[0]
    _validate_fd_rr_nodes(name, doc, fd, rr, FACE_DETECT_DEFAULT_WIDGETS)

    # Zero duplicate ACTIVE Loaders / VAE / CLIP / TextEncoder (allows paired muted SM120 NVFP4 sibling)
    if loaders is not None and len([1 for n, _v in loaders if n.get("mode", 0) == 0]) != 1:
        raise ValueError(f"{name}: embedded FaceRefine must reuse existing active QuantFuncH3Loader (got {len(loaders)} loaders)")
    if len([n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE" and n.get("mode", 0) == 0]) != 1:
        raise ValueError(f"{name}: embedded FaceRefine must reuse existing active QuantFuncFastVAE")
    if len([n for n in doc["nodes"] if n.get("type") == "VAELoader"]) != 1:
        raise ValueError(f"{name}: embedded FaceRefine must not duplicate VAELoader")
    if len([n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP"]) != 1:
        raise ValueError(f"{name}: embedded FaceRefine must not duplicate QuantFuncFastCLIP")
    if any(n.get("type") == "CLIPTextEncode" for n in doc["nodes"]):
        raise ValueError(f"{name}: embedded FaceRefine must reuse MiniMax-H3 conditioning (no duplicate CLIPTextEncode)")

    # Muted tail output nodes: CreateVideo (mode=2) -> SaveVideo (mode=2)
    active_cvs = [n for n in doc["nodes"] if n.get("type") == "CreateVideo" and n.get("mode", 0) == 0]
    muted_cvs = [n for n in doc["nodes"] if n.get("type") == "CreateVideo" and n.get("mode", 0) == 2]
    other_cvs = [n for n in doc["nodes"] if n.get("type") == "CreateVideo" and n.get("mode", 0) not in (0, 2)]
    if len(active_cvs) != 1 or len(muted_cvs) != 1 or other_cvs:
        raise ValueError(
            f"{name}: expected 1 active (mode=0) + 1 muted (mode=2) CreateVideo, "
            f"got active={len(active_cvs)}, muted={len(muted_cvs)}, other={len(other_cvs)}"
        )
    active_svs = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 0]
    muted_svs = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 2]
    other_svs = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) not in (0, 2)]
    if len(active_svs) != 1 or len(muted_svs) != 1 or other_svs:
        raise ValueError(
            f"{name}: expected 1 active (mode=0) + 1 muted (mode=2) QuantFuncSaveVideo, "
            f"got active={len(active_svs)}, muted={len(muted_svs)}, other={len(other_svs)}"
        )
    cv_main, cv_ref = active_cvs[0], muted_cvs[0]
    sv_main, sv_ref = active_svs[0], muted_svs[0]
    _check_node_no_overlap(name, doc, cv_ref)
    _check_node_no_overlap(name, doc, sv_ref)

    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}

    def _in_src(node, slot_name, expected_ltype):
        inp = next((i for i in (node.get("inputs") or []) if i.get("name") == slot_name), None)
        if inp is None:
            raise ValueError(f"{name}: {node['type']} id={node['id']} missing input {slot_name!r}")
        lid = inp.get("link")
        if lid is None:
            return None
        if lid not in links_by_id:
            raise ValueError(f"{name}: {node['type']}.{slot_name} dangling link {lid!r}")
        lnk = links_by_id[lid]
        if lnk[5] != expected_ltype:
            raise ValueError(f"{name}: {node['type']}.{slot_name} link type {lnk[5]!r} != {expected_ltype!r}")
        return nodes_by_id[lnk[1]], lnk[2]

    # Reuse existing VAEDecode, QuantFuncNativeLoRA (mode=4), QuantFuncFastVAE, pos conditioning, VAEDecodeAudio
    fd_img = _in_src(fd, "images", "IMAGE")
    if fd_img is None or fd_img[0].get("type") != "VAEDecode" or fd_img[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: muted {FACE_DETECT_NODE_TYPE}.images must reuse active VAEDecode")
    vdec = fd_img[0]

    rr_img = _in_src(rr, "images", "IMAGE")
    if rr_img is None or rr_img[0]["id"] != vdec["id"]:
        raise ValueError(f"{name}: muted {REGION_REFINE_NODE_TYPE}.images must reuse VAEDecode id={vdec['id']}")

    rr_track = _in_src(rr, "region_track", "QF_REGION_TRACK")
    if rr_track is None or rr_track[0]["id"] != fd["id"]:
        raise ValueError(f"{name}: muted {REGION_REFINE_NODE_TYPE}.region_track must wire from {FACE_DETECT_NODE_TYPE} id={fd['id']}")
    fd_out_links = (fd.get("outputs") or [{}])[0].get("links") or []
    fd_dst_ids = [links_by_id[lid][3] for lid in fd_out_links if lid in links_by_id]
    if fd_dst_ids != [rr["id"]]:
        raise ValueError(f"{name}: muted {FACE_DETECT_NODE_TYPE}.region_track must wire exclusively to {REGION_REFINE_NODE_TYPE}")

    for slot_name, ltype, exp_type, exp_mode in (
        ("model", "MODEL", "QuantFuncH3Loader", 0),
        ("vae", "VAE", "QuantFuncFastVAE", 0),
        ("positive", "CONDITIONING", spec["pos_src_type"], 0),
    ):
        src = _in_src(rr, slot_name, ltype)
        if src is None or src[0].get("type") != exp_type or src[0].get("mode", 0) != exp_mode:
            raise ValueError(
                f"{name}: muted {REGION_REFINE_NODE_TYPE}.{slot_name} must reuse {exp_type} (mode={exp_mode}), "
                f"got {src[0].get('type') if src else None!r} (mode={src[0].get('mode', 0) if src else None!r})"
            )
    if _in_src(rr, "negative", "CONDITIONING") is not None:
        raise ValueError(f"{name}: muted {REGION_REFINE_NODE_TYPE}.negative should stay unwired on MiniMax-H3")

    cv_ref_img = _in_src(cv_ref, "images", "IMAGE")
    if cv_ref_img is None or cv_ref_img[0]["id"] != rr["id"]:
        raise ValueError(f"{name}: muted CreateVideo.images must wire from {REGION_REFINE_NODE_TYPE} id={rr['id']}")
    cv_ref_aud = _in_src(cv_ref, "audio", "AUDIO")
    if cv_ref_aud is None or cv_ref_aud[0].get("type") != "VAEDecodeAudio" or cv_ref_aud[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: muted CreateVideo.audio must reuse active VAEDecodeAudio")
    if (cv_ref.get("widgets_values") or [None])[0] != (cv_main.get("widgets_values") or [None])[0]:
        raise ValueError(f"{name}: muted CreateVideo fps must match primary CreateVideo")

    sv_ref_vid = _in_src(sv_ref, "video", "VIDEO")
    if sv_ref_vid is None or sv_ref_vid[0]["id"] != cv_ref["id"]:
        raise ValueError(f"{name}: muted SaveVideo.video must wire from muted CreateVideo id={cv_ref['id']}")
    expected_ref_prefix = f"{sv_main['widgets_values'][0]}_face_refined"
    if (sv_ref.get("widgets_values") or [None])[0] != expected_ref_prefix:
        raise ValueError(
            f"{name}: muted SaveVideo filename_prefix={sv_ref.get('widgets_values')!r} != {expected_ref_prefix!r}"
        )
    sv_ref_wvn = sv_ref.get("widgets_values_named")
    if isinstance(sv_ref_wvn, dict) and sv_ref_wvn.get("filename_prefix") != expected_ref_prefix:
        raise ValueError(f"{name}: muted SaveVideo widgets_values_named['filename_prefix'] out of sync")

    # LiteGraph groups[] must enclose all 4 muted nodes and NOT enclose primary active SaveVideo
    groups = doc.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{name}: embedded muted FaceRefine workflow missing LiteGraph groups[] box")
    tail_nodes = (fd, rr, cv_ref, sv_ref)
    matching_group = None
    for grp in groups:
        if not isinstance(grp, dict):
            continue
        title = str(grp.get("title") or "")
        bnd = grp.get("bounding")
        if (
            "Optional Face Refine" in title
            and "Muted" in title
            and "Ctrl+M" in title
            and isinstance(bnd, list)
            and len(bnd) == 4
            and all(_is_finite_number(x) for x in bnd)
            and bnd[2] > 0
            and bnd[3] > 0
        ):
            gx, gy, gw, gh = bnd
            all_inside = all(
                (n["pos"][0] >= gx and n["pos"][0] + n["size"][0] <= gx + gw
                 and n["pos"][1] - 30 >= gy and n["pos"][1] + n["size"][1] <= gy + gh)
                for n in tail_nodes
            )
            primary_outside = (
                sv_main["pos"][0] + sv_main["size"][0] <= gx
                or sv_main["pos"][0] >= gx + gw
                or sv_main["pos"][1] + sv_main["size"][1] <= gy
                or sv_main["pos"][1] >= gy + gh
            )
            if all_inside and primary_outside:
                matching_group = grp
                break
    if matching_group is None:
        raise ValueError(
            f"{name}: LiteGraph groups[] missing valid 'Optional Face Refine' group bounding all 4 muted nodes"
        )

    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    ntext = note["widgets_values"][0]
    for tok in (
        FACE_DETECT_NODE_TYPE,
        REGION_REFINE_NODE_TYPE,
        FACE_DETECT_DEFAULT_DETECTOR,
        FACE_DETECT_MODEL_URL,
        "ComfyUI/models/facedetection/",
        "Optional Face Refine",
        "mode: 2",
        "Set Group Nodes to Always",
        "Ctrl+M",
        "_face_refined",
        "QuantFunc-FaceRefine-Video.json",
    ):
        if tok not in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 missing embedded muted face-refine token {tok!r}")
    if "enabled = false" in ntext:
        raise ValueError(f"{name}: MarkdownNote id=1 contains stale 'enabled = false'")


def _validate_face_detect_region_refine(name, doc, loaders=None):
    """Validate 2 active standalone FaceRefine workflows, 8 MiniMax-H3 embedded muted groups, and forbid on other 28."""
    fd_nodes = [n for n in doc["nodes"] if n.get("type") == FACE_DETECT_NODE_TYPE]
    rr_nodes = [n for n in doc["nodes"] if n.get("type") == REGION_REFINE_NODE_TYPE]
    if name in EMBEDDED_MUTED_FACE_REFINE_WORKFLOW_SPECS:
        _validate_embedded_muted_face_refine(name, doc, loaders, fd_nodes, rr_nodes)
        return
    if name not in FACE_REFINE_WORKFLOW_SPECS:
        if fd_nodes or rr_nodes:
            raise ValueError(
                f"{name}: unexpected {FACE_DETECT_NODE_TYPE}/{REGION_REFINE_NODE_TYPE} nodes "
                f"({len(fd_nodes)}/{len(rr_nodes)})"
            )
        return
    spec = FACE_REFINE_WORKFLOW_SPECS[name]
    if len(fd_nodes) != 1 or fd_nodes[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: expected unique active {FACE_DETECT_NODE_TYPE}, got {len(fd_nodes)}")
    if len(rr_nodes) != 1 or rr_nodes[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: expected unique active {REGION_REFINE_NODE_TYPE}, got {len(rr_nodes)}")
    fd, rr = fd_nodes[0], rr_nodes[0]
    _validate_fd_rr_nodes(name, doc, fd, rr, spec["fd_widgets"])

    # Loader / CLIP / FastVAE contracts for standalone workflows
    if loaders is not None:
        exp_ltype = spec["model_src_type"]
        matching_loaders = [(n, vals) for n, vals in loaders if n.get("type") == exp_ltype]
        active_loaders = [(n, vals) for n, vals in matching_loaders if n.get("mode", 0) == 0]
        muted_loaders = [n for n, _vals in matching_loaders if n.get("mode", 0) == 2]
        if "loader_transformer_nvfp4" in spec:
            if len(active_loaders) != 1 or len(matching_loaders) != 2:
                raise ValueError(
                    f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 {exp_ltype}, "
                    f"got active={len(active_loaders)} muted={len(muted_loaders)} total={len(matching_loaders)}"
                )
            _validate_muted_nvfp4_sibling(
                name, doc, muted_loaders,
                expected_nvfp4=spec["loader_transformer_nvfp4"],
                expected_dir="diffusion_models",
                expected_type=exp_ltype,
            )
        else:
            if len(matching_loaders) != 1 or matching_loaders[0][0].get("mode", 0) != 0:
                raise ValueError(f"{name}: expected unique active {exp_ltype}, got {len(matching_loaders)}")
        _lnode, lvals = active_loaders[0]
        if lvals.get("transformer") != spec["loader_transformer"]:
            raise ValueError(
                f"{name}: {exp_ltype}.transformer={lvals.get('transformer')!r} != {spec['loader_transformer']!r}"
            )
        if lvals.get("sparse_attn") != spec["loader_sparse_attn"]:
            raise ValueError(
                f"{name}: {exp_ltype}.sparse_attn={lvals.get('sparse_attn')!r} != {spec['loader_sparse_attn']!r}"
            )
        if lvals.get("quality_enhance") is not True:
            raise ValueError(f"{name}: {exp_ltype}.quality_enhance must be True")
        if muted_loaders:
            _mnode, mvals = next((n, v) for n, v in matching_loaders if n.get("mode", 0) == 2)
            if mvals.get("quality_enhance") is not True:
                raise ValueError(f"{name}: muted {exp_ltype}.quality_enhance must be True")
        if lvals.get("step_cache") != 0.0 or lvals.get("block_cache") != 0.0:
            raise ValueError(f"{name}: {exp_ltype} step_cache/block_cache must be 0.0")
        if spec["kind"] == "video" and lvals.get("audio_enhance") is not False:
            raise ValueError(f"{name}: {exp_ltype}.audio_enhance must be False")

    if any(n.get("type") in ("VAELoader", "QuantFuncH3VAE") for n in doc["nodes"]):
        raise ValueError(f"{name}: standalone FaceRefine workflow must use QuantFuncFastVAE, not VAELoader/QuantFuncH3VAE")
    qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
    active_qf_vaes = [n for n in qf_vaes if n.get("mode", 0) == 0]
    muted_qf_vaes = [n for n in qf_vaes if n.get("mode", 0) == 2]
    if "vae_nvfp4_file" in spec:
        if len(active_qf_vaes) != 1 or len(qf_vaes) != 2:
            raise ValueError(
                f"{name}: expected 1 active INT4 + 1 muted SM120 NVFP4 QuantFuncFastVAE, "
                f"got active={len(active_qf_vaes)} muted={len(muted_qf_vaes)} total={len(qf_vaes)}"
            )
        _validate_muted_nvfp4_sibling(
            name, doc, muted_qf_vaes,
            expected_nvfp4=spec["vae_nvfp4_file"], expected_dir="vae", expected_type="QuantFuncFastVAE",
        )
    else:
        if len(qf_vaes) != 1:
            raise ValueError(f"{name}: expected unique QuantFuncFastVAE node, got {len(qf_vaes)}")
    _validate_quantfunc_fast_vae_node(name, doc, active_qf_vaes[0], spec["vae_file"])
    if "vae_title" in spec and active_qf_vaes[0].get("title") != spec["vae_title"]:
        raise ValueError(f"{name}: QuantFuncFastVAE title={active_qf_vaes[0].get('title')!r} != {spec['vae_title']!r}")

    clip_nodes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP" and n.get("mode", 0) == 0]
    if len(clip_nodes) != 1:
        raise ValueError(f"{name}: expected unique active QuantFuncFastCLIP")
    clip_wv = clip_nodes[0].get("widgets_values") or []
    if clip_wv != [H3_TEXT_ENCODER_FILE, "minimax", "int8", "off", "default"]:
        raise ValueError(
            f"{name}: QuantFuncFastCLIP must use {H3_TEXT_ENCODER_FILE!r} with type 'minimax', got {clip_wv!r}"
        )

    if spec["kind"] == "image":
        _check_loader_clip_vae_models(name, doc, (
            ("QuantFuncH3ImageLoader", "diffusion_models", spec["loader_transformer"]),
            ("QuantFuncFastCLIP", "text_encoders", H3_TEXT_ENCODER_FILE),
            ("QuantFuncFastVAE", "vae", spec["vae_file"]),
        ))

    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}

    def _in_src(node, slot_name, expected_ltype):
        inp = next((i for i in (node.get("inputs") or []) if i.get("name") == slot_name), None)
        if inp is None:
            raise ValueError(f"{name}: {node['type']} missing input {slot_name!r}")
        lid = inp.get("link")
        if lid is None:
            return None
        if lid not in links_by_id:
            raise ValueError(f"{name}: {node['type']}.{slot_name} dangling link {lid!r}")
        lnk = links_by_id[lid]
        if lnk[5] != expected_ltype:
            raise ValueError(f"{name}: {node['type']}.{slot_name} link type {lnk[5]!r} != {expected_ltype!r}")
        return nodes_by_id[lnk[1]], lnk[2]

    fd_img = _in_src(fd, "images", "IMAGE")
    if fd_img is None or fd_img[0].get("type") != spec["src_type"] or fd_img[0].get("mode", 0) != 0:
        raise ValueError(f"{name}: {FACE_DETECT_NODE_TYPE}.images must wire from active {spec['src_type']}")
    src_node = fd_img[0]

    rr_img = _in_src(rr, "images", "IMAGE")
    if rr_img is None or rr_img[0]["id"] != src_node["id"]:
        raise ValueError(
            f"{name}: {REGION_REFINE_NODE_TYPE}.images must wire from the same {spec['src_type']} id={src_node['id']}"
        )

    rr_track = _in_src(rr, "region_track", "QF_REGION_TRACK")
    if rr_track is None or rr_track[0]["id"] != fd["id"]:
        raise ValueError(
            f"{name}: {REGION_REFINE_NODE_TYPE}.region_track must wire from {FACE_DETECT_NODE_TYPE} id={fd['id']}"
        )
    fd_out_links = (fd.get("outputs") or [{}])[0].get("links") or []
    fd_dst_ids = [links_by_id[lid][3] for lid in fd_out_links if lid in links_by_id]
    if fd_dst_ids != [rr["id"]]:
        raise ValueError(
            f"{name}: {FACE_DETECT_NODE_TYPE}.region_track must wire exclusively to {REGION_REFINE_NODE_TYPE} id={rr['id']}, got {fd_dst_ids!r}"
        )

    for slot_name, ltype, exp_src_type in (
        ("model", "MODEL", spec["model_src_type"]),
        ("vae", "VAE", spec["vae_src_type"]),
        ("positive", "CONDITIONING", spec["pos_src_type"]),
    ):
        src = _in_src(rr, slot_name, ltype)
        if src is None or src[0].get("type") != exp_src_type or src[0].get("mode", 0) != 0:
            raise ValueError(
                f"{name}: {REGION_REFINE_NODE_TYPE}.{slot_name} must wire from active {exp_src_type}, "
                f"got {src[0].get('type') if src else None!r}"
            )
    neg_src = _in_src(rr, "negative", "CONDITIONING")
    if spec["has_neg"] and (neg_src is None or neg_src[0].get("mode", 0) != 0):
        raise ValueError(f"{name}: {REGION_REFINE_NODE_TYPE}.negative must be wired")
    if not spec["has_neg"] and neg_src is not None:
        raise ValueError(f"{name}: {REGION_REFINE_NODE_TYPE}.negative should stay unwired")

    rr_out_links = (rr.get("outputs") or [{}])[0].get("links") or []
    rr_dst_nodes = [nodes_by_id[links_by_id[lid][3]] for lid in rr_out_links if lid in links_by_id]
    if len(rr_dst_nodes) != 1 or rr_dst_nodes[0].get("type") != spec["sink_type"] or rr_dst_nodes[0].get("mode", 0) != 0:
        raise ValueError(
            f"{name}: {REGION_REFINE_NODE_TYPE}.images must wire to unique active {spec['sink_type']}, "
            f"got {[n.get('type') for n in rr_dst_nodes]!r}"
        )
    sink = rr_dst_nodes[0]
    src_out_links = (src_node.get("outputs") or [{}])[0].get("links") or []
    src_dst_types = {nodes_by_id[links_by_id[lid][3]].get("type") for lid in src_out_links if lid in links_by_id}
    if spec["sink_type"] in src_dst_types:
        raise ValueError(
            f"{name}: {spec['src_type']} must not bypass {REGION_REFINE_NODE_TYPE} directly to {spec['sink_type']}"
        )

    if spec["kind"] == "video":
        # LoadVideo -> GetVideoComponents
        gvc_vid = _in_src(src_node, "video", "VIDEO")
        if gvc_vid is None or gvc_vid[0].get("type") != "LoadVideo" or gvc_vid[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: GetVideoComponents.video must wire from active LoadVideo")
        lv = gvc_vid[0]
        lv_wv = lv.get("widgets_values")
        if not isinstance(lv_wv, list) or not lv_wv or not isinstance(lv_wv[0], str) or not lv_wv[0].strip():
            raise ValueError(f"{name}: LoadVideo missing valid video filename widget")
        # CreateVideo must wire all 5 lossless pass-through inputs (images + audio + fps + bit_depth + color_space)
        for cv_slot, exp_ltype, exp_node, exp_out_slot in (
            ("images", "IMAGE", rr, 0),
            ("audio", "AUDIO", src_node, 1),
            ("fps", "FLOAT", src_node, 2),
            ("bit_depth", "COMBO", src_node, 3),
            ("color_space", "COMBO", src_node, 4),
        ):
            wired = _in_src(sink, cv_slot, exp_ltype)
            if wired is None or wired[0]["id"] != exp_node["id"] or wired[1] != exp_out_slot:
                raise ValueError(
                    f"{name}: CreateVideo.{cv_slot} must wire from {exp_node['type']}:{exp_out_slot} ({exp_ltype}), got {wired!r}"
                )
        # CreateVideo -> QuantFuncSaveVideo (full 8-slot schema + dual widgets_values/widgets_values_named lock)
        saves = [n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 0]
        if len(saves) != 1:
            raise ValueError(f"{name}: expected unique active QuantFuncSaveVideo node")
        sv = saves[0]
        if (sv.get("properties") or {}).get("Node name for S&R") != "QuantFuncSaveVideo":
            raise ValueError(f"{name}: QuantFuncSaveVideo missing properties['Node name for S&R']=='QuantFuncSaveVideo'")
        exp_slots = [
            ("video", "VIDEO"),
            ("images", "IMAGE"),
            ("audio", "AUDIO"),
            ("filename_prefix", "STRING"),
            ("encoder", "COMBO"),
            ("crf", "INT"),
            ("preset", "COMBO"),
            ("fps", "FLOAT"),
        ]
        got_slots = [(i.get("name"), i.get("type")) for i in (sv.get("inputs") or [])]
        if got_slots != exp_slots:
            raise ValueError(f"{name}: QuantFuncSaveVideo 8-slot inputs mismatch: got {got_slots!r} != {exp_slots!r}")
        sv_vid = _in_src(sv, "video", "VIDEO")
        if sv_vid is None or sv_vid[0]["id"] != sink["id"]:
            raise ValueError(f"{name}: QuantFuncSaveVideo.video must wire from CreateVideo id={sink['id']}")
        sv_wv = sv.get("widgets_values")
        exp_wv = [spec["save_prefix"], "auto", 18, "fast", 24.0]
        if sv_wv != exp_wv:
            raise ValueError(f"{name}: QuantFuncSaveVideo widgets_values={sv_wv!r} != {exp_wv!r}")
        sv_wvn = sv.get("widgets_values_named")
        exp_wvn = {
            "filename_prefix": spec["save_prefix"],
            "encoder": "auto",
            "crf": 18,
            "preset": "fast",
            "fps": 24.0,
        }
        if sv_wvn != exp_wvn:
            raise ValueError(f"{name}: QuantFuncSaveVideo widgets_values_named={sv_wvn!r} != {exp_wvn!r}")
    else:
        # Image: SaveImage prefix check
        si_wv = sink.get("widgets_values")
        if not isinstance(si_wv, list) or not si_wv or si_wv[0] != spec["save_prefix"]:
            raise ValueError(f"{name}: SaveImage filename_prefix={si_wv!r} != {spec['save_prefix']!r}")

    note = next(n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote")
    ntext = note["widgets_values"][0]
    req_note_toks = [
        FACE_DETECT_NODE_TYPE,
        REGION_REFINE_NODE_TYPE,
        FACE_DETECT_DEFAULT_DETECTOR,
        FACE_DETECT_MODEL_URL,
        "ComfyUI/models/facedetection/",
        "ref_images",
        "adaptive_denoise",
        "identity_anchor",
        "QuantFuncFastVAE",
    ]
    if spec["kind"] == "video":
        req_note_toks.extend(["shot_cut_detect", "chunk_frames", "overlap_frames", "LoadVideo", "GetVideoComponents", "CreateVideo"])
    for tok in req_note_toks:
        if tok not in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 missing region-refine token {tok!r}")
    for stale_tok in ("enabled = false", "QuantFuncH3VAE", "attention_mode = sparse"):
        if stale_tok in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale {stale_tok!r}")


_MOSS_STOCK_CLIP_WORKFLOWS = frozenset({
    "QuantFunc-MOSS-Image-t2i.json",
    "QuantFunc-MOSS-Image-edit.json",
})
_MINIMAX_STOCK_CLIP_WORKFLOWS = frozenset()
_STOCK_CLIP_WORKFLOWS = _MOSS_STOCK_CLIP_WORKFLOWS | _MINIMAX_STOCK_CLIP_WORKFLOWS
_FAST_CLIP_WIDGET_KEYS = ["clip_name", "type", "attention_backend", "sparse_attn", "device"]
_AUTO_CLIP_ATTN_WORKFLOWS = frozenset()


def _validate_clip_nodes(name, doc):
    """Enforce stock CLIPLoader on MOSS workflows (2) and QuantFuncFastCLIP on all other CLIP-bearing workflows (38)."""
    fast_clips = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP"]
    stock_clips = [n for n in doc["nodes"] if n.get("type") == "CLIPLoader"]
    if name in _STOCK_CLIP_WORKFLOWS:
        if fast_clips:
            raise ValueError(f"{name}: workflow must keep stock CLIPLoader (not QuantFuncFastCLIP)")
        if len(stock_clips) != 1 or stock_clips[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: workflow expected 1 active CLIPLoader, got {len(stock_clips)}")
        return
    if stock_clips:
        raise ValueError(f"{name}: non-MOSS workflow must use QuantFuncFastCLIP instead of stock CLIPLoader")
    for node in fast_clips:
        nid = node.get("id")
        props = node.get("properties")
        if not isinstance(props, dict) or props.get("Node name for S&R") != "QuantFuncFastCLIP":
            raise ValueError(
                f"{name}: QuantFuncFastCLIP node {nid} S&R={props.get('Node name for S&R') if isinstance(props, dict) else None!r} != 'QuantFuncFastCLIP'"
            )
        if node.get("inputs"):
            raise ValueError(f"{name}: QuantFuncFastCLIP node {nid} must have empty inputs[], got {node.get('inputs')!r}")
        expected_clip_attn = "auto" if name in _AUTO_CLIP_ATTN_WORKFLOWS else "int8"
        wv = node.get("widgets_values")
        if (
            not isinstance(wv, list)
            or len(wv) != 5
            or not isinstance(wv[0], str)
            or not wv[0].strip()
            or not isinstance(wv[1], str)
            or not wv[1].strip()
            or wv[2] != expected_clip_attn
            or wv[3] != "off"
            or wv[4] not in ("default", "cpu")
        ):
            raise ValueError(
                f"{name}: QuantFuncFastCLIP node {nid} widgets_values={wv!r} must be "
                f"[clip_name, type, {expected_clip_attn!r}, 'off', 'default'|'cpu']"
            )
        wvn = node.get("widgets_values_named")
        if isinstance(wvn, dict):
            if list(wvn.keys()) != _FAST_CLIP_WIDGET_KEYS:
                raise ValueError(
                    f"{name}: QuantFuncFastCLIP node {nid} widgets_values_named keys={list(wvn)!r} != {_FAST_CLIP_WIDGET_KEYS!r}"
                )
            for idx, k in enumerate(_FAST_CLIP_WIDGET_KEYS):
                if wvn[k] != wv[idx]:
                    raise ValueError(
                        f"{name}: QuantFuncFastCLIP node {nid} widgets_values_named[{k!r}]={wvn[k]!r} != {wv[idx]!r}"
                    )


def validate_workflow(name, raw_text, loader_schemas):
    """Validate one shipped example workflow JSON against all plugin contracts."""
    if not isinstance(raw_text, str):
        raise ValueError(f"{name}: raw_text must be str")
    doc = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(doc, dict):
        raise ValueError(f"{name}: top-level JSON must be an object")

    _check_topology(name, doc)
    _check_hygiene(name, raw_text, doc)
    _validate_clip_nodes(name, doc)
    _validate_all_samplers_res_multistep(name, doc)
    _validate_all_seeds_randomize(name, doc)

    loaders = []
    for node in doc["nodes"]:
        ntype = node.get("type") or ""
        if ntype.startswith("QuantFunc") and ntype.endswith("Loader"):
            loaders.append((node, _validate_loader_node(name, node, loader_schemas)))
        elif ntype == "QuantFuncFastVAE":
            if not (
                node.get("mode", 0) == 2
                and name in (set(H3_LIGHTX2V_4STEP_SPECS) | set(H3_FLEX_6STEP_SPECS) | {"QuantFunc-FaceRefine-Video.json"})
            ):
                _validate_quantfunc_fast_vae_node(name, doc, node)
    if not loaders:
        raise ValueError(f"{name}: workflow contains zero QuantFunc*Loader nodes")

    _validate_bilingual_usage_and_quality_notes(name, doc, loaders)
    _validate_cond_select(name, doc)

    if name.startswith("QuantFunc-QwenImage21-"):
        _validate_qi21(name, doc, loaders)
    elif name.startswith("QuantFunc-LTX25-"):
        _validate_ltx25(name, doc, loaders)
    elif name.startswith("QuantFunc-Wan22-"):
        _validate_wan22(name, doc, loaders)
    elif name.startswith("QuantFunc-SCAIL2-"):
        _validate_scail2(name, doc, loaders)
    elif name.startswith("QuantFunc-Ideogram46-"):
        _validate_ideogram46(name, doc, loaders)
    elif name.startswith("QuantFunc-Krea2-"):
        _validate_krea2(name, doc, loaders)
    elif name.startswith("QuantFunc-MiniMaxH3-Image-"):
        _validate_h3_image(name, doc, loaders)
    elif name.startswith("QuantFunc-MOSS-Image-"):
        _validate_moss_image(name, doc, loaders)
    elif name.startswith("QuantFunc-MiniMaxH3-"):
        _validate_minimax_h3(name, raw_text, doc, loaders)

    _validate_face_detect_region_refine(name, doc, loaders=loaders)
    return doc


_VSR_WORKFLOW_CONTRACTS = {
    "QuantFunc-PSSR-VideoUpscale.json": {
        "loader_type": "QuantFuncPSSRLoader",
        "loader_keys": [
            "base_model", "draft_model", "vae_name", "empty_context_file",
            "offload_mode", "attention_backend", "vram_budget_mb", "pinned_memory",
            "gpu_devices",
        ],
        "upscale_type": "QuantFuncPSSRUpscale",
        "upscale_keys": [
            "mode", "scale", "target_preset", "target_width", "target_height",
            "tile_size", "tile_overlap", "window_frames", "window_overlap",
            "color_match", "detail_restore", "static_stabilize", "single_pass_decode",
        ],
        "note_tokens": ("Usage (English)", "用法说明（中文）", "QuantFunc PSSR Loader", "PSSR"),
    },
    "QuantFunc-Upscale-SeedVR2-4K.json": {
        "loader_type": "QuantFuncSeedVR2Loader",
        "loader_keys": ["dit_name", "vae_name", "variant", "attention_backend", "offload_mode", "vram_budget_mb", "gpu_devices"],
        "upscale_type": "QuantFuncSeedVR2Upscale",
        "upscale_keys": [
            "target_resolution", "batch_size", "seed", "control_after_generate",
            "noise_scale", "color_correction", "fidelity_blend", "tile_size", "tile_overlap",
        ],
        "expected_defaults": {"tile_size": 960},
        "note_tokens": ("Usage (English)", "用法说明（中文）", "QuantFunc SeedVR2 Loader", "SeedVR2"),
    },
    "QuantFunc-Upscale-RelayVSR-4K.json": {
        "loader_type": "QuantFuncRelayVSRLoader",
        "loader_keys": ["dit_name", "vae_name", "upscale_factor", "attention_backend", "offload_mode", "vram_budget_mb", "gpu_devices"],
        "upscale_type": "QuantFuncRelayVSRUpscale",
        "upscale_keys": [
            "detail", "seed", "control_after_generate",
            "noise_scale", "color_correction", "fidelity_blend", "tile_size", "tile_overlap",
        ],
        "expected_defaults": {"detail": 1.4, "color_correction": "wavelet"},
        "note_tokens": (
            "Usage (English)", "用法说明（中文）", "QuantFunc RelayVSR Loader", "RelayVSR",
            "Saved with `detail = 1.4`", "Saved with `color_correction = wavelet`",
            "预置 `detail = 1.4`", "预置 `color_correction = wavelet`",
        ),
        "stale_note_tokens": (
            "default `1.0`", "默认 `1.0`",
            "Keep `color_correction` at `none`", "默认使用 `color_correction=none`",
        ),
    },
    "QuantFunc-Upscale-FlashVSR-4K.json": {
        "loader_type": "QuantFuncFlashVSRLoader",
        "loader_keys": [
            "dit_name", "lq_proj_name", "vae_or_tcdecoder_name", "prompt_emb_name",
            "lq_proj_mode", "mode", "upscale_factor", "attention_backend", "offload_mode", "vram_budget_mb",
            "gpu_devices",
        ],
        "loader_defaults": {"lq_proj_mode": "buffer"},
        "upscale_type": "QuantFuncFlashVSRUpscale",
        "upscale_keys": [
            "topk_ratio", "kv_ratio", "local_range", "seed", "control_after_generate",
            "noise_scale", "color_correction", "fidelity_blend", "tile_size", "tile_overlap",
        ],
        "note_tokens": (
            "Usage (English)", "用法说明（中文）", "QuantFunc FlashVSR Loader", "FlashVSR",
            "`buffer` for FlashVSR v1.0", "`causal` for FlashVSR v1.1",
            "`buffer` 对应 FlashVSR v1.0", "`causal` 对应 FlashVSR v1.1",
        ),
        "stale_note_tokens": (
            "`causal` for FlashVSR v1,", "`buffer` for FlashVSR+ v1.1",
            "`causal` 对应 FlashVSR，", "`buffer` 对应 FlashVSR+",
        ),
    },
    "QuantFunc-OpenH3-Regenerate-2K-IC.json": {
        "h3_variant": "regenerate_2k_ic",
        "target_resolution": "2k",
        "tile_mode": "auto",
        "note_tokens": ("Usage (English)", "用法说明（中文）", "QuantFunc H3 Loader", "QuantFunc Universal Fast VAE", "Open-H3-Regenerate-2K-IC"),
    },
    "QuantFunc-OpenH3-Regenerate-4K.json": {
        "h3_variant": "regenerate_2k",
        "target_resolution": "4k",
        "tile_mode": "tiled",
        "note_tokens": ("Usage (English)", "用法说明（中文）", "QuantFunc H3 Loader", "QuantFunc Universal Fast VAE", "3840x2160"),
    },
    "QuantFunc-Kandinsky-ImageSR-2.0.json": {
        "loader_type": "QuantFuncKandinskyImageSRLoader",
        "loader_keys": [
            "dit_name", "vae_name", "variant", "attention_backend",
            "offload_mode", "vram_budget_mb", "gpu_devices",
        ],
        "upscale_type": "QuantFuncKandinskyImageSRUpscale",
        "upscale_keys": [
            "scale", "creativity", "tile_size", "tile_overlap", "color_correction",
        ],
        "expected_defaults": {"scale": "x2", "creativity": 2},
        "note_tokens": (
            "Usage (English)", "用法说明（中文）", "QuantFunc Kandinsky ImageSR 2.0 Loader", "Base 4B",
            "`x2` default", "`2` = natural default", "`x2` 默认", "`2` 自然默认",
        ),
        "stale_note_tokens": ("`4` = balanced default", "`4` 推荐均衡"),
    },
    "QuantFunc-Kandinsky-ImageSR-2.0-Flash.json": {
        "loader_type": "QuantFuncKandinskyImageSRLoader",
        "loader_keys": [
            "dit_name", "vae_name", "variant", "attention_backend",
            "offload_mode", "vram_budget_mb", "gpu_devices",
        ],
        "upscale_type": "QuantFuncKandinskyImageSRUpscale",
        "upscale_keys": [
            "scale", "creativity", "tile_size", "tile_overlap", "color_correction",
        ],
        "expected_defaults": {"scale": "x2", "creativity": 2},
        "note_tokens": (
            "Usage (English)", "用法说明（中文）", "QuantFunc Kandinsky ImageSR 2.0 Loader", "Flash 2B",
            "`x2` default", "default `2`", "`x2` 默认", "默认 `2`",
        ),
        "stale_note_tokens": ("default `4`", "默认 `4`"),
    },
    "QuantFunc-Kandinsky-6.0-VSR-2.0.json": {
        "loader_type": "QuantFuncKandinskyVideoSRLoader",
        "loader_keys": [
            "dit_name", "vae_name", "latent_upscaler_name", "attention_backend",
            "offload_mode", "vram_budget_mb", "gpu_devices",
        ],
        "upscale_type": "QuantFuncKandinskyVideoSRUpscale",
        "upscale_keys": [
            "scale", "seed", "control_after_generate", "steps", "frame_rate",
            "target_resolution", "overlap", "window_frames", "window_overlap", "stitch_mode",
        ],
        "kandinsky_vsr_front4": ("2x", 42, "randomize", 2),
        "note_tokens": ("Usage (English)", "用法说明（中文）", "QuantFunc Kandinsky 6.0 Video SR Loader", "Kandinsky 6.0 Video SR 2.0"),
    },
}


_VSR_NODE_ENUM_CACHE = None


def _load_vsr_node_enum_choices():
    """Return {(node_type, widget_name): list_of_allowed_values} for static VSR/PSSR/Kandinsky enum dropdowns."""
    global _VSR_NODE_ENUM_CACHE
    if _VSR_NODE_ENUM_CACHE is not None:
        return _VSR_NODE_ENUM_CACHE
    import importlib  # noqa: PLC0415
    import _source_map as _sm  # noqa: PLC0415

    out = {}
    vsr_modules = (
        ("qf_internal.vsr.pssr", ("QuantFuncPSSRLoader", "QuantFuncPSSRUpscale")),
        ("qf_internal.vsr.seedvr2", ("QuantFuncSeedVR2Loader", "QuantFuncSeedVR2Upscale")),
        ("qf_internal.vsr.relayvsr", ("QuantFuncRelayVSRLoader", "QuantFuncRelayVSRUpscale")),
        ("qf_internal.vsr.flashvsr", ("QuantFuncFlashVSRLoader", "QuantFuncFlashVSRUpscale")),
        (
            "qf_internal.vsr.kandinsky_sr",
            (
                "QuantFuncKandinskyImageSRLoader",
                "QuantFuncKandinskyImageSRUpscale",
                "QuantFuncKandinskyVideoSRLoader",
                "QuantFuncKandinskyVideoSRUpscale",
            ),
        ),
    )
    with _sm.install_comfy_stubs():
        for mod_name, cls_names in vsr_modules:
            mod = importlib.import_module(mod_name)
            for cname in cls_names:
                cls = getattr(mod, cname, None)
                if cls is None or not hasattr(cls, "INPUT_TYPES"):
                    continue
                it = cls.INPUT_TYPES() or {}
                for section in (it.get("required") or {}, it.get("optional") or {}):
                    for wname, wspec in section.items():
                        if isinstance(wspec, (list, tuple)) and wspec and isinstance(wspec[0], (list, tuple)):
                            cands = list(wspec[0])
                            if len(cands) >= 2:
                                out[(cname, wname)] = cands
    _VSR_NODE_ENUM_CACHE = out
    return out


def validate_vsr_workflow(name, raw_text, loader_schemas):
    """Validate Track 3/4 PSSR, OpenH3-Regenerate, and Top-3 VSR shipped workflows."""
    if name not in _VSR_WORKFLOW_CONTRACTS:
        raise ValueError(f"{name}: unknown VSR workflow")
    doc = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(doc, dict):
        raise ValueError(f"{name}: top-level JSON must be an object")
    _check_topology(name, doc)
    _check_hygiene(name, raw_text, doc)
    _validate_clip_nodes(name, doc)
    spec = _VSR_WORKFLOW_CONTRACTS[name]
    note = next((n for n in doc["nodes"] if n.get("id") == 1 and n.get("type") == "MarkdownNote"), None)
    if note is None or not isinstance(note.get("widgets_values"), list) or not note["widgets_values"]:
        raise ValueError(f"{name}: missing bilingual MarkdownNote id=1")
    ntext = note["widgets_values"][0]
    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
        if note["widgets_values_named"]["text"] != ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 widgets_values_named['text'] drift")
    for tok in spec["note_tokens"]:
        if tok not in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 missing {tok!r}")
    for stale in spec.get("stale_note_tokens", ()):
        if stale in ntext:
            raise ValueError(f"{name}: MarkdownNote id=1 contains stale default {stale!r}")

    if "h3_variant" in spec:
        h3_nodes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncH3Loader"]
        if len(h3_nodes) != 1:
            raise ValueError(f"{name}: expected 1 QuantFuncH3Loader, got {len(h3_nodes)}")
        lnode = h3_nodes[0]
        lprops = lnode.get("properties") or {}
        if lprops.get("qf_layout") != 12 or isinstance(lprops.get("qf_layout"), bool):
            raise ValueError(f"{name}: QuantFuncH3Loader properties.qf_layout={lprops.get('qf_layout')!r} != 12")
        h3_schema = loader_schemas["QuantFuncH3Loader"]
        exp_len = len(h3_schema["widgets"])
        wv = lnode.get("widgets_values")
        if not isinstance(wv, list) or len(wv) != exp_len:
            raise ValueError(f"{name}: QuantFuncH3Loader widgets_values len={len(wv) if isinstance(wv, list) else None} != {exp_len}")
        by_name = {k: wv[idx] for idx, (k, _) in enumerate(h3_schema["widgets"])}
        if by_name.get("pinned_memory") is not False:
            raise ValueError(f"{name}: QuantFuncH3Loader pinned_memory={by_name.get('pinned_memory')!r} != False")
        if by_name.get("quality_enhance") is not True:
            raise ValueError(f"{name}: QuantFuncH3Loader quality_enhance={by_name.get('quality_enhance')!r} != True")
        if by_name.get("attention_backend") != "int8" or by_name.get("sparse_attn") != "fast" or by_name.get("refs_speedup") is not True:
            raise ValueError(f"{name}: unexpected H3 loader dials {by_name!r}")
        fast_clips = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastCLIP" and n.get("mode", 0) == 0]
        if len(fast_clips) != 1:
            raise ValueError(f"{name}: expected 1 active QuantFuncFastCLIP, got {len(fast_clips)}")
        if (fast_clips[0].get("widgets_values") or [None])[0] != H3_TEXT_ENCODER_FILE:
            raise ValueError(f"{name}: OpenH3 QuantFuncFastCLIP must use {H3_TEXT_ENCODER_FILE!r}")
        qf_vaes = [n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE"]
        if len(qf_vaes) != 1:
            raise ValueError(f"{name}: expected 1 QuantFuncFastVAE, got {len(qf_vaes)}")
        _validate_quantfunc_fast_vae_node(name, doc, qf_vaes[0], H3_VIDEO_VAE_FILE)
        ksel = next((n for n in doc["nodes"] if n.get("type") == "KSamplerSelect"), None)
        if ksel is None or (ksel.get("widgets_values") or [None])[0] != "lcm":
            raise ValueError(f"{name}: OpenH3 workflow must wire KSamplerSelect='lcm'")
        flex_sched = next((n for n in doc["nodes"] if n.get("type") == "QuantFuncH3FlexScheduler" and n.get("mode", 0) == 0), None)
        if flex_sched is None or (flex_sched.get("widgets_values") or []) != ["6", "standard"]:
            raise ValueError(f"{name}: OpenH3 workflow must wire QuantFuncH3FlexScheduler=['6', 'standard']")
        links_by_id = {lk[0]: lk for lk in doc.get("links", []) if isinstance(lk, list) and len(lk) >= 6}
        guider = next((n for n in doc["nodes"] if n.get("type") == "BasicGuider" and n.get("mode", 0) == 0), None)
        if guider is None:
            raise ValueError(f"{name}: OpenH3 workflow missing active BasicGuider")
        g_model_link = next((i.get("link") for i in (guider.get("inputs") or []) if i.get("name") == "model"), None)
        g_lk = links_by_id.get(g_model_link)
        if g_lk is None or g_lk[1] != lnode["id"]:
            raise ValueError(f"{name}: OpenH3 BasicGuider.model must wire directly from QuantFuncH3Loader")
        f_model_link = next((i.get("link") for i in (flex_sched.get("inputs") or []) if i.get("name") == "model"), None)
        f_lk = links_by_id.get(f_model_link)
        if f_lk is None or f_lk[1] != lnode["id"]:
            raise ValueError(f"{name}: OpenH3 QuantFuncH3FlexScheduler.model must wire directly from QuantFuncH3Loader")
        regens = [n for n in doc["nodes"] if n.get("type") == "QuantFuncOpenH3Regenerate"]
        if len(regens) != 1:
            raise ValueError(f"{name}: expected 1 QuantFuncOpenH3Regenerate, got {len(regens)}")
        rnode = regens[0]
        nlora = next((n for n in doc["nodes"] if n.get("type") == "QuantFuncNativeLoRA" and n.get("mode", 0) == 0), None)
        if nlora is None:
            raise ValueError(f"{name}: OpenH3 workflow missing active QuantFuncNativeLoRA")
        lora_targets = [lk[3] for lk in doc.get("links", []) if isinstance(lk, list) and len(lk) >= 6 and lk[1] == nlora["id"]]
        if lora_targets != [rnode["id"]]:
            raise ValueError(f"{name}: OpenH3 QuantFuncNativeLoRA must connect exclusively to QuantFuncOpenH3Regenerate, got {lora_targets!r}")
        rwv = rnode.get("widgets_values") or []
        rwvn = rnode.get("widgets_values_named") or {}
        if len(rwv) != 21 or len(rwvn) != 21:
            raise ValueError(f"{name}: QuantFuncOpenH3Regenerate malformed widgets (expected 21)")
        if rwv[5] not in ("fixed", "increment", "decrement", "randomize") or rwvn.get("control_after_generate") != rwv[5]:
            raise ValueError(f"{name}: QuantFuncOpenH3Regenerate missing/invalid control_after_generate after seed")
        if rwvn.get("variant") != spec["h3_variant"]:
            raise ValueError(f"{name}: OpenH3 variant={rwvn.get('variant')!r} != {spec['h3_variant']!r}")
        if rwvn.get("target_resolution") != spec["target_resolution"]:
            raise ValueError(f"{name}: OpenH3 target_resolution={rwvn.get('target_resolution')!r} != {spec['target_resolution']!r}")
        if rwvn.get("tile_mode") != spec["tile_mode"]:
            raise ValueError(f"{name}: OpenH3 tile_mode={rwvn.get('tile_mode')!r} != {spec['tile_mode']!r}")
        if spec["target_resolution"] == "4k":
            ss = rwvn.get("sharp_strength")
            if rwvn.get("sharp_model") != "none" or isinstance(ss, bool) or ss != 0.0:
                raise ValueError(
                    f"{name}: OpenH3 4K must disable sharp_model/sharp_strength ('none'/0.0), "
                    f"got {rwvn.get('sharp_model')!r}/{ss!r}"
                )
        if list(rwvn.values()) != rwv:
            raise ValueError(f"{name}: QuantFuncOpenH3Regenerate widgets_values_named out of sync with widgets_values")
        return doc

    vsr_enums = _load_vsr_node_enum_choices()
    for role_key, keys_key in (("loader_type", "loader_keys"), ("upscale_type", "upscale_keys")):
        ntype = spec[role_key]
        exp_keys = spec[keys_key]
        hits = [n for n in doc["nodes"] if n.get("type") == ntype]
        if len(hits) != 1 or hits[0].get("mode", 0) != 0:
            raise ValueError(f"{name}: expected 1 active {ntype}, got {len(hits)}")
        node = hits[0]
        wv = node.get("widgets_values")
        wvn = node.get("widgets_values_named")
        if not isinstance(wv, list) or len(wv) != len(exp_keys):
            raise ValueError(f"{name}: {ntype} widgets_values len={len(wv) if isinstance(wv, list) else None} != {len(exp_keys)}")
        if not isinstance(wvn, dict) or list(wvn.keys()) != exp_keys:
            raise ValueError(f"{name}: {ntype} widgets_values_named keys={list(wvn) if isinstance(wvn, dict) else None} != {exp_keys!r}")
        for idx, k in enumerate(exp_keys):
            if wvn[k] != wv[idx]:
                raise ValueError(f"{name}: {ntype}.{k} mismatch {wvn[k]!r} != {wv[idx]!r}")
            allowed = vsr_enums.get((ntype, k))
            if allowed is not None and wv[idx] not in allowed:
                raise ValueError(f"{name}: {ntype}.{k}={wv[idx]!r} not in allowed choices {allowed!r}")
        if "pinned_memory" in wvn and wvn["pinned_memory"] is not False:
            raise ValueError(f"{name}: {ntype}.pinned_memory={wvn['pinned_memory']!r} != False")
        if "control_after_generate" in wvn and wvn["control_after_generate"] != "randomize":
            raise ValueError(f"{name}: {ntype}.control_after_generate={wvn['control_after_generate']!r} != 'randomize'")
        defaults_key = "loader_defaults" if role_key == "loader_type" else "expected_defaults"
        for dk, dv in spec.get(defaults_key, {}).items():
            actual = wvn.get(dk)
            if isinstance(actual, bool) != isinstance(dv, bool) or actual != dv:
                raise ValueError(f"{name}: {ntype}.{dk}={actual!r} != {dv!r}")
    if "kandinsky_vsr_front4" in spec:
        if "euler" in ntext.lower():
            raise ValueError(f"{name}: MarkdownNote must not mention 'euler'")
        unode = next(n for n in doc["nodes"] if n.get("type") == "QuantFuncKandinskyVideoSRUpscale")
        uwv = unode.get("widgets_values") or []
        exp_f4 = spec["kandinsky_vsr_front4"]
        if tuple(uwv[:4]) != exp_f4:
            raise ValueError(f"{name}: QuantFuncKandinskyVideoSRUpscale front 4 widgets={tuple(uwv[:4])!r} != {exp_f4!r}")
        cnode = next((n for n in doc["nodes"] if n.get("type") == "CreateVideo"), None)
        if cnode is None:
            raise ValueError(f"{name}: missing CreateVideo node")
        links_by_id = {lk[0]: lk for lk in doc.get("links", []) if isinstance(lk, list) and len(lk) >= 6}
        c_inputs = {inp.get("name"): inp.get("link") for inp in (cnode.get("inputs") or [])}
        for cname, exp_slot in (("images", 0), ("fps", 1), ("audio", 2)):
            lid = c_inputs.get(cname)
            lk = links_by_id.get(lid)
            if lk is None or lk[1] != unode["id"] or lk[2] != exp_slot or lk[3] != cnode["id"]:
                raise ValueError(
                    f"{name}: CreateVideo.{cname} must link from QuantFuncKandinskyVideoSRUpscale slot {exp_slot}, got {lk!r}"
                )
    return doc


class ExampleWorkflowsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = load_loader_schemas()
        all_on_disk = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(WORKFLOW_DIR.glob("*.json"))
        }
        cls.all_raw_workflows = all_on_disk
        cls.raw_workflows = {k: v for k, v in all_on_disk.items() if k in EXPECTED_WORKFLOWS}
        cls.vsr_raw_workflows = {k: v for k, v in all_on_disk.items() if k in VSR_WORKFLOWS}

    def _widget_index(self, cls_name, wname):
        return [k for k, _ in self.schemas[cls_name]["widgets"]].index(wname)

    def _mutate_doc(self, wf_name, mutator):
        raw = self.all_raw_workflows[wf_name] if wf_name in self.all_raw_workflows else self.raw_workflows[wf_name]
        doc = copy.deepcopy(json.loads(raw))
        mutator(doc)
        return json.dumps(doc, indent=2, ensure_ascii=False)

    def test_exact_36_example_workflows_exist_and_schemas_loaded(self):
        self.assertEqual(len(self.all_raw_workflows), 49)
        self.assertEqual(set(self.all_raw_workflows), ALL_SHIPPED_WORKFLOWS)
        self.assertEqual(len(self.raw_workflows), 40)
        self.assertEqual(set(self.raw_workflows), EXPECTED_WORKFLOWS)
        self.assertEqual(len(self.vsr_raw_workflows), 9)
        self.assertEqual(set(self.vsr_raw_workflows), VSR_WORKFLOWS)
        self.assertEqual(
            set(self.schemas),
            {
                "QuantFuncLTXLoader",
                "QuantFuncKrea2Loader",
                "QuantFuncQwenImage21Loader",
                "QuantFuncH3Loader",
                "QuantFuncH3ImageLoader",
                "QuantFuncMOSSImageLoader",
                "QuantFuncFlux2Loader",
                "QuantFuncFlux3Loader",
                "QuantFuncQwenImageLoader",
                "QuantFuncWan22Loader",
                "QuantFuncScail2Loader",
                "QuantFuncIdeogram46Loader",
                "QuantFuncZImageLoader",
                "QuantFuncFibo2Loader",
            },
        )

    def test_all_20_shipped_workflows_pass_contract(self):
        h3_prefixes = []
        img_prefixes = []
        loader_count = 0
        minimax_h3_vae_files = []
        fast_vae_workflows = set()
        fast_clip_workflows = set()
        stock_clip_workflows = set()
        legacy_h3_vae_count = 0
        for wf_name, raw_text in sorted(self.raw_workflows.items()):
            with self.subTest(workflow=wf_name):
                doc = validate_workflow(wf_name, raw_text, self.schemas)
                self.assertIsInstance(doc, dict)
                if any(n.get("type") == "QuantFuncFastCLIP" and n.get("mode", 0) == 0 for n in doc["nodes"]):
                    fast_clip_workflows.add(wf_name)
                if any(n.get("type") == "CLIPLoader" and n.get("mode", 0) == 0 for n in doc["nodes"]):
                    stock_clip_workflows.add(wf_name)
                wf_loaders = [
                    n for n in doc["nodes"]
                    if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
                ]
                self.assertTrue(wf_loaders, f"{wf_name} missing QuantFunc loader")
                for lnode in wf_loaders:
                    loader_count += 1
                    pm_idx = self._widget_index(lnode["type"], "pinned_memory")
                    self.assertIs(lnode["widgets_values"][pm_idx], False, f"{wf_name} node {lnode['id']}")
                legacy_h3_vae_count += sum(1 for n in doc["nodes"] if n.get("type") == "QuantFuncH3VAE")
                active_fast_vaes = [
                    n for n in doc["nodes"] if n.get("type") == "QuantFuncFastVAE" and n.get("mode", 0) == 0
                ]
                if active_fast_vaes:
                    fast_vae_workflows.add(wf_name)
                if wf_name.startswith("QuantFunc-MiniMaxH3-"):
                    self.assertEqual(len(active_fast_vaes), 1, wf_name)
                    self.assertEqual(len(active_fast_vaes[0]["widgets_values"]), 1, wf_name)
                    minimax_h3_vae_files.append((
                        wf_name,
                        active_fast_vaes[0]["widgets_values"][0],
                    ))
                if wf_name.startswith("QuantFunc-MiniMaxH3-") and not wf_name.startswith("QuantFunc-MiniMaxH3-Image-"):
                    save = next(n for n in doc["nodes"] if n.get("type") == "QuantFuncSaveVideo" and n.get("mode", 0) == 0)
                    prefix = save["widgets_values"][0]
                    wvn = save.get("widgets_values_named")
                    if isinstance(wvn, dict) and "filename_prefix" in wvn:
                        self.assertEqual(wvn["filename_prefix"], prefix)
                    h3_prefixes.append(prefix)
                elif wf_name.startswith(("QuantFunc-MiniMaxH3-Image-", "QuantFunc-MOSS-Image-")):
                    save = next(n for n in doc["nodes"] if n.get("type") == "SaveImage")
                    img_prefixes.append(save["widgets_values"][0])
        self.assertGreaterEqual(loader_count, 21)
        self.assertEqual(legacy_h3_vae_count, 0, "shipped example workflows must use QuantFuncFastVAE, not QuantFuncH3VAE")
        self.assertEqual(
            fast_vae_workflows,
            EXPECTED_WORKFLOWS,
            "all 38/38 shipped DiT/FaceRefine workflows (incl. LTX-2.5 3-VAE) must wire QuantFuncFastVAE",
        )
        self.assertEqual(
            stock_clip_workflows,
            EXPECTED_WORKFLOWS & _STOCK_CLIP_WORKFLOWS,
            "MOSS-Image workflows should stay on stock CLIPLoader",
        )
        self.assertEqual(
            fast_clip_workflows,
            EXPECTED_WORKFLOWS - _STOCK_CLIP_WORKFLOWS,
            "all other DiT/MiniMax-H3/FaceRefine workflows must wire QuantFuncFastCLIP",
        )
        self.assertEqual(len(minimax_h3_vae_files), 10)
        video_vaes = [(w, v) for w, v in minimax_h3_vae_files if "Image-" not in w]
        image_vaes = [(w, v) for w, v in minimax_h3_vae_files if "Image-" in w]
        self.assertEqual(len(video_vaes), 8)
        self.assertTrue(all(v == H3_VIDEO_VAE_FILE for _, v in video_vaes), video_vaes)
        self.assertEqual(len(image_vaes), 2)
        self.assertTrue(
            all(v == "minimax_h3_image_vae_fp16.safetensors" for _, v in image_vaes),
            image_vaes,
        )
        self.assertEqual(len(h3_prefixes), 8)
        self.assertEqual(len(set(h3_prefixes)), 8, f"Duplicate MiniMax-H3 SaveVideo prefixes: {h3_prefixes!r}")
        self.assertEqual(len(img_prefixes), 4)
        self.assertEqual(len(set(img_prefixes)), 4, f"Duplicate MOSS/H3-Image SaveImage prefixes: {img_prefixes!r}")

    def test_all_6_vsr_and_openh3_workflows_pass_contract(self):
        vsr_fast_clip = set()
        for wf_name, raw_text in sorted(self.vsr_raw_workflows.items()):
            with self.subTest(workflow=wf_name):
                doc = validate_vsr_workflow(wf_name, raw_text, self.schemas)
                self.assertIsInstance(doc, dict)
                if any(n.get("type") == "QuantFuncFastCLIP" and n.get("mode", 0) == 0 for n in doc["nodes"]):
                    vsr_fast_clip.add(wf_name)
        self.assertEqual(
            vsr_fast_clip,
            {"QuantFunc-OpenH3-Regenerate-2K-IC.json", "QuantFunc-OpenH3-Regenerate-4K.json"},
            "both OpenH3-Regenerate workflows must wire QuantFuncFastCLIP with NVFP4 text encoder",
        )

        # Negative mutation arms proving fail-closed VSR/OpenH3 contract enforcement:
        with self.assertRaisesRegex(ValueError, "api_key"):
            def m_seedvr2_key(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncSeedVR2Loader")
                n["widgets_values_named"]["api_key"] = ""
            validate_vsr_workflow("QuantFunc-Upscale-SeedVR2-4K.json", self._mutate_doc("QuantFunc-Upscale-SeedVR2-4K.json", m_seedvr2_key), self.schemas)

        with self.assertRaisesRegex(ValueError, "pinned_memory"):
            def m_pssr_pin(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncPSSRLoader")
                n["widgets_values"][7] = True
                n["widgets_values_named"]["pinned_memory"] = True
            validate_vsr_workflow("QuantFunc-PSSR-VideoUpscale.json", self._mutate_doc("QuantFunc-PSSR-VideoUpscale.json", m_pssr_pin), self.schemas)

        # Kandinsky VSR 2.0 fail-closed workflow mutations:
        with self.assertRaisesRegex(ValueError, "front 4 widgets"):
            def m_kvsr_steps(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncKandinskyVideoSRUpscale")
                n["widgets_values"][3] = 5
                n["widgets_values_named"]["steps"] = 5
            validate_vsr_workflow("QuantFunc-Kandinsky-6.0-VSR-2.0.json", self._mutate_doc("QuantFunc-Kandinsky-6.0-VSR-2.0.json", m_kvsr_steps), self.schemas)

        # FlashVSR-4K lq_proj_mode default ("buffer") & inverted note regression mutations:
        with self.assertRaisesRegex(ValueError, "lq_proj_mode='causal' != 'buffer'"):
            def m_fvsr_causal(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncFlashVSRLoader")
                n["widgets_values"][4] = "causal"
                n["widgets_values_named"]["lq_proj_mode"] = "causal"
            validate_vsr_workflow("QuantFunc-Upscale-FlashVSR-4K.json", self._mutate_doc("QuantFunc-Upscale-FlashVSR-4K.json", m_fvsr_causal), self.schemas)

        with self.assertRaisesRegex(ValueError, "stale default"):
            def m_fvsr_note(doc):
                n = next(x for x in doc["nodes"] if x["id"] == 1 and x["type"] == "MarkdownNote")
                txt = n["widgets_values"][0] + "\n`causal` for FlashVSR v1, `buffer` for FlashVSR+ v1.1"
                n["widgets_values"][0] = txt
                n["widgets_values_named"]["text"] = txt
            validate_vsr_workflow("QuantFunc-Upscale-FlashVSR-4K.json", self._mutate_doc("QuantFunc-Upscale-FlashVSR-4K.json", m_fvsr_note), self.schemas)

        with self.assertRaisesRegex(ValueError, "control_after_generate"):
            def m_kvsr_ctrl(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncKandinskyVideoSRUpscale")
                n["widgets_values"][2] = "fixed"
                n["widgets_values_named"]["control_after_generate"] = "fixed"
            validate_vsr_workflow("QuantFunc-Kandinsky-6.0-VSR-2.0.json", self._mutate_doc("QuantFunc-Kandinsky-6.0-VSR-2.0.json", m_kvsr_ctrl), self.schemas)

        with self.assertRaisesRegex(ValueError, "euler"):
            def m_kvsr_euler(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "MarkdownNote")
                n["widgets_values"][0] += "\nUses euler sampling."
                n["widgets_values_named"]["text"] = n["widgets_values"][0]
            validate_vsr_workflow("QuantFunc-Kandinsky-6.0-VSR-2.0.json", self._mutate_doc("QuantFunc-Kandinsky-6.0-VSR-2.0.json", m_kvsr_euler), self.schemas)

        with self.assertRaisesRegex(ValueError, "CreateVideo.fps"):
            def m_kvsr_fps_link(doc):
                # Rewire CreateVideo.fps (link 7) directly from GetVideoComponents.fps (node 3 slot 2) with valid topology
                gvc = next(x for x in doc["nodes"] if x["id"] == 3)
                ups = next(x for x in doc["nodes"] if x["id"] == 5)
                ups["outputs"][1]["links"] = []
                gvc["outputs"][2]["links"].append(7)
                for lk in doc["links"]:
                    if lk[0] == 7:
                        lk[1] = 3
                        lk[2] = 2
            validate_vsr_workflow("QuantFunc-Kandinsky-6.0-VSR-2.0.json", self._mutate_doc("QuantFunc-Kandinsky-6.0-VSR-2.0.json", m_kvsr_fps_link), self.schemas)

        with self.assertRaisesRegex(ValueError, "target_resolution"):
            def m_openh3_res(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncOpenH3Regenerate")
                n["widgets_values_named"]["target_resolution"] = "1080p"
            validate_vsr_workflow("QuantFunc-OpenH3-Regenerate-4K.json", self._mutate_doc("QuantFunc-OpenH3-Regenerate-4K.json", m_openh3_res), self.schemas)

        qe_idx = self._widget_index("QuantFuncH3Loader", "quality_enhance")
        sp_idx = self._widget_index("QuantFuncH3Loader", "sparse_attn")
        rs_idx = self._widget_index("QuantFuncH3Loader", "refs_speedup")
        for oh3_wf in ("QuantFunc-OpenH3-Regenerate-2K-IC.json", "QuantFunc-OpenH3-Regenerate-4K.json"):
            with self.subTest(wf=oh3_wf, case="openh3_qe_false_rejected"):
                def m_openh3_qe(doc, idx=qe_idx):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncH3Loader")
                    n["widgets_values"][idx] = False
                with self.assertRaisesRegex(ValueError, "quality_enhance"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_qe), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_sparse_balanced_rejected"):
                def m_openh3_sp(doc, idx=sp_idx):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncH3Loader")
                    n["widgets_values"][idx] = "balanced"
                with self.assertRaisesRegex(ValueError, "unexpected H3 loader dials"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_sp), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_refs_speedup_false_rejected"):
                def m_openh3_rs(doc, idx=rs_idx):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncH3Loader")
                    n["widgets_values"][idx] = False
                with self.assertRaisesRegex(ValueError, "unexpected H3 loader dials"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_rs), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_euler_rejected"):
                def m_openh3_euler(doc):
                    n = next(x for x in doc["nodes"] if x["type"] == "KSamplerSelect")
                    n["widgets_values"] = ["euler"]
                with self.assertRaisesRegex(ValueError, "lcm"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_euler), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_guider_lora_wire_rejected"):
                def m_openh3_wire(doc):
                    n2 = next(x for x in doc["nodes"] if x["id"] == 2)
                    n3 = next(x for x in doc["nodes"] if x["id"] == 3)
                    n2["outputs"][0]["links"] = [1, 3]
                    n3["outputs"][0]["links"] = [2, 20]
                    for lk in doc["links"]:
                        if lk[0] == 2:
                            lk[1] = 3
                with self.assertRaisesRegex(ValueError, "BasicGuider.model"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_wire), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_flex_sched_two_stage_rejected"):
                def m_openh3_sched(doc):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncH3FlexScheduler")
                    n["widgets_values"] = ["6", "two_stage_sharp"]
                with self.assertRaisesRegex(ValueError, "standard"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_sched), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_flex_sched_lora_wire_rejected"):
                def m_openh3_sched_wire(doc):
                    n2 = next(x for x in doc["nodes"] if x["id"] == 2)
                    n3 = next(x for x in doc["nodes"] if x["id"] == 3)
                    n2["outputs"][0]["links"] = [1, 2]
                    n3["outputs"][0]["links"] = [3, 20]
                    for lk in doc["links"]:
                        if lk[0] == 3:
                            lk[1] = 3
                with self.assertRaisesRegex(ValueError, "QuantFuncH3FlexScheduler.model"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_sched_wire), self.schemas)
            with self.subTest(wf=oh3_wf, case="openh3_nlora_extra_link_rejected"):
                def m_openh3_extra_lora(doc):
                    n3 = next(x for x in doc["nodes"] if x["id"] == 3)
                    n3["outputs"][0]["links"].append(99)
                    doc["nodes"].append({
                        "id": 99,
                        "type": "BasicGuider",
                        "mode": 0,
                        "inputs": [
                            {"name": "model", "type": "MODEL", "link": 99},
                            {"name": "conditioning", "type": "CONDITIONING", "link": None},
                        ],
                        "outputs": [{"name": "GUIDER", "type": "GUIDER", "links": []}],
                    })
                    doc["links"].append([99, 3, 0, 99, 0, "MODEL"])
                    doc["last_node_id"] = 99
                    doc["last_link_id"] = 99
                with self.assertRaisesRegex(ValueError, "exclusively"):
                    validate_vsr_workflow(oh3_wf, self._mutate_doc(oh3_wf, m_openh3_extra_lora), self.schemas)
        with self.assertRaisesRegex(ValueError, "sharp_model"):
            def m_openh3_4k_sharp(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncOpenH3Regenerate")
                n["widgets_values"][6] = "sharp_curve_branches.safetensors"
                n["widgets_values_named"]["sharp_model"] = "sharp_curve_branches.safetensors"
            validate_vsr_workflow("QuantFunc-OpenH3-Regenerate-4K.json", self._mutate_doc("QuantFunc-OpenH3-Regenerate-4K.json", m_openh3_4k_sharp), self.schemas)
        for bad_ss in (1.0, False):
            with self.subTest(case="openh3_4k_sharp_strength", bad_ss=bad_ss):
                with self.assertRaisesRegex(ValueError, "sharp_strength"):
                    def m_openh3_4k_ss(doc, val=bad_ss):
                        n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncOpenH3Regenerate")
                        n["widgets_values"][7] = val
                        n["widgets_values_named"]["sharp_strength"] = val
                    validate_vsr_workflow("QuantFunc-OpenH3-Regenerate-4K.json", self._mutate_doc("QuantFunc-OpenH3-Regenerate-4K.json", m_openh3_4k_ss), self.schemas)
        with self.assertRaisesRegex(ValueError, "tile_size"):
            def m_seedvr2_tile(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncSeedVR2Upscale")
                n["widgets_values"][7] = 1024
                n["widgets_values_named"]["tile_size"] = 1024
            validate_vsr_workflow("QuantFunc-Upscale-SeedVR2-4K.json", self._mutate_doc("QuantFunc-Upscale-SeedVR2-4K.json", m_seedvr2_tile), self.schemas)

    def test_loader_plugin_defaults_all_pinned_memory_false(self):
        src = read_logical_source(PLUGIN, "__init__.py")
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
        for bad_layout in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
            with self.subTest(bad_layout=bad_layout):
                def m(doc, lay=bad_layout):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                    loader["properties"]["qf_layout"] = lay

                raw = self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", m)
                with self.assertRaisesRegex(ValueError, "qf_layout"):
                    validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json", raw, self.schemas)

        def m_ver(doc):
            loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
            loader["properties"]["qf_sol_version"] = 2

        raw_ver = self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", m_ver)
        with self.assertRaisesRegex(ValueError, "qf_sol_version"):
            validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json", raw_ver, self.schemas)

        for stale_slot in ("sol_start_percent", "refine_algo", "refine_step_pct"):
            with self.subTest(stale_slot=stale_slot):
                def m_stale_inp(doc, slot=stale_slot):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                    loader["inputs"].append({"name": slot, "type": "STRING", "link": None})

                raw_inp = self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", m_stale_inp)
                with self.assertRaisesRegex(ValueError, "stale input slot"):
                    validate_workflow("QuantFunc-MiniMaxH3-ref2va-4step.json", raw_inp, self.schemas)

    def test_mutation_fast_clip_migration_and_refine_algo_removal_rejected(self):
        # 1) Reverting a FastCLIP workflow back to CLIPLoader or 3-widget layout fails closed
        for wf in ("QuantFunc-Krea2-t2i.json", "QuantFunc-LTX25-t2v.json"):
            with self.subTest(case="revert_to_cliploader", wf=wf):
                def mut_revert(doc):
                    c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                    c["type"] = "CLIPLoader"
                    c["properties"]["Node name for S&R"] = "CLIPLoader"
                    c["widgets_values"] = [c["widgets_values"][0], c["widgets_values"][1], c["widgets_values"][4]]

                with self.assertRaisesRegex(ValueError, "QuantFuncFastCLIP instead of stock CLIPLoader"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_revert), self.schemas)

            with self.subTest(case="short_3_widget_fast_clip", wf=wf):
                def mut_short(doc):
                    c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                    c["widgets_values"] = [c["widgets_values"][0], c["widgets_values"][1], c["widgets_values"][4]]

                with self.assertRaisesRegex(ValueError, "widgets_values="):
                    validate_workflow(wf, self._mutate_doc(wf, mut_short), self.schemas)

        # 2) Non-empty inputs[] or wrong S&R on QuantFuncFastCLIP fails closed
        with self.subTest(case="fast_clip_stale_inputs"):
            def mut_inp(doc):
                c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                c["inputs"] = [{"name": "vram_budget_mb", "type": "INT", "link": None}]

            with self.assertRaisesRegex(ValueError, "empty inputs"):
                validate_workflow("QuantFunc-Krea2-t2i.json", self._mutate_doc("QuantFunc-Krea2-t2i.json", mut_inp), self.schemas)

        with self.subTest(case="openh3_forbids_stock_clip"):
            def mut_openh3_clip(doc):
                c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                c["type"] = "CLIPLoader"
                c["properties"]["Node name for S&R"] = "CLIPLoader"
                c["widgets_values"] = [c["widgets_values"][0], c["widgets_values"][1], c["widgets_values"][4]]

            with self.assertRaisesRegex(ValueError, "QuantFuncFastCLIP instead of stock CLIPLoader"):
                validate_vsr_workflow(
                    "QuantFunc-OpenH3-Regenerate-4K.json",
                    self._mutate_doc("QuantFunc-OpenH3-Regenerate-4K.json", mut_openh3_clip),
                    self.schemas,
                )

        # 3) Switching MOSS-Image away from stock CLIPLoader or reverting MiniMax-H3 back to CLIPLoader fails closed
        with self.subTest(case="stock_clip_forbids_fast_clip", wf="QuantFunc-MOSS-Image-t2i.json"):
            def mut_stock(doc):
                c = next(n for n in doc["nodes"] if n["type"] == "CLIPLoader")
                c["type"] = "QuantFuncFastCLIP"
                c["properties"]["Node name for S&R"] = "QuantFuncFastCLIP"
                c["widgets_values"] = [c["widgets_values"][0], c["widgets_values"][1], "int8", "off", c["widgets_values"][2]]

            with self.assertRaisesRegex(ValueError, "must keep stock CLIPLoader"):
                validate_workflow("QuantFunc-MOSS-Image-t2i.json", self._mutate_doc("QuantFunc-MOSS-Image-t2i.json", mut_stock), self.schemas)

        # 4) FastCLIP attention_backend drift fails closed (all 38 FastCLIP workflows enforce int8; reverting to auto must fail)
        for wf, wrong_attn in (
            ("QuantFunc-Krea2-t2i.json", "auto"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "auto"),
            ("QuantFunc-LTX25-t2v.json", "auto"),
            ("QuantFunc-Wan22-t2v-14B.json", "auto"),
            ("QuantFunc-QwenImage-t2i.json", "auto"),
        ):
            with self.subTest(case="fast_clip_attn_drift", wf=wf, wrong_attn=wrong_attn):
                def mut_clip_attn(doc, _val=wrong_attn):
                    c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                    c["widgets_values"][2] = _val
                    if isinstance(c.get("widgets_values_named"), dict):
                        c["widgets_values_named"]["attention_backend"] = _val

                with self.assertRaisesRegex(ValueError, "widgets_values="):
                    validate_workflow(wf, self._mutate_doc(wf, mut_clip_attn), self.schemas)

        with self.subTest(case="minimax_h3_forbids_stock_clip", wf="QuantFunc-MiniMaxH3-ref2va-4step.json"):
            def mut_h3_revert(doc):
                c = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                c["type"] = "CLIPLoader"
                c["properties"]["Node name for S&R"] = "CLIPLoader"
                c["widgets_values"] = [c["widgets_values"][0], c["widgets_values"][1], c["widgets_values"][4]]

            with self.assertRaisesRegex(ValueError, "QuantFuncFastCLIP instead of stock CLIPLoader"):
                validate_workflow(
                    "QuantFunc-MiniMaxH3-ref2va-4step.json",
                    self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", mut_h3_revert),
                    self.schemas,
                )

    def test_mutation_stale_attention_backend_rejected(self):
        attn_idx = self._widget_index("QuantFuncH3Loader", "attention_backend")
        for wf, bad in (("QuantFunc-MiniMaxH3-ref2va-4step.json", "sage"),
                        ("QuantFunc-MiniMaxH3-ref2va-4step.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "auto"),
                        ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-flex-6step.json", "sage"),
                        ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "auto"),
                        ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "auto"),
                        ("QuantFunc-FaceRefine-Video.json", "auto")):
            with self.subTest(wf=wf, bad=bad):
                def m(doc, b=bad):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                    loader["widgets_values"][attn_idx] = b

                raw = self._mutate_doc(wf, m)
                with self.assertRaisesRegex(ValueError, "attention_backend"):
                    validate_workflow(wf, raw, self.schemas)
        for wf, loader_cls, bad in (("QuantFunc-Krea2-t2i.json", "QuantFuncKrea2Loader", "auto"),
                                    ("QuantFunc-QwenImage21-t2i.json", "QuantFuncQwenImage21Loader", "auto"),
                                    ("QuantFunc-Wan22-t2v-14B.json", "QuantFuncWan22Loader", "auto"),
                                    ("QuantFunc-Ideogram46-t2i.json", "QuantFuncIdeogram46Loader", "int8"),
                                    ("QuantFunc-Ideogram46-edit.json", "QuantFuncIdeogram46Loader", "int8"),
                                    ("QuantFunc-Ideogram46-t2i.json", "QuantFuncIdeogram46Loader", "i4xi8")):
            idx = self._widget_index(loader_cls, "attention_backend")
            with self.subTest(wf=wf, bad=bad):
                def m_img(doc, cls_n=loader_cls, i=idx, b=bad):
                    loader = next(n for n in doc["nodes"] if n["type"] == cls_n)
                    loader["widgets_values"][i] = b
                    if isinstance(loader.get("widgets_values_named"), dict) and "attention_backend" in loader["widgets_values_named"]:
                        loader["widgets_values_named"]["attention_backend"] = b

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
        # All v0.0.30 QI-2.1 workflows use the built-in 4-step checkpoint; stacking any LoRA node or indirect hop fails.
        for qi_wf in (
            "QuantFunc-QwenImage21-t2i.json",
            "QuantFunc-QwenImage21-edit.json",
            "QuantFunc-QwenImage21-edit-multi-reference.json",
            "QuantFunc-QwenImage21-edit-remove-background.json",
        ):
            for lora_type in ("QuantFuncNativeLoRA", "LoraLoader", "LoraLoaderModelOnly"):
                with self.subTest(wf=qi_wf, lora_type=lora_type):
                    def attach_lora(doc, lt=lora_type):
                        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")
                        ks = next(n for n in doc["nodes"] if n["type"] == "KSampler")
                        model_link = ks["inputs"][0]["link"]
                        new_nid = max(n["id"] for n in doc["nodes"]) + 1
                        new_lid = max(doc.get("last_link_id", 0), max(l[0] for l in doc["links"])) + 1
                        loader["outputs"][0]["links"] = [new_lid]
                        for lnk in doc["links"]:
                            if lnk[0] == model_link:
                                lnk[1] = new_nid
                        doc["links"].append([new_lid, loader["id"], 0, new_nid, 0, "MODEL"])
                        doc["nodes"].append({
                            "id": new_nid,
                            "type": lt,
                            "mode": 0,
                            "inputs": [{"name": "model", "type": "MODEL", "link": new_lid}],
                            "outputs": [{"name": "MODEL", "type": "MODEL", "links": [model_link]}],
                            "widgets_values": [QI21_LORA_FILE, 1.0],
                        })
                        doc["last_node_id"] = new_nid
                        doc["last_link_id"] = new_lid

                    with self.assertRaisesRegex(ValueError, "must not attach LoRA"):
                        validate_workflow(qi_wf, self._mutate_doc(qi_wf, attach_lora), self.schemas)

        qi_wf = "QuantFunc-QwenImage21-t2i.json"

        def stale_xfm(doc):
            next(n for n in doc["nodes"] if n["type"] == "QuantFuncQwenImage21Loader")["widgets_values"][0] = "qwen_image_21_base_quantfunc_int4_r128.safetensors"

        with self.assertRaisesRegex(ValueError, "qwen_image_21_4step_quantfunc_int4.safetensors"):
            validate_workflow(qi_wf, self._mutate_doc(qi_wf, stale_xfm), self.schemas)

    def test_mutation_qi21_ksampler_steps_and_sampler_rejected(self):
        qi_wf = "QuantFunc-QwenImage21-edit.json"

        for bad_steps in (6, 25, 4.0, True):
            with self.subTest(bad_steps=bad_steps):
                def mut_steps(doc, s=bad_steps):
                    next(n for n in doc["nodes"] if n["type"] == "KSampler")["widgets_values"][2] = s

                with self.assertRaisesRegex(ValueError, "steps"):
                    validate_workflow(qi_wf, self._mutate_doc(qi_wf, mut_steps), self.schemas)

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

        # (b) Exact boundary steps=4 passes; steps=6, 19, 25, float 4.0, bool True all rejected
        for bad_steps in (6, 19, 25, 4.0, True):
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

        # (d) Dual-write drift: widgets_values_named['steps'] disagrees or non-int -> rejected
        for wvn_steps in (6, 19, 25, 4.0, True):
            with self.subTest(case="wvn_steps_drift", wvn_steps=wvn_steps):
                def mut_wvn_steps(doc, s=wvn_steps):
                    ks = next(x for x in doc["nodes"] if x["type"] == "KSampler")
                    ks["widgets_values_named"] = {"steps": s, "sampler_name": "res_multistep"}

                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_steps), self.schemas)

        def valid_wvn_steps(doc):
            ks = next(x for x in doc["nodes"] if x["type"] == "KSampler")
            ks["widgets_values_named"] = {"steps": 4, "sampler_name": "res_multistep"}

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
        # (a) KSamplerSelect mutated to wrong sampler on LTX25 ("res_multistep"/"lcm"),
        #     4-step H3 workflows ("res_multistep"/"euler"), and Flex 6-step H3 workflows ("res_multistep"/"euler").
        for wf, bad_sampler in (
            ("QuantFunc-LTX25-t2v.json", "res_multistep"),
            ("QuantFunc-LTX25-t2v.json", "lcm"),
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "euler"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "euler"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "euler"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step.json", "euler"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "res_multistep"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "euler"),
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
            ("QuantFunc-LTX25-t2v.json", "KSamplerSelect", "res_multistep"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "KSamplerSelect", "res_multistep"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "KSamplerSelect", "euler"),
        ):
            with self.subTest(case="wvn_sampler_drift", wf=wf):
                def mut_wvn_drift(doc, t=ntype, dv=drift_val):
                    n = next(x for x in doc["nodes"] if x["type"] == t)
                    n["widgets_values_named"] = {"sampler_name": dv}
                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_wvn_drift), self.schemas)

        # (d) Non-Euler MarkdownNote referencing stale "euler" (in wv or wvn).
        for wf in (
            "QuantFunc-Krea2-t2i.json",
            "QuantFunc-Wan22-t2v-14B.json",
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
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", H3_PROGRESSIVE_SAMPLER_TYPE),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", H3_PROGRESSIVE_SAMPLER_TYPE),
        ):
            with self.subTest(case="bypassed_sampler", wf=wf):
                def mut_bypass(doc, t=ntype):
                    next(x for x in doc["nodes"] if x["type"] == t)["mode"] = 4
                with self.assertRaisesRegex(ValueError, "active.*mode=0"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass), self.schemas)

            if ntype != H3_PROGRESSIVE_SAMPLER_TYPE:
                with self.subTest(case="truncated_sampler_wv", wf=wf):
                    def mut_trunc(doc, t=ntype):
                        next(x for x in doc["nodes"] if x["type"] == t)["widgets_values"] = []
                    with self.assertRaisesRegex(ValueError, "truncated widgets_values"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_trunc), self.schemas)

        # (f) QuantFuncH3ProgressiveSampler is rejected on any workflow whose expected sampler is not 'lcm'.
        with self.subTest(case="h3_progressive_sampler_rejected_on_res_multistep_workflow"):
            def mut_inject_h3_prog(doc):
                next_id = max((int(n.get("id", 0)) for n in doc["nodes"]), default=0) + 1
                doc["nodes"].append({
                    "id": next_id,
                    "type": H3_PROGRESSIVE_SAMPLER_TYPE,
                    "mode": 0,
                })
            with self.assertRaisesRegex(ValueError, r"expects 'lcm', got 'res_multistep'"):
                _validate_all_samplers_res_multistep(
                    "QuantFunc-Krea2-t2i.json",
                    json.loads(self._mutate_doc("QuantFunc-Krea2-t2i.json", mut_inject_h3_prog)),
                )

    def test_mutation_minimax_h3_sol_vae_and_stale_note_rejected(self):
        h3_wf = "QuantFunc-MiniMaxH3-ref2va-4step.json"

        def restore_sol_vae(doc):
            vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
            vae["widgets_values"][0] = "minimax_h3_sol_vae_int8_convrot.safetensors"
            vae["widgets_values_named"]["vae_name"] = "minimax_h3_sol_vae_int8_convrot.safetensors"

        with self.assertRaisesRegex(ValueError, "sol_vae"):
            validate_workflow(h3_wf, self._mutate_doc(h3_wf, restore_sol_vae), self.schemas)

        # All 4-step H3 workflows expect attention int8 + sparse_attn fast + quality_enhance on + block_cache 0.0 + refs_speedup on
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

            qe_idx = self._widget_index("QuantFuncH3Loader", "quality_enhance")
            with self.subTest(wf=swf, field="muted_quality_enhance", bad_val=False):
                def mut_s_muted(doc, i=qe_idx):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 2)["widgets_values"][i] = False

                with self.assertRaisesRegex(ValueError, "muted QuantFuncH3Loader\\.quality_enhance"):
                    validate_workflow(swf, self._mutate_doc(swf, mut_s_muted), self.schemas)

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
                "minimax_h3_ref2va_4step_quantfunc_int4.safetensors"
                if "fl2va" in wf
                else "minimax_h3_fl2va_6step_quantfunc_int4.safetensors"
            )
            for bad_xfm in (
                "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors",
                "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors",
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "minimax_h3_fl2va_4step_quantfunc_int8convRot_mix.safetensors",
                "minimax_h3_ref2va_4step_quantfunc_int8convRot.safetensors",
                other_base,
            ):
                with self.subTest(case="wrong_transformer", wf=wf, bad_xfm=bad_xfm):
                    def mut_xfm(doc, x=bad_xfm):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)["widgets_values"][xfm_idx] = x

                    with self.assertRaisesRegex(ValueError, "transformer"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_xfm), self.schemas)

            with self.subTest(case="bypass_loader", wf=wf):
                def mut_bypass_loader(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)["mode"] = 4

                with self.assertRaisesRegex(ValueError, "QuantFuncH3Loader|orphan"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_loader), self.schemas)

            with self.subTest(case="missing_loader", wf=wf):
                def mut_missing_loader(doc):
                    drop_ids = {n["id"] for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader"}
                    drop_lids = {lnk[0] for lnk in doc["links"] if lnk[1] in drop_ids or lnk[3] in drop_ids}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] not in drop_ids]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] not in drop_lids]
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
                    min_y = min((n.get("pos") or [0, 0])[1] for n in doc["nodes"])
                    loader2["pos"] = [loader["pos"][0] - 1200, min_y - 1000]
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

                with self.assertRaisesRegex(ValueError, "expected 1 active.*QuantFuncH3Loader"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_dup_loader), self.schemas)

        # 2. Pre-fused 4-step workflow must reject any QuantFuncNativeLoRA node, plus guider bypass/duplicate
        for wf in all_4step:
            spec = H3_LIGHTX2V_4STEP_SPECS[wf]
            with self.subTest(case="lora_injected_rejected", wf=wf):
                def mut_add_lora(doc):
                    nid = doc["last_node_id"] + 1
                    doc["nodes"].append({
                        "id": nid,
                        "type": "QuantFuncNativeLoRA",
                        "pos": [4000, 4000],
                        "size": [300, 110],
                        "mode": 4,
                        "inputs": [{"name": "model", "type": "MODEL", "link": None}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                        "properties": {"Node name for S&R": "QuantFuncNativeLoRA"},
                        "widgets_values": [spec["lora"], 1.0, "auto"],
                        "widgets_values_named": {"lora_name": spec["lora"], "strength": 1.0, "scope": "auto"},
                    })
                    doc["last_node_id"] = nid

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA|orphan"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_add_lora), self.schemas)

            with self.subTest(case="guider_bypass", wf=wf):
                def mut_guider_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == "BasicGuider")["mode"] = 4

                with self.assertRaisesRegex(ValueError, "active BasicGuider nodes"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_guider_bypass), self.schemas)

            with self.subTest(case="guider_duplicate", wf=wf):
                def mut_guider_dup(doc):
                    g = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    nid = doc["last_node_id"] + 1
                    g2 = copy.deepcopy(g)
                    g2["id"] = nid
                    g2["outputs"][0]["links"] = []
                    new_links = []
                    next_lid = doc["last_link_id"]
                    nodes_by_id = {n["id"]: n for n in doc["nodes"]}
                    links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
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

        # 3. MODEL wiring detours (inserting intermediate node or extra MODEL edge off QuantFuncH3Loader)
        for wf in all_4step:
            doc0 = json.loads(self.raw_workflows[wf])
            consumers = [
                n["id"]
                for n in doc0["nodes"]
                if n.get("type") in ("BasicGuider", H3_FLEX_SCHEDULER_TYPE, H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE)
            ]
            for cid in consumers:
                with self.subTest(case="indirect_detour", wf=wf, cid=cid):
                    def mut_detour(doc, target_cid=cid):
                        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                        consumer = next(n for n in doc["nodes"] if n["id"] == target_cid)
                        m_inp = next(i for i in consumer["inputs"] if i.get("type") == "MODEL")
                        lid = m_inp["link"]
                        nid = doc["last_node_id"] + 1
                        new_lid = doc["last_link_id"] + 1
                        loader["outputs"][0]["links"] = [new_lid if x == lid else x for x in loader["outputs"][0]["links"]]
                        for lnk in doc["links"]:
                            if lnk[0] == lid:
                                lnk[1] = nid
                        doc["nodes"].append({
                            "id": nid,
                            "type": "ModelSamplingAuraFlow",
                            "mode": 0,
                            "inputs": [{"name": "model", "type": "MODEL", "link": new_lid}],
                            "outputs": [{"name": "MODEL", "type": "MODEL", "links": [lid]}],
                            "widgets_values": [3.0],
                        })
                        doc["links"].append([new_lid, loader["id"], 0, nid, 0, "MODEL"])
                        doc["last_node_id"] = nid
                        doc["last_link_id"] = new_lid

                    with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncH3Loader|MODEL"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_detour), self.schemas)

            with self.subTest(case="extra_bypass_edge", wf=wf):
                def mut_extra_bypass(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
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

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncH3Loader|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_extra_bypass), self.schemas)

        # 4. QuantFuncH3FlexScheduler(4, simple/standard) & QuantFuncH3ProgressiveSampler(split_step=2, 2+2) contracts
        for wf in all_4step:
            exp_sched = H3_LIGHTX2V_4STEP_SPECS[wf]["schedule"]
            wrong_sched = "standard" if exp_sched == "simple" else "simple"
            for bad_wv, bad_wvn in (
                (["6", exp_sched], {"steps": "6", "schedule": exp_sched}),
                (["4", "curved_4step"], {"steps": "4", "schedule": "curved_4step"}),
                (["4", wrong_sched], {"steps": "4", "schedule": wrong_sched}),
                (["4", "two_stage_sharp"], {"steps": "4", "schedule": "two_stage_sharp"}),
                (["4"], {"steps": "4"}),
            ):
                with self.subTest(case="bad_4step_sched", wf=wf, bad_wv=bad_wv):
                    def mut_fs(doc, wv=bad_wv, wvn=bad_wvn):
                        fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                        fs["widgets_values"] = list(wv)
                        fs["widgets_values_named"] = dict(wvn)

                    with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_fs), self.schemas)

            for drift_wvn in (
                {"steps": "6", "schedule": exp_sched},
                {"steps": "4", "schedule": "curved_4step"},
            ):
                with self.subTest(case="4step_sched_wvn_drift", wf=wf, drift_wvn=drift_wvn):
                    def mut_fs_wvn(doc, wvn=drift_wvn):
                        fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                        fs["widgets_values_named"] = dict(wvn)

                    with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_fs_wvn), self.schemas)

            for bad_title in (
                f"Flex Steps (4-step {wrong_sched})",
                "Flex Steps (4-step curved_4step)",
                "Flex Steps (4-step two_stage_sharp)",
            ):
                with self.subTest(case="4step_sched_stale_title", wf=wf, bad_title=bad_title):
                    def mut_fs_title(doc, title=bad_title):
                        fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                        fs["title"] = title

                    with self.assertRaisesRegex(ValueError, r"title"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_fs_title), self.schemas)

            with self.subTest(case="4step_sched_bypass", wf=wf):
                def mut_fs_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)["mode"] = 4

                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_fs_bypass), self.schemas)

            with self.subTest(case="revert_to_basic_sched", wf=wf):
                def mut_to_basic(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    fs["type"] = "BasicScheduler"
                    fs["widgets_values"] = ["simple", 4, 1]
                    fs["widgets_values_named"] = {"scheduler": "simple", "steps": 4, "denoise": 1}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_to_basic), self.schemas)

            with self.subTest(case="4step_sched_delete", wf=wf):
                def mut_fs_delete(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    fs_id = fs["id"]
                    drop_lids = {lnk[0] for lnk in doc["links"] if lnk[1] == fs_id or lnk[3] == fs_id}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != fs_id]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] not in drop_lids]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in drop_lids]
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in drop_lids:
                                inp["link"] = None

                with self.assertRaisesRegex(ValueError, f"expected unique {H3_FLEX_SCHEDULER_TYPE}, got 0"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_fs_delete), self.schemas)

        for wf in double_4step:
            with self.subTest(case="guider_delete", wf=wf):
                def mut_guider_delete(doc):
                    guider = [n for n in doc["nodes"] if n["type"] == "BasicGuider"][1]
                    gid = guider["id"]
                    drop_lids = {lnk[0] for lnk in doc["links"] if lnk[1] == gid or lnk[3] == gid}
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != gid]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] not in drop_lids]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in drop_lids]
                        for inp in n.get("inputs") or []:
                            if inp.get("link") in drop_lids:
                                inp["link"] = None

                with self.assertRaisesRegex(ValueError, "expected 2 active BasicGuider nodes, got 1/1"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_guider_delete), self.schemas)

            for bad_split in (1, 3, 2.0, True):
                with self.subTest(case="bad_4step_split_step", wf=wf, bad_split=bad_split):
                    def mut_ps_split(doc, s=bad_split):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"][2] = s
                        ps["widgets_values_named"]["split_step"] = s

                    with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_ps_split), self.schemas)

            with self.subTest(case="ps_wvn_split_drift", wf=wf):
                def mut_ps_wvn(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    ps["widgets_values_named"]["split_step"] = 1

                with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_ps_wvn), self.schemas)

            with self.subTest(case="ps_swap_guiders", wf=wf):
                def mut_swap_guiders(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    il = next(i for i, inp in enumerate(ps["inputs"]) if inp["name"] == "guider_low")
                    ih = next(i for i, inp in enumerate(ps["inputs"]) if inp["name"] == "guider_high")
                    ll, lh = ps["inputs"][il]["link"], ps["inputs"][ih]["link"]
                    ps["inputs"][il]["link"], ps["inputs"][ih]["link"] = lh, ll
                    for lnk in doc["links"]:
                        if lnk[0] == ll:
                            lnk[4] = ih
                        elif lnk[0] == lh:
                            lnk[4] = il

                with self.assertRaisesRegex(ValueError, "guider_low/guider_high conditioning mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_swap_guiders), self.schemas)

            with self.subTest(case="ps_unwire_latent_high_template", wf=wf):
                def mut_unwire_lh(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    inp = next(i for i in ps["inputs"] if i["name"] == "latent_high_template")
                    lid = inp["link"]
                    inp["link"] = None
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != lid]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            if isinstance(out.get("links"), list):
                                out["links"] = [x for x in out["links"] if x != lid]

                with self.assertRaisesRegex(ValueError, "latent_high_template is unwired"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_unwire_lh), self.schemas)

            with self.subTest(case="ps_unwire_audio_decode", wf=wf):
                def mut_unwire_audio(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    adec = next(n for n in doc["nodes"] if n["type"] == "VAEDecodeAudio")
                    lid = adec["inputs"][0]["link"]
                    adec["inputs"][0]["link"] = None
                    ps["outputs"][0]["links"] = [x for x in ps["outputs"][0]["links"] if x != lid]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != lid]

                with self.assertRaisesRegex(ValueError, "VAEDecodeAudio"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_unwire_audio), self.schemas)

        for wf in single_4step:
            with self.subTest(case="single_forbids_split", wf=wf):
                def inject_split(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    sig_lid = fs["outputs"][0]["links"][0]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    fs["outputs"][0]["links"] = [lid]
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
                    for lnk in doc["links"]:
                        if lnk[0] == sig_lid:
                            lnk[1] = nid
                    doc["links"].append([lid, fs["id"], 0, nid, 0, "SIGMAS"])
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
                    for lnk in doc["links"]:
                        if lnk[0] == lat_lid:
                            lnk[1] = nid
                            lnk[2] = 0
                    doc["links"].append([lid, sca["id"], 0, nid, 0, "LATENT"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "single-sampling.*must not contain.*QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, inject_upscale), self.schemas)

            with self.subTest(case="single_sigmas_disconnected", wf=wf):
                def mut_sigmas_unwired(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    sca = next(n for n in doc["nodes"] if n["type"] == "SamplerCustomAdvanced")
                    sig_lid = fs["outputs"][0]["links"][0]
                    fs["outputs"][0]["links"] = []
                    for inp in sca["inputs"]:
                        if inp.get("link") == sig_lid:
                            inp["link"] = None
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != sig_lid]

                with self.assertRaisesRegex(ValueError, "SIGMAS wiring mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_sigmas_unwired), self.schemas)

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
                "pre-fused into the default QuantFunc 4-step checkpoint",
                "已预融合 4 步加速 LoRA",
                "QuantFuncFastVAE",
                H3_TEXT_ENCODER_FILE,
                H3_FLEX_SCHEDULER_TYPE,
                spec["schedule"],
                spec["sampler"],
                "4 total steps",
                "4 步",
                "pinned_memory",
                "saved as `fast`",
                "本工作流预置 **`fast`**",
                "QuantFunc-FaceRefine-Video.json",
            ]
            if spec["double_sampling"]:
                req_tokens.extend([
                    "2+2",
                    "2 steps at",
                    "remaining 2 steps",
                    "跑 2 步",
                    "剩余 2 步",
                    H3_PROGRESSIVE_SAMPLER_TYPE,
                    "KSamplerSelect",
                    "sharpness = 1",
                    "zero-restart",
                ])
            for tok in req_tokens:
                with self.subTest(case="missing_note_tok", wf=wf, tok=tok):
                    with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, t=tok: _sync_note(d, lambda x: x.replace(t, "REMOVED"))), self.schemas)

            wrong_4s_sampler = "res_multistep" if spec["sampler"] == "lcm" else "lcm"
            stale_tokens = [
                "BasicScheduler",
                "curved_4step",
                wrong_4s_sampler,
                "euler",
                "two_stage_sharp",
                "`simple`",
                "2d_conv_v1",
                "1.5x",
                "8 total steps",
                "8-step",
                "8 步",
                "3+5",
                "0.03",
                "quantfunc_int4_r128",
                "r64_base",
                "MysticXXX",
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "_mix.safetensors",
                "QuantFuncH3VAE",
                H3_STALE_TEXT_ENCODER_FILE,
                "quality_enhance off",
                "saved as `balanced`",
                "本工作流预置 **`balanced`**",
                "1+3",
                "1 step at",
                "remaining 3 steps",
                "跑 1 步",
                "剩余 3 步",
            ]
            if not spec["double_sampling"]:
                stale_tokens.extend(["2+2", "2 steps at", "remaining 2 steps", "跑 2 步", "剩余 2 步"])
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
            vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
            vae["widgets_values"][0] = "../evil.safetensors"

        with self.assertRaisesRegex(ValueError, "traversal"):
            validate_workflow(wf, self._mutate_doc(wf, path_traversal), self.schemas)

        def abs_path(doc):
            clip = next(n for n in doc["nodes"] if n["type"] in ("CLIPLoader", "QuantFuncFastCLIP"))
            clip["widgets_values"][0] = "/etc/passwd.safetensors"

        with self.assertRaisesRegex(ValueError, "absolute path"):
            validate_workflow(wf, self._mutate_doc(wf, abs_path), self.schemas)

    def test_mutation_ltx_and_h3_sol_min_tokens_nonzero_rejected(self):
        for cls_name in self.schemas:
            w_names = [k for k, _ in self.schemas[cls_name]["widgets"]]
            self.assertIn("sparse_attn", w_names)
            for retired in ("sol_min_tokens", "sol_start_percent", "sol_end_percent", "refine_algo", "refine_step_pct"):
                self.assertNotIn(retired, w_names)
        for field, bad_val in (
            ("attention_backend", "auto"),
            ("attention_backend", "sage"),
            ("sparse_attn", "fast"),
            ("sparse_attn", "balanced"),
            ("quality_enhance", False),
            ("step_cache", 0.05),
            ("block_cache", 0.03),
            ("pinned_memory", True),
        ):
            idx_ltx = self._widget_index("QuantFuncLTXLoader", field)
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", field=field, bad_val=bad_val):
                def m_ltx_dial(doc, i=idx_ltx, v=bad_val):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncLTXLoader")["widgets_values"][i] = v

                with self.assertRaisesRegex(ValueError, field):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_dial), self.schemas)

        for wan_wf in ("QuantFunc-Wan22-i2v-14B.json", "QuantFunc-Wan22-t2v-14B.json", "QuantFunc-Wan22-ti2v-5B.json"):
            for field, bad_val in (
                ("attention_backend", "auto"),
                ("sparse_attn", "balanced"),
                ("quality_enhance", False),
            ):
                idx_wan = self._widget_index("QuantFuncWan22Loader", field)
                with self.subTest(wf=wan_wf, field=field, bad_val=bad_val):
                    def m_wan_dial(doc, i=idx_wan, f=field, v=bad_val):
                        ln = next(n for n in doc["nodes"] if n["type"] == "QuantFuncWan22Loader")
                        ln["widgets_values"][i] = v
                        if isinstance(ln.get("widgets_values_named"), dict) and f in ln["widgets_values_named"]:
                            ln["widgets_values_named"][f] = v

                    with self.assertRaisesRegex(ValueError, field):
                        validate_workflow(wan_wf, self._mutate_doc(wan_wf, m_wan_dial), self.schemas)

        # Explicitly verify every shipped LTX & H3 workflow produces min_tokens=0, first_steps_dense=1, last_steps_dense=0 (fast), window=None
        for wf, cls_name in (
            ("QuantFunc-LTX25-t2v.json", "QuantFuncLTXLoader"),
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
            if wf == "QuantFunc-LTX25-t2v.json":
                self.assertFalse(opt.enabled, wf)
                self.assertIsNone(opt.native(), wf)
            elif opt.enabled:
                payload = opt.native()
                self.assertEqual(payload["min_tokens"], 0, wf)
                self.assertEqual(payload["first_steps_dense"], 1, wf)
                self.assertEqual(payload["last_steps_dense"], 0 if vals["sparse_attn"] == "fast" else 1, wf)
                self.assertIsNone(payload["window"], wf)
                self.assertNotIn("plan_interval", payload, wf)
                nodes = doc["nodes"]
                split_n = next((n for n in nodes if n["type"] == "SplitSigmas"), None)
                prog_n = next((n for n in nodes if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE), None)
                flex_n = next((n for n in nodes if n["type"] == "QuantFuncH3FlexScheduler"), None)
                basic_n = next((n for n in nodes if n["type"] == "BasicScheduler"), None)
                manual_ns = [n for n in nodes if n["type"] == "ManualSigmas"]
                if flex_n is not None:
                    total = int(flex_n["widgets_values"][0])
                    if prog_n is not None:
                        s_step = int(prog_n["widgets_values"][2])
                        stage_steps = (s_step, total - s_step)
                    elif split_n is not None:
                        s_step = int(split_n["widgets_values"][0])
                        stage_steps = (s_step, total - s_step)
                    else:
                        stage_steps = (total,)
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
        orig_ltx_note = next(
            nd for nd in json.loads(self.raw_workflows["QuantFunc-LTX25-t2v.json"])["nodes"] if nd["id"] == 1
        )["widgets_values"][0]
        for old_s, new_s in (
            ("saved as `int8`", "default `auto`"),
            ("saved as `off`", "default `balanced`"),
            ("本工作流预置 **`int8`**", "默认 `auto`"),
            ("本工作流预置 **`off`**", "默认 **`balanced`**"),
        ):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", old=old_s, new=new_s):
                self.assertNotEqual(orig_ltx_note.replace(old_s, new_s), orig_ltx_note)

                def m_ltx_note(doc, o=old_s, n=new_s):
                    note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                    txt = note["widgets_values"][0].replace(o, n)
                    note["widgets_values"][0] = txt
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "missing preset token"):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_note), self.schemas)
        for stale in (
            "default `auto`",
            "default `balanced`",
            "默认 `auto`",
            "默认 **`balanced`**",
            "saved as `fast`",
            "本工作流预置 **`fast`**",
            "0.03",
            "preserving Stage 1 audio",
            "无损保留一阶段音频",
            "res_multistep",
        ):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", stale_append=stale):
                self.assertNotIn(stale, orig_ltx_note)

                def m_ltx_stale(doc, s=stale):
                    note = next(nd for nd in doc["nodes"] if nd["id"] == 1)
                    txt = note["widgets_values"][0] + f"\n{s}"
                    note["widgets_values"][0] = txt
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "contains stale default"):
                    validate_workflow("QuantFunc-LTX25-t2v.json", self._mutate_doc("QuantFunc-LTX25-t2v.json", m_ltx_stale), self.schemas)
        # LTX-2.5 Stage 2 ManualSigmas id=21 and RandomNoise id=31 drift mutations
        for case, mut_fn, pat in (
            ("s2_sigmas_old", lambda d: next(x for x in d["nodes"] if x["id"] == 21)["widgets_values"].__setitem__(0, "0.85, 0.7250, 0.4219, 0.0"), "ManualSigmas"),
            ("s2_sigmas_wvn_drift", lambda d: next(x for x in d["nodes"] if x["id"] == 21)["widgets_values_named"].__setitem__("sigmas", "0.85, 0.7250, 0.4219, 0.0"), "ManualSigmas"),
            ("s2_noise_same_seed", lambda d: (next(x for x in d["nodes"] if x["id"] == 31)["widgets_values"].__setitem__(0, 42), next(x for x in d["nodes"] if x["id"] == 31)["widgets_values_named"].__setitem__("noise_seed", 42)), "RandomNoise id=31"),
            ("s2_noise_fixed", lambda d: (next(x for x in d["nodes"] if x["id"] == 31)["widgets_values"].__setitem__(1, "fixed"), next(x for x in d["nodes"] if x["id"] == 31)["widgets_values_named"].__setitem__("control_after_generate", "fixed")), "RandomNoise.*31.*control_after_generate"),
            ("s2_noise_wvn_drift", lambda d: next(x for x in d["nodes"] if x["id"] == 31)["widgets_values_named"].__setitem__("noise_seed", 99), "RandomNoise id=31"),
            ("s2_noise_reuse_id12", lambda d: (next(x for x in d["nodes"] if x["id"] == 12)["outputs"][0]["links"].append(22), next(x for x in d["nodes"] if x["id"] == 31)["outputs"][0]["links"].clear(), next(lk for lk in d["links"] if lk[0] == 22).__setitem__(1, 12)), "orphan node id=31|link 22"),
        ):
            with self.subTest(wf="QuantFunc-LTX25-t2v.json", stage2_case=case):
                mut_raw = self._mutate_doc("QuantFunc-LTX25-t2v.json", mut_fn)
                self.assertNotEqual(mut_raw, self.raw_workflows["QuantFunc-LTX25-t2v.json"])
                with self.assertRaisesRegex(ValueError, pat):
                    validate_workflow("QuantFunc-LTX25-t2v.json", mut_raw, self.schemas)

        # Missing target loader branch coverage (_validate_ltx25 & _validate_minimax_h3)
        ltx_doc = json.loads(self.raw_workflows["QuantFunc-LTX25-t2v.json"])
        with self.assertRaisesRegex(ValueError, "missing QuantFuncLTXLoader"):
            _validate_ltx25("QuantFunc-LTX25-t2v.json", ltx_doc, [])
        h3_doc = json.loads(self.raw_workflows["QuantFunc-MiniMaxH3-ref2va-4step.json"])
        with self.assertRaisesRegex(ValueError, "missing QuantFuncH3Loader"):
            _validate_minimax_h3("QuantFunc-MiniMaxH3-ref2va-4step.json", self.raw_workflows["QuantFunc-MiniMaxH3-ref2va-4step.json"], h3_doc, [])

        # Exact v0.0.30 transformer filename lock-downs (Krea-2 & LTX-2.5)
        for wf, loader_cls, bad_fname, occ in (
            ("QuantFunc-Krea2-t2i.json", "QuantFuncKrea2Loader", "krea2_turbo_quantfunc_nvfp4.safetensors", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", "QuantFuncKrea2Loader", "krea2_turbo_quantfunc_nvfp4.safetensors", 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", "QuantFuncKrea2Loader", "krea2_turbo_quantfunc_nvfp4.safetensors", 1),
            ("QuantFunc-LTX25-t2v.json", "QuantFuncLTXLoader", "ltx-2.5-22b-distilled-quantfunc-nvfp4.safetensors", 0),
        ):
            idx_t = self._widget_index(loader_cls, "transformer")
            with self.subTest(wf=wf, loader_cls=loader_cls, occ=occ):
                def m_tr(doc, lc=loader_cls, i=idx_t, f=bad_fname, k=occ):
                    ln = [n for n in doc["nodes"] if n["type"] == lc][k]
                    ln["widgets_values"][i] = f
                    if isinstance(ln.get("widgets_values_named"), dict) and "transformer" in ln["widgets_values_named"]:
                        ln["widgets_values_named"]["transformer"] = f

                with self.assertRaisesRegex(ValueError, "loader transformer="):
                    validate_workflow(wf, self._mutate_doc(wf, m_tr), self.schemas)

        # H3 MarkdownNote stale '(fixed)' seed description & PrimitiveInt frame-count preservation
        for wf in (
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
        ):
            with self.subTest(note_wf=wf):
                def m_note(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                    note["widgets_values"][0] = note["widgets_values"][0].replace("(randomize)", "(fixed)")
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = note["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "stale '\\(fixed\\)'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_note), self.schemas)

                def m_note_missing(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                    note["widgets_values"][0] = note["widgets_values"][0].replace("(randomize)", "(increment)")
                    if isinstance(note.get("widgets_values_named"), dict) and "text" in note["widgets_values_named"]:
                        note["widgets_values_named"]["text"] = note["widgets_values"][0]

                with self.assertRaisesRegex(ValueError, "must document '\\(randomize\\)'"):
                    validate_workflow(wf, self._mutate_doc(wf, m_note_missing), self.schemas)

        for wf in (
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
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != lid]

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
                "minimax_h3_ref2va_6step_quantfunc_int4.safetensors"
                if "fl2va" in wf
                else "minimax_h3_fl2va_6step_quantfunc_int4.safetensors"
            )
            for bad_xfm in (
                "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors",
                "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors",
                "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "minimax_h3_fl2va_6step_quantfunc_int8convRot_mix.safetensors",
                "minimax_h3_fl2va_6step_quantfunc_int8convRot.safetensors",
                other_base,
            ):
                with self.subTest(case="wrong_transformer", wf=wf, bad_xfm=bad_xfm):
                    def mut_xfm(doc, x=bad_xfm):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)["widgets_values"][xfm_idx] = x

                    with self.assertRaisesRegex(ValueError, "transformer"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_xfm), self.schemas)

            with self.subTest(case="bypass_loader", wf=wf):
                def mut_bypass_loader(doc):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)["mode"] = 4

                with self.assertRaisesRegex(ValueError, "QuantFuncH3Loader|orphan"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_loader), self.schemas)

            with self.subTest(case="duplicate_loader", wf=wf):
                def mut_dup_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")
                    dup = copy.deepcopy(loader)
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    dup["id"] = nid
                    min_y = min((n.get("pos") or [0, 0])[1] for n in doc["nodes"])
                    dup["pos"] = [loader["pos"][0] - 1200, min_y - 1000]
                    dup["outputs"][0]["links"] = [lid]
                    doc["nodes"].append(dup)
                    guider = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    old_lid = guider["inputs"][0]["link"]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]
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
                ("refs_speedup", False),
                ("pinned_memory", True),
            ]
            for field, bad_val in dial_cases:
                idx = self._widget_index("QuantFuncH3Loader", field)
                with self.subTest(case="loader_dial", wf=wf, field=field):
                    def mut_dial(doc, i=idx, v=bad_val):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader")["widgets_values"][i] = v

                    with self.assertRaisesRegex(ValueError, field):
                        validate_workflow(wf, self._mutate_doc(wf, mut_dial), self.schemas)

            qe_idx = self._widget_index("QuantFuncH3Loader", "quality_enhance")
            with self.subTest(case="muted_loader_qe_false", wf=wf):
                def mut_muted_qe(doc, i=qe_idx):
                    next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 2)["widgets_values"][i] = False

                with self.assertRaisesRegex(ValueError, "muted QuantFuncH3Loader\\.quality_enhance"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_muted_qe), self.schemas)

        # (#13) LoRA missing, non-muted, duplicate, wrong file, wrong strength, wvn drift, truncated wv
        for wf in ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json"):
            with self.subTest(case="lora_delete", wf=wf):
                def mut_del_lora(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != lora["id"]]

                with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_del_lora), self.schemas)

            for bad_mode in (0, 4):
                with self.subTest(case="lora_wrong_mode", wf=wf, bad_mode=bad_mode):
                    def mut_mode_lora(doc, m=bad_mode):
                        next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")["mode"] = m

                    with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA.*muted.*mode=2|orphan"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_mode_lora), self.schemas)

            with self.subTest(case="lora_duplicate", wf=wf):
                def mut_dup_lora(doc):
                    lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                    nid = doc["last_node_id"] + 1
                    lora2 = copy.deepcopy(lora)
                    lora2["id"] = nid
                    lora2["pos"] = [lora["pos"][0], lora["pos"][1] + 200]
                    doc["nodes"].append(lora2)
                    doc["last_node_id"] = nid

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

        # (#14) MODEL wiring detours & wiring muted LoRA into chain
        for wf in flex_all:
            doc0 = json.loads(self.raw_workflows[wf])
            consumer_ids = [n["id"] for n in doc0["nodes"] if n.get("type") == "BasicGuider"]
            for cid in consumer_ids:
                with self.subTest(case="wired_muted_lora_rejected", wf=wf, cid=cid):
                    def mut_wire_lora(doc, target_cid=cid):
                        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                        lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                        consumer = next(n for n in doc["nodes"] if n["id"] == target_cid)
                        lid = consumer["inputs"][0]["link"]
                        new_lid = doc["last_link_id"] + 1
                        loader["outputs"][0]["links"] = [new_lid if x == lid else x for x in loader["outputs"][0]["links"]]
                        lora["inputs"][0]["link"] = new_lid
                        lora["outputs"][0]["links"] = [lid]
                        for lnk in doc["links"]:
                            if lnk[0] == lid:
                                lnk[1] = lora["id"]
                        doc["links"].append([new_lid, loader["id"], 0, lora["id"], 0, "MODEL"])
                        doc["last_link_id"] = new_lid

                    with self.assertRaisesRegex(ValueError, "unconnected|bypass|QuantFuncNativeLoRA|MODEL"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_wire_lora), self.schemas)

            with self.subTest(case="extra_bypass_edge", wf=wf):
                def mut_extra_bypass(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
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

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncH3Loader|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_extra_bypass), self.schemas)

            with self.subTest(case="indirect_loader_bypass", wf=wf):
                def mut_indirect_loader(doc):
                    loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                    guider = next(n for n in doc["nodes"] if n["type"] == "BasicGuider")
                    g_lid = guider["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    loader["outputs"][0]["links"] = [lid if x == g_lid else x for x in loader["outputs"][0]["links"]]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "ModelSamplingAuraFlow",
                        "mode": 0,
                        "inputs": [{"name": "model", "type": "MODEL", "link": lid}],
                        "outputs": [{"name": "MODEL", "type": "MODEL", "links": [g_lid]}],
                        "widgets_values": [3.0],
                    })
                    for lnk in doc["links"]:
                        if lnk[0] == g_lid:
                            lnk[1] = nid
                    doc["links"].append([lid, loader["id"], 0, nid, 0, "MODEL"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "bypass|wire.*QuantFuncH3Loader|MODEL"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_indirect_loader), self.schemas)

        # (#15) QuantFuncH3FlexScheduler missing/duplicate/bypassed/bad steps/wvn drift/wrong model wire & stale ManualSigmas/BasicScheduler rejected
        wf_sched = "QuantFunc-MiniMaxH3-fl2va-flex-6step.json"
        for bad_steps in ("5", "7", "10", "11", 6, ""):
            with self.subTest(case="flex_sched_steps", bad_steps=bad_steps):
                def mut_sched_steps(doc, s=bad_steps):
                    ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    ms["widgets_values"] = [s, "standard"]
                    ms["widgets_values_named"] = {"steps": s, "schedule": "standard"}

                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_steps), self.schemas)

        for mut_fn in (
            lambda doc: next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE).__setitem__("mode", 4),
            lambda doc: next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE).__setitem__(
                "widgets_values_named", {"steps": "8", "schedule": "standard"}
            ),
        ):
            with self.subTest(case="flex_sched_param_or_bypass"):
                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_fn), self.schemas)

        for wf_title in (
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        ):
            for bad_title in (
                "Flex Steps (6-10 simple)",
                "Flex Steps (both stages, two_stage_sharp)",
                "Flex Steps (6-10 curved_4step)",
            ):
                with self.subTest(case="flex_sched_stale_title", wf=wf_title, bad_title=bad_title):
                    def mut_sched_title(doc, title=bad_title):
                        next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)["title"] = title

                    with self.assertRaisesRegex(ValueError, r"contains stale schedule"):
                        validate_workflow(wf_title, self._mutate_doc(wf_title, mut_sched_title), self.schemas)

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
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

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
                doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

            with self.assertRaisesRegex(ValueError, "QuantFuncNativeLoRA|MODEL"):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_disconnect), self.schemas)

        with self.subTest(case="flex_sched_wired_via_muted_lora_rejected"):
            def mut_sched_via_lora(doc):
                loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
                lora = next(n for n in doc["nodes"] if n["type"] == "QuantFuncNativeLoRA")
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                mlid = ms["inputs"][0]["link"]
                new_lid = doc["last_link_id"] + 1
                loader["outputs"][0]["links"] = [new_lid if x == mlid else x for x in loader["outputs"][0]["links"]]
                lora["inputs"][0]["link"] = new_lid
                lora["outputs"][0]["links"] = [mlid]
                for lnk in doc["links"]:
                    if lnk[0] == mlid:
                        lnk[1] = lora["id"]
                doc["links"].append([new_lid, loader["id"], 0, lora["id"], 0, "MODEL"])
                doc["last_link_id"] = new_lid

            with self.assertRaisesRegex(ValueError, "unconnected|QuantFuncNativeLoRA|MODEL"):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_sched_via_lora), self.schemas)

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
                doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != in_lid and lnk[0] not in out_lids]

            with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_del_ms), self.schemas)

        with self.subTest(case="flex_sched_duplicate"):
            def mut_dup_ms(doc):
                ms = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 0)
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
                loader["outputs"][0]["links"].append(lid_mod)
                for inp in sca["inputs"]:
                    if inp.get("name") == "sigmas":
                        inp["link"] = lid_sig
                ms["outputs"][0]["links"] = [old_lid]
                doc["links"].append([lid_sig, nid, 0, sca["id"], 3, "SIGMAS"])
                doc["links"].append([lid_mod, loader["id"], 0, nid, 0, "MODEL"])
                nid2 = nid + 1
                doc["nodes"].append({
                    "id": nid2,
                    "type": "SplitSigmas",
                    "mode": 0,
                    "inputs": [{"name": "sigmas", "type": "SIGMAS", "link": old_lid}],
                    "outputs": [{"name": "high_sigmas", "type": "SIGMAS", "links": []}],
                    "widgets_values": [2],
                })
                for lnk in doc["links"]:
                    if lnk[0] == old_lid:
                        lnk[3] = nid2
                        lnk[4] = 0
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
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != in_lid]
                    else:
                        ms["widgets_values"] = ["simple", 6, 1]
                        ms["widgets_values_named"] = {"scheduler": "simple", "steps": 6, "denoise": 1}

                with self.assertRaisesRegex(ValueError, stale_cls):
                    validate_workflow(wf_sched, self._mutate_doc(wf_sched, mut_inject_stale), self.schemas)

        # (#16) Double-sampling QuantFuncH3ProgressiveSampler (3+3, zero-restart audio, sharpness=1)
        for wf in flex_double:
            for bad_split in (2, 1, 4, 3.0, True):
                with self.subTest(case="progressive_split_step", wf=wf, bad_split=bad_split):
                    def mut_split(doc, s=bad_split):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"][2] = s
                        ps["widgets_values_named"]["split_step"] = s

                    with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_split), self.schemas)

            with self.subTest(case="progressive_wvn_drift", wf=wf):
                def mut_split_wvn(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    ps["widgets_values_named"]["split_step"] = 2

                with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_split_wvn), self.schemas)

            with self.subTest(case="progressive_bypass", wf=wf):
                def mut_ps_bypass(doc):
                    next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)["mode"] = 4

                with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_ps_bypass), self.schemas)

            for bad_seed in (42.5, True):
                with self.subTest(case="progressive_non_int_seed_rejected", wf=wf, bad_seed=bad_seed):
                    def mut_bad_ps_seed(doc, bs=bad_seed):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"][0] = bs
                        ps["widgets_values_named"]["noise_seed"] = bs

                    with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_bad_ps_seed), self.schemas)

            with self.subTest(case="progressive_swap_guiders_rejected", wf=wf):
                def mut_swap_g(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    il = next(i for i, inp in enumerate(ps["inputs"]) if inp["name"] == "guider_low")
                    ih = next(i for i, inp in enumerate(ps["inputs"]) if inp["name"] == "guider_high")
                    ll, lh = ps["inputs"][il]["link"], ps["inputs"][ih]["link"]
                    ps["inputs"][il]["link"], ps["inputs"][ih]["link"] = lh, ll
                    for lnk in doc["links"]:
                        if lnk[0] == ll:
                            lnk[4] = ih
                        elif lnk[0] == lh:
                            lnk[4] = il

                with self.assertRaisesRegex(ValueError, "guider_low/guider_high conditioning mismatch"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_swap_g), self.schemas)

            with self.subTest(case="progressive_forbids_legacy_latent_upscale", wf=wf):
                def mut_inject_legacy_up(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    vdec = next(n for n in doc["nodes"] if n["type"] == "VAEDecode")
                    lat_lid = vdec["inputs"][0]["link"]
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    ps["outputs"][0]["links"] = [lid if x == lat_lid else x for x in ps["outputs"][0]["links"]]
                    doc["nodes"].append({
                        "id": nid,
                        "type": "QuantFuncH3LatentUpscale",
                        "mode": 0,
                        "inputs": [{"name": "samples", "type": "LATENT", "link": lid}],
                        "outputs": [{"name": "LATENT", "type": "LATENT", "links": [lat_lid]}],
                        "widgets_values": [1.5, "nearest-exact", H3_NEURAL_UPSCALER_FILE, H3_NEURAL_UPSCALER_SHARPNESS],
                    })
                    for lnk in doc["links"]:
                        if lnk[0] == lat_lid:
                            lnk[1] = nid
                            lnk[2] = 0
                    doc["links"].append([lid, ps["id"], 0, nid, 0, "LATENT"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "QuantFuncH3LatentUpscale"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_inject_legacy_up), self.schemas)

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
                    for lnk in doc["links"]:
                        if lnk[0] == sig_lid:
                            lnk[1] = nid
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
                    for lnk in doc["links"]:
                        if lnk[0] == sig_lid:
                            lnk[1] = nid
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
                    for lnk in doc["links"]:
                        if lnk[0] == lat_lid:
                            lnk[1] = nid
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
                    out_lids_by_slot = [list(out.get("links") or []) for out in s2.get("outputs") or []]
                    doc["nodes"] = [n for n in doc["nodes"] if n["id"] != s2["id"]]
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x not in in_lids]
                    for slot_idx, lids in enumerate(out_lids_by_slot):
                        if not lids:
                            continue
                        s1["outputs"][slot_idx]["links"].extend(lids)
                        for lnk in doc["links"]:
                            if lnk[0] in lids:
                                lnk[1] = s1["id"]
                                lnk[2] = slot_idx
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] not in in_lids]

                with self.assertRaisesRegex(ValueError, "Stage2"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_s2_delete), self.schemas)

        # (#19) SaveVideo prefix collision & wvn drift
        for wf in ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json"):
            with self.subTest(case="save_prefix_collision", wf=wf):
                def mut_save_wv(doc):
                    sv = next(n for n in doc["nodes"] if n["type"] == "QuantFuncSaveVideo" and n.get("mode", 0) == 0)
                    sv["widgets_values"][0] = "video/QuantFunc_H3_fl2va"
                    sv["widgets_values_named"]["filename_prefix"] = "video/QuantFunc_H3_fl2va"

                with self.assertRaisesRegex(ValueError, "SaveVideo.*filename_prefix"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_save_wv), self.schemas)

            with self.subTest(case="save_prefix_wvn_drift", wf=wf):
                def mut_save_wvn(doc):
                    sv = next(n for n in doc["nodes"] if n["type"] == "QuantFuncSaveVideo" and n.get("mode", 0) == 0)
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
                ("4 / 6 / 7 / 8 / 9 / 10", "1.0, 0.5, 0.0"),
                (spec["transformer"], "minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors"),
                (spec["transformer"], "minimax_h3_fl2va_quantfunc_int4_r64_base.safetensors"),
                (spec["transformer"], "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
                (spec["transformer"], "minimax_h3_fl2va_6step_quantfunc_int8convRot_mix.safetensors"),
                ("Comfy-Org/MiniMax-H3", "REMOVED_REPO"),
                ("QuantFunc INT4", "REMOVED_INT4"),
                ("Muted (`mode: 2`) and unconnected by default", "Active (`mode: 0`"),
                ("默认静音（`mode: 2` / 未连线）", "默认开启"),
                ("QuantFuncFastVAE", "QuantFuncH3VAE"),
                (H3_TEXT_ENCODER_FILE, H3_STALE_TEXT_ENCODER_FILE),
                (spec["lora"], "other_lora.safetensors"),
                (spec["expected_note_mode"], "sparse_attn balanced"),
                (spec["expected_note_mode"], "sparse_attn off"),
                (spec["expected_note_qe"], "quality_enhance off"),
                (spec["expected_note_attn"], spec["expected_note_attn"][:-1]),
                (spec["expected_note_attn"], "attention auto."),
                ("saved as `int8`", "default `auto`"),
                ("saved as `fast`", "saved as `balanced`"),
                ("本工作流预置 **`int8`**", "默认 `auto`"),
                ("本工作流预置 **`fast`**", "本工作流预置 **`balanced`**"),
            ]
            if not spec["double_sampling"]:
                stale_replacements.append(("6 total steps", "3+3"))
                stale_append_tokens = ("3+3", "2+4", "8-step", "8 步", "r64_base", "res_multistep", "two_stage_sharp", "curved_4step", "`simple`", "2d_conv_v1", "1.5x", "BasicScheduler", "ManualSigmas", "quality_enhance off")
            else:
                stale_replacements.extend([
                    ("3+3", "3+5"),
                    ("3+3", "2+4"),
                    ("Stage 1 runs 3 steps", "Stage 1 runs 2 steps"),
                    ("remaining 3 steps", "remaining 5 steps"),
                    ("remaining 3 steps", "remaining 4 steps"),
                    ("跑 3 步", "跑 2 步"),
                    ("剩余 3 步", "剩余 4 步"),
                    (H3_PROGRESSIVE_SAMPLER_TYPE, "SamplerCustomAdvanced"),
                    ("KSamplerSelect", "REMOVED_KSEL"),
                    ("sharpness = 1", "sharpness = 3"),
                ])
                stale_append_tokens = ("2+4", "8-step", "8 步", "r64_base", "Stage 1 runs 2 steps", "remaining 4 steps", "跑 2 步", "剩余 4 步", "res_multistep", "two_stage_sharp", "curved_4step", "`simple`", "2d_conv_v1", "1.5x", "BasicScheduler", "ManualSigmas", "quality_enhance off", "independent Stage 2 RandomNoise")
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
            for stale_append in ("default `auto`", "kept `off` by default", "saved as `balanced`", "默认 `auto`", "默认关闭（**`off`**）", "本工作流预置 **`balanced`**"):
                with self.subTest(case="note_stale_append", wf=wf, stale=stale_append):
                    with self.assertRaisesRegex(ValueError, "contains stale default"):
                        validate_workflow(wf, self._mutate_doc(wf, lambda d, s=stale_append: _sync_note(d, lambda t: t + f"\n{s}")), self.schemas)

    def test_mutation_fixed_seed_rejected(self):
        # Every seed node across all 38 workflows (including KSamplerAdvanced, QuantFuncH3ProgressiveSampler, QuantFuncRegionRefine)
        for wf in sorted(EXPECTED_WORKFLOWS):
            doc0 = json.loads(self.raw_workflows[wf])
            seed_ids = [
                n["id"]
                for n in doc0["nodes"]
                if n.get("type") in ("KSampler", "KSamplerAdvanced", "RandomNoise", H3_PROGRESSIVE_SAMPLER_TYPE, REGION_REFINE_NODE_TYPE)
            ]
            self.assertGreaterEqual(len(seed_ids), 1, f"{wf} missing seed nodes")
            for nid in seed_ids:
                for bad_ctrl in ("fixed", "increment", "decrement"):
                    with self.subTest(wf=wf, nid=nid, bad_ctrl=bad_ctrl):
                        def m(doc, target_id=nid, val=bad_ctrl):
                            node = next(n for n in doc["nodes"] if n["id"] == target_id)
                            nt = node.get("type")
                            ctrl_idx = 2 if nt == "KSamplerAdvanced" else (8 if nt == REGION_REFINE_NODE_TYPE else 1)
                            node["widgets_values"][ctrl_idx] = val

                        with self.assertRaisesRegex(ValueError, "randomize"):
                            validate_workflow(wf, self._mutate_doc(wf, m), self.schemas)

    def test_docs_bilingual_and_guidance_parity(self):
        for rel in ("README.md", "docs/USER_GUIDE.md"):
            with self.subTest(doc=rel):
                _validate_docs_bilingual_and_guidance(rel, (PLUGIN / rel).read_text(encoding="utf-8"))
        _validate_doc_upscaler_guidance("README_zh.md", (PLUGIN / "README_zh.md").read_text(encoding="utf-8"))
        _validate_doc_no_stale_v027_wording("CHANGELOG.md", (PLUGIN / "CHANGELOG.md").read_text(encoding="utf-8"))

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

        # 3. All 3/3 cache tokens (block_cache, step_cache, 0.0) required across BOTH video AND image loaders (Layout 8)
        for c_wf in (
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            wf_krea,
            "QuantFunc-QwenImage21-t2i.json",
            "QuantFunc-Flux2-Klein-t2i.json",
            "QuantFunc-MiniMaxH3-Image-t2i.json",
        ):
            for cache_tok in _VIDEO_CACHE_NOTE_TOKENS:
                with self.subTest(wf=c_wf, stripped_cache=cache_tok):
                    with self.assertRaisesRegex(ValueError, "missing cache token"):
                        validate_workflow(c_wf, self._mutate_doc(c_wf, lambda d, t=cache_tok: _replace_note(d, t, "REMOVED")), self.schemas)

        # 4. Negative check: a synthetic loader without cache widgets still refuses cache tokens in MarkdownNote id=1
        base_doc = json.loads((WORKFLOW_DIR / wf_krea).read_text(encoding="utf-8"))
        for bad_cache in ("block_cache", "step_cache"):
            with self.subTest(synthetic_no_cache=bad_cache):
                with self.assertRaisesRegex(ValueError, "has no cache widget"):
                    _validate_bilingual_usage_and_quality_notes(
                        "synthetic-no-cache.json", base_doc, [({"type": "MockLoader"}, {"transformer": "m.safetensors"})]
                    )

        # 5. All 5/5 MiniMax-H3 480p single-stage vs double-sampling tokens, 6/6 quality_enhance default-ON & scene tokens, and stale default-OFF rejection
        for h3_wf in (
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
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
        with self.subTest(case="reverted_broken_cjk_bold", wf="QuantFunc-QwenImage21-t2i.json"):
            with self.assertRaisesRegex(ValueError, "broken CommonMark CJK bold"):
                validate_workflow(
                    "QuantFunc-QwenImage21-t2i.json",
                    self._mutate_doc(
                        "QuantFunc-QwenImage21-t2i.json",
                        lambda d: _replace_note(d, "本工作流默认已**开启**（`ON`）以", "本工作流默认已**开启（`ON`）**以"),
                    ),
                    self.schemas,
                )
        for bold_wf in ("QuantFunc-MiniMaxH3-ref2va-4step.json", "QuantFunc-QwenImage21-t2i.json"):
            with self.subTest(case="generic_broken_cjk_bold", wf=bold_wf):
                with self.assertRaisesRegex(ValueError, "broken CommonMark CJK bold"):
                    validate_workflow(
                        bold_wf,
                        self._mutate_doc(bold_wf, lambda d: _append_note(d, "\n**测试（`X`）**字")),
                        self.schemas,
                    )

        # 6. NOTE_PARTS inner-vocab canary rejected across ALL 4 model families (without spelling banned words)
        with mock.patch.object(bt, "NOTE_PARTS", bt.NOTE_PARTS | {bt.h("zqvcanary")}):
            for wf in (wf_krea, "QuantFunc-LTX25-t2v.json", "QuantFunc-MiniMaxH3-ref2va-4step.json", "QuantFunc-QwenImage21-t2i.json"):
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
            for scope_tok in ("all 14 loaders", "全部 14 款加载器"):
                with self.subTest(doc=rel, stripped_scope=scope_tok):
                    with self.assertRaisesRegex(ValueError, "cover all 14 loaders"):
                        _validate_docs_bilingual_and_guidance(rel, re.sub(re.escape(scope_tok), "some loaders", raw, flags=re.I))
            # Positive: exact "0.0" passes _DOCS_PLAIN_RE; Negative (C03/M9d): non-zero decimals 0.80/0.85/0.05 are rejected!
            self.assertIsNone(_DOCS_PLAIN_RE.search("keep block_cache and step_cache at `0.0`"))
            for bad_dec in ("0.80", "0.85", "0.05"):
                with self.subTest(doc=rel, bad_decimal=bad_dec):
                    # Mutate a `0.0` inside a quality_enhance paragraph (earlier paragraphs may mention `0.0` e.g. refine_step_pct)
                    paras = re.split(r"(\n\s*\n)", raw)
                    mutated = False
                    for idx, seg in enumerate(paras):
                        if "quality_enhance" in seg and "`0.0`" in seg:
                            paras[idx] = seg.replace("`0.0`", f"`{bad_dec}`", 1)
                            mutated = True
                            break
                    self.assertTrue(mutated, f"{rel}: expected `0.0` inside a quality_enhance paragraph")
                    mut = "".join(paras)
                    with self.assertRaisesRegex(ValueError, "disallowed plain pattern"):
                        _validate_docs_bilingual_and_guidance(rel, mut)
            # M9d mutation: legacy regex 0\.\d+\b falsely rejected "0.0" while overly broad regex would miss "0.85"
            legacy_re = re.compile(r"(?<![\d.])0\.\d+\b(?!\.)|\d\s*%|\bquality`? option", re.I)
            self.assertIsNotNone(legacy_re.search("keep block_cache at `0.0`"))
            self.assertIsNotNone(_DOCS_PLAIN_RE.search("internal ratio 0.85"))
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
                expected_sp = "fast"
                wrong_sp = "balanced"
                with self.subTest(doc=rel, h3_row_sparse=h3_wf):
                    mut = "\n".join(
                        ln.replace(f"`sparse_attn` {expected_sp}", f"`sparse_attn` {wrong_sp}") if needle in ln else ln
                        for ln in raw.splitlines()
                    )
                    with self.assertRaisesRegex(ValueError, h3_wf):
                        _validate_docs_bilingual_and_guidance(rel, mut)
                with self.subTest(doc=rel, h3_row_stale_r64=h3_wf):
                    mut = "\n".join(
                        ln.replace("QuantFunc 4-bit `INT4`", "`r64_base`") if needle in ln else ln
                        for ln in raw.splitlines()
                    )
                    with self.assertRaisesRegex(ValueError, h3_wf):
                        _validate_docs_bilingual_and_guidance(rel, mut)
                exp_lora_doc = (
                    "direct-wired `QuantFuncH3Loader` (pre-fused)"
                    if h3_wf in H3_LIGHTX2V_4STEP_SPECS
                    else "direct-wired `QuantFuncH3Loader` + optional muted `QuantFuncNativeLoRA`"
                )
                for doc_case, old_s, new_s in (
                    ("h3_row_direct_lora", exp_lora_doc, "active LoRA"),
                    ("h3_row_fast_vae_legacy", "`QuantFuncFastVAE`", "`QuantFuncH3VAE`"),
                    ("h3_row_fast_vae_stale_attn", "`QuantFuncFastVAE`", "`QuantFuncFastVAE` `attention_mode = sparse`"),
                ):
                    with self.subTest(doc=rel, case=doc_case, h3_wf=h3_wf):
                        mut = "\n".join(
                            ln.replace(old_s, new_s) if needle in ln else ln
                            for ln in raw.splitlines()
                        )
                        with self.assertRaisesRegex(ValueError, h3_wf):
                            _validate_docs_bilingual_and_guidance(rel, mut)
                if h3_wf in H3_LIGHTX2V_4STEP_SPECS:
                    exp_sched = H3_LIGHTX2V_4STEP_SPECS[h3_wf]["schedule"]
                    wrong_sched = "standard" if exp_sched == "simple" else "simple"
                    exp_sampler = H3_LIGHTX2V_4STEP_SPECS[h3_wf]["sampler"]
                    wrong_sampler = "res_multistep" if exp_sampler == "lcm" else "lcm"
                    for doc_case, old_s, new_s in (
                        ("4step_row_sched_curved", f"`{exp_sched}`", "`curved_4step`"),
                        ("4step_row_sched_wrong", f"`{exp_sched}`", f"`{wrong_sched}`"),
                        ("4step_row_sched_basic", f"`{exp_sched}`", "`BasicScheduler`"),
                        ("4step_row_sampler_wrong", f"`{exp_sampler}`", f"`{wrong_sampler}`"),
                        ("4step_row_sampler_euler", f"`{exp_sampler}`", "`euler`"),
                    ):
                        with self.subTest(doc=rel, case=doc_case, h3_wf=h3_wf):
                            mut = "\n".join(
                                ln.replace(old_s, new_s) if needle in ln else ln
                                for ln in raw.splitlines()
                            )
                            with self.assertRaisesRegex(ValueError, h3_wf):
                                _validate_docs_bilingual_and_guidance(rel, mut)
                    if H3_LIGHTX2V_4STEP_SPECS[h3_wf]["double_sampling"]:
                        exp_s1_str = "672x384"
                        for old_st, new_st in (
                            ("2+2", "1+3"),
                            ("2+2", "3+5"),
                            (f"2 steps at {exp_s1_str}", f"1 step at {exp_s1_str}"),
                            ("2 steps at 1344x768", "3 steps at 1344x768"),
                            ("sharpness = 1", "sharpness = 3"),
                            ("2.0x", "1.5x"),
                            ("672x384", "896x512"),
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
                        ("flex_row_lcm", "`lcm`", "`euler`"),
                        ("flex_row_res_multistep", "`lcm`", "`res_multistep`"),
                        ("flex_row_two_stage_sharp", "`standard`", "`two_stage_sharp`"),
                        ("flex_row_simple", "`standard`", "`simple`"),
                        ("flex_row_range", "4/6/7/8/9/10", "6/8"),
                        ("flex_row_stale_manual", "4/6/7/8/9/10 dropdown", "4/6/7/8/9/10 dropdown (ManualSigmas)"),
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
                        exp_s1_str = "672x384"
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
            for up_tok in (H3_NEURAL_UPSCALER_URL, "ComfyUI/models/latent_upscale_models/", "ComfyUI/models/facedetection/"):
                with self.subTest(doc=rel, stripped_upscaler_doc=up_tok):
                    with self.assertRaisesRegex(ValueError, "missing neural upscaler / region refine guidance token"):
                        _validate_docs_bilingual_and_guidance(
                            rel,
                            raw.replace(up_tok, "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler"),
                        )
            if rel == "docs/USER_GUIDE.md":
                with self.subTest(doc=rel, case="ltx25_row_missing_preset"):
                    mut = raw.replace("; `attention_backend` int8, `sparse_attn` off", "", 1)
                    self.assertNotEqual(mut, raw)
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
            "sharpness = 1",
            H3_PROGRESSIVE_SAMPLER_TYPE,
            FACE_DETECT_NODE_TYPE,
            REGION_REFINE_NODE_TYPE,
            FACE_DETECT_DEFAULT_DETECTOR,
            "ComfyUI/models/facedetection/",
            "QuantFunc-FaceRefine-Video.json",
            "QuantFunc-FaceRefine-Image.json",
        ):
            with self.subTest(doc="README_zh.md", stripped_upscaler_doc=up_tok):
                with self.assertRaisesRegex(ValueError, "missing neural upscaler / region refine guidance token"):
                    _validate_doc_upscaler_guidance(
                        "README_zh.md",
                        zh_raw.replace(up_tok, "REMOVED_TOKEN"),
                    )
        with self.subTest(doc="README_zh.md", case="stale_enabled_false_rejected"):
            with self.assertRaisesRegex(ValueError, "enabled = false"):
                _validate_doc_upscaler_guidance("README_zh.md", zh_raw + "\nSet enabled = false.\n")
        for bad_phrase in _STALE_DOC_PHRASES:
            with self.subTest(doc="CHANGELOG.md", stale_phrase=bad_phrase):
                with self.assertRaisesRegex(ValueError, "stale v0.0.27 doc wording"):
                    _validate_doc_no_stale_v027_wording("CHANGELOG.md", f"clean\n{bad_phrase}\n")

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
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != target_lid]

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_unplug), self.schemas)

            # (2) Swap width (slot 0) and stage1_width (slot 2)
            with self.subTest(case="swap_width_and_stage1_width", wf=wf):
                def mut_swap_w(doc):
                    vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                    l0 = list(vr["outputs"][0].get("links") or [])
                    l2 = list(vr["outputs"][2].get("links") or [])
                    vr["outputs"][0]["links"] = l2
                    vr["outputs"][2]["links"] = l0
                    for lnk in doc["links"]:
                        if lnk[0] in l0:
                            lnk[2] = 2
                        elif lnk[0] in l2:
                            lnk[2] = 0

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

            # (4) Unplug Stage 2 width/height and ProgressiveSampler upscale_method individually on double-sampling workflows
            if spec["kind"] == "h3_double":
                for target_type, slot_name in (
                    (spec["stage2_type"], "width"),
                    (spec["stage2_type"], "height"),
                    (H3_PROGRESSIVE_SAMPLER_TYPE, "upscale_method"),
                ):
                    with self.subTest(case="unplug_double_target", wf=wf, target=target_type, slot=slot_name):
                        def mut_unplug_up(doc, tt=target_type, sn=slot_name):
                            vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                            tgt = next(n for n in doc["nodes"] if n["type"] == tt)
                            inp = next(i for i in tgt["inputs"] if i.get("name") == sn)
                            lid = inp["link"]
                            inp["link"] = None
                            for out in vr["outputs"]:
                                out["links"] = [x for x in (out.get("links") or []) if x != lid]
                            doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != lid]

                        with self.assertRaises(ValueError):
                            validate_workflow(wf, self._mutate_doc(wf, mut_unplug_up), self.schemas)

                with self.subTest(case="upscale_method_wrong_link_type", wf=wf):
                    def mut_method_type(doc):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        lid = next(i["link"] for i in ps["inputs"] if i.get("name") == "upscale_method")
                        vr["outputs"][4]["type"] = "INT"
                        for i in ps["inputs"]:
                            if i.get("name") == "upscale_method":
                                i["type"] = "INT"
                        for lnk in doc["links"]:
                            if lnk[0] == lid:
                                lnk[5] = "INT"

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_method_type), self.schemas)

                with self.subTest(case="upscale_method_wrong_slot", wf=wf):
                    def mut_method_slot(doc):
                        vr = next(n for n in doc["nodes"] if n["type"] == "QuantFuncVideoResolution")
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        lid = next(i["link"] for i in ps["inputs"] if i.get("name") == "upscale_method")
                        vr["outputs"][4]["links"] = []
                        vr["outputs"][0]["links"].append(lid)
                        for lnk in doc["links"]:
                            if lnk[0] == lid:
                                lnk[2] = 0

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_method_slot), self.schemas)

                # (8) Mutate QuantFuncH3ProgressiveSampler widgets_values length
                with self.subTest(case="progressive_widget_len_extra", wf=wf):
                    def mut_ps_len(doc):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"].append(704)

                    with self.assertRaises(ValueError):
                        validate_workflow(wf, self._mutate_doc(wf, mut_ps_len), self.schemas)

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

    # M07: Double-sampling neural upscaler (sharpness=1 via QuantFuncH3ProgressiveSampler), schedules, CAS, and traversal mutations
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
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    ps["widgets_values"][4] = "none"
                    ps["widgets_values_named"]["upscale_model"] = "none"

                with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_none), self.schemas)

            # (1b) KSamplerSelect unwired from ProgressiveSampler.sampler rejected
            with self.subTest(case="ksampler_select_unwired", wf=wf):
                def mut_unwire_ksel(doc):
                    ksel = next(n for n in doc["nodes"] if n["type"] == "KSamplerSelect")
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    inp = next(i for i in ps["inputs"] if i["name"] == "sampler")
                    old_lid = inp["link"]
                    inp["link"] = None
                    ksel["outputs"][0]["links"] = []
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

                with self.assertRaisesRegex(ValueError, "KSamplerSelect|orphan|sampler"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_unwire_ksel), self.schemas)

            # (2) sharpness dropped or altered (default is now 1; 3 is rejected!)
            for bad_sh in (3, 0, 7, True):
                with self.subTest(case="bad_sharpness", wf=wf, bad_sh=bad_sh):
                    def mut_sh(doc, s=bad_sh):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"][5] = s
                        ps["widgets_values_named"]["sharpness"] = s

                    with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_sh), self.schemas)

            with self.subTest(case="drop_sharpness_widget", wf=wf):
                def mut_drop_sh(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    ps["widgets_values"] = ps["widgets_values"][:5]
                    ps["widgets_values_named"].pop("sharpness", None)

                with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_drop_sh), self.schemas)

            # (3) path traversal in upscale_model rejected by hygiene
            with self.subTest(case="upscale_model_traversal", wf=wf):
                def mut_trav(doc):
                    ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                    ps["widgets_values"][4] = "../evil.safetensors"
                    ps["widgets_values_named"]["upscale_model"] = "../evil.safetensors"

                with self.assertRaisesRegex(ValueError, "path traversal"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_trav), self.schemas)

            # (3b) node title, properties.models auto-download metadata & EN/ZH MarkdownNote guidance enforced
            for bad_title_case, bad_title in (
                ("stale_ps_title", "Upscale latent"),
                ("missing_ps_title", None),
            ):
                with self.subTest(case=bad_title_case, wf=wf):
                    def mut_title(doc, t=bad_title):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        if t is None:
                            ps.pop("title", None)
                        else:
                            ps["title"] = t

                    with self.assertRaisesRegex(ValueError, f"{H3_PROGRESSIVE_SAMPLER_TYPE} title"):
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
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        fn(ps)

                    with self.assertRaisesRegex(ValueError, "properties\\.models"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_props), self.schemas)

            zh_marker = "### 用法说明（中文）"
            for sec_label in ("EN", "ZH"):
                for missing_tok in (
                    "ComfyUI/models/latent_upscale_models/",
                    H3_NEURAL_UPSCALER_URL,
                    H3_PROGRESSIVE_SAMPLER_TITLE,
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

            # (4) Removed QuantFuncImageCAS node re-injected or direct VAEDecode -> CreateVideo broken
            with self.subTest(case="forbid_cas_node_reinserted", wf=wf):
                def mut_reinsert_cas(doc):
                    next(n for n in doc["nodes"] if n["type"] == "VAEDecode" and n.get("mode", 0) == 0)
                    cv = next(n for n in doc["nodes"] if n["type"] == "CreateVideo" and n.get("mode", 0) == 0)
                    old_lid = cv["inputs"][0]["link"]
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
                        "inputs": [{"name": "images", "type": "IMAGE", "link": old_lid}],
                        "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [new_lid]}],
                        "properties": {"Node name for S&R": FORBIDDEN_CAS_NODE_TYPE},
                        "widgets_values": [0.25],
                    })
                    for lnk in doc["links"]:
                        if lnk[0] == old_lid:
                            lnk[3] = new_nid
                            lnk[4] = 0
                    doc["links"].append([new_lid, new_nid, 0, cv["id"], 0, "IMAGE"])
                    cv["inputs"][0]["link"] = new_lid

                with self.assertRaisesRegex(ValueError, FORBIDDEN_CAS_NODE_TYPE):
                    validate_workflow(wf, self._mutate_doc(wf, mut_reinsert_cas), self.schemas)

            with self.subTest(case="unwire_vaedecode_to_createvideo", wf=wf):
                def mut_unwire_vd(doc):
                    vdec = next(n for n in doc["nodes"] if n["type"] == "VAEDecode" and n.get("mode", 0) == 0)
                    cv = next(n for n in doc["nodes"] if n["type"] == "CreateVideo" and n.get("mode", 0) == 0)
                    old_lid = cv["inputs"][0]["link"]
                    vdec["outputs"][0]["links"] = [x for x in vdec["outputs"][0]["links"] if x != old_lid]
                    cv["inputs"][0]["link"] = None
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

                with self.assertRaisesRegex(ValueError, "CreateVideo\\.images|VAEDecode"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_unwire_vd), self.schemas)

        # (5) Flex double-sampling reverting schedule away from standard or dropping schedule
        for wf in (
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        ):
            for bad_wv, bad_wvn in (
                (["6", "two_stage_sharp"], {"steps": "6", "schedule": "two_stage_sharp"}),
                (["6", "simple"], {"steps": "6", "schedule": "simple"}),
                (["6", "curved_4step"], {"steps": "6", "schedule": "curved_4step"}),
                (["6"], {"steps": "6"}),
            ):
                with self.subTest(case="flex_double_bad_schedule", wf=wf, bad_wv=bad_wv):
                    def mut_flex_sched(doc, wv=bad_wv, wvn=bad_wvn):
                        sc = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                        sc["widgets_values"] = list(wv)
                        sc["widgets_values_named"] = dict(wvn)

                    with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                        validate_workflow(wf, self._mutate_doc(wf, mut_flex_sched), self.schemas)

        # (6) FL2VA & Ref2VA 4-step double-sampling mutated to BasicScheduler, wrong schedule, or reverted to 1+3 split
        for wf_4d in (
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
        ):
            with self.subTest(case="double_4step_reverted_to_basic_sched", wf=wf_4d):
                def mut_4d_basic(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    fs["type"] = "BasicScheduler"
                    fs["widgets_values"] = ["simple", 4, 1]
                    fs["widgets_values_named"] = {"scheduler": "simple", "steps": 4, "denoise": 1}

                with self.assertRaisesRegex(ValueError, "BasicScheduler"):
                    validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_basic), self.schemas)

            with self.subTest(case="double_4step_wrong_steps", wf=wf_4d):
                def mut_4d_steps(doc):
                    fs = next(n for n in doc["nodes"] if n["type"] == H3_FLEX_SCHEDULER_TYPE)
                    fs["widgets_values"] = ["6", "standard"]
                    fs["widgets_values_named"] = {"steps": "6", "schedule": "standard"}

                with self.assertRaisesRegex(ValueError, H3_FLEX_SCHEDULER_TYPE):
                    validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_steps), self.schemas)

            for bad_split in (1, 3):
                with self.subTest(case=f"double_4step_reverted_split{bad_split}", wf=wf_4d):
                    def mut_4d_split(doc, bs=bad_split):
                        ps = next(n for n in doc["nodes"] if n["type"] == H3_PROGRESSIVE_SAMPLER_TYPE)
                        ps["widgets_values"][2] = bs
                        ps["widgets_values_named"]["split_step"] = bs

                    with self.assertRaisesRegex(ValueError, H3_PROGRESSIVE_SAMPLER_TYPE):
                        validate_workflow(wf_4d, self._mutate_doc(wf_4d, mut_4d_split), self.schemas)

    def test_mutation_face_detect_and_region_refine_contracts_rejected(self):
        # M-U5: Exactly 2 standalone post-processing workflows carry QuantFuncFaceDetect (9 widgets)
        # -> QuantFuncRegionRefine (13 widgets, NO enabled, ctrl_idx=8); all 36 generation workflows forbid them.
        self.assertEqual(len(FACE_REFINE_WORKFLOW_SPECS), 2)
        for wf, spec in sorted(FACE_REFINE_WORKFLOW_SPECS.items()):
            with self.subTest(case="rr_readd_enabled_widget_rejected", wf=wf):
                def mut_readd_enabled(doc):
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    rr["widgets_values"] = [False] + list(rr["widgets_values"])
                    rr["widgets_values_named"] = {"enabled": False, **rr["widgets_values_named"]}

                with self.assertRaisesRegex(ValueError, f"{REGION_REFINE_NODE_TYPE}|randomize"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_readd_enabled), self.schemas)

            with self.subTest(case="rr_ctrl_idx_8_fixed_seed_rejected", wf=wf):
                def mut_rr_fixed_seed(doc):
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    rr["widgets_values"][8] = "fixed"
                    rr["widgets_values_named"]["control_after_generate"] = "fixed"

                with self.assertRaisesRegex(ValueError, "randomize"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_rr_fixed_seed), self.schemas)

            with self.subTest(case="rr_overlap_ge_chunk_rejected", wf=wf):
                def mut_bad_overlap(doc):
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    rr["widgets_values"][12] = 260
                    rr["widgets_values_named"]["overlap_frames"] = 260

                with self.assertRaisesRegex(ValueError, "overlap_frames"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bad_overlap), self.schemas)

            for bad_det, pat in (
                ("face_yolov8n.pt", f"{FACE_DETECT_NODE_TYPE}\\.detector"),
                ("../evil.onnx", "path traversal"),
            ):
                with self.subTest(case="fd_bad_detector", wf=wf, bad_det=bad_det):
                    def mut_det(doc, d=bad_det):
                        fd = next(n for n in doc["nodes"] if n["type"] == FACE_DETECT_NODE_TYPE)
                        fd["widgets_values"][0] = d
                        fd["widgets_values_named"]["detector"] = d

                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(wf, self._mutate_doc(wf, mut_det), self.schemas)

            with self.subTest(case="fd_max_face_ratio_skip_closeup_rejected", wf=wf):
                def mut_ratio(doc):
                    fd = next(n for n in doc["nodes"] if n["type"] == FACE_DETECT_NODE_TYPE)
                    fd["widgets_values"][7] = 0.5
                    fd["widgets_values_named"]["max_face_ratio"] = 0.5

                with self.assertRaisesRegex(ValueError, "max_face_ratio"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_ratio), self.schemas)

            with self.subTest(case="fd_shot_cut_detect_false_rejected", wf=wf):
                def mut_shot_cut(doc):
                    fd = next(n for n in doc["nodes"] if n["type"] == FACE_DETECT_NODE_TYPE)
                    fd["widgets_values"][8] = False
                    fd["widgets_values_named"]["shot_cut_detect"] = False

                with self.assertRaisesRegex(ValueError, "shot_cut_detect"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_shot_cut), self.schemas)

            for ntype in (FACE_DETECT_NODE_TYPE, REGION_REFINE_NODE_TYPE):
                with self.subTest(case="bypass_node", wf=wf, ntype=ntype):
                    def mut_bp(doc, t=ntype):
                        next(n for n in doc["nodes"] if n["type"] == t)["mode"] = 4

                    with self.assertRaisesRegex(ValueError, ntype):
                        validate_workflow(wf, self._mutate_doc(wf, mut_bp), self.schemas)

            with self.subTest(case="src_bypass_region_refine_to_sink_rejected", wf=wf):
                def mut_bypass_rr(doc, srctype=spec["src_type"], stype=spec["sink_type"]):
                    src_n = next(n for n in doc["nodes"] if n["type"] == srctype and n.get("mode", 0) == 0)
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    sink = next(n for n in doc["nodes"] if n["type"] == stype and n.get("mode", 0) == 0)
                    old_lid = sink["inputs"][0]["link"]
                    rr["outputs"][0]["links"] = []
                    src_n["outputs"][0]["links"].append(old_lid)
                    for lnk in doc["links"]:
                        if lnk[0] == old_lid:
                            lnk[1] = src_n["id"]
                            lnk[2] = 0

                with self.assertRaisesRegex(ValueError, f"{REGION_REFINE_NODE_TYPE}.images|bypass"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_bypass_rr), self.schemas)

            with self.subTest(case="note_stale_enabled_false_rejected", wf=wf):
                def mut_note_stale(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1 and n["type"] == "MarkdownNote")
                    updated = note["widgets_values"][0] + "\nSet enabled = false to skip.\n"
                    note["widgets_values"][0] = updated
                    note["widgets_values_named"]["text"] = updated

                with self.assertRaisesRegex(ValueError, "stale 'enabled = false'"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_note_stale), self.schemas)

            ltype = spec["model_src_type"]
            qe_idx = self._widget_index(ltype, "quality_enhance")
            with self.subTest(case="loader_qe_false_rejected", wf=wf):
                def mut_fr_qe(doc, lt=ltype, idx=qe_idx):
                    ln = next(n for n in doc["nodes"] if n["type"] == lt and n.get("mode", 0) == 0)
                    ln["widgets_values"][idx] = False
                    if isinstance(ln.get("widgets_values_named"), dict) and "quality_enhance" in ln["widgets_values_named"]:
                        ln["widgets_values_named"]["quality_enhance"] = False

                with self.assertRaisesRegex(ValueError, "quality_enhance must be True"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_fr_qe), self.schemas)

            if "loader_transformer_nvfp4" in spec:
                with self.subTest(case="muted_loader_qe_false_rejected", wf=wf):
                    def mut_fr_muted_qe(doc, lt=ltype, idx=qe_idx):
                        ln = next(n for n in doc["nodes"] if n["type"] == lt and n.get("mode", 0) == 2)
                        ln["widgets_values"][idx] = False

                    with self.assertRaisesRegex(ValueError, "muted.*quality_enhance must be True"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_fr_muted_qe), self.schemas)

        # Video standalone: M-U5 unwire EACH of the 5 CreateVideo inputs individually + LoadVideo hygiene/wiring
        video_wf = "QuantFunc-FaceRefine-Video.json"
        for cv_slot in ("images", "audio", "fps", "bit_depth", "color_space"):
            with self.subTest(case="video_unwire_createvideo_slot", slot=cv_slot):
                def mut_unwire_cv(doc, sname=cv_slot):
                    cv = next(n for n in doc["nodes"] if n["type"] == "CreateVideo")
                    inp = next(i for i in cv["inputs"] if i["name"] == sname)
                    old_lid = inp["link"]
                    inp["link"] = None
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

                with self.assertRaisesRegex(ValueError, f"CreateVideo\\.{cv_slot}|{REGION_REFINE_NODE_TYPE}\\.images|orphan"):
                    validate_workflow(video_wf, self._mutate_doc(video_wf, mut_unwire_cv), self.schemas)

        with self.subTest(case="video_unwire_loadvideo_to_gvc"):
            def mut_unwire_lv(doc):
                lv = next(n for n in doc["nodes"] if n["type"] == "LoadVideo")
                gvc = next(n for n in doc["nodes"] if n["type"] == "GetVideoComponents")
                old_lid = gvc["inputs"][0]["link"]
                lv["outputs"][0]["links"] = []
                gvc["inputs"][0]["link"] = None
                doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

            with self.assertRaisesRegex(ValueError, "orphan|LoadVideo"):
                validate_workflow(video_wf, self._mutate_doc(video_wf, mut_unwire_lv), self.schemas)

        with self.subTest(case="video_loadvideo_path_traversal_rejected"):
            def mut_lv_trav(doc):
                lv = next(n for n in doc["nodes"] if n["type"] == "LoadVideo")
                lv["widgets_values"][0] = "../evil.mp4"
                lv["widgets_values_named"]["file"] = "../evil.mp4"

            with self.assertRaisesRegex(ValueError, "path traversal"):
                validate_workflow(video_wf, self._mutate_doc(video_wf, mut_lv_trav), self.schemas)

        # Image standalone: M-U5 break LoadImage -> FaceDetect / RegionRefine -> SaveImage topology
        image_wf = "QuantFunc-FaceRefine-Image.json"
        for target_type, slot_name in (
            (FACE_DETECT_NODE_TYPE, "images"),
            (REGION_REFINE_NODE_TYPE, "images"),
            ("SaveImage", "images"),
        ):
            with self.subTest(case="image_unwire_topology", target=target_type, slot=slot_name):
                def mut_img_unwire(doc, t=target_type, s=slot_name):
                    node = next(n for n in doc["nodes"] if n["type"] == t)
                    inp = next(i for i in node["inputs"] if i["name"] == s)
                    old_lid = inp["link"]
                    inp["link"] = None
                    for n in doc["nodes"]:
                        for out in n.get("outputs") or []:
                            out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

                with self.assertRaises(ValueError):
                    validate_workflow(image_wf, self._mutate_doc(image_wf, mut_img_unwire), self.schemas)

        # M-U5b: All 8 MiniMax-H3 video workflows carry a default-muted (mode=2) single-chain FaceRefine group
        self.assertEqual(len(EMBEDDED_MUTED_FACE_REFINE_WORKFLOW_SPECS), 8)
        for h3_wf in sorted(EMBEDDED_MUTED_FACE_REFINE_WORKFLOW_SPECS):
            # 1) Activating (mode=0) or bypassing (mode=4) any of the 4 muted tail nodes must fail
            for node_kind in (FACE_DETECT_NODE_TYPE, REGION_REFINE_NODE_TYPE, "CreateVideo", "QuantFuncSaveVideo"):
                for bad_mode in (0, 4):
                    with self.subTest(case="embedded_unmuted_rejected", wf=h3_wf, node_kind=node_kind, bad_mode=bad_mode):
                        def mut_unmute(doc, nk=node_kind, bm=bad_mode):
                            target = next(n for n in doc["nodes"] if n["type"] == nk and n.get("mode", 0) == 2)
                            target["mode"] = bm

                        with self.assertRaises(ValueError):
                            validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_unmute), self.schemas)

            # 2) Unwiring reused model / vae / positive / audio slots must fail
            for target_type, slot_name in (
                (REGION_REFINE_NODE_TYPE, "model"),
                (REGION_REFINE_NODE_TYPE, "vae"),
                (REGION_REFINE_NODE_TYPE, "positive"),
                ("CreateVideo", "audio"),
            ):
                with self.subTest(case="embedded_unwire_reuse", wf=h3_wf, target=target_type, slot=slot_name):
                    def mut_emb_unwire(doc, tt=target_type, sn=slot_name):
                        node = next(n for n in doc["nodes"] if n["type"] == tt and n.get("mode", 0) == 2)
                        inp = next(i for i in node["inputs"] if i["name"] == sn)
                        old_lid = inp["link"]
                        inp["link"] = None
                        for n in doc["nodes"]:
                            for out in n.get("outputs") or []:
                                out["links"] = [x for x in (out.get("links") or []) if x != old_lid]
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]

                    with self.assertRaises(ValueError):
                        validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_emb_unwire), self.schemas)

            # 3) Missing / shrunk LiteGraph group bounding box must fail
            with self.subTest(case="embedded_missing_group", wf=h3_wf):
                with self.assertRaisesRegex(ValueError, "groups\\[\\]"):
                    validate_workflow(
                        h3_wf,
                        self._mutate_doc(h3_wf, lambda d: d.__setitem__("groups", [])),
                        self.schemas,
                    )

            with self.subTest(case="embedded_shrunk_group", wf=h3_wf):
                def mut_shrink_grp(doc):
                    doc["groups"][0]["bounding"][2] = 200

                with self.assertRaisesRegex(ValueError, "Optional Face Refine"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_shrink_grp), self.schemas)

            # 4) Re-adding removed 'enabled' widget or fixed seed on embedded RegionRefine must fail
            with self.subTest(case="embedded_readd_enabled", wf=h3_wf):
                def mut_emb_enabled(doc):
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    rr["widgets_values"] = [False] + list(rr["widgets_values"])
                    rr["widgets_values_named"] = {"enabled": False, **rr["widgets_values_named"]}

                with self.assertRaisesRegex(ValueError, f"{REGION_REFINE_NODE_TYPE}|randomize"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_emb_enabled), self.schemas)

            with self.subTest(case="embedded_fixed_seed", wf=h3_wf):
                def mut_emb_seed(doc):
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    rr["widgets_values"][8] = "fixed"
                    rr["widgets_values_named"]["control_after_generate"] = "fixed"

                with self.assertRaisesRegex(ValueError, "randomize"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_emb_seed), self.schemas)

            # 5) Duplicate QuantFuncFastVAE inside embedded H3 workflow must fail
            with self.subTest(case="embedded_duplicate_fast_vae", wf=h3_wf):
                def mut_dup_fvae(doc):
                    fv = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    rr = next(n for n in doc["nodes"] if n["type"] == REGION_REFINE_NODE_TYPE)
                    dup = copy.deepcopy(fv)
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    dup["id"] = nid
                    dup["pos"] = [fv["pos"][0] - 1200, fv["pos"][1] + 1200]
                    dup["outputs"][0]["links"] = [lid]
                    vae_inp = next(i for i in rr["inputs"] if i["name"] == "vae")
                    old_lid = vae_inp["link"]
                    fv["outputs"][0]["links"] = [x for x in fv["outputs"][0]["links"] if x != old_lid]
                    vae_inp["link"] = lid
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]
                    doc["links"].append([lid, nid, 0, rr["id"], 3, "VAE"])
                    doc["nodes"].append(dup)
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, "QuantFuncFastVAE"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_dup_fvae), self.schemas)

            # 6) Stripping QuantFuncFaceDetect properties.models or download URL in note must fail
            with self.subTest(case="embedded_strip_fd_models", wf=h3_wf):
                def mut_strip_fd_models(doc):
                    fd = next(n for n in doc["nodes"] if n["type"] == FACE_DETECT_NODE_TYPE)
                    fd["properties"].pop("models", None)

                with self.assertRaisesRegex(ValueError, "properties\\.models"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_strip_fd_models), self.schemas)

            with self.subTest(case="embedded_strip_fd_url_note", wf=h3_wf):
                def mut_strip_fd_url(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace(FACE_DETECT_MODEL_URL, "https://example.invalid/x.onnx")
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.assertRaisesRegex(ValueError, "MarkdownNote"):
                    validate_workflow(h3_wf, self._mutate_doc(h3_wf, mut_strip_fd_url), self.schemas)

        # M-U5c: All other 28 untouched generation workflows strictly forbid QuantFuncFaceDetect injection
        for non_fr_wf in (
            "QuantFunc-MiniMaxH3-Image-t2i.json",
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-Wan22-t2v-14B.json",
            "QuantFunc-Flux3-t2i.json",
            "QuantFunc-Krea2-t2i.json",
        ):
            with self.subTest(case="unexpected_fd_rejected", wf=non_fr_wf):
                def mut_inject_fd(doc):
                    vdec = next(n for n in doc["nodes"] if n["type"] in ("VAEDecode", "VAEDecodeTiled"))
                    nid = doc["last_node_id"] + 1
                    lid = doc["last_link_id"] + 1
                    vdec["outputs"][0]["links"].append(lid)
                    doc["nodes"].append({
                        "id": nid,
                        "type": FACE_DETECT_NODE_TYPE,
                        "pos": [3000, -1000],
                        "size": [320, 260],
                        "mode": 0,
                        "inputs": [{"name": "images", "type": "IMAGE", "link": lid}],
                        "outputs": [{"name": "region_track", "type": "QF_REGION_TRACK", "links": []}],
                        "title": FACE_DETECT_TITLE,
                        "properties": {"Node name for S&R": FACE_DETECT_NODE_TYPE},
                        "widgets_values": list(FACE_DETECT_DEFAULT_WIDGETS),
                        "widgets_values_named": dict(zip(FACE_DETECT_WIDGET_KEYS, FACE_DETECT_DEFAULT_WIDGETS)),
                    })
                    doc["links"].append([lid, vdec["id"], 0, nid, 0, "IMAGE"])
                    doc["last_node_id"] = nid
                    doc["last_link_id"] = lid

                with self.assertRaisesRegex(ValueError, f"unexpected {FACE_DETECT_NODE_TYPE}"):
                    validate_workflow(non_fr_wf, self._mutate_doc(non_fr_wf, mut_inject_fd), self.schemas)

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

            vae_cls = "QuantFuncFastVAE"
            clip_cls = "CLIPLoader" if wf.startswith("QuantFunc-MOSS-Image-") else "QuantFuncFastCLIP"
            for node_type, mut_kind, pat in (
                (lcls, "drop_models", "properties.models"),
                (lcls, "bad_dir", "directory="),
                (clip_cls, "drop_models", "properties.models"),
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

        def _unwire_image_1(doc, cond_type, slot_name="images.image_1"):
            li = next(n for n in doc["nodes"] if n.get("type") == "LoadImage")
            for cond in doc["nodes"]:
                if cond.get("type") != cond_type:
                    continue
                for inp in cond.get("inputs") or []:
                    if inp.get("name") == slot_name and inp.get("link") is not None:
                        lid = inp["link"]
                        inp["link"] = None
                        doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != lid]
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

        def _set_clip_type(doc, node_type, new_type):
            cnode = next(n for n in doc["nodes"] if n["type"] == node_type)
            cnode["widgets_values"][1] = new_type
            if isinstance(cnode.get("widgets_values_named"), dict):
                cnode["widgets_values_named"]["type"] = new_type

        # H3-Image specifics: QuantFuncFastCLIP type, conditioning node, edit <Picture 1> & image_1, KSampler preset
        for h3_wf in ("QuantFunc-MiniMaxH3-Image-t2i.json", "QuantFunc-MiniMaxH3-Image-edit.json"):
            for case, fn, pat in (
                ("bad_clip_type", lambda d: _set_clip_type(d, "QuantFuncFastCLIP", "flux"), "type != 'minimax'"),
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

        # MOSS-Image specifics: CLIPLoader type, EmptyFlux2LatentImage, edit_format & image_1, KSampler 4-step CFG 1.0 preset
        for moss_wf in ("QuantFunc-MOSS-Image-t2i.json", "QuantFunc-MOSS-Image-edit.json"):
            for case, fn, pat in (
                ("bad_clip_type", lambda d: _set_clip_type(d, "CLIPLoader", "flux"), "type != 'moss_image'"),
                ("bad_latent_size", lambda d: next(n for n in d["nodes"] if n["type"] == "EmptyFlux2LatentImage")["widgets_values"].__setitem__(0, 512), "EmptyFlux2LatentImage"),
                ("bypass_empty_latent", lambda d: next(n for n in d["nodes"] if n["type"] == "EmptyFlux2LatentImage").__setitem__("mode", 4), "EmptyFlux2LatentImage"),
                ("bad_steps", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(2, 20), "KSampler"),
                ("bad_cfg", lambda d: next(n for n in d["nodes"] if n["type"] == "KSampler")["widgets_values"].__setitem__(3, 3.0), "KSampler"),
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
            ("unwire_image_0", lambda d: _unwire_image_1(d, "TextEncodeMOSSImageEdit", "images.image_0"), "images.image_0"),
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

            for bad_cls in ("VAELoader", "QuantFuncH3VAE"):
                def revert_type(doc, cls=bad_cls):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    vae["type"] = cls

                with self.subTest(wf=wf, case=f"revert_type_to_{bad_cls}"):
                    with self.assertRaisesRegex(ValueError, "QuantFuncFastVAE"):
                        validate_workflow(wf, self._mutate_doc(wf, revert_type), self.schemas)

            def bad_sr(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                vae["properties"]["Node name for S&R"] = "VAELoader"

            with self.subTest(wf=wf, case="stale_sr"):
                with self.assertRaisesRegex(ValueError, "S&R"):
                    validate_workflow(wf, self._mutate_doc(wf, bad_sr), self.schemas)

            for extra_case, extra_vals in (
                ("reinject_4slot_dropdowns", ["auto", "auto", "sparse" if is_video else "auto"]),
                ("reinject_3slot_dropdowns", ["auto", "auto"]),
            ):
                def mut_extra_widgets(doc, vals=extra_vals):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    vae["widgets_values"] = [vae["widgets_values"][0]] + list(vals)

                with self.subTest(wf=wf, case=extra_case):
                    with self.assertRaisesRegex(ValueError, "single-slot|widgets_values"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_extra_widgets), self.schemas)

            def drift_wvn(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                vae["widgets_values_named"]["attention_mode"] = "sparse"

            with self.subTest(wf=wf, case="drift_widgets_values_named"):
                with self.assertRaisesRegex(ValueError, "widgets_values_named"):
                    validate_workflow(wf, self._mutate_doc(wf, drift_wvn), self.schemas)

            def reinject_input_stub(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                vae["inputs"] = [{"name": "attention_mode", "type": "COMBO", "widget": {"name": "attention_mode"}, "link": None}]

            with self.subTest(wf=wf, case="reinject_input_stub"):
                with self.assertRaisesRegex(ValueError, "unexpected inputs"):
                    validate_workflow(wf, self._mutate_doc(wf, reinject_input_stub), self.schemas)

            for bad_h in (24, 110, 130):
                def bad_size(doc, h=bad_h):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    vae["size"] = [vae["size"][0], h]

                with self.subTest(wf=wf, case=f"wrong_height_{bad_h}"):
                    with self.assertRaisesRegex(ValueError, "58|size"):
                        validate_workflow(wf, self._mutate_doc(wf, bad_size), self.schemas)

            def drop_note_mention(doc):
                note = next(n for n in doc["nodes"] if n["id"] == 1)
                txt = note["widgets_values"][0].replace("QuantFuncFastVAE", "QuantFuncH3VAE")
                note["widgets_values"][0] = txt
                note["widgets_values_named"]["text"] = txt

            with self.subTest(wf=wf, case="stale_note_QuantFuncH3VAE"):
                with self.assertRaisesRegex(ValueError, "QuantFuncFastVAE|QuantFuncH3VAE"):
                    validate_workflow(wf, self._mutate_doc(wf, drop_note_mention), self.schemas)

            if is_video:
                def stale_note_attn_mode(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0] + "\n`attention_mode = sparse`"
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_note_attention_mode_sparse"):
                    with self.assertRaisesRegex(ValueError, "attention_mode = sparse"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_note_attn_mode), self.schemas)
                def upgrade_audio_vae(doc):
                    aud = next(n for n in doc["nodes"] if n["id"] == 5 and n["type"] == "VAELoader")
                    aud["type"] = "QuantFuncFastVAE"
                    aud["properties"]["Node name for S&R"] = "QuantFuncFastVAE"
                    aud["inputs"] = []
                    aud["size"] = [315, 58]
                    aud["widgets_values_named"] = {"vae_name": aud["widgets_values"][0]}

                with self.subTest(wf=wf, case="audio_vae_must_stay_stock"):
                    with self.assertRaisesRegex(ValueError, "expected 1 active.*QuantFuncFastVAE"):
                        validate_workflow(wf, self._mutate_doc(wf, upgrade_audio_vae), self.schemas)

                def stale_video_vae_title(doc):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    vae["title"] = "Load VAE (video)"

                with self.subTest(wf=wf, case="stale_video_vae_title"):
                    with self.assertRaisesRegex(ValueError, "QuantFunc Universal Fast VAE \\(video\\)"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_video_vae_title), self.schemas)

                def stale_the_vaes_note(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace("the audio VAE", "the VAEs")
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_the_vaes_note"):
                    with self.assertRaisesRegex(ValueError, "stale stock-VAE phrasing"):
                        validate_workflow(wf, self._mutate_doc(wf, stale_the_vaes_note), self.schemas)

                def revert_clip_to_stale_te(doc):
                    clip = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
                    clip["widgets_values"][0] = H3_STALE_TEXT_ENCODER_FILE
                    if isinstance(clip.get("widgets_values_named"), dict):
                        clip["widgets_values_named"]["clip_name"] = H3_STALE_TEXT_ENCODER_FILE

                with self.subTest(wf=wf, case="revert_clip_to_stale_te"):
                    with self.assertRaisesRegex(ValueError, H3_TEXT_ENCODER_FILE):
                        validate_workflow(wf, self._mutate_doc(wf, revert_clip_to_stale_te), self.schemas)

                def stale_note_nvfp4(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace(H3_TEXT_ENCODER_FILE, H3_STALE_TEXT_ENCODER_FILE)
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_note_nvfp4"):
                    with self.assertRaisesRegex(ValueError, H3_TEXT_ENCODER_FILE):
                        validate_workflow(wf, self._mutate_doc(wf, stale_note_nvfp4), self.schemas)
            else:
                def stale_image_vae_display_name(doc):
                    note = next(n for n in doc["nodes"] if n["id"] == 1)
                    txt = note["widgets_values"][0].replace("QuantFunc Universal Fast VAE", "QuantFunc MiniMax-H3 VAE")
                    note["widgets_values"][0] = txt
                    note["widgets_values_named"]["text"] = txt

                with self.subTest(wf=wf, case="stale_image_vae_display_name"):
                    with self.assertRaisesRegex(ValueError, "QuantFunc Universal Fast VAE"):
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
                        "QuantFunc Universal Fast VAE", "QuantFunc MiniMax-H3 VAE"
                    )

                with self.subTest(wf=wf, case="drift_image_note_named"):
                    with self.assertRaisesRegex(ValueError, "out of sync"):
                        validate_workflow(wf, self._mutate_doc(wf, drift_image_note_named), self.schemas)

        # MOSS-Image, Krea-2, Qwen-Image-2.1, v0.0.27 & standalone workflows must also enforce single-slot QuantFuncFastVAE
        other_fast_vae_wfs = (
            "QuantFunc-MOSS-Image-t2i.json",
            "QuantFunc-MOSS-Image-edit.json",
            "QuantFunc-Krea2-t2i.json",
            "QuantFunc-Krea2-t2i-double-sampling.json",
            "QuantFunc-QwenImage21-t2i.json",
            "QuantFunc-QwenImage21-t2i-transparent.json",
            "QuantFunc-QwenImage21-edit.json",
            "QuantFunc-QwenImage21-edit-multi-reference.json",
            "QuantFunc-QwenImage21-edit-remove-background.json",
            "QuantFunc-Flux2-Klein-t2i.json",
            "QuantFunc-Wan22-t2v-14B.json",
            "QuantFunc-FaceRefine-Video.json",
        )
        for wf in other_fast_vae_wfs:
            if wf not in ("QuantFunc-Flux2-Klein-t2i.json", "QuantFunc-Wan22-t2v-14B.json"):
                def revert_other_vae(doc):
                    vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                    vae["type"] = "VAELoader"

                with self.subTest(wf=wf, case="revert_other_to_VAELoader"):
                    with self.assertRaisesRegex(ValueError, "QuantFuncFastVAE"):
                        validate_workflow(wf, self._mutate_doc(wf, revert_other_vae), self.schemas)

            def reinject_other_dropdowns(doc):
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
                vae["widgets_values"] = [vae["widgets_values"][0], "auto", "auto", "sparse"]
                vae["widgets_values_named"] = {
                    "vae_name": vae["widgets_values"][0],
                    "backend": "auto",
                    "precision": "auto",
                    "attention_mode": "sparse",
                }

            with self.subTest(wf=wf, case="reinject_other_4slot_dropdowns"):
                with self.assertRaisesRegex(ValueError, "single-slot|widgets_values"):
                    validate_workflow(wf, self._mutate_doc(wf, reinject_other_dropdowns), self.schemas)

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
                vae = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastVAE")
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
        exp_up_mode = spec.get("upstream_mode", 0)
        up = next(n for n in doc["nodes"] if n.get("type") == spec["upstream_type"] and n.get("mode", 0) == exp_up_mode)
        cond_type, cond_slots = spec["cond_slots"][0]
        links_by_id = {lnk[0]: lnk for lnk in doc["links"]}
        if spec.get("aggregate_nodes"):
            cnodes = sorted(
                (n for n in doc["nodes"] if n.get("type") == cond_type and n.get("mode", 0) == 0),
                key=lambda n: n["id"],
            )
            px_srcs = []
            for cnode in cnodes:
                cin_by_name = {i["name"]: i for i in cnode["inputs"]}
                px_srcs.extend(links_by_id[cin_by_name[s]["link"]][1] for s in cond_slots)
        else:
            cnode = next(n for n in doc["nodes"] if n.get("type") == cond_type and n.get("mode", 0) == 0)
            cin_by_name = {i["name"]: i for i in cnode["inputs"]}
            px_srcs = [links_by_id[cin_by_name[s]["link"]][1] for s in cond_slots]

        nid = doc["last_node_id"] + 1
        in_lid = doc["last_link_id"] + 1
        next_lid = in_lid
        out_lids = list(up["outputs"][0]["links"])
        up["outputs"][0]["links"] = [in_lid]
        for lnk in doc["links"]:
            if lnk[0] in out_lids:
                lnk[1] = nid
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
        # 1) M08: ALL 40 shipped main workflows MUST forbid standalone QuantFuncConditionSelect
        self.assertEqual(len(REFS_SPEEDUP_NOTE_WORKFLOWS), 21)
        self.assertEqual(len(REFS_SPEEDUP_TRUE_WORKFLOWS), 33)
        self.assertEqual(len(EXPECTED_WORKFLOWS - REFS_SPEEDUP_TRUE_WORKFLOWS), 7)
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

        # 2) M08: All 33 shipped workflows exposing refs_speedup must enable Loader refs_speedup=True and fail on False / non-bool;
        #    all 21 reference/edit/H3/FaceRefine-Video workflows must also carry note tokens.
        for wf in sorted(REFS_SPEEDUP_TRUE_WORKFLOWS):
            doc0 = json.loads(self.raw_workflows[wf])
            loaders0 = [
                n for n in doc0["nodes"]
                if (n.get("type") or "").startswith("QuantFunc") and (n.get("type") or "").endswith("Loader")
            ]
            for l0 in loaders0:
                lid0 = l0["id"]
                rs_idx = self._widget_index(l0["type"], "refs_speedup")
                with self.subTest(case="refs_speedup_disabled", wf=wf, node_id=lid0):
                    def mut_rs_false(doc, nid=lid0, idx=rs_idx):
                        ln = next(n for n in doc["nodes"] if n["id"] == nid)
                        ln["widgets_values"][idx] = False

                    with self.assertRaisesRegex(ValueError, "refs_speedup"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_rs_false), self.schemas)

                with self.subTest(case="refs_speedup_non_bool", wf=wf, node_id=lid0):
                    def mut_rs_int(doc, nid=lid0, idx=rs_idx):
                        ln = next(n for n in doc["nodes"] if n["id"] == nid)
                        ln["widgets_values"][idx] = 1

                    with self.assertRaisesRegex(ValueError, "strict bool"):
                        validate_workflow(wf, self._mutate_doc(wf, mut_rs_int), self.schemas)

            if wf in REFS_SPEEDUP_NOTE_WORKFLOWS:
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

        # 3) Double-sampling Stage 2 visual conditioning mismatch & Stage 1/2 order swap caught immediately
        for ds_wf, s2_type, s2_drop_slot, s2_swap_slot in (
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3ImageToVideoStage2", "last_frame", "first_frame"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "QuantFuncH3ImageToVideoStage2", "last_frame", "first_frame"),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "QuantFuncH3ReferenceToVideoStage2", "ref_images.ref_image_1", "ref_images.ref_image_0"),
        ):
            with self.subTest(case="stage2_ref_mismatch", wf=ds_wf):
                def mut_s2_drop(doc, stype=s2_type, sslot=s2_drop_slot):
                    s2 = next(n for n in doc["nodes"] if n["type"] == stype)
                    inp = next(i for i in s2["inputs"] if i["name"] == sslot)
                    old_lid = inp["link"]
                    inp["link"] = None
                    doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]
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
                    for lnk in doc["links"]:
                        if lnk[0] == la:
                            lnk[4] = ib
                        elif lnk[0] == lb:
                            lnk[4] = ia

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
                        for lnk in doc["links"]:
                            if lnk[0] == l1:
                                lnk[4] = i2
                            elif lnk[0] == l2:
                                lnk[4] = i1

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

        with self.subTest(case="extended_12_widgets_and_audio_slots_accepted", wf=compact_wf):
            def mut_audio_ext(doc):
                cs = next(n for n in doc["nodes"] if n["type"] == COND_SELECT_NODE_TYPE)
                cs["inputs"].append({"name": "reference_audio", "type": "AUDIO", "shape": 7, "link": None})
                cs["inputs"].append({"name": "custom_audio_keep_mask", "type": "MASK", "shape": 7, "link": None})
                cs["widgets_values"] = list(cs["widgets_values"]) + list(COND_SELECT_AUDIO_WIDGET_DEFAULTS)
                cs["widgets_values_named"] = dict(zip(COND_SELECT_ALL_WIDGET_KEYS, cs["widgets_values"]))

            _validate_standalone_cond_select(compact_wf, _syn_compact(mut_audio_ext), compact_spec)

        for bad_slot in (
            "reference_pixels_17",
            "reference_pixels_0",
            "custom_keep_mask_17",
            "reference_audio_17",
            "reference_audio_0",
            "custom_audio_keep_mask_17",
        ):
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
                doc["links"] = [lnk for lnk in doc["links"] if lnk[0] != old_lid]
                for lnk in doc["links"]:
                    if lnk[3] == cs["id"] and lnk[4] > idx:
                        lnk[4] -= 1
                for n in doc["nodes"]:
                    for out in n.get("outputs") or []:
                        out["links"] = [x for x in (out.get("links") or []) if x != old_lid]

            with self.assertRaisesRegex(ValueError, "missing input slot 'reference_pixels'"):
                _validate_standalone_cond_select(compact_wf, _syn_compact(mut_drop_base_px), compact_spec)

    def test_mc6_dual_loader_and_moss_refine_mutations_rejected(self):
        # 1) Dropping muted SM120 NVFP4 loader or VAE sibling fails closed across H3 video, FaceRefine-Video & MOSS
        for wf, ntype in (
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFuncFastVAE"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncFastVAE"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-ref2va-4step.json", "QuantFuncFastVAE"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFuncH3Loader"),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step.json", "QuantFuncFastVAE"),
            ("QuantFunc-FaceRefine-Video.json", "QuantFuncH3Loader"),
            ("QuantFunc-FaceRefine-Video.json", "QuantFuncFastVAE"),
            ("QuantFunc-MOSS-Image-t2i.json", "QuantFuncMOSSImageLoader"),
            ("QuantFunc-MOSS-Image-edit.json", "QuantFuncMOSSImageLoader"),
        ):
            with self.subTest(case="drop_muted_nvfp4", wf=wf, ntype=ntype):
                def mut_drop_muted(doc, nt=ntype):
                    doc["nodes"] = [n for n in doc["nodes"] if not (n.get("type") == nt and n.get("mode", 0) == 2)]

                with self.assertRaisesRegex(ValueError, "muted SM120 NVFP4"):
                    validate_workflow(wf, self._mutate_doc(wf, mut_drop_muted), self.schemas)

        # 2) Injecting delisted/hybrid filename on muted NVFP4 sibling fails closed
        for bad_name in (
            "minimax_h3_fl2va_4step_quantfunc_nvfp4.safetensors",
            "minimax_h3_ref2va_4step_hybrid_nvfp4.safetensors",
        ):
            with self.subTest(case="bad_muted_nvfp4_name", bad_name=bad_name):
                def mut_bad_muted(doc, bn=bad_name):
                    m = next(n for n in doc["nodes"] if n["type"] == "QuantFuncH3Loader" and n.get("mode", 0) == 2)
                    m["widgets_values"][0] = bn

                with self.assertRaisesRegex(ValueError, "muted NVFP4|file_hints"):
                    validate_workflow(
                        "QuantFunc-MiniMaxH3-ref2va-4step.json",
                        self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", mut_bad_muted),
                        self.schemas,
                    )

        # 3) MOSS refine_steps != 0 or refine_step_anchor != 'first' fails closed
        steps_idx = self._widget_index("QuantFuncMOSSImageLoader", "refine_steps")
        anc_idx = self._widget_index("QuantFuncMOSSImageLoader", "refine_step_anchor")
        for moss_wf in ("QuantFunc-MOSS-Image-t2i.json", "QuantFunc-MOSS-Image-edit.json"):
            with self.subTest(case="moss_bad_refine_steps", wf=moss_wf):
                def mut_steps(doc):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncMOSSImageLoader" and x.get("mode", 0) == 0)
                    n["widgets_values"][steps_idx] = 1
                    if isinstance(n.get("widgets_values_named"), dict):
                        n["widgets_values_named"]["refine_steps"] = 1

                with self.assertRaisesRegex(ValueError, "refine_step_\\*"):
                    validate_workflow(moss_wf, self._mutate_doc(moss_wf, mut_steps), self.schemas)

            with self.subTest(case="moss_bad_refine_anchor", wf=moss_wf):
                def mut_anc(doc):
                    n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncMOSSImageLoader" and x.get("mode", 0) == 0)
                    n["widgets_values"][anc_idx] = "auto"
                    if isinstance(n.get("widgets_values_named"), dict):
                        n["widgets_values_named"]["refine_step_anchor"] = "auto"

                with self.assertRaisesRegex(ValueError, "refine_step_\\*"):
                    validate_workflow(moss_wf, self._mutate_doc(moss_wf, mut_anc), self.schemas)

        # 3b) All non-MOSS workflows enforce refine_steps=(2 for H3 double-sampling, 0 otherwise) and anchor='auto'
        for non_moss_wf, cls_name, nid, bad_steps in (
            ("QuantFunc-MiniMaxH3-fl2va-4step.json", "QuantFuncH3Loader", 2, 2),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3Loader", 2, 0),
            ("QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json", "QuantFuncH3Loader", 44, 0),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "QuantFuncH3Loader", 2, 0),
            ("QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json", "QuantFuncH3Loader", 44, 0),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "QuantFuncH3Loader", 2, 0),
            ("QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json", "QuantFuncH3Loader", 42, 0),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "QuantFuncH3Loader", 2, 0),
            ("QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json", "QuantFuncH3Loader", 43, 0),
            ("QuantFunc-Krea2-t2i-double-sampling.json", "QuantFuncKrea2Loader", 2, 2),
            ("QuantFunc-LTX25-t2v.json", "QuantFuncLTXLoader", 2, 2),
        ):
            s_idx = self._widget_index(cls_name, "refine_steps")
            a_idx = self._widget_index(cls_name, "refine_step_anchor")
            with self.subTest(case="non_moss_bad_steps", wf=non_moss_wf, nid=nid):
                def mut_nm_steps(doc, tid=nid, si=s_idx, bs=bad_steps):
                    n = next(x for x in doc["nodes"] if x["id"] == tid)
                    n["widgets_values"][si] = bs
                    if isinstance(n.get("widgets_values_named"), dict):
                        n["widgets_values_named"]["refine_steps"] = bs

                with self.assertRaisesRegex(ValueError, "refine_step_\\*"):
                    validate_workflow(non_moss_wf, self._mutate_doc(non_moss_wf, mut_nm_steps), self.schemas)
            with self.subTest(case="non_moss_bad_anchor", wf=non_moss_wf, nid=nid):
                def mut_nm_anc(doc, tid=nid, ai=a_idx):
                    n = next(x for x in doc["nodes"] if x["id"] == tid)
                    n["widgets_values"][ai] = "first"
                    if isinstance(n.get("widgets_values_named"), dict):
                        n["widgets_values_named"]["refine_step_anchor"] = "first"

                with self.assertRaisesRegex(ValueError, "refine_step_\\*"):
                    validate_workflow(non_moss_wf, self._mutate_doc(non_moss_wf, mut_nm_anc), self.schemas)

        # 4) Unpaired muted orphan (non-NVFP4 or duplicate muted loader) still fails _check_topology
        with self.subTest(case="unpaired_muted_orphan_rejected"):
            def mut_orphan(doc):
                nid = doc["last_node_id"] + 1
                doc["nodes"].append({
                    "id": nid,
                    "type": "QuantFuncH3Loader",
                    "pos": [3000, 3000],
                    "size": [330, 310],
                    "mode": 2,
                    "inputs": [],
                    "outputs": [{"name": "MODEL", "type": "MODEL", "links": []}],
                    "properties": {"Node name for S&R": "QuantFuncH3Loader", "qf_layout": 12, "qf_sol_version": 3},
                    "widgets_values": ["orphan_int4.safetensors"],
                })
                doc["last_node_id"] = nid

            with self.assertRaisesRegex(ValueError, "orphan node"):
                validate_workflow(
                    "QuantFunc-Krea2-t2i.json",
                    self._mutate_doc("QuantFunc-Krea2-t2i.json", mut_orphan),
                    self.schemas,
                )

    def test_v022_hotfix_all_42_workflow_invariants(self):
        """Permanent contract across all 49 shipped workflows: OpenH3Regenerate 21 slots, LoadVideo 1 slot, zero ComfyUI_temp_, CreateVideo 5 slots."""
        self.assertEqual(len(self.all_raw_workflows), 49)
        valid_ctrl = ("fixed", "increment", "decrement", "randomize")
        seen_openh3 = 0
        seen_load_video = 0
        seen_create_video = 0
        for wf_name, raw_text in sorted(self.all_raw_workflows.items()):
            with self.subTest(workflow=wf_name):
                self.assertNotIn("ComfyUI_temp_", raw_text, f"{wf_name}: forbidden ComfyUI_temp_ filename")
                doc = json.loads(raw_text)
                for node in doc["nodes"]:
                    ntype = node.get("type")
                    wv = node.get("widgets_values")
                    wvn = node.get("widgets_values_named")
                    if ntype == "QuantFuncOpenH3Regenerate":
                        seen_openh3 += 1
                        self.assertIsInstance(wv, list)
                        self.assertEqual(len(wv), 21, f"{wf_name}: QuantFuncOpenH3Regenerate must have 21 widgets")
                        self.assertIn(wv[5], valid_ctrl, f"{wf_name}: missing control_after_generate after seed")
                        self.assertIsInstance(wvn, dict)
                        self.assertEqual(len(wvn), 21)
                        self.assertEqual(wvn.get("control_after_generate"), wv[5])
                        self.assertEqual(list(wvn.values()), wv)
                    elif ntype == "LoadVideo":
                        seen_load_video += 1
                        self.assertIsInstance(wv, list)
                        self.assertEqual(len(wv), 1, f"{wf_name}: LoadVideo widgets_values must have 1 slot, got {wv!r}")
                        self.assertNotIn("image", wv)
                    elif ntype == "CreateVideo":
                        seen_create_video += 1
                        self.assertIsInstance(wv, list)
                        self.assertEqual(len(wv), 5, f"{wf_name}: CreateVideo must have 5 slots, got {wv!r}")
                        self.assertEqual(
                            wv[1:],
                            ["auto", "sRGB", "auto", "none"],
                            f"{wf_name}: CreateVideo slots[1:] mismatch: {wv!r}",
                        )
                        if isinstance(wvn, dict):
                            self.assertEqual(
                                wvn,
                                {
                                    "fps": wv[0],
                                    "bit_depth": "auto",
                                    "color_space": "sRGB",
                                    "chroma_subsampling": "auto",
                                    "codec": "none",
                                },
                            )
                    elif ntype == H3_FLEX_SCHEDULER_TYPE:
                        self.assertIsInstance(wv, list)
                        self.assertEqual(len(wv), 2, f"{wf_name}: QuantFuncH3FlexScheduler must have 2 slots, got {wv!r}")
                    elif ntype == "QuantFuncNativeLoRA":
                        self.assertIsInstance(wv, list)
                        self.assertEqual(len(wv), 3, f"{wf_name}: QuantFuncNativeLoRA must have 3 slots, got {wv!r}")
                        self.assertEqual(wv[2], "auto")
        self.assertEqual(seen_openh3, 2)
        self.assertGreaterEqual(seen_load_video, 5)
        self.assertGreaterEqual(seen_create_video, 17)

        # Packaged reference assets and docs MUST stay aligned with workflow LoadImage filenames
        assets_dir = WORKFLOW_DIR / "assets"
        self.assertTrue((assets_dir / "reference_subject.png").is_file())
        self.assertTrue((assets_dir / "minimax_h3_fl2va_beach_reference.png").is_file())
        self.assertFalse((assets_dir / "ComfyUI_temp_tupev_00031_.png").exists())
        for doc_path in (PLUGIN / "README.md", PLUGIN / "README_zh.md", assets_dir / "README.md"):
            doc_txt = doc_path.read_text(encoding="utf-8")
            self.assertNotIn("ComfyUI_temp_tupev_00031_.png", doc_txt, f"stale temp image ref in {doc_path}")
            self.assertIn("reference_subject.png", doc_txt, f"missing reference_subject.png in {doc_path}")

        # Negative mutation arm: removing control_after_generate from OpenH3Regenerate fails closed
        with self.assertRaisesRegex(ValueError, "malformed widgets"):
            def mut_openh3_20(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "QuantFuncOpenH3Regenerate")
                del n["widgets_values"][5]
                n["widgets_values_named"].pop("control_after_generate", None)

            validate_vsr_workflow(
                "QuantFunc-OpenH3-Regenerate-2K-IC.json",
                self._mutate_doc("QuantFunc-OpenH3-Regenerate-2K-IC.json", mut_openh3_20),
                self.schemas,
            )

        # Negative mutation arm: bogus enum widget value on QuantFunc-Kandinsky-6.0-VSR-2.0.json fails closed
        for bad_node_type, bad_key in (
            ("QuantFuncKandinskyVideoSRLoader", "attention_backend"),
            ("QuantFuncKandinskyVideoSRLoader", "offload_mode"),
            ("QuantFuncKandinskyVideoSRUpscale", "stitch_mode"),
        ):
            with self.subTest(node=bad_node_type, key=bad_key):
                with self.assertRaisesRegex(ValueError, "not in allowed choices"):
                    def _mut_bogus(doc, nt=bad_node_type, k=bad_key):
                        n = next(x for x in doc["nodes"] if x["type"] == nt)
                        idx = list(n["widgets_values_named"].keys()).index(k)
                        n["widgets_values"][idx] = "bogus"
                        n["widgets_values_named"][k] = "bogus"

                    validate_vsr_workflow(
                        "QuantFunc-Kandinsky-6.0-VSR-2.0.json",
                        self._mutate_doc("QuantFunc-Kandinsky-6.0-VSR-2.0.json", _mut_bogus),
                        self.schemas,
                    )

        # Negative mutation arm: injecting ComfyUI_temp_ filename fails hygiene closed
        with self.assertRaisesRegex(ValueError, "ComfyUI_temp_"):
            def mut_temp_img(doc):
                n = next(x for x in doc["nodes"] if x["type"] == "LoadImage")
                n["widgets_values"][0] = "ComfyUI_temp_abc_00001_.png"

            validate_workflow(
                "QuantFunc-MiniMaxH3-ref2va-4step.json",
                self._mutate_doc("QuantFunc-MiniMaxH3-ref2va-4step.json", mut_temp_img),
                self.schemas,
            )

    def test_mutation_v031_workflow_defaults_and_prompts(self):
        # UT-18 / M7: SCAIL-2 sparse_attn='balanced' and bilingual MarkdownNote parity
        for scail_wf in ("QuantFunc-SCAIL2-Animation.json", "QuantFunc-SCAIL2-CharacterReplacement.json"):
            orig = self.raw_workflows[scail_wf]
            for label, mut_fn, pat in (
                ("sparse_fast", lambda d: (next(x for x in d["nodes"] if x["id"] == 2)["widgets_values"].__setitem__(3, "fast"), next(x for x in d["nodes"] if x["id"] == 2)["widgets_values_named"].__setitem__("sparse_attn", "fast")), "sparse_attn"),
                ("note_en_fast", lambda d: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace("saved as `balanced`", "saved as `fast`")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 1)), "missing preset token"),
                ("note_zh_fast", lambda d: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace("本工作流预置 **`balanced`**", "本工作流预置 **`fast`**")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 1)), "missing preset token"),
            ):
                with self.subTest(wf=scail_wf, case=label):
                    mut = self._mutate_doc(scail_wf, mut_fn)
                    self.assertNotEqual(mut, orig)
                    with self.assertRaisesRegex(ValueError, pat):
                        validate_workflow(scail_wf, mut, self.schemas)

        # UT-26 / M10: QwenImage21-t2i-transparent full prompt lock
        qi_wf = "QuantFunc-QwenImage21-t2i-transparent.json"
        qi_orig = self.raw_workflows[qi_wf]
        for drop in (
            "This is an RGBA image with transparency. ",
            "A cute cartoon fox mascot sticker",
            " The image has an alpha channel and the background is transparent.",
        ):
            with self.subTest(wf=qi_wf, drop=drop):
                mut = self._mutate_doc(qi_wf, lambda d, s=drop: next(x for x in d["nodes"] if x["id"] == 5)["widgets_values"].__setitem__(0, next(x for x in d["nodes"] if x["id"] == 5)["widgets_values"][0].replace(s, "")))
                self.assertNotEqual(mut, qi_orig)
                with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                    validate_workflow(qi_wf, mut, self.schemas)

        # UT-30 / M14: Ideogram46-t2i full prompt lock
        id_wf = "QuantFunc-Ideogram46-t2i.json"
        id_orig = self.raw_workflows[id_wf]
        for label, mut_fn in (
            ("drop_subject", lambda d: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace("AUTUMN JAZZ 2026", "")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 5))),
            ("drop_suffix", lambda d: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace(", full-bleed edge-to-edge poster filling the entire frame, no border, no checkerboard background", "")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 5))),
            ("wvn_drift", lambda d: next(x for x in d["nodes"] if x["id"] == 5)["widgets_values_named"].__setitem__("text", "drift")),
        ):
            with self.subTest(wf=id_wf, case=label):
                mut = self._mutate_doc(id_wf, mut_fn)
                self.assertNotEqual(mut, id_orig)
                with self.assertRaisesRegex(ValueError, "prompt mismatch"):
                    validate_workflow(id_wf, mut, self.schemas)

        # UT-28 / M12: Kandinsky ImageSR 2.0 & Flash via validate_vsr_workflow
        for sr_wf, note_old in (
            ("QuantFunc-Kandinsky-ImageSR-2.0.json", "`2` = natural default"),
            ("QuantFunc-Kandinsky-ImageSR-2.0-Flash.json", "default `2`"),
        ):
            orig = self.vsr_raw_workflows[sr_wf]
            for label, mut_fn, pat in (
                ("bad_scale", lambda d: (next(x for x in d["nodes"] if x["id"] == 4)["widgets_values"].__setitem__(0, "x4"), next(x for x in d["nodes"] if x["id"] == 4)["widgets_values_named"].__setitem__("scale", "x4")), "scale"),
                ("bad_creativity", lambda d: (next(x for x in d["nodes"] if x["id"] == 4)["widgets_values"].__setitem__(1, 4), next(x for x in d["nodes"] if x["id"] == 4)["widgets_values_named"].__setitem__("creativity", 4)), "creativity"),
                ("wvn_drift", lambda d: next(x for x in d["nodes"] if x["id"] == 4)["widgets_values_named"].__setitem__("creativity", 4), "mismatch"),
                ("note_revert", lambda d, o=note_old: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace(o, "default `4`")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 1)), "missing"),
            ):
                with self.subTest(wf=sr_wf, case=label):
                    mut = self._mutate_doc(sr_wf, mut_fn)
                    self.assertNotEqual(mut, orig)
                    with self.assertRaisesRegex(ValueError, pat):
                        validate_vsr_workflow(sr_wf, mut, self.schemas)

        # UT-29 / M13: RelayVSR-4K via validate_vsr_workflow
        rv_wf = "QuantFunc-Upscale-RelayVSR-4K.json"
        rv_orig = self.vsr_raw_workflows[rv_wf]
        for label, mut_fn, pat in (
            ("bad_detail", lambda d: (next(x for x in d["nodes"] if x["id"] == 5)["widgets_values"].__setitem__(0, 1.0), next(x for x in d["nodes"] if x["id"] == 5)["widgets_values_named"].__setitem__("detail", 1.0)), "detail"),
            ("bad_cc", lambda d: (next(x for x in d["nodes"] if x["id"] == 5)["widgets_values"].__setitem__(4, "none"), next(x for x in d["nodes"] if x["id"] == 5)["widgets_values_named"].__setitem__("color_correction", "none")), "color_correction"),
            ("wvn_drift", lambda d: next(x for x in d["nodes"] if x["id"] == 5)["widgets_values_named"].__setitem__("color_correction", "none"), "mismatch"),
            ("note_revert", lambda d: (lambda n: (n["widgets_values"].__setitem__(0, n["widgets_values"][0].replace("Saved with `detail = 1.4`", "default `1.0`")), n["widgets_values_named"].__setitem__("text", n["widgets_values"][0])))(next(x for x in d["nodes"] if x["id"] == 1)), "missing"),
        ):
            with self.subTest(wf=rv_wf, case=label):
                mut = self._mutate_doc(rv_wf, mut_fn)
                self.assertNotEqual(mut, rv_orig)
                with self.assertRaisesRegex(ValueError, pat):
                    validate_vsr_workflow(rv_wf, mut, self.schemas)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"EXAMPLE_WORKFLOWS_CONTRACT: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
