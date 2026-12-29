#!/usr/bin/env python3
"""No written-down model or graph facts in the plugin.

A value that describes the model (a latent scale, a channel count, a frame grid, a frame rate, a sampling shift) comes
from where ComfyUI keeps it: the graph's tensors, the model's comfy config (latent_format, model_sampling), ComfyUI's own
stock nodes, or the checkpoint. It is never restated in the plugin.

  R1 every module- or class-level NAMED numeric constant in the plugin's production .py files is listed in ALLOWED
     with the reason it is not a model or graph fact. "Numeric" includes a number wrapped in int()/float(), a
     tuple/list/set of numbers, arithmetic on numbers, and a dict with a numeric key or value. A new one fails:
     derive it, or add it with its reason. An ALLOWED entry that no longer exists fails too, so the list stays true.
  R2 in the family modules (qf_*_modelpatcher.py, the shared base included), inside functions: no arithmetic by a
     written-down number >= 3 (a scale factor, a channel count, a grid step), no local variable or attribute
     assigned such a number (naming it does not make it a model value), no default argument holding one, and no
     comparison against one. Exempt: the C API's fixed array lengths, (ctypes.c_int * N), and tensor-RANK checks
     (x.ndim, x.dim(), getattr(x, "ndim", ...), len(x.shape), len(<...dims/shape name>)), which are the ABI's and
     the latent's structure, not model values.

WHAT IT CANNOT SEE (by design; the value-level tests are the guard there): a number produced by any other call, parsed
from a string, read through getattr defaults, imported from another module, or computed in a helper outside the family
modules; and the function bodies of __init__.py (loader widget ranges are UI policy) and qf_engine.py (binary-format
offsets). The value-level arms that no written-down form can pass: qfltx_safety_layer_test _derive_geometry arm 1b and
h3_partial_denoise_contract_test P10 (a latent_format ComfyUI never uses; the output must follow it).

MUTATION (each goes RED): add `_X_SCALE = 16`, `_X = int(16)` or `_X = {"s": 16}` at module level -> R1; write
`w = x.shape[-1] * 16`, `s = 16` then `w * s`, `def f(x, s=16)` or `if x.shape[-1] == 16:` in a family module -> R2;
delete an ALLOWED constant from the code but not from the list -> R1 (stale).

Run:  python tests/no_hardcoded_values_test.py
"""
import ast
import glob
import os
import sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ABI = "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)"
ALLOWED = {
    ('qf_api_key.py', '_GUIDANCE_CODE_DEFAULTS'): 'HTTP status and UI guidance defaults for standard auth error codes (not a model fact)',
    ('qf_api_key.py', '_SESSION_KEY_EPOCH'): 'monotonic process API key generation counter incremented on save/clear (not a model fact)',
    ('qf_api_key.py', '_GUIDANCE_URL_MAX_LEN'): 'upper bound on official guidance URL length (input validation at a trust boundary)',
    ('qf_api_key.py', '_MAX_FIELD'): 'upper bound on the POSTed field (input validation at a trust boundary)',
    ('qf_api_key.py', '_REF_HEX'): 'length of the reference token this process issues (its own format)',
    ('qf_capi.py', 'QF_ATTN_CAP_FP16'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ATTN_CAP_INT4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ATTN_CAP_INT8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_EX_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_FLAG_INPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_AUDIO_VAE_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_GEMMA3'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_GEMMA4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_LLAMA'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_MISTRAL'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_QWEN25_VL'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_QWEN3'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_UMT5'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ARCH_UNKNOWN'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ATTN_AUTO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ATTN_FP16'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ATTN_INT4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_ATTN_INT8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_CFG_FLAG_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_FINAL_NORM_TAPS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_FORCE_DENSE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_HAS_MROPE_3D'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_OUTPUT_ALL_STACK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_OUTPUT_FP32'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_RETURN_POOLED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FLAG_VISION_ENCODE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_A8W4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_CONVROT_W4A8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_DENSE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_FP8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_INT8_CONVROT'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_MIXED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_NVFP4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_SYM_INT4'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_FMT_UNKNOWN'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_SPARSE_BALANCED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_SPARSE_FAST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_CLIP_SPARSE_OFF'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_BF16'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_E2M1_PACKED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_FP16'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_FP32'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_FP4_E2M1_PACKED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_FP8_E4M3'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_INT32'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_INT4_PACKED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_INT8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_DTYPE_UINT8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CROP_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CROP_FLAG_FORCE_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CROP_FLAG_OUT_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CROP_FLAG_SRC_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_CURVED_4STEP'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_FLEX_SHARP'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_FLEX_STD'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_OPENH3_REGEN'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_OPENH3_REGEN_IC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_PSSR_FLOW'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_CURVE_SIMPLE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PLAN_FLAG_V2_TRACKER'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_BASE_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_CROPS_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_FORCE_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_OUT_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ENHANCE_STITCH_FLAG_REFINED_IS_DEV'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_AUTH'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_BACKEND'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_BUSY'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_INTERNAL'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_INVALID_ARG'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_IO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_OOM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_ERR_UNSUPPORTED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_MAX_REPORTED_GPUS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_MAX_STEP_REFS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_OK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UINT64_MAX'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALER_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALER_FLAG_INPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALER_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALE_MAX_PLANNED_TILES'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALE_TILE_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COLOR_RAW'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COLOR_RGB_01'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COLOR_RGB_NEG1_1'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COLOR_RGB_U8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_TEMPORAL_AUTO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_TEMPORAL_SOL_ALIGNED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COND_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COND_FLAG_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COND_FLAG_RESET_STREAM_MEM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_COND_FLAG_STREAM_CONTINUE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_FLAG_APPLY_LATENT_DENORM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_FLAG_LATENT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_LAYOUT_BCTHW'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VAE_LAYOUT_BTHWC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_ADAIN'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_FLAG_DST_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_FLAG_LAYOUT_BTHWC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_FLAG_REF_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_FLAG_SRC_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_LAB'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_NONE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_OKLAB'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_COLOR_WAVELET'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_FLAG_INPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_MAX_ELEMENTS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_OP_LANCZOS4_RESIZE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_OP_STATIC_LATENT_STABILIZE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_STEP_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_STEP_FLAG_COND_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_STEP_FLAG_RESET_CACHE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_capi.py', 'QF_VSR_STEP_FLAG_USE_NEG_COND'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_image_cas.py', 'CAS_CHUNK_FRAMES'): 'frame chunk size for bounded-memory CAS post-processing (host/VRAM policy)',
    ('qf_image_cas.py', 'CAS_STRENGTH_DEFAULT'): 'default post-decode CAS blend strength for MiniMax-H3 video outputs',
    ('qf_image_cas.py', 'CAS_STRENGTH_MAX'): 'maximum bound for transparent post-decode CAS blend strength',
    ('qf_image_cas.py', 'CAS_STRENGTH_MIN'): 'minimum bound for transparent post-decode CAS blend strength',
    ('qf_image_cas.py', '_CAS_CORING_HI'): 'upper local-contrast threshold for full-edge sharpening in post-decode sharpening',
    ('qf_image_cas.py', '_CAS_CORING_LO'): 'lower local-contrast threshold for noise suppression in post-decode sharpening',
    ('qf_image_cas.py', '_CAS_CPU_STAGE_MAX_BYTES'): 'maximum host RAM staging budget per H2D/D2H CAS chunk transfer (host RAM policy)',
    ('qf_image_cas.py', '_CAS_EPS'): 'numerical stability floor in post-decode sharpening denominator (algorithm constant)',
    ('qf_image_cas.py', '_CAS_LUMA_B'): 'ITU-R BT.709 blue luminance coefficient for post-decode sharpening (color-space standard)',
    ('qf_image_cas.py', '_CAS_LUMA_G'): 'ITU-R BT.709 green luminance coefficient for post-decode sharpening (color-space standard)',
    ('qf_image_cas.py', '_CAS_LUMA_R'): 'ITU-R BT.709 red luminance coefficient for post-decode sharpening (color-space standard)',
    ('qf_image_cas.py', '_CAS_PEAK'): 'post-decode sharpening peak kernel coefficient (algorithm constant)',
    ('qf_image_cas.py', '_CAS_PINNED_SLOTS'): 'double-buffered pinned host staging slot count (2) for overlapped CAS H2D/D2H transfers (host memory/I/O policy)',
    ('qf_image_cas.py', '_CAS_VRAM_BUDGET_FRAC'): 'usable free-VRAM safety fraction for adaptive CAS batch planning (host VRAM policy)',
    ('qf_image_cas.py', '_CAS_VRAM_HEADROOM_MIN_BYTES'): 'minimum VRAM headroom reserve before adaptive CAS batch sizing (host VRAM policy)',
    ('qf_image_cas.py', '_CAS_WORK_FP32_CHANNELS'): 'peak simultaneous FP32 scratch channel equivalents per pixel in post-decode sharpening (algorithmic memory bound)',
    ('qf_image_cas.py', '_NEURAL_UPSCALED_STORAGE_MAX'): 'bounded LRU weakref ring cap (32) tracking neural-upscaled latent storages to prevent double sharpening (host memory policy)',
    ('qf_internal/capi/bindings.py', '_LOG_INFO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/constants.py', 'QF_ERR_BUFFER_TOO_SMALL'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/constants.py', 'QF_ERR_CANCELLED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/constants.py', 'QF_VSR_STEP_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/constants.py', 'QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/constants.py', '_INTROSPECTION_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for #95/#96 introspection JSON cache (host memory policy)',
    ('qf_internal/capi/constants.py', '_INTROSPECTION_CACHE_TTL_SEC'): 'TTL in seconds for #95/#96 introspection JSON cache entries (host caching policy)',
    ('qf_internal/capi/constants.py', '_INTROSPECTION_INIT_CAP'): 'initial C buffer capacity (16 KiB) for #95/#96 JSON introspection retry loop (ABI transport policy)',
    ('qf_internal/capi/constants.py', '_INTROSPECTION_MAX_CAP'): 'hard 1 MiB safety cap on #95/#96 JSON introspection payload (input validation at ABI boundary)',
    ('qf_internal/capi/constants.py', '_VRAM_TELEMETRY_INIT_CAP'): 'initial C buffer capacity (32 KiB) for #97 VRAM telemetry retry loop (ABI transport policy)',
    ('qf_internal/capi/constants.py', '_VRAM_TELEMETRY_INT32_MAX'): 'signed 32-bit device_id upper bound (INT32_MAX, C-API ABI contract)',
    ('qf_internal/capi/constants.py', '_VRAM_TELEMETRY_MAX_COMPONENTS'): 'global component entry cap (256) in read-only fallback telemetry snapshots (host memory/latency guard)',
    ('qf_internal/capi/constants.py', '_VRAM_TELEMETRY_MAX_RETRIES'): 'bounded resize retry cap (4) for #97 BUFFER_TOO_SMALL loop (ABI transport safety policy)',
    ('qf_internal/capi/constants.py', '_VRAM_TELEMETRY_RETRY_HEADROOM'): 'extra 4 KiB buffer growth headroom per #97 resize retry (ABI transport policy)',
    ('qf_internal/capi/runtime_state.py', '_ENGINE_DEVICE'): 'default CUDA device index (0) used by engine resolution and manual install_engine()',
    ('qf_internal/capi/structs.py', '_CFG_PAIR_KEY_BASE'): 'monotone 64-bit synthetic pair_key base in cfg_context_pairs encoding',
    ('qf_internal/capi/structs.py', '_CONSUMER_SMS'): 'QuantFunc PC Engine supported consumer GPU SM set (O6 product scope)',
    ('qf_internal/capi/structs.py', '_DT_NEEDED'): 'ELF / dlinfo format constant (the library-file format, not a model fact)',
    ('qf_internal/capi/structs.py', '_DT_NULL'): 'ELF / dlinfo format constant (the library-file format, not a model fact)',
    ('qf_internal/capi/structs.py', '_ENGINE_PLATFORMS'): 'the published release layout (CUDA major -> engine library file name)',
    ('qf_internal/capi/structs.py', '_LEGACY_PLACEHOLDER_VERSION'): 'sentinel legacy version tuple assigned to historical *-pc placeholder strings (<= 0.0.25)',
    ('qf_internal/capi/structs.py', '_MAX_CFG_CONTEXT_PAIRS'): 'bounded table limit (64) for cfg_context_pairs matching C-API CA_OPT_CFGPAIR cap',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_AUDIO_COND_SELECT'): 'minimum QuantFunc PC Engine version required for audio reference condition selection and ref_audio_only LoRA scope',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_CFG_CONTEXT_PAIRS'): 'minimum native engine version (0.0.30) supporting cfg_context_pairs session option',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_COND_SELECT'): 'minimum QuantFunc PC Engine version required for condition selection and LoRA scope',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_DUAL_XFM'): 'minimum QuantFunc PC Engine version required for dual-transformer weight handoff',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_FAST_VAE'): 'minimum QuantFunc PC Engine version required for universal Fast VAE encode/decode API',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_V028'): 'minimum QuantFunc PC Engine version required for v0.0.28 ABI v17 capabilities',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_V030'): 'minimum QuantFunc PC Engine version required for v0.0.30 step-refinement anchor & sparse calibration',
    ('qf_internal/capi/structs.py', '_MIN_NATIVE_BF16_SM'): 'minimum NVIDIA compute capability (SM80) with native BF16 Tensor Cores (hardware capability, not a model fact)',
    ('qf_internal/capi/structs.py', '_QF_DTYPE_UINT8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_COLOR_RAW'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_COLOR_RGB_01'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_COLOR_RGB_NEG1_1'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_COLOR_RGB_U8'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_ENC_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_ENC_FLAG_APPLY_LATENT_NORM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_ENC_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_ENC_FLAG_PIXELS_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/vram_budget.py', 'MAX_CLIP_VRAM_BUDGET_MB'): 'upper bound on FastCLIP vram_budget_mb matching QFClipConfig.vram_budget_mb c_uint32 ABI limit (input validation)',
    ('qf_internal/capi/vram_budget.py', 'MAX_VRAM_BUDGET_MB'): 'upper bound on vram_budget_mb matching C++ uint64 byte conversion limit (1<<44)-1 (input validation)',
    ('qf_internal/capi/structs.py', '_QF_VAE_ENC_FLAG_RETURN_MOMENTS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAGS_KNOWN_MASK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAG_APPLY_LATENT_DENORM'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAG_FIRST_FRAME_DWD'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAG_LATENT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAG_OUTPUT_IS_HOST'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_FLAG_STILL_FRAME_SINGLE'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_LAYOUT_BCTHW'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_LAYOUT_BTHWC'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_TEMPORAL_AUTO'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_QF_VAE_TEMPORAL_SOL_ALIGNED'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/capi/structs.py', '_SHT_DYNAMIC'): 'ELF / dlinfo format constant (the library-file format, not a model fact)',
    ('qf_internal/capi/structs.py', '_TARGET_KERNEL_PLUGIN_ABI'): 'target kernel plugin ABI version (17) expected by v0.0.28 engine',
    ('qf_internal/clip/comfy_adapter.py', '_AUX_COALESCE_MAX_GAP_BYTES'): 'maximum inter-tensor gap (4 MiB) when coalescing auxiliary safetensors disk reads (host I/O policy)',
    ('qf_internal/clip/comfy_adapter.py', '_AUX_COALESCE_MAX_SPAN_BYTES'): 'maximum coalesced read span size (64 MiB) for auxiliary safetensors loads (host I/O/memory policy)',
    ('qf_internal/clip/comfy_adapter.py', '_AUX_ZERO_COPY_MIN_UTIL'): 'minimum payload utilization fraction (0.90) required to keep a coalesced read buffer zero-copy without trimming (host memory policy)',
    ('qf_internal/clip/comfy_adapter.py', '_BG_VISION_JOIN_TIMEOUT_SEC'): 'join timeout (5.0 s) when awaiting background FastCLIP vision prefetch thread completion (host concurrency policy)',
    ('qf_internal/clip/comfy_adapter.py', '_EMBED_COALESCE_MAX_GAP_BYTES'): 'maximum inter-tensor gap (64 KiB) when coalescing embedding safetensors disk reads (host I/O policy)',
    ('qf_internal/clip/comfy_adapter.py', '_EMBED_COALESCE_MAX_SPAN_BYTES'): 'maximum coalesced read span size (4 MiB) for embedding safetensors loads (host I/O/memory policy)',
    ('qf_internal/clip/comfy_adapter.py', '_SPAN_ALIGN_BYTES'): '16-byte offset alignment for coalesced safetensors span reads (SIMD/memory alignment policy)',
    ('qf_internal/clip/comfy_adapter.py', '_VISION_H2D_CHUNK_BYTES'): 'per-chunk transfer size (64 MiB) for double-buffered FastCLIP vision weight H2D streaming (host/VRAM I/O policy)',
    ('qf_internal/clip/comfy_adapter.py', '_VISION_H2D_RING_SLOTS'): 'ring slot count (2) for overlapped FastCLIP vision weight H2D transfers (host I/O policy)',
    ('qf_internal/clip/holder.py', '_CACHE_DIGEST_BYTES'): 'BLAKE2b digest byte length (32 bytes / 256-bit) for FastCLIP CPU condition and vision caches (host caching policy)',
    ('qf_internal/clip/holder.py', '_CLIP_CPU_CACHE_SOFT_KEEP_MAX_BYTES'): 'soft host-RAM retention budget (256 MiB) for reopenable FastCLIP CPU caches during soft unload (host memory policy)',
    ('qf_internal/clip/holder.py', '_COND_CACHE_MAX_BYTES'): 'hard 128 MiB host-RAM cap across FastCLIP holder CPU conditioning cache entries (host memory policy)',
    ('qf_internal/clip/holder.py', '_COND_CACHE_MAX_ENTRIES'): 'bounded LRU entry cap (16) for FastCLIP holder CPU conditioning cache (host memory policy)',
    ('qf_internal/clip/holder.py', '_CLIP_STREAM_FALLBACK_LAYERS'): 'fallback layer divisor (32) when estimating FastCLIP streaming slot bytes for checkpoints without reported num_layers (host VRAM policy)',
    ('qf_internal/clip/holder.py', '_CLIP_STREAM_MAX_VRAM_FRAC'): 'proportional upper bound (0.25 of effective GPU VRAM) on FastCLIP streaming working-set reservation (host VRAM policy)',
    ('qf_internal/clip/holder.py', '_CLIP_STREAM_NORMS_SCRATCH_FRAC'): 'proportional fraction (0.03 of checkpoint weight bytes) for FastCLIP resident norms/embeddings and scratch buffers in streaming mode (host VRAM policy)',
    ('qf_internal/clip/holder.py', '_CLIP_STREAM_SLOT_COUNT'): 'double-buffered layer streaming slot count (2) for FastCLIP lazy-tiered BlockOffload VRAM estimation (host VRAM policy)',
    ('qf_internal/clip/holder.py', '_DOWNSTREAM_CAT_HEADROOM_FACTOR'): 'safety multiplier for downstream ComfyUI CUDA torch.cat() headroom before returning clip outputs',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_AVAIL_FRAC'): 'fraction of total host RAM (0.35) above which an idle FastCLIP handle stays cached in RAM (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_AVAIL_MIN_BYTES'): 'minimum available host RAM floor (16 GiB) to keep an idle FastCLIP handle cached in RAM (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_HEADROOM_FRAC'): 'fraction of total host RAM (0.25) used as idle FastCLIP retirement headroom threshold (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_HEADROOM_MIN_BYTES'): 'minimum host RAM headroom floor (12 GiB) for idle FastCLIP retirement policy (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_LAZY_CRIT_FRAC'): 'critical available host RAM fraction (0.10) below which a lazy-tiered FastCLIP handle retires on idle offload (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_LAZY_CRIT_MAX_BYTES'): 'maximum critical available host RAM cap (4 GiB) for lazy-tiered FastCLIP idle retirement hysteresis floor (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_LAZY_CRIT_MIN_BYTES'): 'minimum critical available host RAM floor (2 GiB) for lazy-tiered FastCLIP idle retirement policy (host memory policy)',
    ('qf_internal/clip/holder.py', '_IDLE_RETIRE_UNKNOWN_RAM_THRESHOLD_BYTES'): 'fallback host-RAM threshold (8 GiB) for idle FastCLIP retirement when psutil/OS RAM query fails (host memory policy)',
    ('qf_internal/clip/holder.py', '_VISION_CACHE_MAX_BYTES'): 'hard 64 MiB host-RAM output cap across FastCLIP holder CPU vision preprocess cache entries (host memory policy)',
    ('qf_internal/clip/holder.py', '_VISION_CACHE_MAX_ENTRIES'): 'bounded LRU entry cap (16) for FastCLIP holder CPU vision preprocess cache (host memory policy)',
    ('qf_internal/clip/holder.py', '_VISION_CACHE_MAX_INPUT_BYTES'): 'hard 128 MiB per-tensor input hashing cap for FastCLIP vision preprocess cache (host memory/latency guard)',
    ('qf_internal/clip/node.py', '_CLIP_CACHE_MAX_ENTRIES'): 'bounded LRU entry cap (2) for process-level FastCLIP loader cache surviving RAMPressureCache eviction (host memory policy)',
    ('qf_internal/clip/probe_config.py', '_INT8_ATTN_MAX_HEAD_DIM'): 'maximum attention head_dim supported by the native engine INT8 attention mode',
    ('qf_internal/clip/probe_config.py', '_STATS_JSON_BUF_BYTES'): 'fixed-size ctypes string buffer capacity in bytes for qf_clip_get_stats JSON probe (C-API trust boundary)',
    ('qf_internal/cond_select/audio.py', 'AUDIO_TAU_R_MAX'): 'ComfyUI slider upper bound for audio_residual_threshold',
    ('qf_internal/cond_select/audio.py', 'AUDIO_TAU_R_MIN'): 'ComfyUI slider lower bound for audio_residual_threshold',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_ANCHOR_STRIDE'): 'maximum frame stride between forced anchor frames inside non-silent audio segments (signal processing policy)',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_BOUNDARY_PAD'): 'frame dilation radius around active audio regions and silence transitions (signal processing policy)',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_MAX_DROP_RATIO'): 'default conservative upper cap on dropped reference audio frames (preserves >= 65%)',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_MIN_KEEP_FRAMES'): 'minimum kept audio frame count floor in conservative audio frame selection',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_SILENCE_DB_FLOOR'): 'absolute silence RMS threshold in dBFS for audio frame scoring (signal processing policy)',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_SILENCE_DB_MARGIN'): 'relative silence margin below P95 energy in dB for audio frame scoring (signal processing policy)',
    ('qf_internal/cond_select/audio.py', 'DEFAULT_AUDIO_TAU_R'): 'default log-spectrum change threshold for native audio reference frame selection',
    ('qf_internal/cond_select/audio.py', 'LOCAL_NATIVE_AUDIO_ALGO_VERSION'): 'clean-room audio reference selection algorithm parity version matched against QuantFunc SDK',
    ('qf_internal/cond_select/audio.py', 'MAX_AUDIO_CHANNELS'): 'upper bound on audio channel count for streaming STFT and provenance capture (input validation)',
    ('qf_internal/cond_select/audio.py', 'MAX_AUDIO_DROP_RATIO'): 'hard upper bound preventing aggressive audio reference frame dropping',
    ('qf_internal/cond_select/audio.py', 'MIN_AUDIO_SAMPLE_RATE'): 'minimum supported audio sample rate in Hz for STFT filterbank construction (input validation)',
    ('qf_internal/cond_select/audio.py', 'MIN_AUDIO_SELECT_FRAMES'): 'short-clip frame count below which all audio reference frames are preserved unconditionally',
    ('qf_internal/cond_select/audio.py', 'MIN_AUDIO_SILENCE_DB_FLOOR'): 'lower validation bound for silence_db_floor in dBFS (input validation)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_BAND_HIGH_HZ'): 'upper frequency bound in Hz for audio log-spectrum filterbank',
    ('qf_internal/cond_select/audio.py', '_AUDIO_BAND_LOW_HZ'): 'lower frequency bound in Hz for audio log-spectrum filterbank',
    ('qf_internal/cond_select/audio.py', '_AUDIO_BAND_NYQUIST_FRAC'): 'Nyquist fraction upper clamp for audio log-spectrum filterbank',
    ('qf_internal/cond_select/audio.py', '_AUDIO_CACHE_MAX_ENTRIES'): 'bounded LRU cache capacity for computed audio reference masks (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_DB_EPS'): 'numerical floor inside dBFS log10 energy calculation',
    ('qf_internal/cond_select/audio.py', '_AUDIO_ENERGY_SCORE_WEIGHT'): 'priority score weight for normalized relative frame energy',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FFT_MAX_SIZE'): 'maximum power-of-two FFT window length clamping high sample-rate STFT scratch',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FFT_MIN_SIZE'): 'minimum power-of-two FFT window length for streaming audio STFT',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FFT_WINDOW_SEC'): 'target physical analysis window duration in seconds for adaptive STFT FFT sizing',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FLOAT16_BYTES'): 'byte width of IEEE float16 audio provenance samples (2 bytes/sample)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FP_MAX_ENTRIES'): 'maximum active fingerprint entry count in bounded LRU audio VAE provenance registry (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_FP_MAX_TOTAL_BYTES'): 'hard 32 MiB host-RAM cap across fingerprint-retained audio VAE provenance entries (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_NUM_BANDS'): 'number of log-spaced triangular spectral bands in clean-room audio scoring',
    ('qf_internal/cond_select/audio.py', '_AUDIO_ONSET_SCORE_WEIGHT'): 'priority score weight for positive spectral onset flux',
    ('qf_internal/cond_select/audio.py', '_AUDIO_ONSET_TAU_SCALE'): 'threshold multiplier for positive spectral onset flux triggers',
    ('qf_internal/cond_select/audio.py', '_AUDIO_PAD_SCORE_BONUS'): 'priority tie-break bonus for frames inside dilated boundary pads',
    ('qf_internal/cond_select/audio.py', '_AUDIO_POWER_EPS'): 'numerical floor inside log-band spectral energy calculation',
    ('qf_internal/cond_select/audio.py', '_AUDIO_PROVENANCE_MAX_ENTRIES'): 'maximum active entry count in bounded LRU audio VAE provenance registry (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_PROVENANCE_MAX_ENTRY_BYTES'): 'per-entry 32 MiB cap for O(1) pre-allocation guard in audio provenance capture (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_PROVENANCE_MAX_TOTAL_BYTES'): 'hard 128 MiB host-RAM cap across all cached audio VAE provenance float16 entries (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_QUANTILE_P95'): '95th percentile energy reference quantile for relative silence detection',
    ('qf_internal/cond_select/audio.py', '_AUDIO_RMS_EPS'): 'numerical floor inside per-frame waveform RMS square root',
    ('qf_internal/cond_select/audio.py', '_AUDIO_SCAN_SLICE_BYTES'): 'maximum slice byte budget when streaming audio finiteness checks or float16 copies (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_AUDIO_STFT_BYTES_PER_SAMPLE'): 'peak working-byte multiplier per (channel, FFT sample) in streaming STFT chunk sizing',
    ('qf_internal/cond_select/audio.py', '_AUDIO_STFT_CHUNK_BUDGET_BYTES'): 'strict 64 MiB streaming STFT working memory budget for audio frame scoring (host memory policy)',
    ('qf_internal/cond_select/audio.py', '_FP_MAX_NUMEL'): 'O(1) element-count cap for canonical full-BF16 content fingerprinting (host memory/latency guard)',
    ('qf_internal/cond_select/audio.py', '_LTX25_AUDIO_CH'): 'LTX-2.5 4-D audio latent channel count (8) for canonical [1,8,R,16] -> [R,128] reshape',
    ('qf_internal/cond_select/audio.py', '_LTX25_AUDIO_MEL'): 'LTX-2.5 4-D audio latent mel-bin width (16) for canonical [1,8,R,16] -> [R,128] reshape',
    ('qf_internal/cond_select/config.py', 'BT601_B_WEIGHT'): 'ITU-R BT.601 luma blue channel coefficient',
    ('qf_internal/cond_select/config.py', 'BT601_G_WEIGHT'): 'ITU-R BT.601 luma green channel coefficient',
    ('qf_internal/cond_select/config.py', 'BT601_R_WEIGHT'): 'ITU-R BT.601 luma red channel coefficient',
    ('qf_internal/cond_select/config.py', 'COARSE_OFFSETS_HALF'): 'half-resolution coarse block-matching search offsets (SDK parity)',
    ('qf_internal/cond_select/config.py', 'DCT_BLOCK_SIZE'): 'standard 8x8 2-D DCT sub-block size inside a macroblock',
    ('qf_internal/cond_select/config.py', 'DEFAULT_DROP_RATIO'): 'default target fraction of condition tokens dropped in priority/hybrid mode',
    ('qf_internal/cond_select/config.py', 'DEFAULT_IMAGE_TAU_R'): 'default image intra-residual salience threshold for native macroblock selection',
    ('qf_internal/cond_select/config.py', 'DEFAULT_MAX_WORKERS'): 'default worker count recorded in ConditionSelectConfig',
    ('qf_internal/cond_select/config.py', 'DEFAULT_PRIORITY_LAMBDA'): 'default motion-residual priority coupling coefficient',
    ('qf_internal/cond_select/config.py', 'DEFAULT_TAU_M'): 'default motion salience threshold for native macroblock selection',
    ('qf_internal/cond_select/config.py', 'DEFAULT_TAU_R'): 'default video inter-frame residual salience threshold for native macroblock selection',
    ('qf_internal/cond_select/config.py', 'DEFAULT_VLM_IMAGE_TAU_SCALE'): 'scale factor reducing image residual threshold when deriving VLM prompt vision masks',
    ('qf_internal/cond_select/config.py', 'DIAMOND_LARGE'): 'full-resolution large diamond block-matching pattern (SDK parity)',
    ('qf_internal/cond_select/config.py', 'DIAMOND_SMALL'): 'full-resolution small diamond block-matching pattern (SDK parity)',
    ('qf_internal/cond_select/config.py', 'HALF_REFINE_OFFSETS'): 'half-resolution +-1 refinement search offsets (SDK parity)',
    ('qf_internal/cond_select/config.py', 'IMAGE_DEADZONE'): '8x8 DCT dead-zone threshold for image Intra residuals (SDK parity)',
    ('qf_internal/cond_select/config.py', 'LOCAL_NATIVE_MB_ALGO_VERSION'): 'clean-room macroblock selection algorithm parity version matched against QuantFunc SDK',
    ('qf_internal/cond_select/config.py', 'MAX_COND_KEEP_TOKENS'): 'upper token bound matching C-API keep_mask_b64 capacity limit',
    ('qf_internal/cond_select/config.py', 'MAX_DENSE_TAIL_STEPS'): 'upper step bound matching C-API cond_select_schedule dense_tail_steps limit',
    ('qf_internal/cond_select/config.py', 'MAX_DROP_RATIO'): 'hard upper bound preventing empty keep masks in target_drop_ratio validation',
    ('qf_internal/cond_select/config.py', 'MAX_REF_SLOTS'): 'maximum multi-reference IMAGE/MASK input slots matching engine QF_MAX_STEP_REFS=16',
    ('qf_internal/cond_select/config.py', 'MAX_STEP_REF_MASK_TOKENS'): 'upper token bound matching C-API step_ref_keep_masks orig_tokens cap',
    ('qf_internal/cond_select/config.py', 'MAX_TEXT_KEEP_TOKENS'): 'upper token bound matching C-API text_keep_plan orig_len limit',
    ('qf_internal/cond_select/config.py', 'MB_SIZE'): 'standard 16x16 macroblock side length in pixels',
    ('qf_internal/cond_select/config.py', 'MINIMAX_H3_TEMPORAL_GRID'): 'MiniMax-H3 latent temporal compression stride and GOP reset period (4, 17)',
    ('qf_internal/cond_select/config.py', 'REF_IMAGE_SHORT_SIDE'): 'reference short side in Eq. 8 single-image threshold rescaling',
    ('qf_internal/cond_select/config.py', 'REF_RES_HEIGHT'): 'reference height in Eq. 8 resolution-adaptive threshold rescaling',
    ('qf_internal/cond_select/config.py', 'REF_RES_WIDTH'): 'reference width in Eq. 8 resolution-adaptive threshold rescaling',
    ('qf_internal/cond_select/config.py', 'SKIP_MAD_THRESH'): 'zero-motion-vector MAD threshold classifying stationary SKIP macroblocks (SDK parity)',
    ('qf_internal/cond_select/config.py', 'TAU_M_MAX'): 'ComfyUI slider upper bound for motion_threshold',
    ('qf_internal/cond_select/config.py', 'TAU_M_MIN'): 'ComfyUI slider lower bound for motion_threshold',
    ('qf_internal/cond_select/config.py', 'TAU_R_MAX'): 'ComfyUI slider upper bound for residual_threshold',
    ('qf_internal/cond_select/config.py', 'TAU_R_MIN'): 'ComfyUI slider lower bound for residual_threshold',
    ('qf_internal/cond_select/config.py', 'UI_MAX_DENSE_TAIL_STEPS'): 'ComfyUI slider upper bound for dense_tail_steps',
    ('qf_internal/cond_select/config.py', 'UI_MAX_DROP_RATIO'): 'ComfyUI slider upper bound for target_drop_ratio',
    ('qf_internal/cond_select/config.py', 'VIDEO_INTRA_DEADZONE'): '8x8 DCT dead-zone threshold for video Intra/Inter residuals (SDK parity)',
    ('qf_internal/cond_select/config.py', '_AUTO_BIND_MIN_DROP_FRAC'): 'minimum dropped reference token fraction below which loader refs_speedup auto-bypasses sparse schedule (ROI policy)',
    ('qf_internal/cond_select/config.py', '_COND_SELECT_CACHE_MAX_ENTRIES'): 'bounded LRU cache capacity for computed condition selection masks (host memory policy)',
    ('qf_internal/cond_select/config.py', '_DIGEST_DIRECT_MAX_BYTES'): 'payload threshold below which content hashing runs directly before chunked thread-pool CRC32 (host CPU policy)',
    ('qf_internal/cond_select/config.py', '_FP_MAX_NUMEL'): 'O(1) element-count cap for canonical full-BF16 content fingerprinting (host memory/latency guard)',
    ('qf_internal/cond_select/config.py', '_H3_LOADER_TAIL1_MIN_STEPS'): 'minimum terminal step count for H3 Loader refs_speedup to allocate 1 dense tail step (schedule policy)',
    ('qf_internal/cond_select/config.py', '_H3_LOADER_TAIL2_MIN_STEPS'): 'minimum terminal step count for H3 Loader refs_speedup to allocate 2 dense tail steps (schedule policy)',
    ('qf_internal/cond_select/config.py', '_HOST_POOL_MAX_WORKERS'): 'maximum worker thread count for host CPU content hashing and macroblock estimation (host CPU policy)',
    ('qf_internal/cond_select/config.py', '_LTX25_AUDIO_DEFAULT_SAMPLE_RATE'): 'LTX-2.5 audio VAE fallback sample rate in Hz (16000) when stock VAE omits sample_rate',
    ('qf_internal/cond_select/config.py', '_LTX25_AUDIO_EXTRA_1D_CH'): 'LTX-2.5 audio VAE extra_1d_channel marker (16) distinguishing LTX audio from skipped 1-D encoders',
    ('qf_internal/cond_select/config.py', '_LTX25_AUDIO_LATENT_CH'): 'LTX-2.5 4-D audio latent channel count (8) in [1,8,R,16] shape gate',
    ('qf_internal/cond_select/config.py', '_LTX25_AUDIO_LATENT_MEL'): 'LTX-2.5 4-D audio latent mel-bin width (16) in [1,8,R,16] shape gate',
    ('qf_internal/cond_select/config.py', '_LTX25_VIDEO_LATENT_CH'): 'LTX-2.5 5-D video latent channel dimension (128) for content fingerprint validation',
    ('qf_internal/cond_select/config.py', '_MB_GPU_DCT_MICROBATCH_BLOCKS'): 'micro-batch block count for bounded-VRAM 8x8 DCT energy computation (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_MB_GPU_FRAME_WORK_MULTIPLIER'): 'peak scratch memory multiplier per frame in GPU macroblock analysis (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_MB_GPU_MIN_FREE_VRAM_BYTES'): 'minimum free VRAM headroom required before GPU macroblock selection instead of CPU fallback (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_MB_GPU_VRAM_BUDGET_CAP_BYTES'): 'upper cap on dynamic VRAM scratch budget for GPU macroblock chunk sizing (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_MB_GPU_VRAM_FREE_FRAC'): 'usable free-VRAM safety fraction for GPU macroblock chunk sizing (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_MB_GPU_VRAM_HARD_CAP_BYTES'): 'hard per-frame working VRAM limit above which macroblock selection falls back to CPU (host VRAM policy)',
    ('qf_internal/cond_select/config.py', '_PROVENANCE_MAX_ENTRIES'): 'maximum active entry count in bounded LRU VAE latent provenance registry (host memory policy)',
    ('qf_internal/cond_select/config.py', '_PROVENANCE_MAX_ENTRY_BYTES'): 'per-entry host-RAM cap for O(1) pre-allocation guard in VAE provenance capture (host memory policy)',
    ('qf_internal/cond_select/config.py', '_PROVENANCE_MAX_FP_ENTRIES'): 'maximum active fingerprint entry count in bounded LRU VAE latent provenance registry (host memory policy)',
    ('qf_internal/cond_select/config.py', '_PROVENANCE_MAX_FP_TOTAL_BYTES'): 'hard host-RAM cap across fingerprint-retained VAE latent provenance entries (host memory policy)',
    ('qf_internal/cond_select/config.py', '_PROVENANCE_MAX_TOTAL_BYTES'): 'hard host-RAM cap across all cached VAE latent provenance uint8 luma entries (host memory policy)',
    ('qf_internal/cond_select/config.py', '_SLICE_BUDGET_BYTES'): 'maximum byte budget per slice when chunking pixel tensors for digest or luma conversion (host memory policy)',
    ('qf_internal/cond_select/config.py', '_TERMINAL_SIGMA_EPS'): 'epsilon distinguishing terminal last_sigma==0 from non-terminal stage-1 schedules (schedule policy)',
    ('qf_internal/cond_select/config.py', 'dense_tail_steps'): 'ConditionSelectConfig dataclass default: zero tail full-reference steps (static)',
    ('qf_internal/cond_select/spatial_anchor.py', 'IMAGE_EDIT_TAIL_MIN_STEPS'): 'minimum step count (4) to enable 1 dense tail step on non-PrefixCache image-edit models (scheduler policy)',
    ('qf_internal/cond_select/spatial_anchor.py', 'MULTI_REF_MIN_SURVIVAL_FLOOR'): 'per-reference survival floor (35%) when >= 2 visual references are active (condition-selection fairness policy)',
    ('qf_internal/cond_select/spatial_anchor.py', 'SMALL_REF_EXEMPT_MAX_PIXELS'): 'maximum 2D image pixel area (256x256) eligible for small-reference auto-bind exemption (image-size policy)',
    ('qf_internal/cond_select/spatial_anchor.py', 'SMALL_REF_EXEMPT_TOKENS'): 'minimum token count (64) below which visual reference auto-bind exempts tiny icons (token-budget policy)',
    ('qf_internal/cond_select/spatial_anchor.py', 'SPATIAL_ANCHOR_STRIDE'): 'origin-aligned 0::4 spatial anchor stride guaranteeing >= 6.25% grid coverage (condition-selection algorithm constant)',
    ('qf_internal/cond_select/spatial_anchor.py', 'TERMINAL_LAST_SIGMA_EPS'): 'epsilon distinguishing terminal sigma ~0 from intermediate multi-stage handoff sigmas (numerical tolerance)',
    ('qf_internal/cond_select/spatial_anchor.py', 'VIDEO_ANCHOR_KEYFRAME_STRIDE'): 'keyframe temporal stride (0::8) for video spatial anchors so static intermediate frames drop freely (algorithm constant)',
    ('qf_internal/cond_select/spatial_anchor.py', 'VIDEO_TAIL_ONE_MIN_STEPS'): 'minimum step count (4) for 1 dense tail step on video reference selection (scheduler policy)',
    ('qf_internal/cond_select/spatial_anchor.py', 'VIDEO_TAIL_TWO_MIN_STEPS'): 'minimum step count (8) for 2 dense tail steps on video reference selection (scheduler policy)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_ALPHA_NEUTRAL_GRAY'): 'neutral-gray mid-scale matte (127.5) for alpha-premultiplied RGBA edge energy (signal-processing constant)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CB_B'): 'ITU-R BT.601 Cb blue coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CB_G'): 'ITU-R BT.601 Cb green coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CB_R'): 'ITU-R BT.601 Cb red coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CR_B'): 'ITU-R BT.601 Cr blue coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CR_G'): 'ITU-R BT.601 Cr green coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_CR_R'): 'ITU-R BT.601 Cr red coefficient (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_KB'): 'ITU-R BT.601 Y luma blue weight (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_KG'): 'ITU-R BT.601 Y luma green weight (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_BT601_KR'): 'ITU-R BT.601 Y luma red weight (color-space standard, not a model fact)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_CHROMA_BIAS'): 'ITU-R BT.601 chroma offset (128.0) for YCbCr plane centering (color-space standard)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_CHROMA_ENERGY_WEIGHT'): 'relative DCT weight (0.5) on Cb/Cr chroma planes vs Y luma and Alpha (signal-processing constant)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_IMG_FP_DIGEST_BYTES'): '16-byte blake2b digest size for O(1) 2D latent provenance fingerprint (hash format constant)',
    ('qf_internal/cond_select/ycbcra_dct.py', '_IMG_FP_SAMPLE_COUNT'): 'bounded 1024-sample strided gather for O(1) 2D latent provenance fingerprint (host CPU budget)',
    ('qf_internal/enhance/detector.py', 'KPTS_MAX_ROLL_DEG'): 'default maximum face roll-alignment angle in degrees passed to region track planner (post-processing policy)',
    ('qf_internal/enhance/detector.py', 'KPTS_MIN_EYE_PX'): 'minimum inter-eye distance in pixels for 5-point landmark geometric gating (post-processing policy)',
    ('qf_internal/enhance/detector.py', 'KPTS_MIN_EYE_RATIO'): 'minimum inter-eye distance relative to face box width for landmark gating (post-processing policy)',
    ('qf_internal/enhance/detector.py', 'KPTS_ROLL_SMOOTH_WINDOW'): 'default temporal roll smoothing window passed to region track planner (post-processing policy)',
    ('qf_internal/enhance/detector.py', 'KPTS_ROLL_SPIKE_DEG'): 'single-frame roll-angle jump threshold in degrees for isolated landmark spike filtering (post-processing policy)',
    ('qf_internal/enhance/detector.py', 'SHOT_CUT_HIST_PURE_THRESH'): 'pure histogram L1 cutoff catching equal-luminance color-shift shot cuts (video post-processing policy)',
    ('qf_internal/enhance/detector.py', 'SHOT_CUT_HIST_THRESH'): 'RGB histogram L1 difference threshold for hard shot-cut detection (video post-processing policy)',
    ('qf_internal/enhance/detector.py', 'SHOT_CUT_MAD_K'): 'adaptive MAD multiplier above median inter-frame score for shot-cut detection (video post-processing policy)',
    ('qf_internal/enhance/detector.py', 'SHOT_CUT_MIN_FRAMES'): 'minimum shot segment length in frames preventing flash false-positive splits (video post-processing policy)',
    ('qf_internal/enhance/detector.py', 'SHOT_CUT_PIXEL_THRESH'): 'downsampled thumbnail pixel L1 threshold for hard shot-cut detection (video post-processing policy)',
    ('qf_internal/enhance/detector.py', '_GPU_PREP_MAX_UPLOAD_BYTES'): 'per-microbatch host-to-GPU upload byte cap (96 MiB) bounding peak VRAM during ONNX batch preprocessing (host/VRAM policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_MAX_FRAME_RATIO'): 'cap on adaptive sharp-face pixel size relative to shorter frame side (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_RESCUE_BLUR_HI'): 'sharpness cutoff above which close-up blur rescue drops to zero (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_RESCUE_BLUR_LO'): 'severe defocus sharpness threshold triggering close-up blur rescue (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_RESCUE_MAX'): 'maximum rescue alpha applied to severely defocused close-up faces (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_SHARP_BLUR'): 'lower local Laplacian sharpness score for full adaptive denoise (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_SHARP_CRISP'): 'upper local Laplacian sharpness score for reduced adaptive denoise (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_SHARP_FACE_PX'): 'upper face-size threshold in pixels for adaptive denoise scale ramp (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_SKIP_ALPHA'): 'chunk max-alpha floor below which diffusion is skipped (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_SMALL_FACE_PX'): 'lower face-size threshold in pixels for adaptive denoise scale ramp (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ADAPTIVE_STITCH_RAMP_TOP'): 'upper alpha edge for smooth pre-stitch crop blending ramp (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_AMBIGUITY_MARGIN'): 'minimum similarity margin over distinct second candidate to prevent cross-person swap (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_DISTINCT_SIM_CAP'): 'inter-candidate similarity cap separating same-person duplicates from distinct persons (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_EXT_SIM_THRESH'): 'minimum 64D appearance cosine similarity for external ref_images binding (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_MIN_FACE_PX'): 'minimum close-up face size in pixels to enter same-video self-anchor pool (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_MIN_SCALE_GAIN'): 'minimum candidate-to-query face scale ratio for same-video self-anchoring (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_MIN_SHARP'): 'minimum local Laplacian sharpness score to enter same-video self-anchor pool (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'ANCHOR_SELF_SIM_THRESH'): 'minimum 64D appearance cosine similarity for same-video self-anchor binding (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'COLOR_LOCK_SMOOTH_WINDOW'): 'temporal reflective Gaussian window size for low-frequency lighting lock (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'DEFAULT_CHUNK_FRAMES'): 'temporal chunking window length for host/VRAM headroom policy (not a model fact)',
    ('qf_internal/enhance/vlm_conditioning.py', 'DEFAULT_OVERLAP_FRAMES'): 'default temporal chunk overlap frame budget widget value (UI/post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'LOW_VRAM_CHUNK_FRAMES'): 'conservative chunk frame budget when free GPU VRAM is below threshold (host/VRAM policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'LOW_VRAM_THRESHOLD_BYTES'): 'free GPU VRAM threshold in bytes triggering low-VRAM chunk budget (host/VRAM policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'MAX_CHUNK_FRAMES'): 'upper bound on temporal chunk frame budget widget value (UI/post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'MIN_OVERLAP_FRAMES'): 'minimum temporal chunk overlap frame count floor (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'REF_IMAGES_ALPHA_MIN'): 'alpha threshold masking transparent background pixels in RGBA reference images (post-processing policy)',
    ('qf_internal/enhance/vlm_conditioning.py', 'REF_IMAGES_MAX_COUNT'): 'maximum reference image batch count R (input validation at trust boundary)',
    ('qf_internal/enhance/vlm_conditioning.py', 'REF_IMAGES_MAX_DIM'): 'maximum reference image height/width in pixels (input validation at trust boundary)',
    ('qf_internal/enhance/vlm_conditioning.py', 'REF_IMAGES_MAX_TOTAL_PIXELS'): 'upper bound on total reference image pixels R*H*W before host copy (input validation / Host OOM guard)',
    ('qf_internal/installer/atomic_store.py', 'INSTALL_GC_GRACE_SEC'): '10-minute grace window before GC removes stale unreferenced release directories (installer safety policy)',
    ('qf_internal/installer/atomic_store.py', '_FILE_ATTRIBUTE_REPARSE_POINT'): 'Windows OS FILE_ATTRIBUTE_REPARSE_POINT flag bitmask (0x0400, OS ABI constant) for shared NTFS junction detection',
    ('qf_internal/installer/atomic_store.py', '_LOCK_RETRY_SLEEP_SEC'): 'polling sleep interval for blocking installer file lock acquisition (installer I/O policy)',
    ('qf_internal/installer/atomic_store.py', '_LOCK_DEFAULT_TIMEOUT_SEC'): 'blocking Windows installer lock wait timeout ceiling in seconds (OS I/O safety policy)',
    ('qf_internal/installer/atomic_store.py', '_REPLACE_RETRY_DELAYS_SEC'): '5-attempt exponential backoff delays for Windows atomic os.replace antivirus/indexer retries (OS I/O policy)',
    ('qf_internal/installer/manifest_updater.py', '_AUTH_SYNC_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for per-library auth sync deduplication cache (host cache policy)',
    ('qf_internal/installer/manifest_updater.py', '_BUNDLE_SYNCED_DIRS_MAX_ENTRIES'): 'bounded LRU capacity for in-process bundle-sync directory cache (host cache policy)',
    ('qf_internal/installer/manifest_updater.py', '_CONFIG_JSON_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for in-process config JSON cache (host cache policy)',
    ('qf_internal/installer/manifest_updater.py', '_ENGINE_DOWNLOAD_MAX_ATTEMPTS'): 'maximum HTTPS download attempts with Range 206 resume and exponential backoff (transport policy)',
    ('qf_internal/installer/manifest_updater.py', '_ENGINE_HTTP_TIMEOUT_S'): 'network timeout of the engine download',
    ('qf_internal/installer/manifest_updater.py', '_ENGINE_SETS_SCHEMA'): 'schema version of the published schema v2 engine_manifest.json',
    ('qf_internal/capi/structs.py', '_MIN_ENGINE_VERSION_V031'): 'minimum engine version tuple for v0.0.31 session options (ABI gate, not a model fact)',
    ('qf_internal/runtime_policy/auth_ui.py', '_FEATURE_WATERMARKED_FREE'): 'license payload FeatureMask bit 4 (0x10) identifying Perpetual Free (Watermarked) tier (protocol ABI constant)',
    ('qf_internal/installer/manifest_updater.py', '_FILE_ATTRIBUTE_REPARSE_POINT'): 'Windows OS FILE_ATTRIBUTE_REPARSE_POINT flag bitmask (0x0400, OS ABI constant)',
    ('qf_internal/installer/manifest_updater.py', '_FILE_DIGEST_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for in-process engine binary digest cache (host cache policy)',
    ('qf_internal/installer/manifest_updater.py', '_MAX_CONFIG_JSON_CACHE_BYTES'): 'single-file byte ceiling (1 MiB) for in-process config JSON cache (host memory policy)',
    ('qf_internal/installer/manifest_updater.py', '_NVSMI_WAIT_TIMEOUT_S'): 'bounded single-flight wait timeout (seconds) for concurrent nvidia-smi UUID probing (host policy)',
    ('qf_internal/installer/manifest_updater.py', '_RACY_MTIME_GUARD_NS'): '2-second racy-mtime safety window preventing stale digest cache hits on same-tick file overwrites (host cache safety policy)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_CSTR_READ_MAX'): 'upper bound on C-string read length when parsing PE import DLL names (binary format safety cap)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_DELAY_DESC_BYTES'): 'PE IMAGE_DELAYLOAD_DESCRIPTOR fixed size (32 bytes, Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_DELAY_IMPORT_DIR_INDEX'): 'PE DataDirectory index 13 for Delay Import Descriptor (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_DELAY_NAME_OFF'): 'byte offset of DllNameRVA in PE IMAGE_DELAYLOAD_DESCRIPTOR (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_HEADER_READ_MAX_BYTES'): 'bounded 64 KiB header read cap for seek-based PE inspection (prevents reading 250 MB DLLs into RAM)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_IMPORT_DESC_BYTES'): 'PE IMAGE_IMPORT_DESCRIPTOR fixed size (20 bytes, Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_IMPORT_DIR_INDEX'): 'PE DataDirectory index 1 for Import Table (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_IMPORT_NAME_OFF'): 'byte offset of Name RVA in PE IMAGE_IMPORT_DESCRIPTOR (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_MAGIC_PE32PLUS'): 'PE32+ optional header magic 0x20B (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_MAX_IMPORT_DLLS'): 'bounded upper limit on PE import table entries walked (binary parser DoS guard)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_OPT_DIRS_OFFSET_32'): 'PE32 OptionalHeader DataDirectory byte offset 96 (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_OPT_DIRS_OFFSET_64'): 'PE32+ OptionalHeader DataDirectory byte offset 112 (Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_PAIR_ID_MAX_SPAN'): 'maximum valid `.qfpid` PE section span in bytes (binary format trust-boundary cap)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_PAIR_ID_READ_MAX'): 'maximum bytes read from `.qfpid` PE section via seek() (binary format cap)',
    ('qf_internal/installer/pe_elf_verify.py', '_PE_SECTION_HEADER_BYTES'): 'PE IMAGE_SECTION_HEADER fixed size (40 bytes, Microsoft PE/COFF spec)',
    ('qf_internal/installer/pe_elf_verify.py', '_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES'): 'maximum remote signed manifest envelope size cap (384 KiB, trust-boundary OOM/DoS guard)',
    ('qf_internal/installer/pe_elf_verify.py', '_REMOTE_MANIFEST_MAX_BYTES'): 'maximum decoded remote engine manifest size cap (256 KiB, trust-boundary OOM/DoS guard)',
    ('qf_internal/installer/pe_elf_verify.py', '_RTLD_DI_LINKMAP'): 'ELF / dlinfo format constant (the library-file format, not a model fact)',
    ('qf_internal/introspection/engine_query.py', '_QF_ERR_INVALID_ARG'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/introspection/engine_query.py', '_QF_OK'): "C API value, mirrored from include/qf_capi.h (the engine's ABI, not a model fact)",
    ('qf_internal/introspection/lora_preflight.py', '_MAX_LORA_HEADER_BYTES'): 'upper bound on safetensors JSON header read (input validation)',
    ('qf_internal/introspection/safetensors_header.py', '_MAX_COMFY_QUANT_PAYLOAD_BYTES'): 'upper bound on per-tensor .comfy_quant JSON payload read (input validation)',
    ('qf_internal/introspection/safetensors_header.py', '_MAX_SAFETENSORS_HEADER_BYTES'): 'upper bound on safetensors JSON header read (input validation)',
    ('qf_internal/introspection/safetensors_header.py', '_SLAB_MAX_TENSORS'): 'maximum tensor count allowed in an authentic opaque-slab stub safetensors header (security validation cap)',
    ('qf_internal/introspection/safetensors_header.py', '_ST_HEADER_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for in-process safetensors header cache (host cache policy)',
    ('qf_internal/introspection/safetensors_header.py', '_ST_HEADER_CACHE_MAX_ENTRY_BYTES'): 'single-entry byte ceiling (8 MiB) for in-process safetensors header cache (host memory policy)',
    ('qf_internal/introspection/safetensors_header.py', '_ST_HEADER_CACHE_MAX_TOTAL_BYTES'): 'total byte budget (64 MiB) for in-process safetensors header cache (host memory policy)',
    ('qf_internal/introspection/safetensors_header.py', '_SUPPORTED_CONVROT_GROUPSIZE'): "canonical ConvRot rotation block size (256) supported by the engine's ConvRot kernels (format ABI, not a model fact)",
    ('qf_internal/introspection/telemetry.py', '_ARCH_NAME_MAX_LEN'): 'maximum arch_id string length emitted in read-only fallback telemetry entries (input sanitization cap)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_BUSY_BEGIN_RETRY_S'): 'short retry sleep when a previous session is draining',
    ('qf_internal/model_patchers/cfg_parallel.py', '_CAT_KEEP_DEFAULT'): 'default session quality ratio (quality_enhance=False)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_CAT_KEEP_IMAGE'): 'default image session quality ratio (quality_enhance=False, single-cond B=1 T2I)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_KNO_CTX_KEY'): 'sentinel context key (no conditioning), not a model value',
    ('qf_internal/model_patchers/cfg_parallel.py', '_LORA_DRAIN_RETRY_S'): 'short retry sleep when draining an open session before LoRA swap',
    ('qf_internal/model_patchers/cfg_parallel.py', '_OUTER_SAMPLE_LATENT_SHAPES_ARG'): 'ComfyUI OUTER_SAMPLE positional argument index',
    ('qf_internal/model_patchers/cfg_parallel.py', '_SOFT_EMPTY_SKIP_EXTRA_HEADROOM_BYTES'): 'extra free-VRAM cushion above stage need required to skip proactive soft_empty_cache() (host/VRAM policy)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_SOFT_EMPTY_SKIP_HEADROOM_DIVISOR'): 'continuous proportional headroom divisor (eff_total // 12) for skipping proactive soft_empty_cache() (host/VRAM policy)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_SOFT_EMPTY_SKIP_MIN_FREE_BYTES'): 'absolute free-VRAM floor required to skip proactive soft_empty_cache() (host/VRAM policy)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_STEP_REF_LATENT_NDIM'): 'canonical 4-D reference latent rank [B, C, H, W] for QFImageSessionModel step_refs',
    ('qf_internal/model_patchers/cfg_parallel.py', '_ST_HEADER_MAX_BYTES'): 'upper bound on safetensors JSON header read (input validation at trust boundary)',
    ('qf_internal/model_patchers/cfg_parallel.py', '_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES'): 'minimum excess PyTorch CUDA allocator reserve before proactive soft_empty_cache() at session begin (host/VRAM policy)',
    ('qf_internal/model_patchers/families/h3_image.py', '_C_CROSSATTN_NDIM'): '3-D cross-attention conditioning tensor rank [B,seq,dim]',
    ('qf_internal/model_patchers/families/h3_image.py', '_MAX_SIGMAS_LEN'): 'maximum schedule length in C-API sample_sigmas validation',
    ('qf_internal/model_patchers/families/h3_image.py', '_MIN_SIGMAS_LEN'): 'minimum schedule length (start and end sigma) in C-API sample_sigmas validation',
    ('qf_internal/model_patchers/families/h3_image.py', '_PDD_CONFIG_MAX_BYTES'): 'upper bound on checkpoint metadata JSON config read (input validation at trust boundary)',
    ('qf_internal/model_patchers/families/h3_image.py', '_PDD_MAX_STEPS'): 'upper bound on validated PDD head bank steps (input validation at trust boundary)',
    ('qf_internal/model_patchers/families/h3_image.py', '_VIDEO_LATENT_NDIM'): '5-D video latent tensor rank [B,C,F,H,W]',
    ('qf_internal/model_patchers/families/ltx25.py', '_AUDIO_LATENT_NDIM'): '4-D audio latent tensor rank [B,C,L,F]',
    ('qf_internal/model_patchers/families/ltx25.py', '_LTXAV_AUDIO_CH'): "refusal only: the LTX-2 audio lane's input layout as comfy's LTXAVModel writes it; the engine checks the packed width but not the split, data shapes come from the latent",
    ('qf_internal/model_patchers/families/ltx25.py', '_LTXAV_AUDIO_MEL'): "refusal only: the LTX-2 audio lane's input layout as comfy's LTXAVModel writes it; the engine checks the packed width but not the split, data shapes come from the latent",
    ('qf_internal/model_patchers/families/ltx25.py', '_LTX_PREFIX_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for LTX safetensors prefix scan cache (host cache policy)',
    ('qf_internal/model_patchers/families/ltx25.py', '_REF_AUDIO_MAX_NUMEL'): 'upper bound on reference audio token buffer (input validation)',
    ('qf_internal/model_patchers/families/ltx25.py', '_ST_HEADER_MAX_BYTES'): 'upper bound on safetensors JSON header read (input validation at trust boundary)',
    ('qf_internal/model_patchers/families/ltx25.py', '_VIDEO_LATENT_NDIM'): '5-D video latent tensor rank [B,C,F,H,W]',
    ('qf_internal/model_patchers/families/moss.py', '_MAX_CONTEXT_ATTN_BIASES'): 'upper bound on C-API session context_attention_biases table entries',
    ('qf_internal/model_patchers/families/moss.py', '_MAX_CONTEXT_ATTN_BIAS_LEN'): 'upper bound on per-entry context_attention_bias token length',
    ('qf_internal/model_patchers/families/moss.py', '_MAX_CONTROL_IN_CHANNELS'): 'upper bound on validated control-adapter input channels in video_embedder (input validation)',
    ('qf_internal/model_patchers/families/moss.py', '_MOSS_CONTEXT_RANK'): '3-D cross-attention conditioning tensor rank [B,seq,dim]',
    ('qf_internal/model_patchers/families/moss.py', '_MOSS_STEP_LATENT_RANK'): '4-D image/reference latent tensor rank [B,C,H,W]',
    ('qf_internal/model_patchers/families/moss.py', '_MOSS_WEIGHT_MAT_RANK'): '2-D weight matrix tensor rank [out,in] in safetensors header validation',
    ('qf_internal/model_patchers/families/moss.py', '_ROPE_SCALE_MAX'): 'maximum finite NTK RoPE scale bound mirrored from C-API',
    ('qf_internal/model_patchers/families/moss.py', '_ROPE_SCALE_MIN'): 'minimum finite non-zero NTK RoPE scale bound mirrored from C-API',
    ('qf_internal/model_patchers/session_mixin.py', '_QF_COMFY_SIDE_BASE_BYTES'): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ('qf_internal/model_patchers/session_mixin.py', '_QF_COMFY_SIDE_COND_COPIES'): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ('qf_internal/model_patchers/session_mixin.py', '_QF_COMFY_SIDE_ITEMSIZE'): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ('qf_internal/model_patchers/session_mixin.py', '_QF_COMFY_SIDE_LATENT_COPIES'): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ('qf_internal/model_patchers/session_mixin.py', '_block_cache'): "dial default = the loader input's own default (off)",
    ('qf_internal/model_patchers/session_mixin.py', '_step_cache'): "dial default = the loader input's own default (off)",
    ('qf_internal/nodes/loaders.py', '_DEFAULT_REFINE_STEPS'): 'default integer step-refinement count for loader UI widgets (UI policy, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_AAC_MAX_CHANNELS'): 'maximum AAC channel count supported by PyAV layout mapping (codec standard)',
    ('qf_internal/nodes/save_video_node.py', '_AAC_MAX_SAMPLE_RATE'): 'maximum AAC sample rate (96 kHz) for PyAV AudioResampler clamping (codec standard)',
    ('qf_internal/nodes/save_video_node.py', '_AAC_VALID_SAMPLE_RATES'): 'ISO/IEC 14496-3 standard AAC sample-rate set (8..96 kHz) for unified resampling (codec standard)',
    ('qf_internal/nodes/save_video_node.py', '_AUDIO_BITRATE_BPS'): 'AAC audio bitrate (192 kbps) for MP4 export (encoding policy, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_COLOR_CODE'): 'ITU-R BT.709 color tag enum value for MP4 muxing (container metadata standard, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_KB'): 'ITU-R BT.709 blue luma matrix coefficient for RGB-to-NV12 conversion (color-space standard, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_KG'): 'ITU-R BT.709 green luma matrix coefficient for RGB-to-NV12 conversion (color-space standard, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_KR'): 'ITU-R BT.709 red luma matrix coefficient for RGB-to-NV12 conversion (color-space standard, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_UV_MAX'): 'ITU-R BT.709 limited-range chroma upper clamp (240) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_UV_MIN'): 'ITU-R BT.709 limited-range chroma lower clamp (16) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_UV_OFF'): 'ITU-R BT.709 chroma bias offset (128.0) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_UV_SCALE'): 'ITU-R BT.709 limited-range chroma scale (224.0) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_Y_MAX'): 'ITU-R BT.709 limited-range luma upper clamp (235) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_Y_MIN'): 'ITU-R BT.709 limited-range luma lower clamp (16) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_Y_OFF'): 'ITU-R BT.709 limited-range luma offset (16.0) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_BT709_Y_SCALE'): 'ITU-R BT.709 limited-range luma scale (219.0) for 8-bit NV12 export (color-space standard)',
    ('qf_internal/nodes/save_video_node.py', '_CLI_METADATA_MAX_BYTES'): 'byte budget keeping small metadata on lossless ffmpeg CLI -metadata flags before falling back to ffmetadata file (OS argv safety policy)',
    ('qf_internal/nodes/save_video_node.py', '_CPU_YUV_SLOT_BUDGET_BYTES'): 'per-slot 56 MiB host-RAM cap (<=112 MiB double-buffered) for chunked YUV video export (host memory policy)',
    ('qf_internal/nodes/save_video_node.py', '_CPU_YUV_STRIP_WORK_BUDGET_BYTES'): '32 MiB CPU even-row strip scratch budget capping 4K/8K software YUV conversion RAM (host memory policy)',
    ('qf_internal/nodes/save_video_node.py', '_DEFAULT_CRF'): 'default H.264 constant quality factor for QuantFuncSaveVideo UI widget (UI/encoding policy)',
    ('qf_internal/nodes/save_video_node.py', '_DEFAULT_FPS'): 'default frame rate fallback when wiring raw IMAGE batches without VIDEO wrapper (UI policy)',
    ('qf_internal/nodes/save_video_node.py', '_ENCODE_MIN_TIMEOUT_SEC'): 'minimum subprocess timeout floor for ffmpeg encoding (host I/O safety policy)',
    ('qf_internal/nodes/save_video_node.py', '_ENCODE_TIMEOUT_PER_FRAME_SEC'): 'per-frame subprocess timeout allowance for ffmpeg encoding (host I/O safety policy)',
    ('qf_internal/nodes/save_video_node.py', '_FPS_DENOM_LIMIT'): 'maximum rational denominator when passing frame rate to PyAV (muxer precision policy)',
    ('qf_internal/nodes/save_video_node.py', '_FRAME_CHUNK_SIZE'): 'bounded frame-chunk size for streaming 8-bit conversion into video encoder (host memory policy)',
    ('qf_internal/nodes/save_video_node.py', '_GPU_YUV_VRAM_BUDGET_FRAC'): 'usable free-VRAM safety fraction (0.25) for adaptive GPU YUV chunk sizing (host VRAM policy)',
    ('qf_internal/nodes/save_video_node.py', '_GPU_YUV_WORK_BPP'): 'peak FP32 working bytes per pixel (40 B/px) in BT.709 YUV conversion planning (algorithmic memory bound)',
    ('qf_internal/nodes/save_video_node.py', '_HOST_RAM_SLOT_BUDGET_FRAC'): 'effective available host-RAM fraction (0.04) per staging slot in YUV chunk planning (host memory policy)',
    ('qf_internal/nodes/save_video_node.py', '_MIN_CRF'): 'minimum H.264 CRF UI widget bound (codec range, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_MIN_DIM_PX'): 'minimum frame dimension required for yuv420p video encoding (codec constraint, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_MIN_FPS'): 'minimum frame rate UI widget bound (UI policy, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_MAX_CRF'): 'maximum H.264 CRF UI widget bound (codec range, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_MAX_FPS'): 'maximum frame rate UI widget bound (UI policy, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_NVENC_MAX_DIM_PX'): 'H.264 NVENC hardware maximum width/height ceiling (4096 px) for auto-mode software fallback (hardware codec limit)',
    ('qf_internal/nodes/save_video_node.py', '_NVENC_NEG_CACHE_TTL_SEC'): 'TTL in seconds for negative h264_nvenc probe cache entries so transient GPU exhaustion self-heals (host probe policy)',
    ('qf_internal/nodes/save_video_node.py', '_NVENC_PROBE_SIZE'): 'square frame size for 1-frame h264_nvenc dry-run probe meeting hardware minimum size (host probe policy)',
    ('qf_internal/nodes/save_video_node.py', '_NVENC_PROBE_TIMEOUT_SEC'): 'timeout for 1-frame h264_nvenc capability dry-run probe (host probe policy)',
    ('qf_internal/nodes/save_video_node.py', '_NVENC_VRAM_RESERVE_BPP'): 'VRAM reserve bytes per pixel (32 B/px) for NVENC encoder session surfaces (host VRAM policy)',
    ('qf_internal/nodes/save_video_node.py', '_NV12_QUEUE_MAX'): 'bounded producer-consumer queue depth (2) for streaming NV12 chunks into ffmpeg writer (host memory policy)',
    ('qf_internal/nodes/save_video_node.py', '_PCM16_MAX_INT'): 'signed 16-bit PCM full-scale factor for temporary WAV audio muxing (PCM format constant)',
    ('qf_internal/nodes/save_video_node.py', '_POSIX_DEFAULT_UMASK'): 'temporary fallback umask probe value on POSIX systems lacking /proc/self/status (OS permission policy)',
    ('qf_internal/nodes/save_video_node.py', '_POSIX_FILE_MODE_BASE'): 'base file creation mode masked by process umask before atomic MP4 replace (OS permission policy)',
    ('qf_internal/nodes/save_video_node.py', '_PROCESS_WAIT_KILL_TIMEOUT_SEC'): 'wait timeout after killing a hung/aborted ffmpeg subprocess (host process cleanup policy)',
    ('qf_internal/nodes/save_video_node.py', '_PYAV_CHANNEL_LAYOUTS'): 'standard FFmpeg/PyAV speaker layout names indexed by audio channel count (codec standard, not a model fact)',
    ('qf_internal/nodes/save_video_node.py', '_STDERR_MAX_CAPTURE_BYTES'): 'maximum buffered ffmpeg stderr bytes retained in memory during encoding (host memory guard)',
    ('qf_internal/nodes/save_video_node.py', '_STDERR_READ_CHUNK_BYTES'): 'read chunk size when draining ffmpeg stderr pipe (host I/O policy)',
    ('qf_internal/nodes/save_video_node.py', '_STDERR_TAIL_MAX_CHARS'): 'maximum stderr tail length surfaced in ffmpeg error messages (diagnostics cap)',
    ('qf_internal/nodes/save_video_node.py', '_WRITER_JOIN_TIMEOUT_SEC'): 'join timeout (2.0 s) when shutting down background ffmpeg stdin writer thread (host process cleanup policy)',
    ('qf_internal/nodes/save_video_node.py', '_WRITER_POLL_TIMEOUT_SEC'): 'queue poll interval (0.05 s) in background ffmpeg stdin writer thread for responsive abort checks (host I/O policy)',
    ('qf_internal/nodes/utility_nodes.py', '_ESTIMATE_CACHE_MAX_ENTRIES'): 'bounded cache capacity for cold VRAM estimates (host policy, not a model fact)',
    ('qf_internal/nodes/utility_nodes.py', '_OS_PREFETCH_CHUNK_BYTES'): 'per-read chunk size for host OS page-cache prefetch (host I/O policy)',
    ('qf_internal/nodes/utility_nodes.py', '_OS_PREFETCH_MIN_BYTES'): 'minimum file size to trigger host OS page-cache prefetch (host I/O policy)',
    ('qf_internal/nodes/utility_nodes.py', '_OS_PREFETCH_RAM_RESERVE_BYTES'): 'host RAM headroom guard before OS page-cache prefetch (host memory policy)',
    ('qf_internal/nodes/utility_nodes.py', '_OS_PREFETCH_THREADS'): 'worker thread count for host OS page-cache prefetch (host I/O policy)',
    ('qf_internal/nodes/utility_nodes.py', '_SYSFS_MAX_DEPTH'): 'maximum recursion depth when walking Linux sysfs slave device links (host I/O policy)',
    ('qf_internal/nodes/utility_nodes.py', '_SYSFS_READ_MAX_BYTES'): 'upper bound on bytes read from a sysfs rotational flag file (input validation)',
    ('qf_internal/nodes/utility_nodes.py', '_SYSFS_ROTA_CACHE_MAX_ENTRIES'): 'bounded cache capacity for Linux sysfs rotational device lookups (host I/O policy)',
    ('qf_internal/runtime_policy/allowlists.py', 'MAX_REFINE_STEPS'): 'upper bound (64) on validated integer refine_steps input for loader UI widgets (input validation)',
    ('qf_internal/runtime_policy/auth_ui.py', '_BUNDLE_SYNC_CUTOFF_TS'): 'UTC cutoff timestamp for one-time stale local cache bundle sync (host cache policy)',
    ('qf_internal/runtime_policy/handle.py', '_COMFY_LOAD_MODELS_GPU_MEM_DEN'): 'integer denominator (10) for ComfyUI load_models_gpu 1.1x unloaded-weight headroom accounting (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_COMFY_LOAD_MODELS_GPU_MEM_NUM'): 'integer numerator (11) for ComfyUI load_models_gpu 1.1x unloaded-weight headroom accounting (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_LOAD_PROGRESS_TOTAL'): 'percentage scale upper bound (100) for ComfyUI ProgressBar updates (UI policy)',
    ('qf_internal/runtime_policy/handle.py', '_PARTIAL_UNLOAD_FULL_EVICT_DEN'): 'integer denominator (4) for shared 3/4 (75%) partial-unload full-eviction escalation threshold (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES'): 'minimum resident native VRAM (64 MiB) before partial-unload requests may escalate to full eviction (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_PARTIAL_UNLOAD_FULL_EVICT_NUM'): 'integer numerator (3) for shared 3/4 (75%) partial-unload full-eviction escalation threshold (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_COMFY_RESERVE_CAP_DIV'): 'denominator capping ComfyUI extra_reserved_memory floor at total_vram // 4 (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_DIT_VRAM_CAP_PCT'): 'maximum percentage of total GPU VRAM requested by DiT cross-stage eviction (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_SAFETY_MARGIN_MAX_BYTES'): 'maximum 1536 MiB engine reserve headroom for cross-stage VRAM eviction (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_SAFETY_MARGIN_MIN_BYTES'): 'minimum 512 MiB engine reserve headroom for cross-stage VRAM eviction (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_SAFETY_MARGIN_PCT'): 'percentage of total GPU VRAM used for cross-stage engine safety margin (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_STAGE_VAE_VRAM_CAP_PCT'): 'maximum percentage of total GPU VRAM requested by VAE cross-stage eviction (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_SURGICAL_MAX_YIELD_BYTES'): 'upper cap (2.0 GiB) on shared surgical tail-block offload preventing full DiT wipeout (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_SURGICAL_MIN_YIELD_BYTES'): 'minimum yield floor (256 MiB) for shared surgical tail-block offload (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_WDDM_MARGIN_1GIB_BYTES'): 'small-VRAM threshold for engine WDDM safety margin policy (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_WDDM_MARGIN_4GIB_BYTES'): '4 GiB tier threshold for engine WDDM safety margin policy (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_WDDM_MARGIN_MAX_BYTES'): 'maximum 1536 MiB WDDM safety margin on >=4 GiB GPUs (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_WDDM_MARGIN_MIN_BYTES'): 'minimum 1024 MiB WDDM safety margin on >=4 GiB GPUs (host/VRAM policy)',
    ('qf_internal/runtime_policy/handle.py', '_WDDM_MARGIN_PCT'): 'percentage of total VRAM used by engine WDDM safety margin policy (host/VRAM policy)',
    ('qf_internal/runtime_policy/refine_wire.py', 'LEGACY_FALLBACK_TOTAL_STEPS'): 'legacy <0.0.30 fallback denominator when converting refine_steps to refine_step_pct without known total_steps (wire compat policy)',
    ('qf_internal/runtime_policy/sampler_policy.py', '_MAX_UNWRAP_HOPS'): 'upper bound on wrapper chain traversal hops when unwrapping sampler functions (safety guard)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_3D_WINDOW_CHUNKS'): 'temporal chunk window multiplier for 3D video VAE activation estimation (host/VRAM policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_DECODE_2D_CHANNELS'): 'peak channel-equivalent scratch multiplier for untiled 2D Conv-ResNet VAE decode eviction planning (host/VRAM policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_DECODE_3D_CHANNELS'): 'peak channel-equivalent scratch multiplier for untiled 3D video Conv-ResNet VAE decode eviction planning (host/VRAM policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_ENCODE_2D_CHANNELS'): 'peak channel-equivalent scratch multiplier for untiled 2D Conv-ResNet VAE encode eviction planning (host/VRAM policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_ENCODE_3D_CHANNELS'): 'peak channel-equivalent scratch multiplier for untiled 3D video Conv-ResNet VAE encode eviction planning (host/VRAM policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_VIDEO_DECODE_TILE_BATCH_MULT'): 'balanced tile_batch working-set multiplier for 3D video FastVAE cross-stage decode eviction planning (host/VRAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_FP8_MAX_BLOCK_SIZE'): 'upper bound (4096) on FP8 weight_block_size and group_size matching engine classifyFp8Scale2d trust boundary',
    ('qf_internal/vae/h3_audio_vae.py', '_GEOM_CACHE_MAX_ENTRIES'): 'bounded LRU cache capacity for 3D shifted-window geometry plans (host memory policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_HEADER_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for MiniMax-H3 VAE safetensors header cache (host cache policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_HEADER_CACHE_MAX_ENTRY_BYTES'): 'single-entry byte ceiling (8 MiB) for MiniMax-H3 VAE safetensors header cache (host memory policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_HEADER_CACHE_MAX_TOTAL_BYTES'): 'total byte budget (64 MiB) for MiniMax-H3 VAE safetensors header cache (host memory policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_UNTILED_WORK_MULT'): 'peak intermediate activation multiplier over base estimate for untiled H3 VAE cross-stage eviction planning (host/VRAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_VIDEO_DECODE_WORK_MULT'): 'balanced tile_batch working-set multiplier over base estimate for H3 video VAE decode cross-stage eviction planning (host/VRAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_COMFY_QUANT_BYTES'): 'upper bound on .comfy_quant JSON tensor payload read (input validation at trust boundary)',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_FFN_CHUNK_ROWS'): 'upper bound on row-chunked FFN slice size (VRAM budget policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_QUANT_CONFIG_BYTES'): 'upper bound (16 MiB) on file-level quantization_config JSON metadata size at trust boundary',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_QUANT_CONFIG_DEPTH'): 'upper bound (16) on file-level quantization_config JSON nesting depth at trust boundary',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_SAFETENSORS_HEADER_BYTES'): 'upper bound on safetensors JSON header read (input validation)',
    ('qf_internal/vae/h3_audio_vae.py', '_MAX_TILE_BATCH'): 'upper bound on adaptive batched tile decode group size (VRAM budget policy)',
    ('qf_internal/clip/comfy_adapter.py', '_BG_VISION_RAM_SAFETY_MULT'): '4x vision weight host RAM headroom multiplier for background vision prefetch admission (host RAM policy)',
    ('qf_internal/clip/probe_config.py', '_CLIP_INSPECT_CACHE_MAX_BYTES'): '10 MiB total Python heap byte cap for bounded stat4 CLIP inspect metadata LRU (host cache policy)',
    ('qf_internal/clip/probe_config.py', '_CLIP_INSPECT_CACHE_MAX_ENTRIES'): '8-entry LRU capacity for stat4 CLIP inspect metadata cache (host cache policy)',
    ('qf_internal/model_patchers/lazy_engine.py', '_BG_PRELOAD_ACTIVE_UNLOADS'): 'process-wide active unload refcount for cross-thread bg DiT preload coordination (concurrency state, not a model fact)',
    ('qf_internal/model_patchers/lazy_engine.py', '_BG_PRELOAD_UNLOAD_EPOCH'): 'monotonic unload generation counter for bg DiT preload zero-late-publish guard (concurrency state, not a model fact)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_BG_DIT_ENC_RESERVE_CLIP_FLOOR_RATIO'): 'dimensionless proportional encode-stage reserve ratio when CLIP is already resident on device (host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_BG_DIT_ENC_RESERVE_DEFAULT_RATIO'): 'dimensionless proportional encode-stage reserve ratio for non-multimodal DiT bg preload admission (host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_BG_DIT_ENC_RESERVE_MULTIMODAL_RATIO'): 'dimensionless proportional encode-stage reserve ratio for multimodal DiT bg preload admission (host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_BG_DIT_FAST_STAT_MULT'): 'dimensionless file-size multiplier (1.15x) for sub-millisecond main-thread bg DiT preload cold estimate (host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_BG_DIT_PRELOAD_DEFAULT_JOIN_TIMEOUT_SEC'): '15.0s bounded thread join timeout for background DiT preload cancellation during cold loads (lifecycle policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_ALPHA_LINUX'): 'dimensionless continuous Linux VRAM co-residency occupancy cap ratio (0.88; host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_ALPHA_UNK_LINUX'): 'dimensionless continuous Linux unknown-next-stage VRAM co-residency cap ratio (0.50; host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_ALPHA_UNK_WDDM'): 'dimensionless continuous Windows WDDM unknown-next-stage VRAM co-residency cap ratio (0.45; host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_ALPHA_WDDM'): 'dimensionless continuous Windows WDDM VRAM co-residency occupancy cap ratio (0.82; host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_BETA_UNK'): 'dimensionless continuous unknown-next-stage candidate-to-total-VRAM ratio cap (0.025; host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_K_RAM_LINUX'): 'dimensionless continuous Linux host-RAM admission multiplier over candidate size (1.25; host RAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_K_RAM_WDDM'): 'dimensionless continuous Windows WDDM host-RAM admission multiplier over candidate size (1.50; host RAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_RHO_RAM_LINUX'): 'dimensionless continuous Linux post-admission host-RAM reserve fraction (0.10; host RAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_CO_RES_RHO_RAM_WDDM'): 'dimensionless continuous Windows WDDM post-admission host-RAM reserve fraction (0.15; host RAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_ESTIMATE_OBJECT_BYTES_DEPTH_EXCEEDED_FLOOR'): '10 MiB fail-closed floor returned when deep Python object byte estimator hits max_depth truncation (host cache policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_LARGE_VRAM_POLICY_MIB_SHIFT'): 'bit-shift exponent (20) converting MiB budgets to bytes (unit conversion, not a model fact)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_STANDALONE_UPSCALER_DEFAULT_BYTES'): 'nominal 700 MiB candidate size for standalone latent upscaler unknown-next-stage co-residency check (host VRAM policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_BETA_UNK'): 'dimensionless unknown-next-stage candidate-to-total-VRAM ratio cap (0.02) decoupling tiny torch warmup from 700 MiB upscaler residency so 16G/24G GPUs admit while 6G/8G/12G remain guarded (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_BF16_MIN_SM_MAJOR'): 'CUDA SM major version >=8 threshold for native BF16 warmup dtype selection (hardware capability policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_CH'): 'aligned 16-channel synthetic Conv1d/ConvTranspose1d warmup width (<2 MiB peak) for one-shot cuDNN engine-family warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DILATION'): 'dilation 3 for synthetic dilated Conv1d warmup exercising cuDNN dilated 1D engine family (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DIL_KERNEL'): '3-tap kernel for synthetic dilated Conv1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DIL_PAD'): 'padding 3 for synthetic dilated Conv1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DW_KERNEL'): '12-tap kernel for synthetic depthwise Conv1d/ConvTranspose1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DW_PAD'): 'replicate padding 5 for synthetic depthwise Conv1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_DW_STRIDE'): 'stride 2 for synthetic depthwise Conv1d/ConvTranspose1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_LEN'): 'tiny 32-sample synthetic Conv1d/ConvTranspose1d warmup length (<2 MiB peak) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_STD_KERNEL'): '7-tap kernel for synthetic standard Conv1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV1D_STD_PAD'): 'padding 3 for synthetic standard Conv1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV2D_HW'): 'tiny 8x8 spatial synthetic Conv2d warmup tensor size (<4 KiB) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV3D_CH'): 'tiny 4-channel synthetic Conv3d warmup tensor size (<1 MiB) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV3D_HW'): 'tiny 4x4 spatial synthetic Conv3d warmup tensor size (<1 MiB) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV3D_T'): 'tiny 2-frame temporal synthetic Conv3d warmup tensor size (<1 MiB) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV_KERNEL'): 'tiny 3-tap synthetic Conv2d kernel size (<4 KiB) for one-shot cuDNN cold-start warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV_T1D_NP2_KERNEL'): '9-tap non-power-of-2 kernel for synthetic ConvTranspose1d warmup exercising cuDNN upsampling family (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV_T1D_NP2_PAD'): 'padding 2 for synthetic non-power-of-2 ConvTranspose1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_CONV_T1D_NP2_STRIDE'): 'stride 5 for synthetic non-power-of-2 ConvTranspose1d warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_DEFAULT_JOIN_TIMEOUT_SEC'): '5.0s bounded thread join timeout for async torch warmup cancellation (lifecycle policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_MATMUL_DIM'): 'tiny 16x16 synthetic Matmul/SDPA head dimension (<1 MiB) for one-shot cuBLASLt/SDPA warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_SDPA_SEQ'): 'tiny 8-token synthetic SDPA sequence length (<1 MiB) for one-shot SDPA backend warmup (runtime init policy)',
    ('qf_internal/runtime_policy/cuda_warmup.py', '_TORCH_WARMUP_WORKSPACE_ESTIMATE_BYTES'): 'nominal 250 MiB transient workspace byte estimate for one-shot async PyTorch cuBLASLt/cuDNN warmup co-residency check (runtime init policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_REJECT_CACHE_MAX_ENTRIES'): '4-entry bounded LRU capacity for rejected/unsupported FastVAE specs separate from valid 16-entry cache (host cache policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_SPEC_CACHE_MAX_BYTES'): '10 MiB total Python heap byte cap for bounded stat4 FastVAE spec LRU (host cache policy)',
    ('qf_internal/vae/fast_vae_core.py', '_FAST_VAE_SPEC_CACHE_MAX_ENTRIES'): '16-entry LRU capacity for stat4 FastVAE checkpoint spec cache (host cache policy)',
    ('qf_internal/vae/fast_vae_core.py', '_LTX25_MAX_STAT_ABS'): 'IEEE-754 FP16 max finite magnitude guarding LTX-2.5 per_channel_statistics against FP16 overflow to Inf/NaN (numerical safety policy)',
    ('qf_internal/vae/fast_vae_core.py', '_LTX25_MIN_STAT_STD'): 'minimum safe std floor guarding LTX-2.5 per_channel_statistics against FP16 underflow/division-by-zero (numerical safety policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_SPEC_CACHE_MAX_BYTES'): '10 MiB total Python heap byte cap for bounded stat4 H3 VAE spec LRU (host cache policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_H3_VAE_SPEC_CACHE_MAX_ENTRIES'): '16-entry LRU capacity for stat4 H3 VAE checkpoint spec cache (host cache policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_MIN_FFN_CHUNK_ROWS'): 'lower bound on row-chunked FFN slice size (VRAM budget policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_SEALED_H3_VALID_RATIOS'): 'sealed H3 VAE temporal ratio validation set (1=image, 4=video) at metadata trust boundary',
    ('qf_internal/vae/h3_audio_vae.py', '_SPATIAL_OVERLAP_LATENT_DEFAULT'): 'default spatial overlap in latent cells for OOM tiling fallback (tiling policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VAE_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for hot native VAE engine handle cache (host/VRAM lifecycle policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VAE_ESTIMATE_CACHE_MAX_ENTRIES'): 'bounded FIFO capacity for cold native VAE VRAM estimate cache (host cache policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VAE_MRU_MIN_HOST_RAM_HEADROOM_BYTES'): 'minimum 2 GiB host RAM headroom required to retain 1 passive-GC MRU warm native VAE handle under VRAM pressure (host RAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VRAM_BUDGET_FRAC'): 'usable free-VRAM safety fraction for adaptive batch planning (host VRAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VRAM_HEADROOM_MAX_BYTES'): 'maximum VRAM headroom reserve before adaptive chunk sizing (host VRAM policy)',
    ('qf_internal/vae/h3_audio_vae.py', '_VRAM_HEADROOM_MIN_BYTES'): 'minimum VRAM headroom reserve before adaptive chunk sizing (host VRAM policy)',
    ('qf_internal/vae/tile_algebra.py', 'EMERGENCY_TILE_TARGET_PX'): 'target 256px spatial tile dimension for VAE OOM emergency fallback (derived as max(8, 256 // spatial_ratio); host VRAM policy)',
    ('qf_internal/vae/tile_algebra.py', 'MIN_EMERGENCY_TILE_LATENT'): 'minimum latent tile floor (8 latent units) for VAE OOM emergency fallback (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', 'DEFAULT_CHUNK_FRAMES'): 'temporal chunking window length for host/VRAM headroom policy (not a model fact)',
    ('qf_internal/vsr/h3_upscaler.py', 'SHARPNESS_DEFAULT'): 'UI default sharpness tier for neural latent upscaler (not a model fact)',
    ('qf_internal/vsr/h3_upscaler.py', 'SHARPNESS_MAX'): 'UI maximum sharpness tier for neural latent upscaler (not a model fact)',
    ('qf_internal/vsr/h3_upscaler.py', 'SHARPNESS_MIN'): 'UI minimum sharpness tier for neural latent upscaler (not a model fact)',
    ('qf_internal/vsr/h3_upscaler.py', '_MAX_MODEL_CACHE_ENTRIES'): 'single-slot CPU cache capacity policy for neural latent upscaler',
    ('qf_internal/vsr/h3_upscaler.py', '_MAX_SAFETENSORS_HEADER_BYTES'): 'upper bound on safetensors JSON header read (input validation)',
    ('qf_internal/vsr/h3_upscaler.py', '_NATIVE_UPSCALER_CACHE_MAX_ENTRIES'): 'bounded LRU capacity for hot native H3 latent upscaler engine handle cache (host/VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_MAX_ACT_BYTES'): 'single-tile activation cap for surgical DiT tail-block yield before P4a upscaler (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_MAX_TILE_HW'): 'spatial tile pixel cap for surgical DiT tail-block yield estimation (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_MAX_YIELD_BYTES'): 'upper cap on surgical DiT tail-block offload preventing full DiT wipeout (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_MIN_ACT_BYTES'): 'activation floor for surgical DiT tail-block yield before P4a upscaler (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_MIN_YIELD_BYTES'): 'minimum yield floor for surgical DiT tail-block offload (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_SAFETY_BYTES'): '1.0 GiB safety headroom for surgical DiT tail-block yield before P4a upscaler (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_TILE_T'): 'temporal slice cap for single-tile activation estimate in surgical DiT tail-block yield (host VRAM policy)',
    ('qf_internal/vsr/h3_upscaler.py', '_UPSCALER_SURGICAL_WEIGHT_BYTES_BF16'): 'baseline ~0.68 GiB BF16 weight reserve for surgical DiT tail-block yield (host VRAM policy)',
    ('qf_internal/vsr/kandinsky_sr.py', '_FEATHER_MIN_WEIGHT'): 'minimum non-zero weight floor for narrow-band raised-cosine VSR tile feathering (numerical safety policy)',
    ('qf_log_level.py', 'LOG_LEVELS'): "the engine's log scale for qf_set_log_level (C API), not a model fact",
    ('qf_ltx_ancestral_audio_fix.py', '_RES_MULTISTEP_DEGENERATE_H'): 'degenerate step-size floor in log-sigma space triggering safe Euler fallback in deterministic res_multistep (numerical safety policy)',
    ('qf_ltx_ancestral_audio_fix.py', '_RES_MULTISTEP_MIN_STEP_RATIO'): 'minimum |h_prev/h| ratio before falling back to Euler in deterministic LTX-2.5 res_multistep solver (numerical stability policy)',
    ('qf_ltx_ancestral_audio_fix.py', '_RES_MULTISTEP_SMALL_H'): 'Taylor-expansion switch threshold for phi1/phi2 in deterministic res_multistep solver (numerical stability policy)',
    ('qf_sol.py', '_MIN_SPARSE_STEPS_BEFORE_TAIL'): 'minimum dense-head + sparse-body steps before adding a dense tail step',
    ('qf_sol.py', '_SHORT_SCHEDULE_MAX_STEPS'): 'short-schedule step threshold for sparse-attention plan_interval=1 policy',
    ('qf_sol.py', 'min_tokens'): 'UI/protocol default for sparse-attention options (not a model fact)',
    ('qf_video_resolution.py', 'ASPECT_RATIO_SPECS'): 'UI aspect-ratio dropdown labels and canonical ratio pairs (not a model fact)',
    ('qf_video_resolution.py', 'MIN_OUTPUT_DIM'): 'UI minimum output dimension floor for universal video resolution presets',
    ('qf_video_resolution.py', 'OUTPUT_MULTIPLE'): 'universal 64px output alignment grid for video resolution presets (not a single model fact)',
    ('qf_video_resolution.py', 'RESOLUTION_TIER_PIXELS'): 'UI constant-area resolution tier pixel targets (320p/480p/720p/768p/1080p, not a model fact)',
    ('qf_video_resolution.py', 'STAGE1_MULTIPLE'): 'universal 32px Stage 1 alignment grid for two-stage video resolution presets',
    ('qf_video_resolution.py', 'UPSCALE_RATIO_DEFAULT'): 'UI default Stage 1->2 upscale_ratio widget value',
    ('qf_video_resolution.py', 'UPSCALE_RATIO_MAX'): 'UI maximum bound for Stage 1->2 upscale_ratio widget',
    ('qf_video_resolution.py', 'UPSCALE_RATIO_MIN'): 'UI minimum bound for Stage 1->2 upscale_ratio widget',
    ('qf_video_resolution.py', 'UPSCALE_RATIO_STEP'): 'UI step increment for Stage 1->2 upscale_ratio widget',
}

def _num(node):
    """The number a node writes down: a literal, its negation, or a literal wrapped in int()/float()."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _num(node.operand)
        return None if v is None else -v
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("int", "float")
            and len(node.args) == 1 and not node.keywords):
        return _num(node.args[0])
    return None


def _numeric(node):
    """True for a number, a tuple/list/set of numbers, arithmetic on numbers, or a dict with a numeric key or value."""
    if _num(node) is not None:
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return bool(node.elts) and all(_numeric(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return any(k is not None and _numeric(k) for k in node.keys) or any(_numeric(v) for v in node.values)
    if isinstance(node, ast.BinOp):
        return _numeric(node.left) and _numeric(node.right)
    return False


def production_files():
    out = [os.path.basename(f) for f in glob.glob(os.path.join(PLUGIN, "*.py"))]
    internal_dir = os.path.join(PLUGIN, "qf_internal")
    if os.path.isdir(internal_dir):
        for root, _, files in os.walk(internal_dir):
            for fn in files:
                if fn.endswith(".py"):
                    rel = os.path.relpath(os.path.join(root, fn), PLUGIN).replace(os.sep, "/")
                    out.append(rel)
    return sorted(out)


def named_constants():
    found = set()
    for rel in production_files():
        tree = ast.parse(open(os.path.join(PLUGIN, rel), encoding="utf-8").read())
        bodies = [tree.body] + [c.body for c in ast.walk(tree) if isinstance(c, ast.ClassDef)]
        for body in bodies:
            for n in body:
                if isinstance(n, ast.Assign) and _numeric(n.value):
                    for t in n.targets:
                        name = getattr(t, "id", None) or getattr(t, "attr", None)
                        if name:
                            found.add((rel, name, n.lineno))
                elif isinstance(n, ast.AnnAssign) and n.value is not None and _numeric(n.value):
                    name = getattr(n.target, "id", None)
                    if name:
                        found.add((rel, name, n.lineno))
    return found


def _is_ctypes_array_length(binop):
    side = binop.left if _num(binop.right) is not None else binop.right
    return isinstance(side, ast.Attribute) and isinstance(side.value, ast.Name) and side.value.id == "ctypes"


def _is_rank(node):
    """A tensor-rank expression: x.ndim, x.dim(), getattr(x, "ndim", ...), len(x.shape), len(<...dims/shape name>)."""
    if isinstance(node, ast.Attribute) and node.attr == "ndim":
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dim" and not node.args:
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) >= 1:
        if node.func.id == "getattr" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) \
                and node.args[1].value == "ndim":
            return True
        if node.func.id == "len":
            a = node.args[0]
            return (isinstance(a, ast.Attribute) and a.attr == "shape") or \
                (isinstance(a, ast.Name) and ("dims" in a.id or "shape" in a.id))
    return False


def _big(node):
    v = _num(node)
    return v is not None and abs(v) >= 3


def written_down_factors():
    hits = []
    for rel in production_files():
        if not (
            (rel.startswith("qf_") and rel.endswith("_modelpatcher.py"))
            or rel.startswith("qf_internal/model_patchers/")
            or rel == "qf_internal/vsr/kandinsky_sr.py"
        ):
            continue
        tree = ast.parse(open(os.path.join(PLUGIN, rel), encoding="utf-8").read())
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            where = f"{rel}:{{}} {fn.name}()"
            for d in [d for d in fn.args.defaults + fn.args.kw_defaults if d is not None and _big(d)]:
                hits.append(f"{where.format(fn.lineno)}: default argument {_num(d)}")
            for n in ast.walk(fn):
                if isinstance(n, ast.BinOp) and isinstance(
                        n.op, (ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Add, ast.Sub)):
                    for side in (n.left, n.right):
                        if _big(side) and not _is_ctypes_array_length(n):
                            hits.append(f"{where.format(n.lineno)}: {type(n.op).__name__} {_num(side)}")
                elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None and _big(n.value):
                    hits.append(f"{where.format(n.lineno)}: assigns {_num(n.value)}")
                elif isinstance(n, ast.Compare):
                    ops = [n.left] + n.comparators
                    for i, o in enumerate(ops):
                        if _big(o) and not any(_is_rank(x) for j, x in enumerate(ops) if j != i):
                            hits.append(f"{where.format(n.lineno)}: compares with {_num(o)}")
    return hits


def main():
    bad = 0
    found = named_constants()
    unlisted = sorted((rel, name, line) for rel, name, line in found if (rel, name) not in ALLOWED)
    stale = sorted(k for k in ALLOWED if k not in {(rel, name) for rel, name, _ in found})
    for rel, name, line in unlisted:
        print(f"  FAIL R1 {rel}:{line} {name}: a written-down number. Derive it from the graph, the model's comfy config "
              f"or the checkpoint, or list it in ALLOWED with the reason it is not a model fact")
    for rel, name in stale:
        print(f"  FAIL R1 {rel} {name}: listed in ALLOWED but no longer in the code - remove the entry")
    bad += len(unlisted) + len(stale)
    print(f"  {'PASS' if not unlisted and not stale else 'FAIL'} R1 {len(found)} named numeric constants, each must be "
          f"listed with a reason ({sum(1 for v in ALLOWED.values() if v.startswith('PENDING'))} PENDING)")
    factors = written_down_factors()
    for h in factors:
        print(f"  FAIL R2 {h}: a written-down number in a family module; read it from the model or the tensors")
    bad += len(factors)
    print(f"  {'PASS' if not factors else 'FAIL'} R2 no written-down number in the family modules' functions")
    # the rules can fail: every planted form is caught, and a tensor-rank check is not
    r1_forms = ("_X = 16", "_X = int(16)", "_X = float(24)", "_X = {'s': 16}", "_X = (32, 8)")
    planted_r1 = all(_numeric(ast.parse(f).body[0].value) for f in r1_forms)
    rank_ok = _is_rank(ast.parse("x.ndim").body[0].value) and not _is_rank(ast.parse("x.shape[-1]").body[0].value)
    ok = planted_r1 and rank_ok
    print(f"  {'PASS' if ok else 'FAIL'} the rules see each planted constant form and tell a rank check from a size")
    bad += 0 if ok else 1
    print(f"NO_HARDCODED_VALUES: {'PASS' if bad == 0 else f'FAIL ({bad})'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
