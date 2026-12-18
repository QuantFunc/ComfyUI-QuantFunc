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
    ("__init__.py", "_MAX_LORA_HEADER_BYTES"): "upper bound on safetensors JSON header read (input validation)",
    ("__init__.py", "_ESTIMATE_CACHE_MAX_ENTRIES"): "bounded cache capacity for cold VRAM estimates (host policy, not a model fact)",
    ("__init__.py", "_OS_PREFETCH_MIN_BYTES"): "minimum file size to trigger host OS page-cache prefetch (host I/O policy)",
    ("__init__.py", "_OS_PREFETCH_RAM_RESERVE_BYTES"): "host RAM headroom guard before OS page-cache prefetch (host memory policy)",
    ("__init__.py", "_OS_PREFETCH_CHUNK_BYTES"): "per-read chunk size for host OS page-cache prefetch (host I/O policy)",
    ("__init__.py", "_OS_PREFETCH_THREADS"): "worker thread count for host OS page-cache prefetch (host I/O policy)",
    ("__init__.py", "_SYSFS_MAX_DEPTH"): "maximum recursion depth when walking Linux sysfs slave device links (host I/O policy)",
    ("__init__.py", "_SYSFS_READ_MAX_BYTES"): "upper bound on bytes read from a sysfs rotational flag file (input validation)",
    ("__init__.py", "_SYSFS_ROTA_CACHE_MAX_ENTRIES"): "bounded cache capacity for Linux sysfs rotational device lookups (host I/O policy)",
    ("__init__.py", "_DEFAULT_REFINE_STEPS"): "default integer step-refinement count for loader UI widgets (UI policy, not a model fact)",
    ("qf_api_key.py", "_REF_HEX"): "length of the reference token this process issues (its own format)",
    ("qf_api_key.py", "_MAX_FIELD"): "upper bound on the POSTed field (input validation at a trust boundary)",
    ("qf_api_key.py", "_GUIDANCE_URL_MAX_LEN"): "upper bound on official guidance URL length (input validation at a trust boundary)",
    ("qf_api_key.py", "_GUIDANCE_CODE_DEFAULTS"): "HTTP status and UI guidance defaults for standard auth error codes (not a model fact)",
    **{("qf_capi.py", n): _ABI for n in (
        "QF_OK", "QF_ERR_INVALID_ARG", "QF_ERR_BACKEND", "QF_ERR_OOM", "QF_ERR_IO",
        "QF_ERR_INTERNAL", "QF_ERR_BUSY", "QF_ERR_AUTH", "QF_ERR_UNSUPPORTED",
        "QF_DTYPE_FP32", "QF_DTYPE_FP16", "QF_DTYPE_BF16", "QF_DTYPE_INT8", "QF_DTYPE_INT32",
        "QF_DTYPE_FP8_E4M3", "QF_DTYPE_INT4_PACKED", "QF_DTYPE_E2M1_PACKED",
        "QF_ATTN_CAP_FP16", "QF_ATTN_CAP_INT8", "QF_ATTN_CAP_INT4",
        "QF_MAX_STEP_REFS", "QF_UINT64_MAX",
        "QF_ENHANCE_PLAN_FLAG_ALIGN_ROLL",
        "QF_ENHANCE_PLAN_FLAG_V2_TRACKER",
        "QF_ENHANCE_PLAN_FLAGS_KNOWN_MASK",
        "QF_ENHANCE_CROP_FLAG_HQ_RESAMPLE",
        "QF_ENHANCE_CROP_FLAG_SRC_IS_DEV",
        "QF_ENHANCE_CROP_FLAG_OUT_IS_DEV",
        "QF_ENHANCE_CROP_FLAG_FORCE_HOST",
        "QF_ENHANCE_CROP_FLAGS_KNOWN_MASK",
        "QF_ENHANCE_STITCH_FLAG_ELLIPSE_MASK",
        "QF_ENHANCE_STITCH_FLAG_FULL_CROP_MASK",
        "QF_ENHANCE_STITCH_FLAG_ENABLE_DESHINE",
        "QF_ENHANCE_STITCH_FLAG_HQ_RESAMPLE",
        "QF_ENHANCE_STITCH_FLAG_OKLAB_COLOR_MATCH",
        "QF_ENHANCE_STITCH_FLAG_CANVAS_FEATHER_CORE",
        "QF_ENHANCE_STITCH_FLAG_ANATOMICAL_5PT_MASK",
        "QF_ENHANCE_STITCH_FLAGS_KNOWN_MASK",
        "QF_ENHANCE_STITCH_FLAG_BASE_IS_DEV",
        "QF_ENHANCE_STITCH_FLAG_REFINED_IS_DEV",
        "QF_ENHANCE_STITCH_FLAG_CROPS_IS_DEV",
        "QF_ENHANCE_STITCH_FLAG_OUT_IS_DEV",
        "QF_ENHANCE_STITCH_FLAG_FORCE_HOST",
        "QF_ENHANCE_PROGRESSIVE_MODE_SOLVE_SIGMAS",
        "QF_ENHANCE_PROGRESSIVE_MODE_HANDOFF_AV",
        "QF_ENHANCE_CURVE_SIMPLE",
        "QF_ENHANCE_CURVE_CURVED_4STEP",
        "QF_ENHANCE_CURVE_FLEX_STD",
        "QF_ENHANCE_CURVE_FLEX_SHARP",
        "QF_ENHANCE_CURVE_OPENH3_REGEN",
        "QF_ENHANCE_CURVE_OPENH3_REGEN_IC",
        "QF_ENHANCE_CURVE_PSSR_FLOW",
        "QF_ENHANCE_PROG_FLAG_FREEZE_AUDIO",
        "QF_VAE_LAYOUT_BCTHW",
        "QF_VAE_LAYOUT_BTHWC",
        "QF_VAE_COLOR_RAW",
        "QF_VAE_COLOR_RGB_01",
        "QF_VAE_FLAG_APPLY_LATENT_DENORM",
        "QF_VAE_FLAG_LATENT_IS_HOST",
        "QF_VAE_FLAG_OUTPUT_IS_HOST",
        "QF_DTYPE_UINT8",
        "QF_AUDIO_VAE_FLAG_INPUT_IS_HOST",
        "QF_AUDIO_VAE_FLAG_OUTPUT_IS_HOST",
        "QF_AUDIO_VAE_FLAGS_KNOWN_MASK",
        "QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST",
        "QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST",
        "QF_AUDIO_VAE_EX_FLAGS_KNOWN_MASK",
        "QF_UPSCALER_FLAG_INPUT_IS_HOST",
        "QF_UPSCALER_FLAG_OUTPUT_IS_HOST",
        "QF_UPSCALER_FLAGS_KNOWN_MASK",
        "QF_VSR_POST_OP_LANCZOS4_RESIZE",
        "QF_VSR_POST_OP_STATIC_LATENT_STABILIZE",
        "QF_VSR_POST_OP_TEMPORAL_BLEND_AFFINE",
        "QF_VSR_POST_OP_YUV_FFT_DETAIL_FUSE",
        "QF_VSR_POST_FLAG_INPUT_IS_HOST",
        "QF_VSR_POST_FLAG_OUTPUT_IS_HOST",
        "QF_VSR_POST_FLAGS_KNOWN_MASK",
        "QF_VSR_POST_MAX_ELEMENTS",
        "QF_VSR_STEP_FLAG_COND_IS_HOST",
        "QF_VSR_STEP_FLAG_RESET_CACHE",
        "QF_VSR_STEP_FLAG_USE_NEG_COND",
        "QF_VSR_STEP_FLAGS_KNOWN_MASK",
        "QF_VAE_COND_FLAG_IS_HOST",
        "QF_VAE_COND_FLAG_RESET_STREAM_MEM",
        "QF_VAE_COND_FLAG_STREAM_CONTINUE",
        "QF_VAE_COND_FLAGS_KNOWN_MASK",
        "QF_VSR_COLOR_NONE",
        "QF_VSR_COLOR_WAVELET",
        "QF_VSR_COLOR_LAB",
        "QF_VSR_COLOR_OKLAB",
        "QF_VSR_COLOR_ADAIN",
        "QF_VSR_COLOR_FLAG_SRC_IS_HOST",
        "QF_VSR_COLOR_FLAG_REF_IS_HOST",
        "QF_VSR_COLOR_FLAG_DST_IS_HOST",
        "QF_VSR_COLOR_FLAG_LAYOUT_BTHWC",
        "QF_VSR_COLOR_FLAGS_KNOWN_MASK",
        "QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD",
        "QF_UPSCALE_TILE_FLAGS_KNOWN_MASK",
        "QF_UPSCALE_MAX_PLANNED_TILES",
        "QF_ENHANCE_FLOW_LOCK_FLAG_FORCE_HOST",
        "QF_ENHANCE_FLOW_LOCK_FLAG_FB_CONSISTENCY",
        "QF_ENHANCE_FLOW_LOCK_FLAG_SRC_IS_HOST",
        "QF_ENHANCE_FLOW_LOCK_FLAG_REFINED_IS_HOST",
        "QF_ENHANCE_FLOW_LOCK_FLAG_OUT_IS_HOST",
        "QF_ENHANCE_FLOW_LOCK_FLAG_WEIGHTS_IS_HOST",
        "QF_ENHANCE_FLOW_LOCK_FLAGS_KNOWN_MASK",
        "QF_MAX_REPORTED_GPUS",
        "QF_CLIP_ATTN_AUTO",
        "QF_CLIP_ATTN_INT8",
        "QF_CLIP_ATTN_FP16",
        "QF_CLIP_ATTN_INT4",
        "QF_CLIP_SPARSE_OFF",
        "QF_CLIP_SPARSE_BALANCED",
        "QF_CLIP_SPARSE_FAST",
        "QF_CLIP_FMT_UNKNOWN",
        "QF_CLIP_FMT_NVFP4",
        "QF_CLIP_FMT_INT8_CONVROT",
        "QF_CLIP_FMT_A8W4",
        "QF_CLIP_ARCH_UNKNOWN",
        "QF_CLIP_ARCH_QWEN3",
        "QF_CLIP_ARCH_QWEN25_VL",
        "QF_CLIP_ARCH_MISTRAL",
        "QF_CLIP_ARCH_LLAMA",
        "QF_CLIP_ARCH_GEMMA4",
        "QF_CLIP_ARCH_UMT5",
        "QF_CLIP_ARCH_GEMMA3",
        "QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM",
        "QF_CLIP_CFG_FLAG_KNOWN_MASK",
        "QF_CLIP_FLAG_FINAL_NORM_TAPS",
        "QF_CLIP_FLAG_OUTPUT_FP32",
        "QF_CLIP_FLAG_RETURN_POOLED",
        "QF_CLIP_FLAG_FORCE_DENSE",
        "QF_CLIP_FLAG_HAS_MROPE_3D",
        "QF_CLIP_FLAG_OUTPUT_ALL_STACK",
        "QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD",
        "QF_CLIP_FLAG_KNOWN_MASK")},
    ("qf_engine.py", "_LOG_INFO"): _ABI,
    **{("qf_engine.py", n): _ABI for n in (
        "QF_ERR_CANCELLED",
        "_QF_DTYPE_UINT8",
        "_QF_VAE_LAYOUT_BCTHW", "_QF_VAE_LAYOUT_BTHWC",
        "_QF_VAE_COLOR_RAW", "_QF_VAE_COLOR_RGB_01", "_QF_VAE_COLOR_RGB_U8", "_QF_VAE_COLOR_RGB_NEG1_1",
        "_QF_VAE_TEMPORAL_AUTO", "_QF_VAE_TEMPORAL_SOL_ALIGNED", "_QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS",
        "_QF_VAE_FLAG_APPLY_LATENT_DENORM", "_QF_VAE_FLAG_LATENT_IS_HOST",
        "_QF_VAE_FLAG_OUTPUT_IS_HOST", "_QF_VAE_FLAG_STILL_FRAME_SINGLE",
        "_QF_VAE_FLAG_FIRST_FRAME_DWD", "_QF_VAE_FLAGS_KNOWN_MASK",
        "_QF_VAE_ENC_FLAG_APPLY_LATENT_NORM", "_QF_VAE_ENC_FLAG_PIXELS_IS_HOST",
        "_QF_VAE_ENC_FLAG_OUTPUT_IS_HOST", "_QF_VAE_ENC_FLAG_RETURN_MOMENTS",
        "_QF_VAE_ENC_FLAGS_KNOWN_MASK")},
    **{("qf_engine.py", n): "ELF / dlinfo format constant (the library-file format, not a model fact)"
       for n in ("_SHT_DYNAMIC", "_DT_NULL", "_DT_NEEDED", "_RTLD_DI_LINKMAP")},
    ("qf_engine.py", "_CONSUMER_SMS"): "QuantFunc PC Engine supported consumer GPU SM set (O6 product scope)",
    ("qf_engine.py", "_MIN_NATIVE_BF16_SM"): "minimum NVIDIA compute capability (SM80) with native BF16 Tensor Cores (hardware capability, not a model fact)",
    ("qf_engine.py", "_MIN_ENGINE_VERSION_COND_SELECT"): "minimum QuantFunc PC Engine version required for condition selection and LoRA scope",
    ("qf_engine.py", "_MIN_ENGINE_VERSION_AUDIO_COND_SELECT"): "minimum QuantFunc PC Engine version required for audio reference condition selection and ref_audio_only LoRA scope",
    ("qf_engine.py", "_MIN_ENGINE_VERSION_FAST_VAE"): "minimum QuantFunc PC Engine version required for universal Fast VAE encode/decode API",
    ("qf_engine.py", "_MIN_ENGINE_VERSION_DUAL_XFM"): "minimum QuantFunc PC Engine version required for dual-transformer weight handoff",
    ("qf_engine.py", "_MIN_ENGINE_VERSION_V028"): "minimum QuantFunc PC Engine version required for v0.0.28 ABI v17 capabilities",
    ("qf_engine.py", "_TARGET_KERNEL_PLUGIN_ABI"): "target kernel plugin ABI version (17) expected by v0.0.28 engine",
    ("qf_engine.py", "_LEGACY_PLACEHOLDER_VERSION"): "sentinel legacy version tuple assigned to historical *-pc placeholder strings (<= 0.0.25)",
    ("qf_engine.py", "_ENGINE_PLATFORMS"): "the published release layout (CUDA major -> engine library file name)",
    ("qf_engine.py", "_ENGINE_SETS_SCHEMA"): "schema version of the published engine sets.json",
    ("qf_engine.py", "_ENGINE_VERIFY_SCHEMA_MAX"): "newest verify.json schema this plugin reads",
    ("qf_engine.py", "_ENGINE_HTTP_TIMEOUT_S"): "network timeout of the engine download",
    ("qf_engine.py", "_REMOTE_MANIFEST_MAX_BYTES"): "maximum decoded remote engine manifest size cap (256 KiB, trust-boundary OOM/DoS guard)",
    ("qf_engine.py", "_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES"): "maximum remote signed manifest envelope size cap (384 KiB, trust-boundary OOM/DoS guard)",
    ("qf_engine.py", "_ENGINE_DOWNLOAD_MAX_ATTEMPTS"): "maximum HTTPS download attempts with Range 206 resume and exponential backoff (transport policy)",
    ("qf_engine.py", "_ENGINE_DEVICE"): "default CUDA device index (0) used by engine resolution and manual install_engine()",
    ("qf_engine.py", "_LOAD_PROGRESS_TOTAL"): "percentage scale upper bound (100) for ComfyUI ProgressBar updates (UI policy)",
    ("qf_engine.py", "_WDDM_MARGIN_1GIB_BYTES"): "small-VRAM threshold for engine WDDM safety margin policy (host/VRAM policy)",
    ("qf_engine.py", "_WDDM_MARGIN_4GIB_BYTES"): "4 GiB tier threshold for engine WDDM safety margin policy (host/VRAM policy)",
    ("qf_engine.py", "_WDDM_MARGIN_MIN_BYTES"): "minimum 1024 MiB WDDM safety margin on >=4 GiB GPUs (host/VRAM policy)",
    ("qf_engine.py", "_WDDM_MARGIN_MAX_BYTES"): "maximum 1536 MiB WDDM safety margin on >=4 GiB GPUs (host/VRAM policy)",
    ("qf_engine.py", "_WDDM_MARGIN_PCT"): "percentage of total VRAM used by engine WDDM safety margin policy (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_DIT_VRAM_CAP_PCT"): "maximum percentage of total GPU VRAM requested by DiT cross-stage eviction (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_VAE_VRAM_CAP_PCT"): "maximum percentage of total GPU VRAM requested by VAE cross-stage eviction (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_SAFETY_MARGIN_MIN_BYTES"): "minimum 512 MiB engine reserve headroom for cross-stage VRAM eviction (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_SAFETY_MARGIN_MAX_BYTES"): "maximum 1536 MiB engine reserve headroom for cross-stage VRAM eviction (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_SAFETY_MARGIN_PCT"): "percentage of total GPU VRAM used for cross-stage engine safety margin (host/VRAM policy)",
    ("qf_engine.py", "_STAGE_COMFY_RESERVE_CAP_DIV"): "denominator capping ComfyUI extra_reserved_memory floor at total_vram // 4 (host/VRAM policy)",
    ("qf_engine.py", "_BUNDLE_SYNC_CUTOFF_TS"): "UTC cutoff timestamp for one-time stale local cache bundle sync (host cache policy)",
    ("qf_engine.py", "MAX_REFINE_STEPS"): "upper bound (64) on validated integer refine_steps input for loader UI widgets (input validation)",
    ("qf_file_hints.py", "_MAX_SAFETENSORS_HEADER_BYTES"): "upper bound on safetensors JSON header read (input validation)",
    ("qf_file_hints.py", "_MAX_COMFY_QUANT_PAYLOAD_BYTES"): "upper bound on per-tensor .comfy_quant JSON payload read (input validation)",
    ("qf_file_hints.py", "_SUPPORTED_CONVROT_GROUPSIZE"): "canonical ConvRot rotation block size (256) supported by the engine's ConvRot kernels (format ABI, not a model fact)",
    ("qf_log_level.py", "LOG_LEVELS"): "the engine's log scale for qf_set_log_level (C API), not a model fact",
    ("qf_modelpatcher.py", "_KNO_CTX_KEY"): "sentinel context key (no conditioning), not a model value",
    ("qf_modelpatcher.py", "_CAT_KEEP_DEFAULT"): "default session quality ratio (quality_enhance=False)",
    ("qf_modelpatcher.py", "_CAT_KEEP_IMAGE"): "default image session quality ratio (quality_enhance=False, single-cond B=1 T2I)",
    ("qf_modelpatcher.py", "_OUTER_SAMPLE_LATENT_SHAPES_ARG"): "ComfyUI OUTER_SAMPLE positional argument index",
    ("qf_modelpatcher.py", "_BUSY_BEGIN_RETRY_S"): "short retry sleep when a previous session is draining",
    ("qf_modelpatcher.py", "_LORA_DRAIN_RETRY_S"): "short retry sleep when draining an open session before LoRA swap",
    ("qf_modelpatcher.py", "_TORCH_CACHE_SOFT_EMPTY_MIN_BYTES"): "minimum excess PyTorch CUDA allocator reserve before proactive soft_empty_cache() at session begin (host/VRAM policy)",
    ("qf_modelpatcher.py", "_PARTIAL_UNLOAD_FULL_EVICT_MIN_BYTES"): "minimum resident native VRAM before a large partial-unload request escalates to clean full eviction (host/VRAM policy)",
    ("qf_modelpatcher.py", "_PARTIAL_UNLOAD_FULL_EVICT_FRAC"): "fraction of resident native VRAM requested in partially_unload above which an idle model unloads cleanly in full (host/VRAM policy)",
    ("qf_modelpatcher.py", "_step_cache"): "dial default = the loader input's own default (off)",
    ("qf_modelpatcher.py", "_block_cache"): "dial default = the loader input's own default (off)",
    ("qf_modelpatcher.py", "_QF_COMFY_SIDE_BASE_BYTES"): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ("qf_modelpatcher.py", "_QF_COMFY_SIDE_LATENT_COPIES"): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ("qf_modelpatcher.py", "_QF_COMFY_SIDE_COND_COPIES"): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ("qf_modelpatcher.py", "_QF_COMFY_SIDE_ITEMSIZE"): "estimate of ComfyUI's own sampler buffers (vram_ledger_test pins it)",
    ("qf_modelpatcher.py", "_ST_HEADER_MAX_BYTES"): "upper bound on safetensors JSON header read (input validation at trust boundary)",
    ("qf_modelpatcher.py", "_STEP_REF_LATENT_NDIM"): "canonical 4-D reference latent rank [B, C, H, W] for QFImageSessionModel step_refs",
    **{("qf_ltx_modelpatcher.py", n): "refusal only: the LTX-2 audio lane's input layout as comfy's LTXAVModel writes "
       "it; the engine checks the packed width but not the split, data shapes come from the latent"
       for n in ("_LTXAV_AUDIO_CH", "_LTXAV_AUDIO_MEL")},
    ("qf_ltx_modelpatcher.py", "_VIDEO_LATENT_NDIM"): "5-D video latent tensor rank [B,C,F,H,W]",
    ("qf_ltx_modelpatcher.py", "_AUDIO_LATENT_NDIM"): "4-D audio latent tensor rank [B,C,L,F]",
    ("qf_ltx_modelpatcher.py", "_REF_AUDIO_MAX_NUMEL"): "upper bound on reference audio token buffer (input validation)",
    ("qf_ltx_modelpatcher.py", "_ST_HEADER_MAX_BYTES"): "upper bound on safetensors JSON header read (input validation)",
    ("qf_sol.py", "min_tokens"): "UI/protocol default for sparse-attention options (not a model fact)",
    ("qf_sol.py", "_SHORT_SCHEDULE_MAX_STEPS"): "short-schedule step threshold for sparse-attention plan_interval=1 policy",
    ("qf_sol.py", "_MIN_SPARSE_STEPS_BEFORE_TAIL"): "minimum dense-head + sparse-body steps before adding a dense tail step",
    ("qf_video_resolution.py", "ASPECT_RATIO_SPECS"): "UI aspect-ratio dropdown labels and canonical ratio pairs (not a model fact)",
    ("qf_video_resolution.py", "RESOLUTION_TIER_PIXELS"): "UI constant-area resolution tier pixel targets (320p/480p/720p/768p/1080p, not a model fact)",
    ("qf_video_resolution.py", "OUTPUT_MULTIPLE"): "universal 64px output alignment grid for video resolution presets (not a single model fact)",
    ("qf_video_resolution.py", "MIN_OUTPUT_DIM"): "UI minimum output dimension floor for universal video resolution presets",
    ("qf_video_resolution.py", "STAGE1_MULTIPLE"): "universal 32px Stage 1 alignment grid for two-stage video resolution presets",
    ("qf_video_resolution.py", "UPSCALE_RATIO_MIN"): "UI minimum bound for Stage 1->2 upscale_ratio widget",
    ("qf_video_resolution.py", "UPSCALE_RATIO_MAX"): "UI maximum bound for Stage 1->2 upscale_ratio widget",
    ("qf_video_resolution.py", "UPSCALE_RATIO_DEFAULT"): "UI default Stage 1->2 upscale_ratio widget value",
    ("qf_video_resolution.py", "UPSCALE_RATIO_STEP"): "UI step increment for Stage 1->2 upscale_ratio widget",
    ("qf_h3_latent_upscaler.py", "SHARPNESS_MIN"): "UI minimum sharpness tier for neural latent upscaler (not a model fact)",
    ("qf_h3_latent_upscaler.py", "SHARPNESS_MAX"): "UI maximum sharpness tier for neural latent upscaler (not a model fact)",
    ("qf_h3_latent_upscaler.py", "SHARPNESS_DEFAULT"): "UI default sharpness tier for neural latent upscaler (not a model fact)",
    ("qf_h3_latent_upscaler.py", "DEFAULT_CHUNK_FRAMES"): "temporal chunking window length for host/VRAM headroom policy (not a model fact)",
    ("qf_h3_latent_upscaler.py", "_MAX_MODEL_CACHE_ENTRIES"): "single-slot CPU cache capacity policy for neural latent upscaler",
    ("qf_h3_latent_upscaler.py", "_MAX_SAFETENSORS_HEADER_BYTES"): "upper bound on safetensors JSON header read (input validation at trust boundary)",
    ("qf_image_cas.py", "CAS_STRENGTH_MIN"): "minimum bound for transparent post-decode CAS blend strength",
    ("qf_image_cas.py", "CAS_STRENGTH_MAX"): "maximum bound for transparent post-decode CAS blend strength",
    ("qf_image_cas.py", "CAS_STRENGTH_DEFAULT"): "default post-decode CAS blend strength for MiniMax-H3 video outputs",
    ("qf_image_cas.py", "CAS_CHUNK_FRAMES"): "frame chunk size for bounded-memory CAS post-processing (host/VRAM policy)",
    ("qf_image_cas.py", "_CAS_VRAM_HEADROOM_MIN_BYTES"): "minimum VRAM headroom reserve before adaptive CAS batch sizing (host VRAM policy)",
    ("qf_image_cas.py", "_CAS_VRAM_BUDGET_FRAC"): "usable free-VRAM safety fraction for adaptive CAS batch planning (host VRAM policy)",
    ("qf_image_cas.py", "_CAS_WORK_FP32_CHANNELS"): "peak simultaneous FP32 scratch channel equivalents per pixel in post-decode sharpening (algorithmic memory bound)",
    ("qf_image_cas.py", "_CAS_CPU_STAGE_MAX_BYTES"): "maximum host RAM staging budget per H2D/D2H CAS chunk transfer (host RAM policy)",
    ("qf_image_cas.py", "_CAS_PEAK"): "post-decode sharpening peak kernel coefficient (algorithm constant)",
    ("qf_image_cas.py", "_CAS_EPS"): "numerical stability floor in post-decode sharpening denominator (algorithm constant)",
    ("qf_h3_vae.py", "_MAX_SAFETENSORS_HEADER_BYTES"): "upper bound on safetensors JSON header read (input validation at trust boundary)",
    ("qf_h3_vae.py", "_MAX_COMFY_QUANT_BYTES"): "upper bound on .comfy_quant JSON tensor payload read (input validation at trust boundary)",
    ("qf_h3_vae.py", "_MAX_VRAM_BUDGET_MB"): "upper bound on VAE vram_budget_mb option matching C++ uint64 byte conversion limit (input validation)",
    ("qf_h3_vae.py", "_VAE_CACHE_MAX_ENTRIES"): "bounded LRU capacity for hot native VAE engine handle cache (host/VRAM lifecycle policy)",
    ("qf_h3_vae.py", "_VAE_ESTIMATE_CACHE_MAX_ENTRIES"): "bounded FIFO capacity for cold native VAE VRAM estimate cache (host cache policy)",
    ("qf_h3_vae.py", "_H3_VAE_UNTILED_WORK_MULT"): "peak intermediate activation multiplier over base estimate for untiled H3 VAE cross-stage eviction planning (host/VRAM policy)",
    ("qf_fast_clip.py", "_STATS_JSON_BUF_BYTES"): "fixed-size ctypes string buffer capacity in bytes for qf_clip_get_stats JSON probe (C-API trust boundary)",
    ("qf_fast_vae.py", "_FAST_VAE_DECODE_2D_CHANNELS"): "peak channel-equivalent scratch multiplier for untiled 2D Conv-ResNet VAE decode eviction planning (host/VRAM policy)",
    ("qf_fast_vae.py", "_FAST_VAE_DECODE_3D_CHANNELS"): "peak channel-equivalent scratch multiplier for untiled 3D video Conv-ResNet VAE decode eviction planning (host/VRAM policy)",
    ("qf_fast_vae.py", "_FAST_VAE_ENCODE_2D_CHANNELS"): "peak channel-equivalent scratch multiplier for untiled 2D Conv-ResNet VAE encode eviction planning (host/VRAM policy)",
    ("qf_fast_vae.py", "_FAST_VAE_ENCODE_3D_CHANNELS"): "peak channel-equivalent scratch multiplier for untiled 3D video Conv-ResNet VAE encode eviction planning (host/VRAM policy)",
    ("qf_fast_vae.py", "_FAST_VAE_3D_WINDOW_CHUNKS"): "temporal chunk window multiplier for 3D video VAE activation estimation (host/VRAM policy)",
    ("qf_h3_vae.py", "_GEOM_CACHE_MAX_ENTRIES"): "bounded LRU cache capacity for 3D shifted-window geometry plans (host memory policy)",
    ("qf_h3_vae.py", "_MAX_TILE_BATCH"): "upper bound on adaptive batched tile decode group size (VRAM budget policy)",
    ("qf_h3_vae.py", "_MAX_FFN_CHUNK_ROWS"): "upper bound on row-chunked FFN slice size (VRAM budget policy)",
    ("qf_h3_vae.py", "_MIN_FFN_CHUNK_ROWS"): "lower bound on row-chunked FFN slice size (VRAM budget policy)",
    ("qf_h3_vae.py", "_VRAM_HEADROOM_MIN_BYTES"): "minimum VRAM headroom reserve before adaptive chunk sizing (host VRAM policy)",
    ("qf_h3_vae.py", "_VRAM_HEADROOM_MAX_BYTES"): "maximum VRAM headroom reserve before adaptive chunk sizing (host VRAM policy)",
    ("qf_h3_vae.py", "_VRAM_BUDGET_FRAC"): "usable free-VRAM safety fraction for adaptive batch planning (host VRAM policy)",
    ("qf_h3_vae.py", "_SPATIAL_OVERLAP_LATENT_DEFAULT"): "default spatial overlap in latent cells for OOM tiling fallback (tiling policy)",
    ("qf_image_cas.py", "_CAS_LUMA_R"): "ITU-R BT.709 red luminance coefficient for post-decode sharpening (color-space standard)",
    ("qf_image_cas.py", "_CAS_LUMA_G"): "ITU-R BT.709 green luminance coefficient for post-decode sharpening (color-space standard)",
    ("qf_image_cas.py", "_CAS_LUMA_B"): "ITU-R BT.709 blue luminance coefficient for post-decode sharpening (color-space standard)",
    ("qf_image_cas.py", "_CAS_CORING_LO"): "lower local-contrast threshold for noise suppression in post-decode sharpening",
    ("qf_image_cas.py", "_CAS_CORING_HI"): "upper local-contrast threshold for full-edge sharpening in post-decode sharpening",
    ("qf_h3_image_modelpatcher.py", "_PDD_CONFIG_MAX_BYTES"): "upper bound on checkpoint metadata JSON config read (input validation at trust boundary)",
    ("qf_h3_image_modelpatcher.py", "_PDD_MAX_STEPS"): "upper bound on validated PDD head bank steps (input validation at trust boundary)",
    ("qf_h3_image_modelpatcher.py", "_MIN_SIGMAS_LEN"): "minimum schedule length (start and end sigma) in C-API sample_sigmas validation",
    ("qf_h3_image_modelpatcher.py", "_MAX_SIGMAS_LEN"): "maximum schedule length in C-API sample_sigmas validation",
    ("qf_h3_image_modelpatcher.py", "_VIDEO_LATENT_NDIM"): "5-D MiniMax-H3-Image latent tensor rank [1,C,1,H,W]",
    ("qf_h3_image_modelpatcher.py", "_C_CROSSATTN_NDIM"): "3-D cross-attention conditioning tensor rank [B,seq,dim]",
    ("qf_moss_modelpatcher.py", "_MAX_CONTROL_IN_CHANNELS"): "upper bound on validated control-adapter input channels in video_embedder (input validation)",
    ("qf_moss_modelpatcher.py", "_MOSS_WEIGHT_MAT_RANK"): "2-D weight matrix tensor rank [out,in] in safetensors header validation",
    ("qf_moss_modelpatcher.py", "_MOSS_STEP_LATENT_RANK"): "4-D image/reference latent tensor rank [B,C,H,W]",
    ("qf_moss_modelpatcher.py", "_MOSS_CONTEXT_RANK"): "3-D cross-attention conditioning tensor rank [B,seq,dim]",
    ("qf_moss_modelpatcher.py", "_MAX_CONTEXT_ATTN_BIASES"): "upper bound on C-API session context_attention_biases table entries",
    ("qf_moss_modelpatcher.py", "_MAX_CONTEXT_ATTN_BIAS_LEN"): "upper bound on per-entry context_attention_bias token length",
    ("qf_moss_modelpatcher.py", "_ROPE_SCALE_MIN"): "minimum finite non-zero NTK RoPE scale bound mirrored from C-API",
    ("qf_moss_modelpatcher.py", "_ROPE_SCALE_MAX"): "maximum finite NTK RoPE scale bound mirrored from C-API",
    ("qf_cond_select.py", "LOCAL_NATIVE_MB_ALGO_VERSION"): "clean-room macroblock selection algorithm parity version matched against QuantFunc SDK",
    ("qf_cond_select.py", "MAX_COND_KEEP_TOKENS"): "upper token bound matching C-API keep_mask_b64 capacity limit",
    ("qf_cond_select.py", "MAX_TEXT_KEEP_TOKENS"): "upper token bound matching C-API text_keep_plan orig_len limit",
    ("qf_cond_select.py", "MAX_STEP_REF_MASK_TOKENS"): "upper token bound matching C-API step_ref_keep_masks orig_tokens cap",
    ("qf_cond_select.py", "MAX_DENSE_TAIL_STEPS"): "upper step bound matching C-API cond_select_schedule dense_tail_steps limit",
    ("qf_cond_select.py", "MAX_REF_SLOTS"): "maximum multi-reference IMAGE/MASK input slots matching engine QF_MAX_STEP_REFS=16",
    ("qf_cond_select.py", "DEFAULT_TAU_M"): "default motion salience threshold for native macroblock selection",
    ("qf_cond_select.py", "DEFAULT_TAU_R"): "default video inter-frame residual salience threshold for native macroblock selection",
    ("qf_cond_select.py", "DEFAULT_IMAGE_TAU_R"): "default image intra-residual salience threshold for native macroblock selection",
    ("qf_cond_select.py", "DEFAULT_DROP_RATIO"): "default target fraction of condition tokens dropped in priority/hybrid mode",
    ("qf_cond_select.py", "MAX_DROP_RATIO"): "hard upper bound preventing empty keep masks in target_drop_ratio validation",
    ("qf_cond_select.py", "UI_MAX_DROP_RATIO"): "ComfyUI slider upper bound for target_drop_ratio",
    ("qf_cond_select.py", "TAU_R_MIN"): "ComfyUI slider lower bound for residual_threshold",
    ("qf_cond_select.py", "TAU_R_MAX"): "ComfyUI slider upper bound for residual_threshold",
    ("qf_cond_select.py", "TAU_M_MIN"): "ComfyUI slider lower bound for motion_threshold",
    ("qf_cond_select.py", "TAU_M_MAX"): "ComfyUI slider upper bound for motion_threshold",
    ("qf_cond_select.py", "UI_MAX_DENSE_TAIL_STEPS"): "ComfyUI slider upper bound for dense_tail_steps",
    ("qf_cond_select.py", "DEFAULT_PRIORITY_LAMBDA"): "default motion-residual priority coupling coefficient",
    ("qf_cond_select.py", "DEFAULT_VLM_IMAGE_TAU_SCALE"): "scale factor reducing image residual threshold when deriving VLM prompt vision masks",
    ("qf_cond_select.py", "DEFAULT_MAX_WORKERS"): "default worker count recorded in ConditionSelectConfig",
    ("qf_cond_select.py", "REF_RES_WIDTH"): "reference width in Eq. 8 resolution-adaptive threshold rescaling",
    ("qf_cond_select.py", "REF_RES_HEIGHT"): "reference height in Eq. 8 resolution-adaptive threshold rescaling",
    ("qf_cond_select.py", "REF_IMAGE_SHORT_SIDE"): "reference short side in Eq. 8 single-image threshold rescaling",
    ("qf_cond_select.py", "BT601_R_WEIGHT"): "ITU-R BT.601 luma red channel coefficient",
    ("qf_cond_select.py", "BT601_G_WEIGHT"): "ITU-R BT.601 luma green channel coefficient",
    ("qf_cond_select.py", "BT601_B_WEIGHT"): "ITU-R BT.601 luma blue channel coefficient",
    ("qf_cond_select.py", "MB_SIZE"): "standard 16x16 macroblock side length in pixels",
    ("qf_cond_select.py", "DCT_BLOCK_SIZE"): "standard 8x8 2-D DCT sub-block size inside a macroblock",
    ("qf_cond_select.py", "IMAGE_DEADZONE"): "8x8 DCT dead-zone threshold for image Intra residuals (SDK parity)",
    ("qf_cond_select.py", "VIDEO_INTRA_DEADZONE"): "8x8 DCT dead-zone threshold for video Intra/Inter residuals (SDK parity)",
    ("qf_cond_select.py", "SKIP_MAD_THRESH"): "zero-motion-vector MAD threshold classifying stationary SKIP macroblocks (SDK parity)",
    ("qf_cond_select.py", "COARSE_OFFSETS_HALF"): "half-resolution coarse block-matching search offsets (SDK parity)",
    ("qf_cond_select.py", "HALF_REFINE_OFFSETS"): "half-resolution +-1 refinement search offsets (SDK parity)",
    ("qf_cond_select.py", "DIAMOND_LARGE"): "full-resolution large diamond block-matching pattern (SDK parity)",
    ("qf_cond_select.py", "DIAMOND_SMALL"): "full-resolution small diamond block-matching pattern (SDK parity)",
    ("qf_cond_select.py", "MINIMAX_H3_TEMPORAL_GRID"): "MiniMax-H3 latent temporal compression stride and GOP reset period (4, 17)",
    ("qf_cond_select.py", "dense_tail_steps"): "ConditionSelectConfig dataclass default: zero tail full-reference steps (static)",
    ("qf_cond_select.py", "_COND_SELECT_CACHE_MAX_ENTRIES"): "bounded LRU cache capacity for computed condition selection masks (host memory policy)",
    ("qf_cond_select.py", "_SLICE_BUDGET_BYTES"): "maximum byte budget per slice when chunking pixel tensors for digest or luma conversion (host memory policy)",
    ("qf_cond_select.py", "_DIGEST_DIRECT_MAX_BYTES"): "payload threshold below which content hashing runs directly before chunked thread-pool CRC32 (host CPU policy)",
    ("qf_cond_select.py", "_HOST_POOL_MAX_WORKERS"): "maximum worker thread count for host CPU content hashing and macroblock estimation (host CPU policy)",
    ("qf_cond_select.py", "_MB_GPU_MIN_FREE_VRAM_BYTES"): "minimum free VRAM headroom required before GPU macroblock selection instead of CPU fallback (host VRAM policy)",
    ("qf_cond_select.py", "_MB_GPU_VRAM_BUDGET_CAP_BYTES"): "upper cap on dynamic VRAM scratch budget for GPU macroblock chunk sizing (host VRAM policy)",
    ("qf_cond_select.py", "_MB_GPU_VRAM_HARD_CAP_BYTES"): "hard per-frame working VRAM limit above which macroblock selection falls back to CPU (host VRAM policy)",
    ("qf_cond_select.py", "_MB_GPU_VRAM_FREE_FRAC"): "usable free-VRAM safety fraction for GPU macroblock chunk sizing (host VRAM policy)",
    ("qf_cond_select.py", "_MB_GPU_FRAME_WORK_MULTIPLIER"): "peak scratch memory multiplier per frame in GPU macroblock analysis (host VRAM policy)",
    ("qf_cond_select.py", "_MB_GPU_DCT_MICROBATCH_BLOCKS"): "micro-batch block count for bounded-VRAM 8x8 DCT energy computation (host VRAM policy)",
    ("qf_cond_select.py", "_PROVENANCE_MAX_TOTAL_BYTES"): "hard host-RAM cap across all cached VAE latent provenance uint8 luma entries (host memory policy)",
    ("qf_cond_select.py", "_PROVENANCE_MAX_ENTRY_BYTES"): "per-entry host-RAM cap for O(1) pre-allocation guard in VAE provenance capture (host memory policy)",
    ("qf_cond_select.py", "_PROVENANCE_MAX_ENTRIES"): "maximum active entry count in bounded LRU VAE latent provenance registry (host memory policy)",
    ("qf_cond_select.py", "_TERMINAL_SIGMA_EPS"): "epsilon distinguishing terminal last_sigma==0 from non-terminal stage-1 schedules (schedule policy)",
    ("qf_cond_select.py", "_H3_LOADER_TAIL2_MIN_STEPS"): "minimum terminal step count for H3 Loader refs_speedup to allocate 2 dense tail steps (schedule policy)",
    ("qf_cond_select.py", "_H3_LOADER_TAIL1_MIN_STEPS"): "minimum terminal step count for H3 Loader refs_speedup to allocate 1 dense tail step (schedule policy)",
    ("qf_cond_select.py", "_AUTO_BIND_MIN_DROP_FRAC"): "minimum dropped reference token fraction below which loader refs_speedup auto-bypasses sparse schedule (ROI policy)",
    ("qf_cond_select_audio.py", "LOCAL_NATIVE_AUDIO_ALGO_VERSION"): "clean-room audio reference selection algorithm parity version matched against QuantFunc SDK",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_TAU_R"): "default log-spectrum change threshold for native audio reference frame selection",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_MAX_DROP_RATIO"): "default conservative upper cap on dropped reference audio frames (preserves >= 65%)",
    ("qf_cond_select_audio.py", "MAX_AUDIO_DROP_RATIO"): "hard upper bound preventing aggressive audio reference frame dropping",
    ("qf_cond_select_audio.py", "AUDIO_TAU_R_MIN"): "ComfyUI slider lower bound for audio_residual_threshold",
    ("qf_cond_select_audio.py", "AUDIO_TAU_R_MAX"): "ComfyUI slider upper bound for audio_residual_threshold",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_SILENCE_DB_FLOOR"): "absolute silence RMS threshold in dBFS for audio frame scoring (signal processing policy)",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_SILENCE_DB_MARGIN"): "relative silence margin below P95 energy in dB for audio frame scoring (signal processing policy)",
    ("qf_cond_select_audio.py", "MIN_AUDIO_SILENCE_DB_FLOOR"): "lower validation bound for silence_db_floor in dBFS (input validation)",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_BOUNDARY_PAD"): "frame dilation radius around active audio regions and silence transitions (signal processing policy)",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_ANCHOR_STRIDE"): "maximum frame stride between forced anchor frames inside non-silent audio segments (signal processing policy)",
    ("qf_cond_select_audio.py", "DEFAULT_AUDIO_MIN_KEEP_FRAMES"): "minimum kept audio frame count floor in conservative audio frame selection",
    ("qf_cond_select_audio.py", "MIN_AUDIO_SELECT_FRAMES"): "short-clip frame count below which all audio reference frames are preserved unconditionally",
    ("qf_cond_select_audio.py", "MIN_AUDIO_SAMPLE_RATE"): "minimum supported audio sample rate in Hz for STFT filterbank construction (input validation)",
    ("qf_cond_select_audio.py", "MAX_AUDIO_CHANNELS"): "upper bound on audio channel count for streaming STFT and provenance capture (input validation)",
    ("qf_cond_select_audio.py", "_AUDIO_FFT_WINDOW_SEC"): "target physical analysis window duration in seconds for adaptive STFT FFT sizing",
    ("qf_cond_select_audio.py", "_AUDIO_FFT_MIN_SIZE"): "minimum power-of-two FFT window length for streaming audio STFT",
    ("qf_cond_select_audio.py", "_AUDIO_FFT_MAX_SIZE"): "maximum power-of-two FFT window length clamping high sample-rate STFT scratch",
    ("qf_cond_select_audio.py", "_AUDIO_NUM_BANDS"): "number of log-spaced triangular spectral bands in clean-room audio scoring",
    ("qf_cond_select_audio.py", "_AUDIO_BAND_LOW_HZ"): "lower frequency bound in Hz for audio log-spectrum filterbank",
    ("qf_cond_select_audio.py", "_AUDIO_BAND_HIGH_HZ"): "upper frequency bound in Hz for audio log-spectrum filterbank",
    ("qf_cond_select_audio.py", "_AUDIO_BAND_NYQUIST_FRAC"): "Nyquist fraction upper clamp for audio log-spectrum filterbank",
    ("qf_cond_select_audio.py", "_AUDIO_STFT_CHUNK_BUDGET_BYTES"): "strict 64 MiB streaming STFT working memory budget for audio frame scoring (host memory policy)",
    ("qf_cond_select_audio.py", "_AUDIO_STFT_BYTES_PER_SAMPLE"): "peak working-byte multiplier per (channel, FFT sample) in streaming STFT chunk sizing",
    ("qf_cond_select_audio.py", "_AUDIO_SCAN_SLICE_BYTES"): "maximum slice byte budget when streaming audio finiteness checks or float16 copies (host memory policy)",
    ("qf_cond_select_audio.py", "_AUDIO_POWER_EPS"): "numerical floor inside log-band spectral energy calculation",
    ("qf_cond_select_audio.py", "_AUDIO_RMS_EPS"): "numerical floor inside per-frame waveform RMS square root",
    ("qf_cond_select_audio.py", "_AUDIO_DB_EPS"): "numerical floor inside dBFS log10 energy calculation",
    ("qf_cond_select_audio.py", "_AUDIO_QUANTILE_P95"): "95th percentile energy reference quantile for relative silence detection",
    ("qf_cond_select_audio.py", "_AUDIO_ONSET_TAU_SCALE"): "threshold multiplier for positive spectral onset flux triggers",
    ("qf_cond_select_audio.py", "_AUDIO_ONSET_SCORE_WEIGHT"): "priority score weight for positive spectral onset flux",
    ("qf_cond_select_audio.py", "_AUDIO_ENERGY_SCORE_WEIGHT"): "priority score weight for normalized relative frame energy",
    ("qf_cond_select_audio.py", "_AUDIO_PAD_SCORE_BONUS"): "priority tie-break bonus for frames inside dilated boundary pads",
    ("qf_cond_select_audio.py", "_AUDIO_FLOAT16_BYTES"): "byte width of IEEE float16 audio provenance samples (2 bytes/sample)",
    ("qf_cond_select_audio.py", "_AUDIO_CACHE_MAX_ENTRIES"): "bounded LRU cache capacity for computed audio reference masks (host memory policy)",
    ("qf_cond_select_audio.py", "_AUDIO_PROVENANCE_MAX_ENTRIES"): "maximum active entry count in bounded LRU audio VAE provenance registry (host memory policy)",
    ("qf_cond_select_audio.py", "_AUDIO_PROVENANCE_MAX_ENTRY_BYTES"): "per-entry 32 MiB cap for O(1) pre-allocation guard in audio provenance capture (host memory policy)",
    ("qf_cond_select_audio.py", "_AUDIO_PROVENANCE_MAX_TOTAL_BYTES"): "hard 128 MiB host-RAM cap across all cached audio VAE provenance float16 entries (host memory policy)",
    ("qf_face_detect.py", "SHOT_CUT_HIST_THRESH"): "RGB histogram L1 difference threshold for hard shot-cut detection (video post-processing policy)",
    ("qf_face_detect.py", "SHOT_CUT_PIXEL_THRESH"): "downsampled thumbnail pixel L1 threshold for hard shot-cut detection (video post-processing policy)",
    ("qf_face_detect.py", "SHOT_CUT_HIST_PURE_THRESH"): "pure histogram L1 cutoff catching equal-luminance color-shift shot cuts (video post-processing policy)",
    ("qf_face_detect.py", "SHOT_CUT_MAD_K"): "adaptive MAD multiplier above median inter-frame score for shot-cut detection (video post-processing policy)",
    ("qf_face_detect.py", "SHOT_CUT_MIN_FRAMES"): "minimum shot segment length in frames preventing flash false-positive splits (video post-processing policy)",
    ("qf_face_detect.py", "KPTS_MIN_EYE_PX"): "minimum inter-eye distance in pixels for 5-point landmark geometric gating (post-processing policy)",
    ("qf_face_detect.py", "KPTS_MIN_EYE_RATIO"): "minimum inter-eye distance relative to face box width for landmark gating (post-processing policy)",
    ("qf_face_detect.py", "KPTS_ROLL_SPIKE_DEG"): "single-frame roll-angle jump threshold in degrees for isolated landmark spike filtering (post-processing policy)",
    ("qf_face_detect.py", "KPTS_ROLL_SMOOTH_WINDOW"): "default temporal roll smoothing window passed to region track planner (post-processing policy)",
    ("qf_face_detect.py", "KPTS_MAX_ROLL_DEG"): "default maximum face roll-alignment angle in degrees passed to region track planner (post-processing policy)",
    ("qf_face_detect.py", "_GPU_PREP_MAX_UPLOAD_BYTES"): "per-microbatch host-to-GPU upload byte cap (96 MiB) bounding peak VRAM during ONNX batch preprocessing (host/VRAM policy)",
    ("qf_region_refine.py", "ADAPTIVE_SMALL_FACE_PX"): "lower face-size threshold in pixels for adaptive denoise scale ramp (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_SHARP_FACE_PX"): "upper face-size threshold in pixels for adaptive denoise scale ramp (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_MAX_FRAME_RATIO"): "cap on adaptive sharp-face pixel size relative to shorter frame side (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_SHARP_BLUR"): "lower local Laplacian sharpness score for full adaptive denoise (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_SHARP_CRISP"): "upper local Laplacian sharpness score for reduced adaptive denoise (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_RESCUE_BLUR_LO"): "severe defocus sharpness threshold triggering close-up blur rescue (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_RESCUE_BLUR_HI"): "sharpness cutoff above which close-up blur rescue drops to zero (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_RESCUE_MAX"): "maximum rescue alpha applied to severely defocused close-up faces (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_SKIP_ALPHA"): "chunk max-alpha floor below which diffusion is skipped (post-processing policy)",
    ("qf_region_refine.py", "ADAPTIVE_STITCH_RAMP_TOP"): "upper alpha edge for smooth pre-stitch crop blending ramp (post-processing policy)",
    ("qf_region_refine.py", "DEFAULT_CHUNK_FRAMES"): "default temporal chunk frame budget widget value (UI/post-processing policy)",
    ("qf_region_refine.py", "MAX_CHUNK_FRAMES"): "upper bound on temporal chunk frame budget widget value (UI/post-processing policy)",
    ("qf_region_refine.py", "LOW_VRAM_CHUNK_FRAMES"): "conservative chunk frame budget when free GPU VRAM is below threshold (host/VRAM policy)",
    ("qf_region_refine.py", "LOW_VRAM_THRESHOLD_BYTES"): "free GPU VRAM threshold in bytes triggering low-VRAM chunk budget (host/VRAM policy)",
    ("qf_region_refine.py", "DEFAULT_OVERLAP_FRAMES"): "default temporal chunk overlap frame budget widget value (UI/post-processing policy)",
    ("qf_region_refine.py", "MIN_OVERLAP_FRAMES"): "minimum temporal chunk overlap frame count floor (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_MIN_FACE_PX"): "minimum close-up face size in pixels to enter same-video self-anchor pool (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_MIN_SHARP"): "minimum local Laplacian sharpness score to enter same-video self-anchor pool (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_MIN_SCALE_GAIN"): "minimum candidate-to-query face scale ratio for same-video self-anchoring (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_SELF_SIM_THRESH"): "minimum 64D appearance cosine similarity for same-video self-anchor binding (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_EXT_SIM_THRESH"): "minimum 64D appearance cosine similarity for external ref_images binding (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_AMBIGUITY_MARGIN"): "minimum similarity margin over distinct second candidate to prevent cross-person swap (post-processing policy)",
    ("qf_region_refine.py", "ANCHOR_DISTINCT_SIM_CAP"): "inter-candidate similarity cap separating same-person duplicates from distinct persons (post-processing policy)",
    ("qf_region_refine.py", "COLOR_LOCK_SMOOTH_WINDOW"): "temporal reflective Gaussian window size for low-frequency lighting lock (post-processing policy)",
    ("qf_region_refine.py", "REF_IMAGES_MAX_COUNT"): "maximum reference image batch count R (input validation at trust boundary)",
    ("qf_region_refine.py", "REF_IMAGES_MAX_DIM"): "maximum reference image height/width in pixels (input validation at trust boundary)",
    ("qf_region_refine.py", "REF_IMAGES_MAX_TOTAL_PIXELS"): "upper bound on total reference image pixels R*H*W before host copy (input validation / Host OOM guard)",
    ("qf_region_refine.py", "REF_IMAGES_ALPHA_MIN"): "alpha threshold masking transparent background pixels in RGBA reference images (post-processing policy)",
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
    return sorted(os.path.basename(f) for f in glob.glob(os.path.join(PLUGIN, "*.py")))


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
        if not (rel.startswith("qf_") and rel.endswith("_modelpatcher.py")):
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
