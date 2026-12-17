"""Universal Fast VAE (`QuantFuncFastVAE`) loader and native accelerator for ComfyUI.

Supports automatic checkpoint detection and native decode/encode acceleration for:
  - 2D Conv-ResNet VAEs (FLUX.2 / FLUX.3 / Ideogram 4.6 / FIBO 2.0 / MOSS-Image /
    FLUX.1 / Z-Image / SDXL / SD3, both ComfyUI/BFL and Diffusers key layouts)
  - 3D Causal Conv-ResNet VAEs (Wan 2.1 / Wan 2.2 16ch & 48ch, Qwen-Image Classic &
    Layered 4ch RGBA including Diffusers Wan layout, Qwen-Image 2.1 5-stage 64ch RGBA,
    and Krea-2)
  - LTX-2.5 3-VAE suite (`ltx25_video_na`, `ltx25_video_conv`, and `ltx25_audio` + BWE)
  - MiniMax-H3 video and image VAEs (transparently delegated to `qf_h3_vae`)

Supports original dense FP16/BF16/FP32 checkpoints and `int8_tensorwise` (non-rotated)
quantized checkpoints with fail-closed validation and transparent stock `comfy.sd.VAE`
fallback in `auto` mode.
"""

import ctypes
from dataclasses import dataclass
import json
import math
import os
import re
import struct
import sys
import threading
from types import SimpleNamespace
import weakref

import torch
import torch.nn as nn

if __package__:
    from . import qf_engine as qfe
    from . import qf_h3_vae as qfh3
    try:
        from . import qf_cond_select as qfcs
    except Exception:  # noqa: BLE001
        qfcs = None
else:
    import qf_engine as qfe
    import qf_h3_vae as qfh3
    try:
        import qf_cond_select as qfcs
    except Exception:  # noqa: BLE001
        qfcs = None

try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None

try:
    from . import qf_multigpu as _qfmg
except Exception:  # noqa: BLE001
    try:
        import qf_multigpu as _qfmg
    except Exception:  # noqa: BLE001
        _qfmg = None

_log = qfe.logger(__name__)

NODE_DISPLAY_NAME = "QuantFunc Universal Fast VAE"

_VALID_BACKENDS = ("auto", "native", "python")
_VALID_PRECISIONS = ("auto", "bf16", "fp16", "fp32")
_VALID_ATTENTION_MODES = ("auto", "fp16", "sparse")
_VALID_OFFLOAD_MODES = ("auto", "resident", "block_offload")
_ENV_VAE_BACKEND = "QF_VAE_BACKEND"
_DENSE_ST_DTYPES = frozenset({"F16", "BF16", "F32"})
_FP8_ST_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
_SUPPORTED_CONV_QUANT_FORMAT = "int8_tensorwise"

_DIFFUSERS_UP_BLOCK_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.")
_DIFFUSERS_UPSAMPLER_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.weight$")
_COMFY_UP_BLOCK_RE = re.compile(r"^decoder\.up\.(\d+)\.")
_COMFY_UPSAMPLER_RE = re.compile(r"^decoder\.up\.(\d+)\.upsample\.conv\.weight$")
_WAN_DIFFUSERS_SPATIAL_UP_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.resample\.1\.weight$")
_WAN_DIFFUSERS_TIME_UP_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.time_conv\.weight$")
_WAN_DIFFUSERS_STAGE_SLOT_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.(resnets\.(\d+)|upsamplers\.0)\.")
_WAN_DIFFUSERS_RESNET_KEY_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$")
_WAN_DIFFUSERS_UPSAMPLER_KEY_RE = re.compile(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.(.+)$")
_WAN_FLAT_SPATIAL_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.resample\.1\.weight$")
_WAN_FLAT_TIME_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.time_conv\.weight$")
_WAN_NESTED_STAGE_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.")
_WAN_NESTED_SPATIAL_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.resample\.1\.weight$")
_WAN_NESTED_TIME_UP_RE = re.compile(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.time_conv\.weight$")
_H3_ANCHOR_KEYS = tuple(
    f"{pfx}0.attn.to_qkv{suf}"
    for pfx in ("decoder.blocks.", "blocks.", "decoder.transformer_blocks.", "transformer_blocks.")
    for suf in qfh3._H3_LINEAR_WEIGHT_SUFFIXES
)

_FAST_COMFY_CLASSES_CACHE = None
_FAST_COMFY_CLASSES_LOCK = threading.Lock()

# Cross-stage VRAM policy constants (registered in tests/no_hardcoded_values_test.py::ALLOWED).
_FAST_VAE_DECODE_2D_CHANNELS = 512
_FAST_VAE_DECODE_3D_CHANNELS = 128
_FAST_VAE_ENCODE_2D_CHANNELS = 384
_FAST_VAE_ENCODE_3D_CHANNELS = 96
_FAST_VAE_3D_WINDOW_CHUNKS = 4


def _fast_vae_working_set_bytes(shape, dt_size, *, spatial_ratio, temporal_ratio, is_encode):
    """Estimate untiled Conv-ResNet 2D/3D VAE peak activation working set for eviction planning."""
    if shape is None or len(shape) not in (4, 5):
        return 0
    r_s = max(1, int(spatial_ratio or 1))
    r_t = max(1, int(temporal_ratio or 1))
    b = max(1, int(shape[0]))
    if is_encode:
        # Handle both BTHWC/BHWC ([B,(F,)H,W,C]) and BCTHW/BCHW ([B,C,(F,)H,W]) pixel shapes.
        if len(shape) == 5:
            if int(shape[-1]) in (1, 3, 4) and int(shape[-2]) > 4:
                f_in, h_px, w_px = max(1, int(shape[1])), max(1, int(shape[2])), max(1, int(shape[3]))
            else:
                f_in, h_px, w_px = max(1, int(shape[2])), max(1, int(shape[3])), max(1, int(shape[4]))
        else:
            f_in = 1
            if int(shape[-1]) in (1, 3, 4) and int(shape[-2]) > 4:
                h_px, w_px = max(1, int(shape[1])), max(1, int(shape[2]))
            else:
                h_px, w_px = max(1, int(shape[2])), max(1, int(shape[3]))
        if r_t > 1 and f_in > 1:
            f_eff = min(f_in, r_t * _FAST_VAE_3D_WINDOW_CHUNKS + 1)
            return b * f_eff * h_px * w_px * int(dt_size) * _FAST_VAE_ENCODE_3D_CHANNELS
        return b * h_px * w_px * int(dt_size) * _FAST_VAE_ENCODE_2D_CHANNELS
    if len(shape) == 5:
        t_lat, h_lat, w_lat = max(1, int(shape[2])), max(1, int(shape[3])), max(1, int(shape[4]))
        f_out = 1 if r_t == 1 else max(1, (t_lat - 1) * r_t + 1)
    else:
        f_out = 1
        h_lat, w_lat = max(1, int(shape[2])), max(1, int(shape[3]))
    h_px = h_lat * r_s
    w_px = w_lat * r_s
    if r_t > 1 and f_out > 1:
        f_eff = min(f_out, r_t * _FAST_VAE_3D_WINDOW_CHUNKS + 1)
        return b * f_eff * h_px * w_px * int(dt_size) * _FAST_VAE_DECODE_3D_CHANNELS
    return b * h_px * w_px * int(dt_size) * _FAST_VAE_DECODE_2D_CHANNELS


def _fast_vae_stage_vram_bytes(vae_weights_bytes, act_work_bytes, floor_bytes, device, *, vram_budget_bytes=0):
    """Compute Fast VAE cross-stage VRAM demand: weights + untiled working set + reserve, capped at 85%."""
    weights = max(0, int(vae_weights_bytes or 0))
    work = max(int(act_work_bytes or 0), int(floor_bytes or 0))
    total_vram = qfe.cuda_total_vram_bytes(device)
    headroom = int(
        qfe.stage_vram_safety_margin_bytes(
            device, total_vram_bytes=total_vram, vram_budget_bytes=vram_budget_bytes
        )
    )
    raw_total = weights + work + headroom
    return int(qfe.compute_stage_vram_target_bytes(raw_total, total_vram, is_vae=True))


def get_vae_encode_params_cls():
    """Return the canonical encode-params ctypes struct from qf_engine / qf_capi."""
    cls = getattr(qfe, "_QFVaeEncodeParams", None) or getattr(qfe, "QFVaeEncodeParams", None)
    if cls is not None:
        return cls
    if __package__:
        from . import qf_capi as qfc  # noqa: PLC0415
    else:
        import qf_capi as qfc  # noqa: PLC0415
    return qfc.QFVaeEncodeParams


def _ltx25_defaults():
    """Return bounded LTX-2.5 3-VAE metadata and memory heuristics without polluting module globals."""
    return SimpleNamespace(
        audio_z_ch=8,
        audio_ch=2,
        audio_freq_bins=16,
        audio_sr_in=16000,
        audio_sr_out_bwe=48000,
        audio_sr_out_base=24000,
        audio_hop=160,
        audio_ds=4,
        audio_mel_bins=64,
        audio_ratio=4096,
        video_z_ch=128,
        video_ch=3,
        video_sp_ratio=32,
        video_tm_ratio=8,
        max_stat_tensor_bytes=64 * 1024,
        max_meta_cfg_bytes=256 * 1024,
        audio_dec_mem_mult=87000,
        audio_enc_mem_mult=330,
    )


def _capi_spec():
    """Return ABI enums, flags, and policy limits without duplicating module-level numeric literals."""
    return SimpleNamespace(
        color_raw=qfe._QF_VAE_COLOR_RAW,
        color_rgb_01=qfe._QF_VAE_COLOR_RGB_01,
        color_rgb_u8=qfe._QF_VAE_COLOR_RGB_U8,
        color_rgb_neg1_1=getattr(qfe, "_QF_VAE_COLOR_RGB_NEG1_1", 3),
        layout_bcthw=qfe._QF_VAE_LAYOUT_BCTHW,
        layout_bthwc=qfe._QF_VAE_LAYOUT_BTHWC,
        temporal_auto=qfe._QF_VAE_TEMPORAL_AUTO,
        dec_flag_apply_denorm=qfe._QF_VAE_FLAG_APPLY_LATENT_DENORM,
        dec_flag_latent_is_host=qfe._QF_VAE_FLAG_LATENT_IS_HOST,
        dec_flag_output_is_host=qfe._QF_VAE_FLAG_OUTPUT_IS_HOST,
        enc_flag_apply_norm=getattr(qfe, "_QF_VAE_ENC_FLAG_APPLY_LATENT_NORM", 1 << 0),
        enc_flag_pixels_is_host=getattr(qfe, "_QF_VAE_ENC_FLAG_PIXELS_IS_HOST", 1 << 1),
        enc_flag_output_is_host=getattr(qfe, "_QF_VAE_ENC_FLAG_OUTPUT_IS_HOST", 1 << 2),
        enc_flag_return_moments=getattr(qfe, "_QF_VAE_ENC_FLAG_RETURN_MOMENTS", 1 << 3),
        enc_flags_known_mask=getattr(qfe, "_QF_VAE_ENC_FLAGS_KNOWN_MASK", 0x0F),
        aud_ex_flag_in_host=getattr(qfe, "QF_AUDIO_VAE_EX_FLAG_INPUT_IS_HOST", 1 << 0),
        aud_ex_flag_out_host=getattr(qfe, "QF_AUDIO_VAE_EX_FLAG_OUTPUT_IS_HOST", 1 << 1),
        min_engine_version=getattr(qfe, "_MIN_ENGINE_VERSION_FAST_VAE", (0, 0, 27)),
        min_v028_engine_version=getattr(qfe, "_MIN_ENGINE_VERSION_V028", (0, 0, 28)),
        max_batch_items=64,
        default_spatial_overlap_latent=2,
    )


def _optional_vae_encode_signatures():
    v_ptr = ctypes.c_void_p
    enc_cls = get_vae_encode_params_cls()
    return (
        ("qf_default_vae_encode_params", enc_cls, []),
        ("qf_vae_has_encoder", ctypes.c_int, [v_ptr, ctypes.POINTER(ctypes.c_int32)]),
        (
            "qf_vae_query_encode_output_shape",
            ctypes.c_int,
            [v_ptr, ctypes.POINTER(enc_cls), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64)],
        ),
        ("qf_vae_encode", ctypes.c_int, [v_ptr, ctypes.POINTER(enc_cls)]),
    )


def bind_optional_vae_encode(lib):
    """Idempotently probe and bind the 4 optional qf_vae_encode* C-API symbols on lib."""
    if lib is None:
        return False
    deleg = getattr(qfe, "_bind_optional_vae_encode", None)
    if callable(deleg):
        return bool(deleg(lib))
    sigs = _optional_vae_encode_signatures()
    fns = []
    for name, restype, argtypes in sigs:
        fn = getattr(lib, name, None)
        if fn is None or not callable(fn):
            try:
                lib._qf_has_vae_encode_api = False
            except (AttributeError, TypeError):
                pass
            return False
        fns.append((fn, restype, argtypes))
    for fn, restype, argtypes in fns:
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass
    try:
        lib._qf_has_vae_encode_api = True
    except (AttributeError, TypeError):
        pass
    return True


def has_native_vae_encode_api(lib):
    """Return True iff lib exposes all 4 qf_vae_encode* symbols (compatible with older 37-sym engines)."""
    if lib is None:
        return False
    deleg = getattr(qfe, "has_native_vae_encode_api", None)
    if callable(deleg):
        return bool(deleg(lib))
    cached = getattr(lib, "_qf_has_vae_encode_api", None)
    if isinstance(cached, bool):
        return cached
    return bind_optional_vae_encode(lib)


def assert_engine_supports_fast_vae(lib, feature="QuantFunc Universal Fast VAE"):
    """Fail closed with QFVaeUnsupportedError when engine version is missing, legacy, or < 0.0.27."""
    spec = _capi_spec()
    min_ver = spec.min_engine_version
    min_str = ".".join(str(x) for x in min_ver)
    ver = qfe.engine_version_tuple(lib)
    if ver is None:
        raise qfe.QFVaeUnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str}, "
            "but the loaded engine version could not be determined."
        )
    if ver == (0, 0, 0):
        raise qfe.QFVaeUnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str} (legacy placeholder build detected)."
        )
    if ver < min_ver:
        ver_str = ".".join(str(x) for x in ver)
        raise qfe.QFVaeUnsupportedError(
            f"{feature} requires QuantFunc PC Engine >= {min_str} (loaded {ver_str})."
        )


def device_supports_native_bf16(device, *, lib=None, device_id=None):
    """Return True iff target device natively supports BF16 tensor compute (delegates to qf_engine)."""
    target = int(device_id) if device_id is not None else device
    return bool(qfe.device_supports_native_bf16(target, lib=lib))


# -- Option validation & dtype resolution -------------------------------------

def validate_backend_choice(backend):
    if not isinstance(backend, str) or backend not in _VALID_BACKENDS:
        raise ValueError(
            f"QuantFuncFastVAE: backend must be one of {list(_VALID_BACKENDS)}, got {backend!r}"
        )
    return backend


def validate_precision_choice(precision):
    if not isinstance(precision, str) or precision not in _VALID_PRECISIONS:
        raise ValueError(
            f"QuantFuncFastVAE: precision must be one of {list(_VALID_PRECISIONS)}, got {precision!r}"
        )
    return precision


def validate_attention_mode(attention_mode):
    if not isinstance(attention_mode, str) or attention_mode not in _VALID_ATTENTION_MODES:
        raise ValueError(
            f"QuantFuncFastVAE: attention_mode must be one of {list(_VALID_ATTENTION_MODES)}, got {attention_mode!r}"
        )
    return attention_mode


def resolve_effective_backend(backend="auto"):
    """Combine node backend parameter with QF_VAE_BACKEND environment override."""
    choice = validate_backend_choice(backend)
    if choice != "auto":
        return choice
    raw = os.environ.get(_ENV_VAE_BACKEND, "auto")
    env_mode = raw.strip().lower() if isinstance(raw, str) else ""
    if not env_mode:
        return "auto"
    if env_mode not in _VALID_BACKENDS:
        raise ValueError(
            f"QuantFuncFastVAE: {_ENV_VAE_BACKEND} must be one of {list(_VALID_BACKENDS)}, got {raw!r}"
        )
    return env_mode


def resolve_fast_vae_dtype(precision, device, *, lib=None, checkpoint_dtype=None, family=None):
    """Resolve target torch.dtype with hardware BF16 guard on pre-Ampere GPUs."""
    choice = validate_precision_choice(precision)
    if family == "ltx25_audio" and choice in ("auto", "fp32"):
        return torch.float32
    dev = torch.device(device)
    if dev.type == "cpu":
        if choice == "fp16":
            raise ValueError(
                "QuantFuncFastVAE: precision='fp16' is not supported on CPU; select 'auto', 'bf16', or 'fp32'"
            )
        return torch.bfloat16 if choice == "bf16" else torch.float32

    if choice == "fp32":
        return torch.float32
    if choice == "fp16":
        return torch.float16

    native_bf16 = device_supports_native_bf16(dev, lib=lib)
    if choice == "bf16":
        if not native_bf16:
            _log.warning(
                "[qf_native] QuantFuncFastVAE: target GPU lacks native BF16 tensor support; "
                "using FP16 instead of BF16."
            )
            return torch.float16
        return torch.bfloat16

    # choice == "auto"
    if not native_bf16:
        return torch.float16
    if checkpoint_dtype == "F16":
        return torch.float16
    return torch.bfloat16


def _torch_to_qf_dtype(dt):
    return {
        torch.float32: qfe.QF_DTYPE_FP32,
        torch.float16: qfe.QF_DTYPE_FP16,
        torch.bfloat16: qfe.QF_DTYPE_BF16,
        torch.uint8: qfe._QF_DTYPE_UINT8,
    }.get(dt)


def _resolve_producer_stream(t):
    if getattr(t.device, "type", None) != "cuda" or not torch.cuda.is_available():
        return 0
    try:
        cs = torch.cuda.current_stream(t.device)
        raw = int(getattr(cs, "cuda_stream", 0) or 0)
        return raw if raw != 0 else 1
    except Exception:  # noqa: BLE001
        return 0


_intermediate_device = qfh3._intermediate_device


# -- Header-only universal VAE checkpoint detection ---------------------------

@dataclass(frozen=True)
class FastVaeSpec:
    """Validated structural and quantization summary probed from a VAE safetensors header."""

    path: str
    family: str  # "h3" | "autoencoder_kl_2d" | "wan_causal_3d" | "ltx25_video_na" | "ltx25_video_conv" | "ltx25_audio" | "unsupported"
    vae_arch: str  # C-API vae_arch or "unsupported"
    key_style: str  # "h3" | "comfy" | "diffusers" | "wan21" | "wan22" | "diffusers_wan" | "ltx25_na" | "ltx25_conv" | "ltx25_audio" | "unknown"
    latent_channels: int
    in_channels: int
    out_channels: int
    spatial_downscale_ratio: int
    temporal_downscale_ratio: int
    latent_dim: int
    not_video: bool
    truncates_unaligned_video_frames: bool
    pad_channel_value: float | None
    has_encoder: bool
    has_bn: bool
    has_quant_conv: bool
    has_post_quant_conv: bool
    patch_size: int
    temporal_kernel: int
    quant: str  # "dense" | "int8_tensorwise"
    checkpoint_dtype: str
    unsupported_reason: str | None = None
    h3_spec: object | None = None
    ltx_stats: tuple[tuple[float, ...], tuple[float, ...]] | None = None
    audio_info: dict | None = None


def _unsupported_spec(path, reason, checkpoint_dtype="F32"):
    return FastVaeSpec(
        path=os.fspath(path),
        family="unsupported",
        vae_arch="unsupported",
        key_style="unknown",
        latent_channels=0,
        in_channels=0,
        out_channels=0,
        spatial_downscale_ratio=1,
        temporal_downscale_ratio=1,
        latent_dim=2,
        not_video=True,
        truncates_unaligned_video_frames=False,
        pad_channel_value=None,
        has_encoder=False,
        has_bn=False,
        has_quant_conv=False,
        has_post_quant_conv=False,
        patch_size=1,
        temporal_kernel=1,
        quant="dense",
        checkpoint_dtype=checkpoint_dtype,
        unsupported_reason=reason,
    )


def _validate_conv_quant_metadata(fh, data_start, tensors, metadata):
    """Validate optional int8_tensorwise (convrot=false) conv quantization metadata fail-closed."""
    max_cq = int(qfh3._MAX_COMFY_QUANT_BYTES)
    quant_layers = 0

    if "_quantization_metadata" in metadata:
        raw_qm = metadata["_quantization_metadata"]
        if not isinstance(raw_qm, str):
            raise ValueError("QuantFuncFastVAE: _quantization_metadata must be a JSON string")
        qmeta = qfh3._strict_json_loads(raw_qm, context="_quantization_metadata")
        if not isinstance(qmeta, dict):
            raise ValueError("QuantFuncFastVAE: _quantization_metadata must be a JSON object")
        layers = qmeta.get("layers", {})
        if not isinstance(layers, dict):
            raise ValueError("QuantFuncFastVAE: _quantization_metadata.layers must be a JSON object")
        for layer_name, desc in layers.items():
            if not isinstance(desc, dict):
                raise ValueError(f"QuantFuncFastVAE: invalid quantization entry for {layer_name!r}")
            fmt = desc.get("format")
            if fmt != _SUPPORTED_CONV_QUANT_FORMAT:
                raise ValueError(
                    f"QuantFuncFastVAE: unsupported quantization format {fmt!r} on {layer_name!r}; "
                    f"only {_SUPPORTED_CONV_QUANT_FORMAT!r} is supported for Conv-ResNet VAEs"
                )
            convrot = desc.get("convrot", False)
            if not isinstance(convrot, bool) or convrot:
                raise ValueError(
                    f"QuantFuncFastVAE: convrot must be false for Conv-ResNet VAE layer {layer_name!r}"
                )
            w_info = tensors.get(f"{layer_name}.weight")
            ws_info = tensors.get(f"{layer_name}.weight_scale")
            if w_info is None or w_info["dtype"] != "I8":
                raise ValueError(
                    f"QuantFuncFastVAE: quantized layer {layer_name!r} requires I8 weight tensor"
                )
            if ws_info is None or ws_info["dtype"] not in _DENSE_ST_DTYPES:
                raise ValueError(
                    f"QuantFuncFastVAE: quantized layer {layer_name!r} requires floating weight_scale tensor"
                )
            if len(w_info["shape"]) not in (2, 4, 5) or not w_info["shape"] or w_info["shape"][0] <= 0:
                raise ValueError(f"QuantFuncFastVAE: invalid quantized weight shape on {layer_name!r}")
            out_ch = int(w_info["shape"][0])
            ws_shape = tuple(ws_info["shape"])
            if ws_shape not in ((), (1,), (out_ch,), (out_ch, 1)):
                raise ValueError(
                    f"QuantFuncFastVAE: weight_scale shape {ws_shape!r} incompatible with out_ch={out_ch} "
                    f"on {layer_name!r}"
                )
            quant_layers += 1

    for k, info in tensors.items():
        if not k.endswith(".comfy_quant"):
            continue
        nbytes = info["data_offsets"][1] - info["data_offsets"][0]
        if nbytes <= 0 or nbytes > max_cq:
            raise ValueError(
                f"QuantFuncFastVAE: .comfy_quant tensor {k!r} size {nbytes} exceeds limit 1..{max_cq}"
            )
        if info["dtype"] not in ("U8", "I8"):
            raise ValueError(
                f"QuantFuncFastVAE: .comfy_quant tensor {k!r} must be U8/I8, got {info['dtype']!r}"
            )
        raw_cq = qfh3._read_tensor_bytes(fh, data_start, info)
        try:
            cq_text = raw_cq.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"QuantFuncFastVAE: .comfy_quant tensor {k!r} is not valid UTF-8: {exc}") from exc
        cq_obj = qfh3._strict_json_loads(cq_text, context=f".comfy_quant ({k})")
        if not isinstance(cq_obj, dict):
            raise ValueError(f"QuantFuncFastVAE: .comfy_quant tensor {k!r} must decode to a JSON object")
        fmt = cq_obj.get("format")
        if fmt != _SUPPORTED_CONV_QUANT_FORMAT:
            raise ValueError(
                f"QuantFuncFastVAE: unsupported quantization format {fmt!r} on {k!r}; "
                f"only {_SUPPORTED_CONV_QUANT_FORMAT!r} is supported"
            )
        convrot = cq_obj.get("convrot", False)
        if not isinstance(convrot, bool) or convrot:
            raise ValueError(f"QuantFuncFastVAE: convrot must be false on Conv-ResNet VAE layer {k!r}")
        base = k[: -len(".comfy_quant")]
        w_info = tensors.get(f"{base}.weight")
        ws_info = tensors.get(f"{base}.weight_scale")
        if w_info is None or w_info["dtype"] != "I8":
            raise ValueError(f"QuantFuncFastVAE: quantized layer {base!r} requires I8 weight tensor")
        if ws_info is None or ws_info["dtype"] not in _DENSE_ST_DTYPES:
            raise ValueError(f"QuantFuncFastVAE: quantized layer {base!r} requires floating weight_scale tensor")
        out_ch = int(w_info["shape"][0]) if w_info["shape"] else 0
        ws_shape = tuple(ws_info["shape"])
        if out_ch <= 0 or ws_shape not in ((), (1,), (out_ch,), (out_ch, 1)):
            raise ValueError(
                f"QuantFuncFastVAE: weight_scale shape {ws_shape!r} incompatible with out_ch={out_ch} on {base!r}"
            )
        quant_layers += 1

    # Also catch orphan I8 conv weights lacking metadata
    if quant_layers == 0 and any(
        info["dtype"] == "I8" and k.endswith(".weight") for k, info in tensors.items()
    ):
        raise ValueError(
            "QuantFuncFastVAE: found I8 weights without valid int8_tensorwise quantization metadata"
        )

    return _SUPPORTED_CONV_QUANT_FORMAT if quant_layers > 0 else "dense"


def _dominant_float_dtype(tensors):
    for key in (
        "decoder.conv_in.weight",
        "decoder.conv1.weight",
        "decoder.conv_out.weight",
        "decoder.head.2.weight",
    ):
        info = tensors.get(key)
        if info is not None and info["dtype"] in _DENSE_ST_DTYPES:
            return info["dtype"]
    for info in tensors.values():
        if info["dtype"] in _DENSE_ST_DTYPES:
            return info["dtype"]
    return "F32"


def _decode_1d_float_tensor(fh, data_start, info, *, max_bytes):
    nbytes = info["data_offsets"][1] - info["data_offsets"][0]
    if nbytes <= 0 or nbytes > max_bytes:
        raise ValueError(f"QuantFuncFastVAE: stat tensor byte length {nbytes} out of bounds (1..{max_bytes})")
    raw = qfh3._read_tensor_bytes(fh, data_start, info)
    dt = info["dtype"]
    if dt == "F32":
        vals = struct.unpack(f"<{len(raw) // 4}f", raw)
    elif dt == "F16":
        vals = struct.unpack(f"<{len(raw) // 2}e", raw)
    elif dt == "BF16":
        u16s = struct.unpack(f"<{len(raw) // 2}H", raw)
        vals = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    else:
        raise ValueError(f"QuantFuncFastVAE: stat tensor must be F32/F16/BF16, got {dt!r}")
    out = tuple(float(v) for v in vals)
    if not all(math.isfinite(v) for v in out):
        raise ValueError("QuantFuncFastVAE: stat tensor contains non-finite values")
    return out


def _read_ltx25_stats_and_meta(fh, data_start, tensors, metadata, *, prefix=""):
    d = _ltx25_defaults()
    cfg_obj = {}
    if isinstance(metadata, dict) and "config" in metadata:
        raw_cfg = metadata["config"]
        if not isinstance(raw_cfg, str):
            raise ValueError("QuantFuncFastVAE: LTX-2.5 metadata['config'] must be a JSON string")
        if len(raw_cfg.encode("utf-8")) > d.max_meta_cfg_bytes:
            raise ValueError("QuantFuncFastVAE: LTX-2.5 metadata['config'] exceeds size limit")
        parsed = qfh3._strict_json_loads(raw_cfg, context="LTX-2.5 metadata.config")
        if not isinstance(parsed, dict):
            raise ValueError("QuantFuncFastVAE: LTX-2.5 metadata.config must decode to a JSON object")
        cfg_obj = parsed

    mean_key = f"{prefix}per_channel_statistics.mean-of-means"
    std_key = f"{prefix}per_channel_statistics.std-of-means"
    stats = None
    if mean_key in tensors or std_key in tensors:
        if mean_key not in tensors or std_key not in tensors:
            raise ValueError("QuantFuncFastVAE: incomplete LTX-2.5 per_channel_statistics pair")
        means = _decode_1d_float_tensor(fh, data_start, tensors[mean_key], max_bytes=d.max_stat_tensor_bytes)
        stds = _decode_1d_float_tensor(fh, data_start, tensors[std_key], max_bytes=d.max_stat_tensor_bytes)
        if not means or len(means) != len(stds):
            raise ValueError("QuantFuncFastVAE: mismatched LTX-2.5 per_channel_statistics lengths")
        stats = (means, stds)
    return stats, cfg_obj


def detect_fast_vae_checkpoint(path, *, raise_on_unsupported=False):
    """Detect and fail-closed validate any supported VAE checkpoint from its safetensors header."""
    with qfh3._open_validated_safetensors_fd(path) as (fh, file_size):
        tensors, metadata, data_start, _fsize = qfh3._parse_safetensors_header_from_fh(fh, file_size)
        path_s = os.fspath(path)
        dom_dtype = _dominant_float_dtype(tensors)

        def _reject(code, detail):
            if raise_on_unsupported:
                raise ValueError(f"QuantFuncFastVAE [{code}]: {detail}")
            return _unsupported_spec(path_s, code, checkpoint_dtype=dom_dtype)

        # 1. Explicit fail-closed rejections before family dispatch.
        if "pre_block.attn.zero_k_bias" in tensors:
            return _reject("VF_REJ_AUD", "Audio VAE checkpoints are not supported by QuantFuncFastVAE")

        has_ltx_aud_dec = "audio_vae.decoder.conv_in.conv.weight" in tensors
        has_ltx_voc = (
            "vocoder.vocoder.resblocks.0.convs1.0.weight" in tensors
            or "vocoder.resblocks.0.convs1.0.weight" in tensors
        )
        if has_ltx_aud_dec and has_ltx_voc:
            if any(info["dtype"] in _FP8_ST_DTYPES for info in tensors.values()):
                return _reject("VF_REJ_FP8", "FP8 VAE checkpoints are not supported by native acceleration")
            quant = _validate_conv_quant_metadata(fh, data_start, tensors, metadata)
            ltx_stats, cfg_obj = _read_ltx25_stats_and_meta(
                fh, data_start, tensors, metadata, prefix="audio_vae."
            )
            d = _ltx25_defaults()
            av_cfg = cfg_obj.get("audio_vae", {}) if isinstance(cfg_obj, dict) else {}
            av_model = av_cfg.get("model", {}) if isinstance(av_cfg, dict) else {}
            av_params = av_model.get("params", {}) if isinstance(av_model, dict) else {}
            dd = av_params.get("ddconfig", {}) if isinstance(av_params, dict) else {}
            voc_cfg = cfg_obj.get("vocoder", {}) if isinstance(cfg_obj, dict) else {}
            bwe_cfg = voc_cfg.get("bwe", {}) if isinstance(voc_cfg, dict) else {}
            has_bwe = bool(bwe_cfg) or any("bwe" in k for k in tensors)
            z_ch = int(dd.get("z_channels", tensors["audio_vae.decoder.conv_in.conv.weight"]["shape"][1] or d.audio_z_ch))
            in_ch = int(dd.get("in_channels", d.audio_ch))
            out_ch = int(dd.get("out_ch", d.audio_ch))
            mel_bins = int(dd.get("mel_bins", d.audio_mel_bins))
            freq_bins = max(1, mel_bins // d.audio_ds)
            sr_in = int(av_params.get("sampling_rate", d.audio_sr_in))
            stft_cfg = av_cfg.get("preprocessing", {}).get("stft", {}) if isinstance(av_cfg, dict) else {}
            hop_len = int(stft_cfg.get("hop_length", d.audio_hop)) if isinstance(stft_cfg, dict) else d.audio_hop
            default_sr_out = d.audio_sr_out_bwe if has_bwe else d.audio_sr_out_base
            sr_out = int(bwe_cfg.get("output_sampling_rate", default_sr_out)) if isinstance(bwe_cfg, dict) else default_sr_out
            has_enc = "audio_vae.encoder.conv_in.conv.weight" in tensors or "encoder.conv_in.conv.weight" in tensors
            return FastVaeSpec(
                path=path_s,
                family="ltx25_audio",
                vae_arch="ltx25_audio",
                key_style="ltx25_audio",
                latent_channels=z_ch,
                in_channels=in_ch,
                out_channels=out_ch,
                spatial_downscale_ratio=d.audio_ratio,
                temporal_downscale_ratio=1,
                latent_dim=2,
                not_video=True,
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=has_enc,
                has_bn=False,
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=1,
                temporal_kernel=1,
                quant=quant,
                checkpoint_dtype=dom_dtype,
                ltx_stats=ltx_stats,
                audio_info={
                    "latent_frequency_bins": freq_bins,
                    "input_sample_rate": sr_in,
                    "output_sample_rate": sr_out,
                    "mel_hop_length": hop_len,
                    "latent_downsample_factor": d.audio_ds,
                    "has_bwe": has_bwe,
                    "audio_channels": out_ch,
                },
            )
        if has_ltx_aud_dec or has_ltx_voc:
            return _reject("VF_REJ_AUD", "Audio VAE checkpoints are not supported by QuantFuncFastVAE")

        is_h3_candidate = (
            any(k in tensors for k in _H3_ANCHOR_KEYS)
            or qfh3._is_sealed_h3_video_vae_header(metadata, tensors)
        )

        if not is_h3_candidate and any(info["dtype"] in _FP8_ST_DTYPES for info in tensors.values()):
            return _reject(
                "VF_REJ_FP8",
                "FP8 VAE checkpoints are not supported by native acceleration",
            )

        is_ltx_na = "decoder.conv_in_x_t.weight" in tensors
        is_ltx_conv = "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight" in tensors
        if is_ltx_na or is_ltx_conv:
            quant = _validate_conv_quant_metadata(fh, data_start, tensors, metadata)
            ltx_stats, cfg_obj = _read_ltx25_stats_and_meta(fh, data_start, tensors, metadata)
            d = _ltx25_defaults()
            cin = tensors.get("decoder.conv_in.weight") or tensors.get("decoder.conv_in.conv.weight")
            z_ch = int(cin["shape"][1]) if (cin is not None and len(cin["shape"]) >= 2) else d.video_z_ch
            has_enc = "encoder.conv_in.conv.weight" in tensors or "encoder.conv_in.weight" in tensors
            return FastVaeSpec(
                path=path_s,
                family="ltx25_video_na" if is_ltx_na else "ltx25_video_conv",
                vae_arch="ltx25_video",
                key_style="ltx25_na" if is_ltx_na else "ltx25_conv",
                latent_channels=z_ch,
                in_channels=d.video_ch,
                out_channels=d.video_ch,
                spatial_downscale_ratio=d.video_sp_ratio,
                temporal_downscale_ratio=d.video_tm_ratio,
                latent_dim=3,
                not_video=False,
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=has_enc,
                has_bn=False,
                has_quant_conv=False,
                has_post_quant_conv=False,
                patch_size=4,
                temporal_kernel=3,
                quant=quant,
                checkpoint_dtype=dom_dtype,
                ltx_stats=ltx_stats,
            )

        if "decoder.conv_in.conv.weight" in tensors:
            return _reject(
                "VF_REJ_COG",
                "CogVideoX and legacy 3D conv VAE checkpoints are outside Universal Fast VAE scope",
            )

        if (
            "decoder.up_blocks.2.upsamplers.0.upscale_conv.weight" in tensors
            or any(k.endswith(".upscale_conv.weight") for k in tensors)
        ):
            return _reject("VF_REJ_SEEDVR2", "SeedVR2 VAE checkpoints are not supported natively")

        if "decoder.mid.block_1.mix_factor" in tensors:
            return _reject("VF_REJ_SVD", "SVD Temporal VideoDecoder checkpoints are not supported natively")

        if any(k.startswith("student.dconv_encoder.") for k in tensors):
            return _reject("VF_REJ_MAGE", "Mage-VAE checkpoints are not supported natively")

        if "decoder.22.bias" in tensors or (
            "decoder.1.weight" in tensors and "decoder.conv_in.weight" not in tensors
        ):
            return _reject("VF_REJ_TAE", "TAESD/TAEHV checkpoints are not supported natively")

        # 2. MiniMax-H3 video/image VAE delegation (dense, INT8, unsealed 4-bit, and sealed 4-bit).
        if is_h3_candidate:
            h3_spec = qfh3.detect_h3_vae_checkpoint(path_s, validate_scales=True)
            h3_arch_map = {
                "sol": "minimax_h3_sol",
                "vit2d": "minimax_h3_image",
                "ph3_vit": "minimax_ph3_image",
                "vit3d": "minimax_h3_native",
                "sealed_h3": "auto",
            }
            return FastVaeSpec(
                path=path_s,
                family="h3",
                vae_arch=h3_arch_map.get(h3_spec.arch, "minimax_h3_native"),
                key_style="h3",
                latent_channels=int(h3_spec.latent_channels),
                in_channels=int(h3_spec.out_channels),
                out_channels=int(h3_spec.out_channels),
                spatial_downscale_ratio=int(h3_spec.vae_ratio),
                temporal_downscale_ratio=int(h3_spec.vae_ratio_t),
                latent_dim=3,
                not_video=(int(h3_spec.vae_ratio_t) == 1),
                truncates_unaligned_video_frames=False,
                pad_channel_value=None,
                has_encoder=bool(h3_spec.has_encoder),
                has_bn=False,
                has_quant_conv=(h3_spec.quant_conv_prefix is not None),
                has_post_quant_conv=(h3_spec.post_quant_conv_prefix is not None),
                patch_size=1,
                temporal_kernel=1,
                quant=str(h3_spec.quant),
                checkpoint_dtype=dom_dtype,
                h3_spec=h3_spec,
            )

        # 3. Family B: Wan Causal 3D (Wan 2.1 / Wan 2.2 TI2V / Qwen-Image Classic & Layered / Qwen-Image 2.1)
        is_diffusers_wan = (
            "decoder.up_blocks.0.resnets.0.norm1.gamma" in tensors
            and "decoder.conv_in.weight" in tensors
            and len(tensors["decoder.conv_in.weight"]["shape"]) == 5
        )
        is_native_wan = "decoder.middle.0.residual.0.gamma" in tensors

        if is_diffusers_wan or is_native_wan:
            quant = _validate_conv_quant_metadata(fh, data_start, tensors, metadata)
            if is_diffusers_wan:
                cin = tensors["decoder.conv_in.weight"]["shape"]
                cout = tensors.get("decoder.conv_out.weight")
                if cout is None or len(cout["shape"]) != 5:
                    raise ValueError("QuantFuncFastVAE: Diffusers Wan checkpoint missing 5D decoder.conv_out.weight")
                z_dim = int(cin[1])
                out_ch = int(cout["shape"][0])
                tk = int(cout["shape"][2])
                has_enc = "encoder.conv_in.weight" in tensors
                in_ch = int(tensors["encoder.conv_in.weight"]["shape"][1]) if has_enc else out_ch
                n_sp = len({int(m.group(1)) for k in tensors for m in (_WAN_DIFFUSERS_SPATIAL_UP_RE.match(k),) if m})
                n_tm = len({int(m.group(1)) for k in tensors for m in (_WAN_DIFFUSERS_TIME_UP_RE.match(k),) if m})
                sp_ratio = 1 << (n_sp if n_sp > 0 else 3)
                tm_ratio = 1 << (n_tm if n_tm > 0 else 2)
                return FastVaeSpec(
                    path=path_s,
                    family="wan_causal_3d",
                    vae_arch="wan21_causal3d",
                    key_style="diffusers_wan",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    spatial_downscale_ratio=sp_ratio,
                    temporal_downscale_ratio=tm_ratio,
                    latent_dim=3,
                    not_video=False,
                    truncates_unaligned_video_frames=(tm_ratio > 1),
                    pad_channel_value=1.0 if out_ch == 4 or in_ch == 4 else None,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("quant_conv.weight" in tensors),
                    has_post_quant_conv=("post_quant_conv.weight" in tensors),
                    patch_size=1,
                    temporal_kernel=tk,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            conv1 = tensors.get("decoder.conv1.weight")
            head2 = tensors.get("decoder.head.2.weight")
            if conv1 is None or head2 is None or len(conv1["shape"]) != 5 or len(head2["shape"]) != 5:
                raise ValueError("QuantFuncFastVAE: Wan checkpoint missing 5D decoder.conv1.weight / decoder.head.2.weight")
            z_dim = int(conv1["shape"][1])
            head_out_ch = int(head2["shape"][0])
            tk = int(head2["shape"][2])
            has_enc = "encoder.conv1.weight" in tensors
            is_nested = "decoder.upsamples.0.upsamples.0.residual.2.weight" in tensors

            if is_nested and tk == 1:
                # Qwen-Image 2.1: 5-stage Wan 2.2 layout, temporal_kernel=1, patch_size=1, 4ch RGBA
                stages = {int(m.group(1)) for k in tensors for m in (_WAN_NESTED_STAGE_RE.match(k),) if m}
                sp_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_SPATIAL_UP_RE.match(k),)
                    if m
                }
                n_sp = len(sp_ups) if sp_ups else max(1, len(stages) - 1)
                sp_ratio = 1 << n_sp
                in_ch = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
                return FastVaeSpec(
                    path=path_s,
                    family="wan_causal_3d",
                    vae_arch="qwen_image21_causal3d",
                    key_style="wan22",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=head_out_ch,
                    spatial_downscale_ratio=sp_ratio,
                    temporal_downscale_ratio=1,
                    latent_dim=2,
                    not_video=True,
                    truncates_unaligned_video_frames=False,
                    pad_channel_value=1.0,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("conv1.weight" in tensors),
                    has_post_quant_conv=("conv2.weight" in tensors),
                    patch_size=1,
                    temporal_kernel=1,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            if is_nested:
                # Wan 2.2 TI2V 5B (48ch, patch_size=2, 4x16x16)
                patch_size = 2 if (head_out_ch > 4 and head_out_ch % 4 == 0) else 1
                out_ch = head_out_ch // (patch_size * patch_size)
                enc_in_raw = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
                in_ch = enc_in_raw // (patch_size * patch_size) if (patch_size > 1 and enc_in_raw % (patch_size * patch_size) == 0) else out_ch
                sp_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_SPATIAL_UP_RE.match(k),)
                    if m
                }
                tm_ups = {
                    (int(m.group(1)), int(m.group(2)))
                    for k in tensors
                    for m in (_WAN_NESTED_TIME_UP_RE.match(k),)
                    if m
                }
                n_sp = len(sp_ups) if sp_ups else 3
                n_tm = len(tm_ups) if tm_ups else 2
                sp_ratio = (1 << n_sp) * patch_size
                tm_ratio = 1 << n_tm
                return FastVaeSpec(
                    path=path_s,
                    family="wan_causal_3d",
                    vae_arch="wan22_ti2v_causal3d",
                    key_style="wan22",
                    latent_channels=z_dim,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    spatial_downscale_ratio=sp_ratio,
                    temporal_downscale_ratio=tm_ratio,
                    latent_dim=3,
                    not_video=False,
                    truncates_unaligned_video_frames=(tm_ratio > 1),
                    pad_channel_value=1.0 if out_ch == 4 or in_ch == 4 else None,
                    has_encoder=has_enc,
                    has_bn=False,
                    has_quant_conv=("conv1.weight" in tensors),
                    has_post_quant_conv=("conv2.weight" in tensors),
                    patch_size=patch_size,
                    temporal_kernel=tk,
                    quant=quant,
                    checkpoint_dtype=dom_dtype,
                )

            # Wan 2.1 flat layout (16ch 3D RGB/RGBA)
            n_sp = len({int(m.group(1)) for k in tensors for m in (_WAN_FLAT_SPATIAL_UP_RE.match(k),) if m})
            n_tm = len({int(m.group(1)) for k in tensors for m in (_WAN_FLAT_TIME_UP_RE.match(k),) if m})
            sp_ratio = 1 << (n_sp if n_sp > 0 else 3)
            tm_ratio = 1 << (n_tm if n_tm > 0 else 2)
            in_ch = int(tensors["encoder.conv1.weight"]["shape"][1]) if has_enc else head_out_ch
            return FastVaeSpec(
                path=path_s,
                family="wan_causal_3d",
                vae_arch="wan21_causal3d",
                key_style="wan21",
                latent_channels=z_dim,
                in_channels=in_ch,
                out_channels=head_out_ch,
                spatial_downscale_ratio=sp_ratio,
                temporal_downscale_ratio=tm_ratio,
                latent_dim=3,
                not_video=False,
                truncates_unaligned_video_frames=(tm_ratio > 1),
                pad_channel_value=1.0 if head_out_ch == 4 or in_ch == 4 else None,
                has_encoder=has_enc,
                has_bn=False,
                has_quant_conv=("conv1.weight" in tensors),
                has_post_quant_conv=("conv2.weight" in tensors),
                patch_size=1,
                temporal_kernel=tk,
                quant=quant,
                checkpoint_dtype=dom_dtype,
            )

        # 4. Family A: AutoencoderKL2D (FLUX.2 32ch+BN, FLUX.1/Z-Image 16ch, SDXL/SD3 4ch/16ch)
        if "decoder.conv_in.weight" in tensors:
            cin_info = tensors["decoder.conv_in.weight"]
            cin_shape = cin_info["shape"]
            if len(cin_shape) == 5 and int(cin_shape[1]) in (32, 64):
                return _reject(
                    "VF_REJ_HUNYUAN",
                    "5D HunyuanVideo VAE checkpoints are not supported by AutoencoderKL2D",
                )
            if len(cin_shape) == 4 and int(cin_shape[1]) == 64:
                return _reject(
                    "VF_REJ_HUNYUAN",
                    "64ch 32x HunyuanVideo VAE checkpoints are not supported by AutoencoderKL2D",
                )
            if len(cin_shape) != 4:
                return _reject(
                    "VF_REJ_UNSUPPORTED",
                    f"Unsupported decoder.conv_in.weight rank {len(cin_shape)}",
                )

            is_diffusers = (
                "decoder.up_blocks.0.resnets.0.conv1.weight" in tensors
                or "decoder.up_blocks.0.resnets.0.norm1.weight" in tensors
            )
            is_comfy = "decoder.up.0.block.0.conv1.weight" in tensors
            if is_diffusers == is_comfy:
                return _reject(
                    "VF_REJ_UNSUPPORTED",
                    "2D VAE checkpoint must match either ComfyUI/BFL or Diffusers up-block layout",
                )
            cout_info = tensors.get("decoder.conv_out.weight")
            if cout_info is None or len(cout_info["shape"]) != 4:
                raise ValueError("QuantFuncFastVAE: 2D VAE checkpoint missing 4D decoder.conv_out.weight")

            quant = _validate_conv_quant_metadata(fh, data_start, tensors, metadata)
            z_ch = int(cin_shape[1])
            out_ch = int(cout_info["shape"][0])
            has_enc = "encoder.conv_in.weight" in tensors
            in_ch = int(tensors["encoder.conv_in.weight"]["shape"][1]) if has_enc else out_ch
            has_bn = "bn.running_mean" in tensors or "bn.running_var" in tensors
            if has_bn:
                if "bn.running_mean" not in tensors or "bn.running_var" not in tensors:
                    raise ValueError("QuantFuncFastVAE: incomplete FLUX.2 batch-norm statistics")
                bm_info = tensors["bn.running_mean"]
                bv_info = tensors["bn.running_var"]
                if bm_info["dtype"] not in _DENSE_ST_DTYPES or bv_info["dtype"] not in _DENSE_ST_DTYPES:
                    raise ValueError("QuantFuncFastVAE: bn.running_mean/var must have floating dtype")
                if tuple(bm_info["shape"]) != (4 * z_ch,) or tuple(bv_info["shape"]) != (4 * z_ch,):
                    raise ValueError(
                        f"QuantFuncFastVAE: bn.running_mean/var shape {bm_info['shape']}/{bv_info['shape']} "
                        f"!= expected {(4 * z_ch,)}"
                    )

            if is_diffusers:
                ups = {int(m.group(1)) for k in tensors for m in (_DIFFUSERS_UPSAMPLER_RE.match(k),) if m}
                lvls = {int(m.group(1)) for k in tensors for m in (_DIFFUSERS_UP_BLOCK_RE.match(k),) if m}
            else:
                ups = {int(m.group(1)) for k in tensors for m in (_COMFY_UPSAMPLER_RE.match(k),) if m}
                lvls = {int(m.group(1)) for k in tensors for m in (_COMFY_UP_BLOCK_RE.match(k),) if m}
            n_up = len(ups) if ups else max(1, len(lvls) - 1)
            base_ratio = 1 << n_up

            has_qc = "quant_conv.weight" in tensors or "encoder.quant_conv.weight" in tensors
            has_pqc = "post_quant_conv.weight" in tensors or "decoder.post_quant_conv.weight" in tensors
            if has_bn:
                vae_arch = "flux2_kl2d"
                patch_size = 2
                latent_ch = 4 * z_ch
                sp_ratio = base_ratio * 2
            elif z_ch == 16 and not has_pqc:
                vae_arch = "flux1_kl2d"
                patch_size = 1
                latent_ch = z_ch
                sp_ratio = base_ratio
            else:
                vae_arch = "sdxl_kl2d"
                patch_size = 1
                latent_ch = z_ch
                sp_ratio = base_ratio

            return FastVaeSpec(
                path=path_s,
                family="autoencoder_kl_2d",
                vae_arch=vae_arch,
                key_style="diffusers" if is_diffusers else "comfy",
                latent_channels=latent_ch,
                in_channels=in_ch,
                out_channels=out_ch,
                spatial_downscale_ratio=sp_ratio,
                temporal_downscale_ratio=1,
                latent_dim=2,
                not_video=True,
                truncates_unaligned_video_frames=False,
                pad_channel_value=1.0 if out_ch == 4 or in_ch == 4 else None,
                has_encoder=has_enc,
                has_bn=has_bn,
                has_quant_conv=has_qc,
                has_post_quant_conv=has_pqc,
                patch_size=patch_size,
                temporal_kernel=1,
                quant=quant,
                checkpoint_dtype=dom_dtype,
            )

        return _reject("VF_REJ_UNSUPPORTED", "Unrecognized VAE checkpoint layout")


# -- Diffusers AutoencoderKLWan -> Wan 2.1 fallback key remapper --------------

def remap_diffusers_wan_state_dict(sd):
    """Map Diffusers AutoencoderKLWan keys (e.g. Qwen-Image Layered RGBA) to stock Wan 2.1 keys."""
    res_sub = {
        "norm1": "residual.0",
        "conv1": "residual.2",
        "norm2": "residual.3",
        "conv2": "residual.6",
        "conv_shortcut": "shortcut",
    }

    def _map_res_tail(tail):
        head, sep, rest = tail.partition(".")
        mapped = res_sub.get(head)
        return f"{mapped}.{rest}" if (mapped and sep and rest) else tail

    up_stages = {}
    for k in sd:
        m = _WAN_DIFFUSERS_STAGE_SLOT_RE.match(k)
        if m:
            stage = int(m.group(1))
            entry = up_stages.setdefault(stage, [set(), False])
            if m.group(3) is not None:
                entry[0].add(int(m.group(3)))
            else:
                entry[1] = True

    up_slot = {}
    flat_idx = 0
    for stage in sorted(up_stages):
        res_indices, has_up = up_stages[stage]
        for r_idx in sorted(res_indices):
            up_slot[(stage, "r", r_idx)] = flat_idx
            flat_idx += 1
        if has_up:
            up_slot[(stage, "u", 0)] = flat_idx
            flat_idx += 1

    remapped = {}
    for k, val in sd.items():
        if k.startswith("quant_conv."):
            nk = "conv1." + k[len("quant_conv."):]
        elif k.startswith("post_quant_conv."):
            nk = "conv2." + k[len("post_quant_conv."):]
        elif k.startswith(("decoder.conv_in.", "encoder.conv_in.")):
            side = k.split(".", 1)[0]
            nk = f"{side}.conv1." + k.split(".conv_in.", 1)[1]
        elif k.startswith(("decoder.norm_out.", "encoder.norm_out.")):
            side = k.split(".", 1)[0]
            nk = f"{side}.head.0." + k.split(".norm_out.", 1)[1]
        elif k.startswith(("decoder.conv_out.", "encoder.conv_out.")):
            side = k.split(".", 1)[0]
            nk = f"{side}.head.2." + k.split(".conv_out.", 1)[1]
        elif ".mid_block.resnets." in k:
            side, rest = k.split(".mid_block.resnets.", 1)
            ridx, tail = rest.split(".", 1)
            mid_idx = "0" if ridx == "0" else "2"
            nk = f"{side}.middle.{mid_idx}." + _map_res_tail(tail)
        elif ".mid_block.attentions.0." in k:
            side, tail = k.split(".mid_block.attentions.0.", 1)
            nk = f"{side}.middle.1.{tail}"
        elif k.startswith("encoder.down_blocks."):
            rest = k[len("encoder.down_blocks."):]
            idx, tail = rest.split(".", 1)
            nk = f"encoder.downsamples.{idx}." + _map_res_tail(tail)
        elif k.startswith("decoder.up_blocks."):
            m_r = _WAN_DIFFUSERS_RESNET_KEY_RE.match(k)
            if m_r:
                fi = up_slot[(int(m_r.group(1)), "r", int(m_r.group(2)))]
                nk = f"decoder.upsamples.{fi}." + _map_res_tail(m_r.group(3))
            else:
                m_u = _WAN_DIFFUSERS_UPSAMPLER_KEY_RE.match(k)
                if m_u:
                    fi = up_slot[(int(m_u.group(1)), "u", 0)]
                    nk = f"decoder.upsamples.{fi}.{m_u.group(2)}"
                else:
                    nk = k
        else:
            nk = k
        remapped[nk] = val
    return remapped


# -- Shared-cache lazy native handle with encode + batch decode ---------------

class QFLazyFastVaeEngine(qfh3.QFLazyVaeEngine):
    """QFLazyVaeEngine extension adding qf_vae_encode* and qf_vae_decode_batch forwarding."""

    def has_encoder(self):
        real = self.ensure()
        deleg = getattr(real, "has_encoder", None)
        if callable(deleg):
            return bool(deleg())
        if not has_native_vae_encode_api(real.lib):
            return False
        if real.vae is None:
            return False
        out = ctypes.c_int32(0)
        st = real.lib.qf_vae_has_encoder(real.vae, ctypes.byref(out))
        if st != qfe.QF_OK:
            raise RuntimeError(f"qf_vae_has_encoder failed (status {st}): {qfe.last_err(real.lib)}")
        return bool(out.value)

    def new_encode_params(self):
        enc_cls = get_vae_encode_params_cls()
        lib = self.lib
        factory = getattr(lib, "qf_default_vae_encode_params", None) if lib is not None else None
        params = factory() if callable(factory) else None
        if not isinstance(params, enc_cls):
            params = enc_cls()
        if not params.struct_size:
            params.struct_size = ctypes.sizeof(enc_cls)
        return params

    def query_encode_output_shape(self, params):
        real = self.ensure()
        deleg = getattr(real, "query_encode_output_shape", None)
        if callable(deleg):
            return deleg(params)
        if not has_native_vae_encode_api(real.lib):
            raise qfe.QFVaeUnsupportedError(
                "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
            )
        if real.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        out_dims = (ctypes.c_int32 * 5)()
        out_bytes = ctypes.c_uint64(0)
        st = real.lib.qf_vae_query_encode_output_shape(
            real.vae, ctypes.byref(params), out_dims, ctypes.byref(out_bytes)
        )
        if st == qfe.QF_ERR_UNSUPPORTED:
            raise qfe.QFVaeUnsupportedError(
                f"qf_vae_query_encode_output_shape unsupported: {qfe.last_err(real.lib)}"
            )
        if st != qfe.QF_OK:
            raise RuntimeError(
                f"qf_vae_query_encode_output_shape failed (status {st}): {qfe.last_err(real.lib)}"
            )
        return tuple(int(d) for d in out_dims), int(out_bytes.value)

    def encode(self, params):
        real = self.ensure()
        deleg = getattr(real, "encode", None)
        if callable(deleg):
            return deleg(params)
        if not has_native_vae_encode_api(real.lib):
            raise qfe.QFVaeUnsupportedError(
                "Loaded QuantFunc engine library does not expose qf_vae_encode* C-API symbols"
            )
        if real.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        st = real.lib.qf_vae_encode(real.vae, ctypes.byref(params))
        if st == qfe.QF_OK:
            return
        detail = qfe.last_err(real.lib)
        if st == qfe.QF_ERR_UNSUPPORTED:
            raise qfe.QFVaeUnsupportedError(f"qf_vae_encode unsupported: {detail}")
        if st == qfe.QF_ERR_OOM:
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None) or getattr(torch, "OutOfMemoryError", None)
            msg = f"QuantFunc native VAE encode out of memory (QF_ERR_OOM): {detail}"
            if oom_cls is not None:
                raise oom_cls(msg)
            raise RuntimeError(msg)
        raise RuntimeError(f"qf_vae_encode failed (status {st}): {detail}")

    def decode_batch(self, params):
        real = self.ensure()
        deleg = getattr(real, "decode_batch", None)
        if callable(deleg):
            return deleg(params)
        if real.vae is None:
            raise RuntimeError("qf_native VAE: no live qf_vae_t handle")
        fn = getattr(real.lib, "qf_vae_decode_batch", None)
        if not callable(fn):
            raise qfe.QFVaeUnsupportedError("Loaded engine library lacks qf_vae_decode_batch")
        st = fn(real.vae, ctypes.byref(params))
        if st == qfe.QF_OK:
            return
        detail = qfe.last_err(real.lib)
        if st == qfe.QF_ERR_UNSUPPORTED:
            raise qfe.QFVaeUnsupportedError(f"qf_vae_decode_batch unsupported: {detail}")
        if st == qfe.QF_ERR_OOM:
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None) or getattr(torch, "OutOfMemoryError", None)
            msg = f"QuantFunc native VAE batch decode out of memory (QF_ERR_OOM): {detail}"
            if oom_cls is not None:
                raise oom_cls(msg)
            raise RuntimeError(msg)
        raise RuntimeError(f"qf_vae_decode_batch failed (status {st}): {detail}")

    def query_audio_info(self):
        return self.ensure().query_info()

    def new_audio_decode_ex_params(self):
        real = self._real
        if real is not None and callable(getattr(real, "new_decode_ex_params", None)):
            return real.new_decode_ex_params()
        cls_p = qfe.QFAudioVaeDecodeExParams
        factory = getattr(self._lib, "qf_default_audio_vae_decode_ex_params", None) if self._lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, cls_p):
            p = cls_p()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(cls_p)
        return p

    def new_audio_encode_ex_params(self):
        real = self._real
        if real is not None and callable(getattr(real, "new_encode_ex_params", None)):
            return real.new_encode_ex_params()
        cls_p = qfe.QFAudioVaeEncodeExParams
        factory = getattr(self._lib, "qf_default_audio_vae_encode_ex_params", None) if self._lib is not None else None
        p = factory() if callable(factory) else None
        if not isinstance(p, cls_p):
            p = cls_p()
        if not p.struct_size:
            p.struct_size = ctypes.sizeof(cls_p)
        return p

    def query_audio_decode_output_shape(self, params):
        return self.ensure().query_decode_ex_output_shape(params)

    def decode_audio_ex(self, params):
        return self.ensure().decode_ex(params)

    def encode_audio_ex(self, params):
        return self.ensure().encode_ex(params)


class _PerChannelStatisticsProxy(nn.Module):
    """Lightweight LTX-2.5 per_channel_statistics proxy exposing un_normalize/normalize for LTXV* nodes."""

    def __init__(self, mean_vals, std_vals):
        super().__init__()
        self.register_buffer("mean-of-means", torch.tensor(mean_vals, dtype=torch.float32), persistent=False)
        self.register_buffer("std-of-means", torch.tensor(std_vals, dtype=torch.float32), persistent=False)

    def un_normalize(self, x):
        std = self.get_buffer("std-of-means")
        mean = self.get_buffer("mean-of-means")
        shape = (1, -1) + (1,) * max(0, x.ndim - 2)
        return (x * std.view(shape).to(device=x.device, dtype=x.dtype)) + mean.view(shape).to(
            device=x.device, dtype=x.dtype
        )

    def normalize(self, x):
        std = self.get_buffer("std-of-means")
        mean = self.get_buffer("mean-of-means")
        shape = (1, -1) + (1,) * max(0, x.ndim - 2)
        return (x - mean.view(shape).to(device=x.device, dtype=x.dtype)) / std.view(shape).to(
            device=x.device, dtype=x.dtype
        )


# -- Stock ComfyUI fallback loader --------------------------------------------

def _stock_fallback_vae_path(logical_path, resolved_path=None):
    """Preserve a .safetensors symlink path when its realpath target is an extensionless blob."""
    lp = os.fspath(logical_path)
    rp = os.path.realpath(lp) if resolved_path is None else os.path.realpath(os.fspath(resolved_path))
    if not rp.lower().endswith(".safetensors") and lp.lower().endswith(".safetensors"):
        return lp
    return rp


def _load_stock_comfy_vae(path, *, spec=None, device=None, dtype=None):
    """Load checkpoint through stock comfy.sd.VAE, remapping Diffusers Wan keys when needed."""
    if spec is not None and (
        getattr(spec, "quant", "") in ("quantfunc_sealed", "quantfunc_4bit")
        or getattr(getattr(spec, "h3_spec", None), "requires_native", False)
    ):
        raise RuntimeError(
            "QuantFuncFastVAE: 4-bit and sealed MiniMax-H3 VAE checkpoints require native CUDA acceleration "
            "and cannot fall back to stock ComfyUI VAE"
        )
    import comfy.sd as csd  # noqa: PLC0415
    import comfy.utils as cutils  # noqa: PLC0415

    sd, metadata = cutils.load_torch_file(os.fspath(path), return_metadata=True)
    if spec is not None and spec.key_style == "diffusers_wan":
        sd = remap_diffusers_wan_state_dict(sd)
    return csd.VAE(sd=sd, device=device, dtype=dtype, metadata=metadata)


# -- Native first_stage_model wrapper -----------------------------------------

@qfe.console_safe_methods
class _QuantFuncFastVaeModel(nn.Module):
    """ComfyUI first_stage_model driving native qf_vae_t for Conv-ResNet 2D/3D VAEs."""

    comfy_has_chunked_io = True
    _qf_is_native_vae = True

    def __init__(
        self,
        spec,
        target_dtype,
        handle,
        *,
        cold_fallback_bytes=0,
        target_device=None,
        require_native=False,
        attention_mode="auto",
        parallel_devices=None,
    ):
        super().__init__()
        self.spec = spec
        self.arch = spec.vae_arch
        self.family = spec.family
        self.compute_dtype = target_dtype
        self.attention_mode = validate_attention_mode(attention_mode)
        self._qf = handle
        self._qf_cold_fallback_bytes = int(cold_fallback_bytes or 0)
        self._target_device = None if target_device is None else torch.device(target_device)
        self._parallel_devices = tuple(int(d) for d in parallel_devices) if parallel_devices else None
        self._require_native = bool(require_native)
        self._backend_lock = threading.RLock()
        self._fallback_vae = None
        self.model_loaded_weight_memory = 0
        self.latent_channels = int(spec.latent_channels)
        self.in_channels = int(spec.in_channels)
        self.out_channels = int(spec.out_channels)
        self.spatial_downscale_ratio = int(spec.spatial_downscale_ratio)
        self.temporal_downscale_ratio = int(spec.temporal_downscale_ratio)
        self.has_encoder = bool(spec.has_encoder)
        self._qf_patchers = weakref.WeakSet()
        if spec.family in ("ltx25_video_na", "ltx25_video_conv"):
            if spec.ltx_stats is not None:
                means, stds = spec.ltx_stats
            else:
                means = (0.0,) * self.latent_channels
                stds = (1.0,) * self.latent_channels
            self.per_channel_statistics = _PerChannelStatisticsProxy(means, stds)
        if spec.family == "ltx25_audio":
            d = _ltx25_defaults()
            ainfo = spec.audio_info or {}
            self.latent_frequency_bins = int(ainfo.get("latent_frequency_bins", d.audio_freq_bins))
            self.sample_rate = int(ainfo.get("input_sample_rate", d.audio_sr_in))
            self.output_sample_rate = int(ainfo.get("output_sample_rate", d.audio_sr_out_bwe))
            self.mel_hop_length = int(ainfo.get("mel_hop_length", d.audio_hop))
            self.latent_downsample_factor = int(ainfo.get("latent_downsample_factor", d.audio_ds))
            self.latents_per_second = float(self.sample_rate) / float(self.mel_hop_length) / float(
                self.latent_downsample_factor
            )

    def num_of_latents_from_frames(self, frames_number: int, frame_rate: float) -> int:
        lat_per_s = getattr(self, "latents_per_second", 25.0)
        return round((float(frames_number) / float(frame_rate)) * float(lat_per_s))

    def decode_output_shape(self, input_shape, *, layout_bthwc=False):
        if len(input_shape) == 4:
            b, _c, h, w = (int(v) for v in input_shape)
            oh = h * self.spatial_downscale_ratio
            ow = w * self.spatial_downscale_ratio
            return (b, oh, ow, self.out_channels) if layout_bthwc else (b, self.out_channels, oh, ow)
        if len(input_shape) == 5:
            b, _c, t, h, w = (int(v) for v in input_shape)
            frames = 1 if self.temporal_downscale_ratio == 1 else max(1, (t - 1) * self.temporal_downscale_ratio + 1)
            oh = h * self.spatial_downscale_ratio
            ow = w * self.spatial_downscale_ratio
            return (
                (b, frames, oh, ow, self.out_channels)
                if layout_bthwc
                else (b, self.out_channels, frames, oh, ow)
            )
        raise ValueError(f"QuantFuncFastVAE: expected 4D or 5D latent shape, got {tuple(input_shape)}")

    def encode_output_shape(self, input_shape, *, layout_bthwc=False):
        r_s = self.spatial_downscale_ratio
        r_t = self.temporal_downscale_ratio
        if len(input_shape) == 4:
            if layout_bthwc:
                b, h, w, _c = (int(v) for v in input_shape)
            else:
                b, _c, h, w = (int(v) for v in input_shape)
            return (b, self.latent_channels, h // r_s, w // r_s)
        if len(input_shape) == 5:
            if layout_bthwc:
                b, f, h, w, _c = (int(v) for v in input_shape)
            else:
                b, _c, f, h, w = (int(v) for v in input_shape)
            t_lat = 1 if r_t == 1 else (1 + max(0, f - 1) // r_t)
            return (b, self.latent_channels, t_lat, h // r_s, w // r_s)
        raise ValueError(f"QuantFuncFastVAE: expected 4D or 5D pixel shape, got {tuple(input_shape)}")

    def memory_required(self, input_shape=None, cond_shapes=None, **_kw):
        if self._qf is not None and callable(getattr(self._qf, "cold_vram_need_bytes", None)):
            cold = self._qf.cold_vram_need_bytes()
            if cold is not None and getattr(cold, "bytes", None) is not None:
                return int(getattr(cold, "working_set_floor_bytes", 0) or 0)
        return int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0)

    def _validate_latent(self, z):
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            raise ValueError("QuantFuncFastVAE: latent z must be a floating-point torch.Tensor")
        if z.device.type not in ("cpu", "cuda"):
            raise ValueError(f"QuantFuncFastVAE: unsupported latent device {z.device!r}")
        if self.family == "ltx25_audio":
            freq_bins = int(getattr(self, "latent_frequency_bins", _ltx25_defaults().audio_freq_bins))
            if z.ndim != 4 or int(z.shape[1]) != self.latent_channels or int(z.shape[3]) != freq_bins or any(
                int(d) <= 0 for d in z.shape
            ):
                raise ValueError(
                    f"QuantFuncFastVAE: invalid audio latent shape {tuple(z.shape)} "
                    f"(expected [B, {self.latent_channels}, T, {freq_bins}])"
                )
        else:
            if z.ndim not in (4, 5):
                raise ValueError(f"QuantFuncFastVAE: expected 4D or 5D latent tensor, got shape {tuple(z.shape)}")
            if int(z.shape[1]) != self.latent_channels or any(int(d) <= 0 for d in z.shape):
                raise ValueError(
                    f"QuantFuncFastVAE: invalid latent shape {tuple(z.shape)} (expected C={self.latent_channels})"
                )
        if not bool(torch.isfinite(z).all().item()):
            raise ValueError("QuantFuncFastVAE: latent tensor contains non-finite values")

    def _pin_device_id(self, parallel_rank_pin=None):
        if parallel_rank_pin is not None:
            pin = int(parallel_rank_pin)
            if pin < 0:
                raise ValueError(f"QuantFuncFastVAE: parallel_rank_pin must be >= 0, got {pin}")
            if self._parallel_devices and pin < len(self._parallel_devices):
                return int(self._parallel_devices[pin])
            return pin
        return int(self._qf.device_id) if self._qf is not None else 0

    def _stage_keep_objects(self):
        kept = list(getattr(self, "_qf_patchers", ()))
        kept.append(self)
        if self._qf is not None:
            kept.append(self._qf)
        return tuple(kept)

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
        if self.family == "ltx25_audio" and shape is not None:
            d = _ltx25_defaults()
            if is_encode and len(shape) >= 3:
                act_work = max(1, int(shape[-1])) * d.audio_enc_mem_mult * dt_size
            elif len(shape) >= 4:
                act_work = max(1, int(shape[0])) * max(1, int(shape[2])) * max(1, int(shape[3])) * d.audio_dec_mem_mult * dt_size
            else:
                act_work = 0
        else:
            act_work = _fast_vae_working_set_bytes(
                shape,
                dt_size,
                spatial_ratio=self.spatial_downscale_ratio,
                temporal_ratio=self.temporal_downscale_ratio,
                is_encode=is_encode,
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
                    cold = cold_fn()
                    cold_b = int(getattr(cold, "bytes", 0) or 0) if cold is not None else 0
                except Exception:  # noqa: BLE001
                    cold_b = 0
            weights = max(cap, res, cold_b, int(getattr(self, "_qf_cold_fallback_bytes", 0) or 0))
        floor = int(self.memory_required(shape) or 0)
        budget = int(getattr(self._qf, "vram_budget_bytes", 0) or 0) if self._qf is not None else 0
        return _fast_vae_stage_vram_bytes(weights, act_work, floor, cuda_dev, vram_budget_bytes=budget)

    def _reclaim_vram_for_op(
        self, shape, tensor_device=None, *, is_encode=False, dtype=None, parallel_rank_pin=None
    ):
        cuda_dev = self._resolve_stage_cuda_device(tensor_device, parallel_rank_pin=parallel_rank_pin)
        if cuda_dev is None:
            return 0
        needed = self._stage_vram_needed_bytes(shape, cuda_dev, is_encode=is_encode, dtype=dtype)
        if needed <= 0:
            return 0
        return qfe.reclaim_comfy_vram_for_stage(needed, cuda_dev, keep_patchers=self._stage_keep_objects())

    def _ensure_native_or_fallback(self):
        if not self._qf_is_native_vae or self._qf is None:
            return False
        with self._backend_lock:
            if not self._qf_is_native_vae or self._qf is None:
                return False
            try:
                with qfe.active_stage_patchers(*self._stage_keep_objects()):
                    self._qf.ensure()
                return True
            except qfe.QFVaeUnsupportedError as exc:
                if self._require_native:
                    raise RuntimeError(str(exc)) from exc
                _log.info(
                    "[qf_native] QuantFuncFastVAE native refused checkpoint/config, falling back to stock VAE: %s",
                    exc,
                )
                self._activate_fallback_unlocked()
                return False

    def _activate_fallback_unlocked(self):
        if self._fallback_vae is None:
            self._fallback_vae = _load_stock_comfy_vae(
                self.spec.path,
                spec=self.spec,
                device=self._target_device,
                dtype=self.compute_dtype,
            )
        old_qf = self._qf
        self._qf = None
        self._qf_is_native_vae = False
        for patcher in list(self._qf_patchers):
            patcher.size = 0
        if old_qf is not None:
            try:
                old_qf.destroy()
            except Exception:  # noqa: BLE001
                pass

    def _decode_audio_native_impl(self, z, *, output_buffer=None, output_device=None, parallel_rank_pin=None):
        self._validate_latent(z)
        target_dev_id = self._pin_device_id(parallel_rank_pin)
        z_in = z
        if z_in.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            z_in = z_in.to(dtype=torch.float32)
        in_qf_dt = _torch_to_qf_dtype(z_in.dtype)
        if z_in.device.type == "cuda" and int(z_in.device.index or 0) != target_dev_id:
            z_in = z_in.to(device=torch.device("cuda", target_dev_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        info_fn = getattr(self._qf, "query_audio_info", None)
        if callable(info_fn):
            try:
                info = info_fn()
                sr_out = int(getattr(info, "output_sample_rate", 0) or 0)
                if sr_out > 0:
                    self.output_sample_rate = sr_out
            except Exception:  # noqa: BLE001
                pass

        spec_c = _capi_spec()
        params = self._qf.new_audio_decode_ex_params()
        params.latent_in = int(z_in.data_ptr())
        params.latent_in_bytes = int(z_in.numel()) * int(z_in.element_size())
        params.latent_dims = (ctypes.c_int32 * 4)(*(int(d) for d in z_in.shape))
        params.latent_dtype = int(in_qf_dt)
        params.producer_stream = _resolve_producer_stream(z_in)
        params.options_json = None
        params.flags = spec_c.aud_ex_flag_in_host if z_in.device.type == "cpu" else 0
        out_ch, out_samples, req_bytes = self._qf.query_audio_decode_output_shape(params)
        if out_ch <= 0 or out_samples <= 0:
            raise RuntimeError(
                f"QuantFuncFastVAE: qf_audio_vae_query_output_shape returned invalid ({out_ch}, {out_samples})"
            )

        out_dev = _intermediate_device() if output_device is None else torch.device(output_device)
        target_shape = (int(z_in.shape[0]), int(out_ch), int(out_samples))
        if output_buffer is not None:
            if not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != target_shape:
                raise ValueError(
                    f"QuantFuncFastVAE: audio output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                    f"!= expected {target_shape!r}"
                )
            direct_write = (
                output_buffer.dtype == torch.float32
                and output_buffer.is_contiguous()
                and (
                    output_buffer.device.type == "cpu"
                    or (output_buffer.device.type == "cuda" and int(output_buffer.device.index or 0) == target_dev_id)
                )
            )
            write_buf = output_buffer if direct_write else torch.empty(target_shape, dtype=torch.float32, device=out_dev)
        else:
            direct_write = False
            write_buf = torch.empty(target_shape, dtype=torch.float32, device=out_dev)

        buf_bytes = int(write_buf.numel()) * int(write_buf.element_size())
        if req_bytes > 0 and buf_bytes < req_bytes:
            raise RuntimeError(
                f"QuantFuncFastVAE: allocated audio decode buffer ({buf_bytes} B) < required ({req_bytes} B)"
            )
        if write_buf.device.type == "cpu":
            params.flags |= spec_c.aud_ex_flag_out_host
        params.pcm_out = int(write_buf.data_ptr())
        params.pcm_out_capacity = buf_bytes
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z_in.device, is_encode=False, dtype=torch.float32, parallel_rank_pin=parallel_rank_pin
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.decode_audio_ex(params)
        if output_buffer is not None:
            if not direct_write:
                output_buffer.copy_(write_buf.to(device=output_buffer.device, dtype=output_buffer.dtype))
            return output_buffer
        return write_buf

    def _encode_audio_native_impl(
        self, pcm_bcl, *, sample_rate=None, output_device=None, parallel_rank_pin=None
    ):
        if not isinstance(pcm_bcl, torch.Tensor) or pcm_bcl.ndim != 3:
            raise ValueError(
                f"QuantFuncFastVAE: expected 3D [B, C, L] waveform for audio encode, got {getattr(pcm_bcl, 'shape', None)!r}"
            )
        if pcm_bcl.device.type not in ("cpu", "cuda"):
            raise ValueError(f"QuantFuncFastVAE: unsupported audio device {pcm_bcl.device!r}")
        if not bool(torch.isfinite(pcm_bcl).all().item()):
            raise ValueError("QuantFuncFastVAE: audio waveform contains non-finite values")
        b, ch, n_samples = (int(v) for v in pcm_bcl.shape)
        if b <= 0 or ch not in (1, 2) or n_samples <= 0:
            raise ValueError(f"QuantFuncFastVAE: invalid audio shape {tuple(pcm_bcl.shape)}")

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        pcm_in = pcm_bcl if pcm_bcl.dtype == torch.float32 else pcm_bcl.to(dtype=torch.float32)
        if pcm_in.device.type == "cuda" and int(pcm_in.device.index or 0) != target_dev_id:
            pcm_in = pcm_in.to(device=torch.device("cuda", target_dev_id))
        if not pcm_in.is_contiguous():
            pcm_in = pcm_in.contiguous()

        sr_in = int(sample_rate or getattr(self, "sample_rate", _ltx25_defaults().audio_sr_in))
        target_sr = int(getattr(self, "sample_rate", _ltx25_defaults().audio_sr_in))
        hop = int(getattr(self, "mel_hop_length", _ltx25_defaults().audio_hop))
        ds = int(getattr(self, "latent_downsample_factor", _ltx25_defaults().audio_ds))
        freq_bins = int(getattr(self, "latent_frequency_bins", _ltx25_defaults().audio_freq_bins))
        if sr_in != target_sr:
            g = math.gcd(int(sr_in), int(target_sr))
            f_len = struct.unpack(
                "<f",
                struct.pack("<f", float((int(target_sr) // g) * int(n_samples)) / float(int(sr_in) // g)),
            )[0]
            n_target = max(1, int(math.ceil(f_len)))
        else:
            n_target = n_samples
        mel_frames = (n_target // hop) + 1
        t_lat = max(1, (mel_frames + ds - 1) // ds)

        out_dev = _intermediate_device() if output_device is None else torch.device(output_device)
        out_buf = torch.empty((b, self.latent_channels, t_lat, freq_bins), dtype=torch.float32, device=out_dev)
        spec_c = _capi_spec()
        flags = 0
        if pcm_in.device.type == "cpu":
            flags |= spec_c.aud_ex_flag_in_host
        if out_dev.type == "cpu":
            flags |= spec_c.aud_ex_flag_out_host

        params = self._qf.new_audio_encode_ex_params()
        params.pcm_in = int(pcm_in.data_ptr())
        params.pcm_in_bytes = int(pcm_in.numel()) * int(pcm_in.element_size())
        params.latent_out = int(out_buf.data_ptr())
        params.latent_out_capacity = int(out_buf.numel()) * int(out_buf.element_size())
        params.batch = b
        params.in_channels = ch
        params.num_samples = n_samples
        params.input_sample_rate = sr_in
        params.out_dtype = qfe.QF_DTYPE_FP32
        params.flags = int(flags)
        params.producer_stream = _resolve_producer_stream(pcm_in)
        params.options_json = None
        self._reclaim_vram_for_op(
            pcm_in.shape, tensor_device=pcm_in.device, is_encode=True, dtype=torch.float32, parallel_rank_pin=parallel_rank_pin
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.encode_audio_ex(params)
        return out_buf

    def _decode_native_impl(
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
    ):
        self._validate_latent(z)
        is_4d = z.ndim == 4
        out_shape = self.decode_output_shape(z.shape, layout_bthwc=layout_bthwc)
        out_dev = _intermediate_device() if output_device is None else torch.device(output_device)
        out_dt = torch.float32 if output_dtype is None else output_dtype

        if output_buffer is None:
            output_buffer = torch.empty(out_shape, dtype=out_dt, device=out_dev)
        elif not isinstance(output_buffer, torch.Tensor) or tuple(output_buffer.shape) != out_shape:
            raise ValueError(
                f"QuantFuncFastVAE: output_buffer shape {getattr(output_buffer, 'shape', None)!r} "
                f"!= expected {out_shape!r}"
            )

        z_5d = z.unsqueeze(2) if is_4d else z
        buf_5d = (output_buffer.unsqueeze(1) if layout_bthwc else output_buffer.unsqueeze(2)) if is_4d else output_buffer

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = _torch_to_qf_dtype(z_5d.dtype)
        if in_qf_dt is None or z_5d.dtype == torch.uint8:
            z_in = z_5d.to(dtype=self.compute_dtype if self.compute_dtype in (torch.float16, torch.bfloat16) else torch.float32)
            in_qf_dt = _torch_to_qf_dtype(z_in.dtype)
        else:
            z_in = z_5d
        if z_in.device.type == "cuda" and int(z_in.device.index or 0) != target_dev_id:
            z_in = z_in.to(device=torch.device("cuda", target_dev_id))
        if not z_in.is_contiguous():
            z_in = z_in.contiguous()

        out_qf_dt = _torch_to_qf_dtype(output_buffer.dtype)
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
            write_buf = torch.empty(tuple(buf_5d.shape), dtype=torch.float32, device=torch.device("cpu"))
            out_qf_dt = qfe.QF_DTYPE_FP32

        # CRITICAL (zero double-scaling): non-H3 2D/Wan VAEs NEVER set QF_VAE_FLAG_APPLY_LATENT_DENORM
        # (external LatentFormat handles scaling); LTX-2.5 Video VAEs apply per_channel_statistics inside native decode.
        spec_c = _capi_spec()
        flags = spec_c.dec_flag_apply_denorm if self.family in ("ltx25_video_na", "ltx25_video_conv") else 0
        if z_in.device.type == "cpu":
            flags |= spec_c.dec_flag_latent_is_host
        if write_buf.device.type == "cpu":
            flags |= spec_c.dec_flag_output_is_host

        opts_dict = {}
        if self.family not in ("ltx25_video_na", "ltx25_video_conv"):
            opts_dict["attention_mode"] = self.attention_mode
        if parallel_rank_pin is not None:
            opts_dict["parallel_rank_pin"] = int(parallel_rank_pin)
        opts_bytes = (
            json.dumps(
                opts_dict,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if opts_dict
            else None
        )
        params = qfe._QFVaeDecodeParams(
            struct_size=ctypes.sizeof(qfe._QFVaeDecodeParams),
            latent_in=z_in.data_ptr(),
            pixels_out=write_buf.data_ptr(),
            pixels_out_capacity=int(write_buf.numel()) * int(write_buf.element_size()),
            dims=(ctypes.c_int32 * 5)(*(int(d) for d in z_in.shape)),
            latent_dtype=int(in_qf_dt),
            out_dtype=int(out_qf_dt),
            out_layout=int(spec_c.layout_bthwc if layout_bthwc else spec_c.layout_bcthw),
            color_space=int(spec_c.color_rgb_01),
            temporal_mode=int(spec_c.temporal_auto),
            flags=int(flags),
            t_global_offset=0,
            tile_h=int(tile_h),
            tile_w=int(tile_w),
            tile_overlap=int(tile_overlap),
            tile_t=int(tile_t),
            producer_stream=_resolve_producer_stream(z_in),
            options_json=opts_bytes,
        )
        self._reclaim_vram_for_op(
            z.shape, tensor_device=z_in.device, is_encode=False, dtype=z_in.dtype, parallel_rank_pin=parallel_rank_pin
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.decode(params)
        if not direct_write:
            src_out = (write_buf.squeeze(1) if layout_bthwc else write_buf.squeeze(2)) if is_4d else write_buf
            output_buffer.copy_(src_out.to(device=output_buffer.device, dtype=output_buffer.dtype))
        return output_buffer

    def decode(self, z, output_buffer=None, *, parallel_rank_pin=None):
        self._validate_latent(z)
        if not self._ensure_native_or_fallback():
            out = self._fallback_vae.first_stage_model.decode(z)
            if output_buffer is not None:
                output_buffer.copy_(out.to(device=output_buffer.device, dtype=output_buffer.dtype))
                return output_buffer
            return out
        if self.family == "ltx25_audio":
            return self._decode_audio_native_impl(
                z, output_buffer=output_buffer, parallel_rank_pin=parallel_rank_pin
            )
        return self._decode_native_impl(
            z, output_buffer=output_buffer, layout_bthwc=False, parallel_rank_pin=parallel_rank_pin
        )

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
    ):
        """Zero-copy BTHWC decode writing [B, (F,) H, W, C] RGB_01 directly into final ComfyUI layout."""
        return self._decode_native_impl(
            z,
            layout_bthwc=True,
            tile_h=tile_h,
            tile_w=tile_w,
            tile_overlap=tile_overlap,
            tile_t=tile_t,
            output_device=output_device,
            output_dtype=output_dtype,
            parallel_rank_pin=parallel_rank_pin,
        )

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
        parallel_rank_pin=None,
    ):
        self._validate_latent(z)
        if not self._ensure_native_or_fallback():
            res = self._fallback_vae.first_stage_model.decode(z)
            if output_buffer is not None:
                output_buffer.copy_(res.to(device=output_buffer.device, dtype=output_buffer.dtype))
                return output_buffer
            return res
        if self.family == "ltx25_audio":
            return self._decode_audio_native_impl(
                z, output_buffer=output_buffer, parallel_rank_pin=parallel_rank_pin
            )
        th, tw, ov, tt = self._normalize_decode_tile_args(z, tile_x, tile_y, overlap, tile_t)
        return self._decode_native_impl(
            z,
            output_buffer=output_buffer,
            layout_bthwc=False,
            tile_h=th,
            tile_w=tw,
            tile_overlap=ov,
            tile_t=tt,
            parallel_rank_pin=parallel_rank_pin,
        )

    def _normalize_decode_tile_args(self, z, tile_x, tile_y, overlap, tile_t):
        spec_c = _capi_spec()
        if z.ndim == 4:
            _b, _c, h, w = (int(v) for v in z.shape)
            t_lat = 1
        else:
            _b, _c, t_lat, h, w = (int(v) for v in z.shape)
        if tile_x is not None or tile_y is not None:
            req_h = h if tile_y is None else max(1, int(tile_y))
            req_w = w if tile_x is None else max(1, int(tile_x))
            if req_h >= h and req_w >= w:
                th_lat, tw_lat, ov_lat = 0, 0, 0
            else:
                th_lat = 0 if req_h >= h else min(req_h, h)
                tw_lat = 0 if req_w >= w else min(req_w, w)
                edge_min = min(th_lat if th_lat > 0 else h, tw_lat if tw_lat > 0 else w)
                ov_req = spec_c.default_spatial_overlap_latent if overlap is None else max(0, int(overlap))
                ov_lat = min(ov_req, max(0, edge_min - 1))
        else:
            th_lat, tw_lat, ov_lat = 0, 0, 0
        tt_lat = 0 if (t_lat == 1 or tile_t is None or int(tile_t) <= 0) else min(t_lat, int(tile_t))
        return th_lat, tw_lat, ov_lat, tt_lat

    def _encode_native_impl(
        self,
        pixels,
        *,
        layout_bthwc=True,
        tile_h=0,
        tile_w=0,
        tile_overlap=0,
        output_device=None,
        output_dtype=None,
        parallel_rank_pin=None,
    ):
        if not isinstance(pixels, torch.Tensor):
            raise ValueError("QuantFuncFastVAE: pixels must be a torch.Tensor")
        if pixels.device.type not in ("cpu", "cuda"):
            raise ValueError(f"QuantFuncFastVAE: unsupported pixels device {pixels.device!r}")
        if pixels.ndim not in (4, 5):
            raise ValueError(f"QuantFuncFastVAE: expected 4D or 5D pixel tensor, got shape {tuple(pixels.shape)}")
        if pixels.is_floating_point() and not bool(torch.isfinite(pixels).all().item()):
            raise ValueError("QuantFuncFastVAE: input pixels contain non-finite values")

        is_4d = pixels.ndim == 4
        if layout_bthwc:
            px_5d = pixels.unsqueeze(1) if is_4d else pixels
            b, f_in, h_in, w_in, c_in = (int(v) for v in px_5d.shape)
        else:
            px_5d = pixels.unsqueeze(2) if is_4d else pixels
            b, c_in, f_in, h_in, w_in = (int(v) for v in px_5d.shape)

        r_s = self.spatial_downscale_ratio
        if b <= 0 or f_in <= 0 or h_in < r_s or w_in < r_s or (h_in % r_s) != 0 or (w_in % r_s) != 0:
            raise ValueError(
                f"QuantFuncFastVAE: input spatial dims ({h_in}, {w_in}) must be positive multiples of {r_s}"
            )
        allowed_c = {self.in_channels}
        if self.in_channels == 4 and self.spec.pad_channel_value is not None:
            allowed_c.add(3)
        if c_in not in allowed_c:
            raise ValueError(
                f"QuantFuncFastVAE: input channel count {c_in} not in expected {sorted(allowed_c)}"
            )

        # Align pixel tiles to spatial_downscale_ratio
        for name, val in (("tile_h", tile_h), ("tile_w", tile_w), ("tile_overlap", tile_overlap)):
            iv = int(val)
            if iv < 0 or (iv > 0 and iv % r_s != 0):
                raise ValueError(f"QuantFuncFastVAE: {name}={iv} must be 0 or a multiple of {r_s}")

        target_dev_id = self._pin_device_id(parallel_rank_pin)
        in_qf_dt = _torch_to_qf_dtype(px_5d.dtype)
        if in_qf_dt is None:
            px_in = px_5d.to(dtype=torch.float32)
            in_qf_dt = qfe.QF_DTYPE_FP32
        else:
            px_in = px_5d
        if px_in.device.type == "cuda" and int(px_in.device.index or 0) != target_dev_id:
            px_in = px_in.to(device=torch.device("cuda", target_dev_id))
        if not px_in.is_contiguous():
            px_in = px_in.contiguous()

        out_dev = _intermediate_device() if output_device is None else torch.device(output_device)
        out_dt = torch.float32 if output_dtype is None else output_dtype
        out_qf_dt = _torch_to_qf_dtype(out_dt)
        if out_qf_dt is None or out_dt == torch.uint8:
            out_dt = torch.float32
            out_qf_dt = qfe.QF_DTYPE_FP32

        spec_c = _capi_spec()
        # CRITICAL (zero double-scaling): non-H3 2D/Wan VAEs NEVER set QF_VAE_ENC_FLAG_APPLY_LATENT_NORM;
        # LTX-2.5 Video VAEs normalize via per_channel_statistics inside native encode.
        flags = spec_c.enc_flag_apply_norm if self.family in ("ltx25_video_na", "ltx25_video_conv") else 0
        if px_in.device.type == "cpu":
            flags |= spec_c.enc_flag_pixels_is_host
        if out_dev.type == "cpu":
            flags |= spec_c.enc_flag_output_is_host

        color_space = (
            spec_c.color_rgb_u8
            if px_in.dtype == torch.uint8
            else spec_c.color_rgb_01
        )
        opts_bytes = (
            json.dumps(
                {"parallel_rank_pin": int(parallel_rank_pin)},
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            if parallel_rank_pin is not None
            else None
        )

        params = self._qf.new_encode_params()
        params.pixels_in = int(px_in.data_ptr())
        params.latent_out = None
        params.latent_out_capacity = 0
        params.dims = (ctypes.c_int32 * 5)(*(int(d) for d in px_in.shape))
        params.pixels_dtype = int(in_qf_dt)
        params.out_dtype = int(out_qf_dt)
        params.in_layout = int(spec_c.layout_bthwc if layout_bthwc else spec_c.layout_bcthw)
        params.color_space = int(color_space)
        params.flags = int(flags)
        params.tile_h = int(tile_h)
        params.tile_w = int(tile_w)
        params.tile_overlap = int(tile_overlap)
        params.producer_stream = _resolve_producer_stream(px_in)
        params.options_json = opts_bytes

        queried_dims, queried_bytes = self._qf.query_encode_output_shape(params)
        if all(d > 0 for d in queried_dims):
            out_5d_shape = queried_dims
        else:
            est = self.encode_output_shape(px_in.shape, layout_bthwc=layout_bthwc)
            out_5d_shape = est if len(est) == 5 else (est[0], est[1], 1, est[2], est[3])

        out_buf = torch.empty(out_5d_shape, dtype=out_dt, device=out_dev)
        buf_bytes = int(out_buf.numel()) * int(out_buf.element_size())
        if queried_bytes > 0 and buf_bytes < queried_bytes:
            raise RuntimeError(
                f"QuantFuncFastVAE: allocated encode buffer ({buf_bytes} B) < required ({queried_bytes} B)"
            )
        params.latent_out = int(out_buf.data_ptr())
        params.latent_out_capacity = buf_bytes
        self._reclaim_vram_for_op(
            pixels.shape, tensor_device=px_in.device, is_encode=True, dtype=px_in.dtype, parallel_rank_pin=parallel_rank_pin
        )
        with qfe.active_stage_patchers(*self._stage_keep_objects()):
            self._qf.encode(params)
        if self.spec.latent_dim == 2 and out_buf.ndim == 5 and int(out_buf.shape[2]) == 1:
            return out_buf.squeeze(2)
        return out_buf

    def encode(self, x, device=None, *, sample_rate=None, parallel_rank_pin=None):
        if not self._ensure_native_or_fallback():
            if self.family == "ltx25_audio" and sample_rate is not None:
                return self._fallback_vae.first_stage_model.encode(x, sample_rate=sample_rate)
            return self._fallback_vae.first_stage_model.encode(x)
        if self.family == "ltx25_audio":
            return self._encode_audio_native_impl(
                x, sample_rate=sample_rate, parallel_rank_pin=parallel_rank_pin
            )
        return self._encode_native_impl(x, layout_bthwc=False, parallel_rank_pin=parallel_rank_pin)

    def encode_bthwc(
        self,
        pixels,
        *,
        tile_h=0,
        tile_w=0,
        tile_overlap=0,
        output_device=None,
        output_dtype=None,
        parallel_rank_pin=None,
    ):
        return self._encode_native_impl(
            pixels,
            layout_bthwc=True,
            tile_h=tile_h,
            tile_w=tile_w,
            tile_overlap=tile_overlap,
            output_device=output_device,
            output_dtype=output_dtype,
            parallel_rank_pin=parallel_rank_pin,
        )

    def encode_tiled(
        self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None, *, parallel_rank_pin=None
    ):
        if not self._ensure_native_or_fallback():
            return self._fallback_vae.first_stage_model.encode(x)
        if self.family == "ltx25_audio":
            return self._encode_audio_native_impl(x, parallel_rank_pin=parallel_rank_pin)
        r_s = self.spatial_downscale_ratio
        th = 0 if tile_y is None else max(r_s, (int(tile_y) // r_s) * r_s)
        tw = 0 if tile_x is None else max(r_s, (int(tile_x) // r_s) * r_s)
        ov = 0 if overlap is None else max(0, (int(overlap) // r_s) * r_s)
        if th > 0 and ov >= th:
            ov = max(0, th - r_s)
        if tw > 0 and ov >= tw:
            ov = max(0, tw - r_s)
        return self._encode_native_impl(
            x, layout_bthwc=False, tile_h=th, tile_w=tw, tile_overlap=ov, parallel_rank_pin=parallel_rank_pin
        )


# -- ComfyUI ModelPatcher + comfy.sd.VAE wrapper (lazy class factory) ---------

def _get_fast_comfy_vae_classes():
    global _FAST_COMFY_CLASSES_CACHE
    if _FAST_COMFY_CLASSES_CACHE is not None:
        return _FAST_COMFY_CLASSES_CACHE
    with _FAST_COMFY_CLASSES_LOCK:
        if _FAST_COMFY_CLASSES_CACHE is not None:
            return _FAST_COMFY_CLASSES_CACHE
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
                cold = cold_fn() if callable(cold_fn) else None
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

            def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
                if device_to != self.load_device:
                    raise ValueError("QuantFuncFastVAE: native VAE cannot migrate across devices in-place")
                if extra_memory < 0:
                    self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
                    return 0
                eng = self._engine()
                before_native = int(eng.resident_vram_bytes()) if eng is not None else 0
                before_torch = int(getattr(self.model, "model_loaded_weight_memory", 0))
                super().partially_load(device_to, extra_memory, force_patch_weights=force_patch_weights)
                torch_size = int(super().model_size())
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
                if want > 0 and eng is not None and callable(getattr(eng, "unload_vram", None)):
                    try:
                        freed_native = int(eng.unload_vram(want))
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("[qf_native] Fast VAE partial VRAM unload skipped: %s", exc)
                freed_torch = int(
                    super().partially_unload(device_to, memory_to_free, force_patch_weights=force_patch_weights) or 0
                )
                return freed_native + freed_torch

            def detach(self, unpatch_all=True):
                if unpatch_all:
                    eng = self._engine()
                    retired = False
                    if eng is not None and qfe.in_unload_all_models():
                        retire_fn = getattr(eng, "retire_for_full_unload", None)
                        if callable(retire_fn):
                            try:
                                retired = bool(retire_fn())
                            except Exception as exc:  # noqa: BLE001
                                _log.warning("[qf_native] Fast VAE retire fell back to unload_vram: %s", exc)
                                retired = False
                    if not retired and eng is not None and callable(getattr(eng, "unload_vram", None)):
                        try:
                            eng.unload_vram(qfe.QF_UINT64_MAX)
                        except Exception as exc:  # noqa: BLE001
                            _log.warning("[qf_native] Fast VAE full VRAM unload returned error: %s", exc)
                if sys is None or sys.is_finalizing():
                    return self.model
                return super().detach(unpatch_all=unpatch_all)

        @qfe.console_safe_methods
        class _QuantFuncFastComfyVAE(csd.VAE):
            """ComfyUI comfy.sd.VAE wrapper driving universal native Fast VAE decode & encode."""

            _qf_supports_rank_local = True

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
                    int(getattr(first_stage_model, "latent_frequency_bins", _ltx25_defaults().audio_freq_bins))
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
                    self.audio_sample_rate = int(getattr(first_stage_model, "sample_rate", _ltx25_defaults().audio_sr_in))
                    self.audio_sample_rate_output = int(
                        getattr(first_stage_model, "output_sample_rate", _ltx25_defaults().audio_sr_out_bwe)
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
                        d = _ltx25_defaults()
                        act_work = (
                            max(1, int(shape[0])) * max(1, int(shape[2])) * max(1, int(shape[3])) * d.audio_dec_mem_mult * int(mm.dtype_size(eff_dt))
                            if shape is not None and len(shape) >= 4
                            else 0
                        )
                    else:
                        act_work = (
                            _fast_vae_working_set_bytes(
                                shape,
                                int(mm.dtype_size(eff_dt)),
                                spatial_ratio=r_s,
                                temporal_ratio=r_t,
                                is_encode=False,
                            )
                            if shape is not None
                            else 0
                        )
                    weights, budget = _vae_weights_and_budget()
                    return _fast_vae_stage_vram_bytes(
                        weights, act_work, floor, getattr(self, "device", device), vram_budget_bytes=budget
                    )

                def _memory_used_encode(shape=None, dt=None):
                    floor = int(first_stage_model.memory_required(shape) or 0)
                    eff_dt = vae_dtype if dt is None else dt
                    if spec.family == "ltx25_audio":
                        d = _ltx25_defaults()
                        act_work = (
                            max(1, int(shape[-1])) * d.audio_enc_mem_mult * int(mm.dtype_size(eff_dt))
                            if shape is not None and len(shape) >= 3
                            else 0
                        )
                    else:
                        act_work = (
                            _fast_vae_working_set_bytes(
                                shape,
                                int(mm.dtype_size(eff_dt)),
                                spatial_ratio=r_s,
                                temporal_ratio=r_t,
                                is_encode=True,
                            )
                            if shape is not None
                            else 0
                        )
                    weights, budget = _vae_weights_and_budget()
                    return _fast_vae_stage_vram_bytes(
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

            def _reclaim_stage_vram(self, needed_bytes, *, target_device=None):
                keep_objs = (self.patcher, self.first_stage_model, getattr(self.first_stage_model, "_qf", None))
                qfe.reclaim_comfy_vram_for_stage(
                    needed_bytes,
                    self.device if target_device is None else target_device,
                    keep_patchers=keep_objs,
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

            def decode(self, samples_in, vae_options=None, *, parallel_rank_pin=None):
                self.throw_exception_if_invalid()
                if self.first_stage_model.family == "ltx25_audio":
                    memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
                    rank_dev = self._rank_stage_device(parallel_rank_pin)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    if not self._ensure_native_ready():
                        return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})
                    if parallel_rank_pin is None:
                        mm.load_models_gpu(
                            [self.patcher], memory_required=memory_used, force_full_load=self.disable_offload
                        )
                        self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    out = self.first_stage_model._decode_audio_native_impl(
                        samples_in, output_device=self.output_device, parallel_rank_pin=parallel_rank_pin
                    )
                    self._sync_audio_output_sample_rate()
                    return out.to(device=self.output_device).movedim(1, -1)

                if self.latent_dim == 2 and samples_in.ndim == 5:
                    samples_in = samples_in[:, :, 0]
                memory_used = self.memory_used_decode(samples_in.shape, self.vae_dtype)
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                if not self._ensure_native_ready():
                    if parallel_rank_pin is not None:
                        with self.first_stage_model._backend_lock:
                            return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})
                    return self._fallback_stock().decode(samples_in, vae_options=vae_options or {})

                if parallel_rank_pin is None:
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                try:
                    return self.first_stage_model.decode_bthwc(
                        samples_in,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
                    )
                except Exception as exc:
                    if not qfh3._is_oom_error(exc):
                        raise
                    mm.soft_empty_cache()
                    tile = max(32, 256 // self.spacial_compression_decode())
                    overlap = max(2, tile // 4)
                    return self.first_stage_model.decode_bthwc(
                        samples_in,
                        tile_h=tile,
                        tile_w=tile,
                        tile_overlap=overlap,
                        output_device=self.output_device,
                        output_dtype=self.vae_output_dtype(),
                        parallel_rank_pin=parallel_rank_pin,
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
            ):
                self.throw_exception_if_invalid()
                if self.first_stage_model.family == "ltx25_audio":
                    memory_used = self.memory_used_decode(samples.shape, self.vae_dtype)
                    rank_dev = self._rank_stage_device(parallel_rank_pin)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    if not self._ensure_native_ready():
                        return self._fallback_stock().decode_tiled(
                            samples,
                            tile_x=tile_x,
                            tile_y=tile_y,
                            overlap=overlap,
                            tile_t=tile_t,
                            overlap_t=overlap_t,
                        )
                    if parallel_rank_pin is None:
                        mm.load_models_gpu(
                            [self.patcher], memory_required=memory_used, force_full_load=self.disable_offload
                        )
                        self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    out = self.first_stage_model._decode_audio_native_impl(
                        samples, output_device=self.output_device, parallel_rank_pin=parallel_rank_pin
                    )
                    self._sync_audio_output_sample_rate()
                    return out.to(device=self.output_device).movedim(1, -1)

                if self.latent_dim == 2 and samples.ndim == 5:
                    samples = samples[:, :, 0]
                memory_used = self.memory_used_decode(
                    self._tile_bounded_shape(samples.shape, tile_x, tile_y, tile_t), self.vae_dtype
                )
                rank_dev = self._rank_stage_device(parallel_rank_pin)
                self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                if not self._ensure_native_ready():
                    return self._fallback_stock().decode_tiled(
                        samples,
                        tile_x=tile_x,
                        tile_y=tile_y,
                        overlap=overlap,
                        tile_t=tile_t,
                        overlap_t=overlap_t,
                    )
                if parallel_rank_pin is None:
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                th, tw, ov, tt = self.first_stage_model._normalize_decode_tile_args(
                    samples, tile_x, tile_y, overlap, tile_t
                )
                return self.first_stage_model.decode_bthwc(
                    samples,
                    tile_h=th,
                    tile_w=tw,
                    tile_overlap=ov,
                    tile_t=tt,
                    output_device=self.output_device,
                    output_dtype=self.vae_output_dtype(),
                    parallel_rank_pin=parallel_rank_pin,
                )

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
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    if not self._ensure_native_ready():
                        return self._fallback_stock().encode(pixel_samples)
                    if not qfe.has_native_audio_ex_api(self.first_stage_model._qf.lib):
                        if self.first_stage_model._require_native:
                            raise RuntimeError(
                                "QuantFuncFastVAE: backend='native' requested for audio encode, "
                                "but loaded engine library lacks qf_audio_vae_encode_ex C-API"
                            )
                        return self._fallback_stock().encode(pixel_samples)
                    if parallel_rank_pin is None:
                        mm.load_models_gpu(
                            [self.patcher], memory_required=memory_used, force_full_load=self.disable_offload
                        )
                        self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    return self.first_stage_model._encode_audio_native_impl(
                        pcm_bcl,
                        sample_rate=getattr(self, "audio_sample_rate", _ltx25_defaults().audio_sr_in),
                        output_device=self.output_device,
                        parallel_rank_pin=parallel_rank_pin,
                    )

                px = self._prepare_encode_pixels_bthwc(pixel_samples)
                memory_used = self.memory_used_encode(px.shape, self.vae_dtype)
                self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                if not self._ensure_native_ready():
                    if parallel_rank_pin is not None:
                        with self.first_stage_model._backend_lock:
                            return self._fallback_stock().encode(pixel_samples)
                    return self._fallback_stock().encode(pixel_samples)
                if not has_native_vae_encode_api(self.first_stage_model._qf.lib):
                    if self.first_stage_model._require_native:
                        raise RuntimeError(
                            "QuantFuncFastVAE: backend='native' requested for encode, "
                            "but loaded engine library lacks qf_vae_encode* C-API symbols"
                        )
                    return self._fallback_stock().encode(pixel_samples)
                if parallel_rank_pin is None:
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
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
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    if not self._ensure_native_ready():
                        return self._fallback_stock().encode_tiled(
                            pixel_samples,
                            tile_x=tile_x,
                            tile_y=tile_y,
                            overlap=overlap,
                            tile_t=tile_t,
                            overlap_t=overlap_t,
                        )
                    if not qfe.has_native_audio_ex_api(self.first_stage_model._qf.lib):
                        if self.first_stage_model._require_native:
                            raise RuntimeError(
                                "QuantFuncFastVAE: backend='native' requested for audio encode_tiled, "
                                "but loaded engine library lacks qf_audio_vae_encode_ex C-API"
                            )
                        return self._fallback_stock().encode_tiled(
                            pixel_samples,
                            tile_x=tile_x,
                            tile_y=tile_y,
                            overlap=overlap,
                            tile_t=tile_t,
                            overlap_t=overlap_t,
                        )
                    if parallel_rank_pin is None:
                        mm.load_models_gpu(
                            [self.patcher], memory_required=memory_used, force_full_load=self.disable_offload
                        )
                        self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                    return self.first_stage_model._encode_audio_native_impl(
                        pcm_bcl,
                        sample_rate=getattr(self, "audio_sample_rate", _ltx25_defaults().audio_sr_in),
                        output_device=self.output_device,
                        parallel_rank_pin=parallel_rank_pin,
                    )

                px = self._prepare_encode_pixels_bthwc(pixel_samples)
                memory_used = self.memory_used_encode(px.shape, self.vae_dtype)
                self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                if not self._ensure_native_ready():
                    return self._fallback_stock().encode_tiled(
                        pixel_samples,
                        tile_x=tile_x,
                        tile_y=tile_y,
                        overlap=overlap,
                        tile_t=tile_t,
                        overlap_t=overlap_t,
                    )
                if not has_native_vae_encode_api(self.first_stage_model._qf.lib):
                    if self.first_stage_model._require_native:
                        raise RuntimeError(
                            "QuantFuncFastVAE: backend='native' requested for encode_tiled, "
                            "but loaded engine library lacks qf_vae_encode* C-API symbols"
                        )
                    return self._fallback_stock().encode_tiled(
                        pixel_samples,
                        tile_x=tile_x,
                        tile_y=tile_y,
                        overlap=overlap,
                        tile_t=tile_t,
                        overlap_t=overlap_t,
                    )
                if parallel_rank_pin is None:
                    mm.load_models_gpu([self.patcher], memory_required=memory_used, force_full_load=self.disable_offload)
                    self._reclaim_stage_vram(memory_used, target_device=rank_dev)
                r_s = self.first_stage_model.spatial_downscale_ratio
                th = 0 if tile_y is None else max(r_s, (int(tile_y) // r_s) * r_s)
                tw = 0 if tile_x is None else max(r_s, (int(tile_x) // r_s) * r_s)
                ov = 0 if overlap is None else max(0, (int(overlap) // r_s) * r_s)
                if th > 0 and ov >= th:
                    ov = max(0, th - r_s)
                if tw > 0 and ov >= tw:
                    ov = max(0, tw - r_s)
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

        _FAST_COMFY_CLASSES_CACHE = (_QuantFuncFastVaePatcher, _QuantFuncFastComfyVAE)
        return _FAST_COMFY_CLASSES_CACHE


# -- Unified loader entry points ----------------------------------------------

def _try_build_native_fast_vae(
    spec,
    target_device,
    target_dtype,
    *,
    precision,
    backend_mode,
    attention_mode="auto",
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    attention_mode = validate_attention_mode(attention_mode)
    if backend_mode == "python":
        return None
    require_native = backend_mode == "native"
    is_audio = spec.family == "ltx25_audio"
    is_ltx = spec.family in ("ltx25_video_na", "ltx25_video_conv", "ltx25_audio")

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
            assert_engine_supports_fast_vae(lib)
            if is_ltx:
                ver = qfe.engine_version_tuple(lib)
                min_v028 = _capi_spec().min_v028_engine_version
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
        assert_engine_supports_fast_vae(lib)
        if is_ltx:
            ver = qfe.engine_version_tuple(lib)
            min_v028 = _capi_spec().min_v028_engine_version
            if ver is None or ver < min_v028:
                ver_s = "unknown" if ver is None else ".".join(str(x) for x in ver)
                raise RuntimeError(
                    f"QuantFuncFastVAE: backend='native' for LTX-2.5 requires Engine >= 0.0.28 (loaded {ver_s})"
                )

    if not is_audio:
        bind_optional_vae_encode(lib)

    eff_dtype = resolve_fast_vae_dtype(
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

    handle = QFLazyFastVaeEngine(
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
        model = _QuantFuncFastVaeModel(
            spec,
            eff_dtype,
            handle,
            cold_fallback_bytes=file_bytes,
            target_device=target_device,
            require_native=require_native,
            attention_mode=attention_mode,
            parallel_devices=parallel_devices,
        )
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
    pinned_memory=False,
    offload_mode="auto",
    vram_budget_mb=0,
    lazy=True,
    parallel_config=None,
):
    """Load any supported VAE checkpoint and return a ComfyUI-compatible comfy.sd.VAE."""
    backend_mode = resolve_effective_backend(backend)
    validate_precision_choice(precision)
    attention_mode = validate_attention_mode(attention_mode)
    pinned_memory = qfh3.validate_pinned_memory(pinned_memory)
    offload_mode = qfh3.validate_offload_mode(offload_mode)
    vram_budget_mb = qfh3.validate_vram_budget_mb(vram_budget_mb)
    lazy = qfh3.validate_lazy(lazy)

    spec = detect_fast_vae_checkpoint(path, raise_on_unsupported=(backend_mode == "native"))

    if spec.family == "h3":
        # Delegate MiniMax-H3 checkpoints to qf_h3_vae directly without mutating process-global os.environ.
        return qfh3.load_h3_comfy_vae(
            path,
            device=device,
            dtype=precision,
            attention_mode=attention_mode,
            backend=backend_mode,
            pinned_memory=pinned_memory,
            offload_mode=offload_mode,
            vram_budget_mb=vram_budget_mb,
            lazy=lazy,
            parallel_config=parallel_config,
        )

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

    target_dtype = resolve_fast_vae_dtype(
        precision,
        target_device,
        checkpoint_dtype=spec.checkpoint_dtype,
        family=spec.family,
    )

    fallback_path = _stock_fallback_vae_path(path, spec.path)
    if spec.family == "unsupported":
        _log.info(
            "[qf_native] QuantFuncFastVAE checkpoint %s (%s) not natively accelerated; "
            "falling back to stock ComfyUI VAE.",
            os.path.basename(fallback_path),
            spec.unsupported_reason,
        )
        return _load_stock_comfy_vae(fallback_path, spec=spec, device=target_device, dtype=target_dtype)

    native_pair = _try_build_native_fast_vae(
        spec,
        target_device,
        target_dtype,
        precision=precision,
        backend_mode=backend_mode,
        attention_mode=attention_mode,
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
        _log.info(
            "[qf_native] QuantFuncFastVAE loaded arch=%s family=%s quant=%s dtype=%s device=%s backend=native",
            spec.vae_arch,
            spec.family,
            spec.quant,
            eff_dtype,
            target_device,
        )
        return vae

    return _load_stock_comfy_vae(fallback_path, spec=spec, device=target_device, dtype=target_dtype)


# -- ComfyUI Node (no 'Loader' suffix -> local, zero API-key) -----------------

@qfe.console_safe_methods
class QuantFuncFastVAE:
    """Universal Fast VAE node loading 2D/3D/LTX-2.5 VAEs from ComfyUI/models/vae/."""

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("VAE",)
    OUTPUT_TOOLTIPS = (
        "Loaded VAE compatible with VAEDecode, VAEDecodeTiled, VAEEncode, and VAEEncodeTiled.",
    )
    FUNCTION = "load_vae"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads standard 2D, 3D, and audio VAEs from models/vae/ with automatic format detection, "
        "built-in default native acceleration, and transparent fallback."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae_name": (
                    qfh3.vae_choices(_folder_paths),
                    {
                        "tooltip": "VAE checkpoint file in ComfyUI/models/vae/.",
                    },
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": "Optional Multi-GPU configuration wired from QuantFunc Multi-GPU Config.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls, vae_name=None, backend="auto", precision="auto", attention_mode="auto", parallel_config=None
    ):
        try:
            validate_backend_choice(backend)
            validate_precision_choice(precision)
            validate_attention_mode(attention_mode)
            if vae_name is not None:
                qfh3.resolve_vae_path(vae_name, _folder_paths)
        except (FileNotFoundError, ValueError) as exc:
            return str(exc)
        return True

    def load_vae(self, vae_name, backend="auto", precision="auto", attention_mode="auto", parallel_config=None):
        validate_backend_choice(backend)
        validate_precision_choice(precision)
        validate_attention_mode(attention_mode)
        path = qfh3.resolve_vae_path(vae_name, _folder_paths, preserve_safetensors_symlink=True)
        return (
            load_fast_comfy_vae(
                path,
                backend=backend,
                precision=precision,
                attention_mode=attention_mode,
                parallel_config=parallel_config,
            ),
        )


if callable(getattr(qfe, "register_vae_shutdown_hook", None)):
    qfe.register_vae_shutdown_hook(qfh3._drain_vae_cache_for_shutdown)
