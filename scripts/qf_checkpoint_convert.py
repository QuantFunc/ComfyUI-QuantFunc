#!/usr/bin/env python3
"""Standalone single-file QuantFunc INT8 ConvRot checkpoint converter & inspector.

Zero QuantFunc repository imports; zero third-party safetensors/numpy dependencies.
`--inspect` runs with Python standard library only (no `torch` import).
Conversion and `--verify` require only `torch`.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import errno
import hashlib
import json
import math
import os
import re
try:
    import resource as _resource
except ImportError:
    _resource = None
import shutil
import signal
import stat
import statistics
import struct
import sys
import tempfile
import threading
import time
from typing import Any

# ---------------------------------------------------------------------------
# Constants & Canonical Contract
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
CONVROT_GROUPSIZE = 256
VALID_CONVROT_GROUPSIZES = frozenset({4, 16, 64, 256, 1024, 4096})

MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024
MAX_INDEX_JSON_BYTES = 32 * 1024 * 1024
MAX_COMFY_QUANT_PAYLOAD_BYTES = 16384
MAX_TENSOR_NDIM = 16
MAX_TENSOR_DIM = (1 << 31) - 1
MIN_SCALE_CLAMP = 1e-30
DISK_SPACE_MARGIN_BYTES = 64 * 1024 * 1024
STREAM_COPY_CHUNK_BYTES = 16 * 1024 * 1024
VERIFY_BATCH_ROWS = 16
SCALE_INV_MEDIAN_WARN_THRESHOLD = 10.0
CONV_GAMMA_OUTLIER_MAX_ABS = 5.0
CONV_GAMMA_OUTLIER_BORDER_MAX_ABS = 4.5
CONV_GAMMA_OUTLIER_RATIO = 5.0
CONV_GAMMA_SCALE_EPS = 1e-6
MAX_NORM_GAMMA_BYTES = 256 * 1024
_CONV_PREDECESSOR_GAMMA_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".residual.2", ".residual.0.gamma"),
    (".residual.6", ".residual.3.gamma"),
    (".conv1", ".norm1.gamma"),
    (".conv2", ".norm2.gamma"),
)

CANONICAL_COMFY_QUANT_STR = (
    '{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}'
)
CANONICAL_COMFY_QUANT_BYTES = CANONICAL_COMFY_QUANT_STR.encode("utf-8")
assert len(CANONICAL_COMFY_QUANT_BYTES) == 72

CANONICAL_VAE_COMFY_QUANT_STR = '{"format": "int8_tensorwise", "convrot": false}'
CANONICAL_VAE_COMFY_QUANT_BYTES = CANONICAL_VAE_COMFY_QUANT_STR.encode("utf-8")

H4_ROWS: tuple[tuple[int, int, int, int], ...] = (
    (1, 1, 1, -1),
    (1, 1, -1, 1),
    (1, -1, 1, 1),
    (-1, 1, 1, 1),
)

DTYPE_NBYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
FP8_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
DENSE_TARGET_DTYPES = {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}

SCALE_SUFFIXES = (
    ".weight_scale",
    ".scale_weight",
    ".weight_scales",
    ".scales",
    ".weight_scale_inv",
)
NONWEIGHT_SCALE_SUFFIXES = ("_scale", ".scale", ".scale_inv") + SCALE_SUFFIXES
INV_SCALE_SUFFIXES = frozenset({".weight_scale_inv", ".scale_inv"})
DROP_AUX_SUFFIXES = (".input_scale", ".scale_input", ".scaled_fp8")
STRIP_META_KEYS = frozenset({"_quantization_metadata", "quantization_config"})

OUTER_WRAPPERS = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
CPP_NATIVE_WRAPPERS = frozenset({"", "model.diffusion_model.", "transformer."})
DWD_LEGAL_OUTER_WRAPPERS = frozenset({"", "model.diffusion_model.", "diffusion_model."})

ALL_FAMILIES = (
    "krea2",
    "ltx2",
    "ltx2-connectors",
    "minimax-h3",
    "minimax-h3-image",
    "qwenimage21",
    "moss-image",
    "flux2",
    "flux3",
    "qwen-image",
    "wan",
    "ideogram46",
    "zimage",
    "fibo2",
    "h3-video-vae",
    "flux2-vae",
    "flux1-vae",
    "wan-vae",
)
TRANSFORMER_FAMILIES = frozenset({
    "krea2",
    "ltx2",
    "minimax-h3",
    "minimax-h3-image",
    "qwenimage21",
    "moss-image",
    "flux2",
    "flux3",
    "qwen-image",
    "wan",
    "ideogram46",
    "zimage",
    "fibo2",
})
CONV_VAE_FAMILIES = frozenset({
    "flux2-vae",
    "flux1-vae",
    "wan-vae",
})

# Forbidden format / architecture signatures (aligned with qf_file_hints.py)
_CONVROT_MIXED_FMT_HASH = "05fd57d66f96f870e282f42a00df88f472c07531ff92984aedcc9b8fcc0e5e75"
_LORA_KEY_PREFIXES = (
    "lora_unet_",
    "lora_transformer_",
    "lora_te_",
    "lora_te1_",
    "lora_te2_",
    "lora_a.",
    "lora_b.",
    "lora_down.",
    "lora_up.",
)
_LORA_KEY_SUBSTRS = (
    ".lora_a.",
    ".lora_b.",
    ".lora_down.",
    ".lora_up.",
    ".hada_",
    ".lokr_",
    ".oft_",
    ".boft_",
)
_UNCONDITIONAL_LEGACY_PREFIXES = (
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
)
_WAN21_EXCLUDED_HINTS = (
    "img_emb.",
    ".k_img.",
    ".v_img.",
    ".norm_k_img.",
    "condition_embedder.image_embedder.",
    ".attn2.add_k_proj.",
    ".attn2.add_v_proj.",
    ".attn2.norm_added_k.",
    "vace_blocks.",
    "vace_",
    "control_adapter.",
    "casual_audio_encoder.",
    "audio_proj.",
    "face_adapter.",
    "patch_embedding_pose.",
    "patch_embedding_mask.",
    "patch_embedding_global.",
    "lq_proj_in.",
    "ref_conv.",
)
_WAN22_ALLOWED_HIDDEN_DIMS = frozenset({3072, 5120})
_WAN22_DIM_ANCHOR_KEYS = (
    "patch_embedding.weight",
    "blocks.0.self_attn.q.weight",
    "blocks.0.attn1.to_q.weight",
)
_UNSUPPORTED_VAE_HINTS = (
    "per_channel_statistics.mean-of-means",
    "decoder.conv_in.conv.weight",
    "upsample_conv.",
    "time_mix_weight",
    ".time_mix_",
)
_LEGACY_KEY_SUBSTRS = (".txt_mlp.", ".to_add_out.", ".img_mod.", ".txt_mod.")
_LEGACY_KEY_PREFIXES = (
    "double_blocks.",
    "single_blocks.",
    "blocks.0.self_attn.",
    "blocks.0.cross_attn.",
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
)
_PACKED_INT4_SUFFIXES = (".qweight", ".qweight_n64", ".wscales", ".wcscales", ".wtscale")
_GPTQ_AWQ_SUFFIXES = (".qzeros", ".g_idx")
_BNB_SUFFIXES = (".absmax", ".quant_map", ".nested_absmax")
_CONV_VAE_PREFIXES = (
    "decoder.up_blocks.",
    "up_blocks.",
    "encoder.down_blocks.",
    "down_blocks.",
    "decoder.mid.",
)
_AUDIO_VAE_EXACT = frozenset({
    "pre_block.attn.zero_k_bias",
    "decoder.pre_block.attn.zero_k_bias",
})

_SHARD_FILENAME_RE = re.compile(r"-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)
_H3_TRANSFORMER_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.")
_H3_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.")

_SHORT_ALIAS_CONNECTOR_PREFIXES = (
    "video_connector.transformer_1d_blocks.",
    "video_connector.transformer_blocks.",
    "audio_connector.transformer_1d_blocks.",
    "audio_connector.transformer_blocks.",
)
_NON_CPP_CONNECTOR_PREFIXES = (
    "video_embeddings_connector.transformer_blocks.",
    "audio_embeddings_connector.transformer_blocks.",
)
_LTX2_CONN_ANCHOR_RE = re.compile(
    r"^((video|audio)_embeddings_connector\.transformer_1d_blocks"
    r"|(video|audio)_connector\.(transformer_1d_blocks|transformer_blocks))\.0\.attn1\.to_q\."
)

# Exact per-family quantizable linear slot whitelists (after outer wrapper strip)
FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "krea2": {
        "main": (
            re.compile(r"^blocks\.\d+\.(attn\.(wq|wk|wv|gate|wo)|mlp\.(gate|up|down))$"),
            re.compile(
                r"^transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_gate|to_out\.0)|ff\.(gate|up|down))$"
            ),
        ),
    },
    "ltx2": {
        "main": (
            re.compile(
                r"^transformer_blocks\.\d+\.("
                r"(attn1|attn2|audio_attn1|audio_attn2|audio_to_video_attn|video_to_audio_attn)"
                r"\.(to_q|to_k|to_v|to_out\.0)"
                r"|(ff|audio_ff)\.net\.(0\.proj|2))$"
            ),
            re.compile(
                r"^((video|audio)_embeddings_connector\.transformer_1d_blocks"
                r"|(video|audio)_connector\.(transformer_1d_blocks|transformer_blocks))"
                r"\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))$"
            ),
        ),
    },
    "ltx2-connectors": {
        "main": (
            re.compile(
                r"^((video|audio)_embeddings_connector\.transformer_1d_blocks"
                r"|(video|audio)_connector\.(transformer_1d_blocks|transformer_blocks))"
                r"\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))$"
            ),
        ),
    },
    "minimax-h3": {
        "main": (
            re.compile(r"^blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$"),
        ),
        "refiner": (
            re.compile(r"^token_refiner\.blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$"),
        ),
    },
    "minimax-h3-image": {
        "main": (
            re.compile(r"^blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$"),
        ),
        "refiner": (
            re.compile(r"^token_refiner\.blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.(fc1|fc2))$"),
        ),
    },
    "qwenimage21": {
        "main": (
            re.compile(
                r"^transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0)|img_mlp\.(gate_up|out))$"
            ),
        ),
    },
    "moss-image": {
        "main": (
            re.compile(r"^layers\.\d+\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)$"),
        ),
    },
    "flux2": {
        "main": (
            re.compile(r"^double_blocks\.\d+\.(img|txt)_(attn\.(qkv|proj)|mlp\.(0|2))$"),
            re.compile(r"^single_blocks\.\d+\.(linear1|linear2)$"),
            re.compile(
                r"^transformer_blocks\.\d+\.("
                r"attn\.(to_q|to_k|to_v|to_out\.0|to_out_0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                r"|ff(_context)?\.linear_(in|out))$"
            ),
            re.compile(r"^single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out|to_out\.0|to_out_0)$"),
            re.compile(r"^(double_stream_modulation_(img|txt)|single_stream_modulation)\.(lin|linear)$"),
        ),
    },
    "flux3": {
        "main": (
            re.compile(
                r"^content_mode_blocks\.(image|image_cond)\.\d+\.("
                r"qkv|q_proj|k_proj|v_proj|mlp_in|attn_out|mlp_out"
                r"|attn\.(qkv|to_q|to_k|to_v|proj|to_out|to_out\.0|to_out_0)"
                r"|mlp\.(0|2|linear_in|linear_out)|ff\.linear_(in|out))$"
            ),
            re.compile(
                r"^txt_mode_blocks\.\d+\.("
                r"qkv|q_proj|k_proj|v_proj|mlp_in|attn_out|mlp_out"
                r"|attn\.(qkv|to_q|to_k|to_v|proj|to_out|to_out\.0|to_out_0)"
                r"|mlp\.(0|2|linear_in|linear_out)|ff\.linear_(in|out))$"
            ),
            re.compile(
                r"^single_blocks\.\d+\.("
                r"qkv|q_proj|k_proj|v_proj|mlp_in|attn_out|mlp_out"
                r"|linear1|linear2|attn\.(qkv|to_qkv_mlp_proj|proj|to_out|to_out\.0|to_out_0)"
                r"|mlp\.(0|2|linear_in|linear_out))$"
            ),
            re.compile(
                r"^single_transformer_blocks\.\d+\.("
                r"attn\.(to_qkv_mlp_proj|to_out|to_out\.0|to_out_0)|ff\.linear_(in|out))$"
            ),
        ),
    },
    "qwen-image": {
        "main": (
            re.compile(
                r"^transformer_blocks\.\d+\.("
                r"attn\.(to_qkv|add_qkv_proj|to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                r"|(img|txt)_mlp\.net\.(0\.proj|2))$"
            ),
        ),
    },
    "wan": {
        "main": (
            re.compile(
                r"^blocks\.\d+\.("
                r"(self_attn|cross_attn)\.(q|k|v|o)|ffn\.(0|2)"
                r"|(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))$"
            ),
        ),
    },
    "ideogram46": {
        "main": (
            re.compile(
                r"^(blocks|layers|transformer_blocks)\.\d+\.("
                r"(attn|attention)\.(qkv|qkv_proj|to_qkv|to_q|to_k|to_v|o|out|out_proj|proj|to_out|to_out\.0)"
                r"|(mlp|feed_forward|ff)\.(fc1|fc2|w1|w2|w3|w13|gate_proj|up_proj|down_proj|net\.0\.proj|net\.2))$"
            ),
        ),
    },
    "zimage": {
        "main": (
            re.compile(
                r"^(layers|noise_refiner|context_refiner|siglip_refiner)\.\d+\.("
                r"attention\.(qkv|to_q|to_k|to_v|out|to_out\.0)"
                r"|feed_forward\.(w1|w2|w3|w13|net\.0\.proj|net\.2))$"
            ),
        ),
    },
    "fibo2": {
        "main": (
            re.compile(
                r"^(layers|noise_refiner)\.\d+\.("
                r"attention\.(qkv|to_q|to_k|to_v|out|to_out|to_out\.0)"
                r"|cross_attention\.(to_q|to_k|to_v|to_kv|to_out|to_out\.0|out)"
                r"|(feed_forward|ffn)\.(w1|w2|w3|w13))$"
            ),
            re.compile(
                r"^perceiver\.(layers|blocks)\.\d+\.("
                r"(cross_attention|self_attention)\.(to_q|to_k|to_v|to_kv|to_out|to_out\.0|out)"
                r"|(ffn|feed_forward)\.(w1|w2|w3|w13))$"
            ),
        ),
    },
    "h3-video-vae": {
        "main": (
            re.compile(
                r"^(decoder\.|dwd_pixel_refiner\.|)(blocks|transformer_blocks)\.\d+\."
                r"(attn\.(to_qkv|to_out)|ff\.(w1|w2))$"
            ),
        ),
    },
    "flux2-vae": {
        "main": (
            re.compile(r"^(encoder|decoder)\.(up_blocks|down_blocks)\.\d+\.resnets\.\d+\.(conv1|conv2)$"),
            re.compile(r"^(encoder|decoder)\.(up|down)\.\d+\.block\.\d+\.(conv1|conv2)$"),
            re.compile(r"^(encoder|decoder)\.(mid_block\.resnets\.\d+\.(conv1|conv2)|mid\.block_\d+\.(conv1|conv2))$"),
        ),
    },
    "flux1-vae": {
        "main": (
            re.compile(r"^(encoder|decoder)\.(up_blocks|down_blocks)\.\d+\.resnets\.\d+\.(conv1|conv2)$"),
            re.compile(r"^(encoder|decoder)\.(up|down)\.\d+\.block\.\d+\.(conv1|conv2)$"),
            re.compile(r"^(encoder|decoder)\.(mid_block\.resnets\.\d+\.(conv1|conv2)|mid\.block_\d+\.(conv1|conv2))$"),
        ),
    },
    "wan-vae": {
        "main": (
            re.compile(
                r"^(encoder|decoder)\.(middle\.\d+|upsamples\.\d+(\.upsamples\.\d+)?|downsamples\.\d+(\.downsamples\.\d+)?)\.residual\.(2|6)$"
            ),
            re.compile(r"^(encoder|decoder)\.(up_blocks|down_blocks)\.\d+\.resnets\.\d+\.(conv1|conv2)$"),
            re.compile(r"^(encoder|decoder)\.mid_block\.resnets\.\d+\.(conv1|conv2)$"),
        ),
    },
}

_ROT_CACHE: dict[tuple[int, str], Any] = {}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ConvertError(Exception):
    exit_code: int = 1

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class UsageError(ConvertError):
    exit_code = 2


class UnsupportedFormatError(ConvertError):
    exit_code = 3


class DataIntegrityError(ConvertError):
    exit_code = 4


class IoEnvError(ConvertError):
    exit_code = 5


class InterruptedConvertError(ConvertError):
    exit_code = 130


# ---------------------------------------------------------------------------
# Header & Container Safe Parsing (Stdlib Only)
# ---------------------------------------------------------------------------

@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


def _no_dup_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise DataIntegrityError(f"duplicate JSON key in safetensors header: {k!r}")
        obj[k] = v
    return obj


def _reject_const(val: str) -> Any:
    raise DataIntegrityError(f"non-standard JSON constant {val!r} in safetensors header")


def _reject_nul_in_json_strings(obj: Any, context: str) -> None:
    """Recursively reject NUL characters inside parsed JSON string keys or values."""
    if isinstance(obj, str):
        if "\x00" in obj:
            raise DataIntegrityError(f"JSON string contains NUL character in {context}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and "\x00" in k:
                raise DataIntegrityError(f"JSON key contains NUL character in {context}")
            _reject_nul_in_json_strings(v, context)
    elif isinstance(obj, list):
        for item in obj:
            _reject_nul_in_json_strings(item, context)


def _strict_json_loads(text: str, context: str) -> Any:
    if "\x00" in text:
        raise DataIntegrityError(f"NUL byte inside {context}")
    try:
        obj = json.loads(
            text,
            object_pairs_hook=_no_dup_hook,
            parse_constant=_reject_const,
        )
        _reject_nul_in_json_strings(obj, context)
    except DataIntegrityError:
        raise
    except (ValueError, RecursionError) as exc:
        raise DataIntegrityError(f"invalid JSON in {context}: {exc}") from exc
    return obj


def open_regular_file_nonblock(path: str) -> tuple[Any, os.stat_result]:
    """Open path with O_RDONLY|O_NONBLOCK|O_BINARY (when defined) and verify S_ISREG via fstat."""
    if not path or not isinstance(path, (str, bytes, os.PathLike)):
        raise IoEnvError(f"invalid input path: {path!r}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise IoEnvError(f"cannot open input file {path!r}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise IoEnvError(f"input path is not a regular file: {path!r}")
        fh = os.fdopen(fd, "rb")
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fh, st


def _looks_like_valid_safetensors_prefix(fh: Any, file_size: int, len_buf: bytes) -> bool:
    if len(len_buf) < 8:
        return False
    hdr_len = struct.unpack("<Q", len_buf)[0]
    if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or hdr_len > file_size - 8:
        return False
    pos = fh.tell()
    try:
        peek = fh.read(min(64, hdr_len))
    finally:
        fh.seek(pos)
    return peek.lstrip().startswith(b"{")


def read_safetensors_header(
    fh: Any,
    file_size: int,
    *,
    path: str = "",
    max_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> tuple[dict[str, TensorInfo], dict[str, str], int]:
    """Parse and strictly validate safetensors header without reading weight payloads."""
    fh.seek(0)
    prefix_size = 8
    len_buf = fh.read(prefix_size)

    # Container detection (unsupported formats -> exit 3)
    if len_buf[:4] == b"GGUF":
        raise UnsupportedFormatError("GGUF checkpoints are not supported (expected .safetensors)")
    if len_buf[:2] == b"PK" and not _looks_like_valid_safetensors_prefix(fh, file_size, len_buf):
        raise UnsupportedFormatError(
            "PyTorch ZIP/pickle archive is not supported; convert to .safetensors first"
        )
    is_index_name = path.lower().endswith(".index.json")
    if is_index_name or (
        len_buf.lstrip().startswith(b"{")
        and not _looks_like_valid_safetensors_prefix(fh, file_size, len_buf)
    ):
        if file_size <= MAX_INDEX_JSON_BYTES:
            fh.seek(0)
            try:
                raw_json = fh.read(file_size).decode("utf-8")
                obj = json.loads(raw_json)
            except (UnicodeDecodeError, ValueError, RecursionError):
                obj = None
            if isinstance(obj, dict) and ("weight_map" in obj or is_index_name):
                raise UnsupportedFormatError(
                    "sharded safetensors index JSON (weight_map) is not supported; "
                    "merge shards into a single .safetensors file first"
                )
        elif is_index_name:
            raise UnsupportedFormatError(
                "sharded safetensors index JSON is not supported; merge shards first"
            )
        fh.seek(len(len_buf))
    if len(len_buf) >= 1 and len_buf[0] == 0x80 and not _looks_like_valid_safetensors_prefix(
        fh, file_size, len_buf
    ):
        raise UnsupportedFormatError(
            "PyTorch pickle checkpoint is not supported; convert to .safetensors first"
        )

    # Structural safetensors header validation (malformed/adversarial -> exit 4)
    if len(len_buf) < prefix_size:
        raise DataIntegrityError("file is too small to be a valid .safetensors file")
    hdr_len = struct.unpack("<Q", len_buf)[0]
    if hdr_len == 0:
        raise DataIntegrityError("safetensors header length is 0")
    if hdr_len > max_bytes:
        raise DataIntegrityError(
            f"safetensors header length {hdr_len} exceeds {max_bytes} byte limit"
        )
    if hdr_len > file_size - prefix_size:
        raise DataIntegrityError(
            f"truncated safetensors header ({hdr_len} > {file_size - prefix_size} available bytes)"
        )

    raw = fh.read(hdr_len)
    if len(raw) != hdr_len:
        raise DataIntegrityError(f"truncated safetensors header ({len(raw)} < {hdr_len} bytes)")
    if b"\x00" in raw:
        raise DataIntegrityError("safetensors header contains NUL byte")
    try:
        hdr_text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DataIntegrityError(f"safetensors header is not valid UTF-8: {exc}") from exc

    hdr = _strict_json_loads(hdr_text, "safetensors header")
    if not isinstance(hdr, dict):
        raise DataIntegrityError("safetensors header must be a JSON object")

    metadata: dict[str, str] = {}
    if "__metadata__" in hdr:
        raw_meta = hdr["__metadata__"]
        if not isinstance(raw_meta, dict):
            raise DataIntegrityError("safetensors __metadata__ must be a JSON object")
        for mk, mv in raw_meta.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise DataIntegrityError(
                    f"safetensors __metadata__ entries must be string-to-string, got {mk!r}: {type(mv).__name__}"
                )
            if "\x00" in mk or "\x00" in mv:
                raise DataIntegrityError(
                    f"safetensors __metadata__ entry {mk!r} contains NUL character"
                )
            metadata[mk] = mv

    data_start = prefix_size + hdr_len
    tensors: dict[str, TensorInfo] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(k, str) or not k:
            raise DataIntegrityError(f"invalid tensor name: {k!r}")
        if "\x00" in k:
            raise DataIntegrityError(f"tensor name {k!r} contains NUL character")
        if not isinstance(info, dict):
            raise DataIntegrityError(f"malformed tensor entry for {k!r}")
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or dtype not in DTYPE_NBYTES:
            raise DataIntegrityError(f"unsupported or invalid dtype {dtype!r} for {k!r}")
        shape = info.get("shape")
        if not isinstance(shape, list):
            raise DataIntegrityError(f"shape must be a list for {k!r}")
        if len(shape) > MAX_TENSOR_NDIM:
            raise DataIntegrityError(f"tensor {k!r} ndim {len(shape)} exceeds limit {MAX_TENSOR_NDIM}")
        shape_tuple: list[int] = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 or dim > MAX_TENSOR_DIM:
                raise DataIntegrityError(f"invalid shape dimension {dim!r} for {k!r}")
            shape_tuple.append(dim)
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise DataIntegrityError(f"malformed data_offsets for {k!r}")
        begin, end = offsets[0], offsets[1]
        if isinstance(begin, bool) or isinstance(end, bool) or not (
            isinstance(begin, int) and isinstance(end, int)
        ):
            raise DataIntegrityError(f"non-integer data_offsets for {k!r}")
        if begin < 0 or end < begin:
            raise DataIntegrityError(f"invalid data_offsets [{begin}, {end}] for {k!r}")
        if data_start + end > file_size:
            raise DataIntegrityError(
                f"data_offsets [{begin}, {end}] for {k!r} exceeds file size {file_size}"
            )
        expected_nbytes = math.prod(shape_tuple) * DTYPE_NBYTES[dtype]
        if end - begin != expected_nbytes:
            raise DataIntegrityError(
                f"data_offsets length {end - begin} != expected {expected_nbytes} for {k!r}"
            )
        tensors[k] = TensorInfo(
            name=k,
            dtype=dtype,
            shape=tuple(shape_tuple),
            begin=begin,
            end=end,
        )

    if not tensors:
        raise DataIntegrityError("safetensors header contains no tensors")

    return tensors, metadata, data_start


def read_comfy_quant_payloads(
    fh: Any,
    tensors: dict[str, TensorInfo],
    data_start: int,
) -> dict[str, tuple[bytes, dict[str, Any]]]:
    """Read all small `.comfy_quant` payloads sorted by offset for fast sequential I/O."""
    cq_entries: list[TensorInfo] = []
    for k, info in tensors.items():
        if not k.endswith(".comfy_quant"):
            continue
        if info.dtype != "U8":
            raise DataIntegrityError(f"invalid .comfy_quant dtype {info.dtype!r} for {k!r}")
        if info.nbytes == 0 or info.nbytes > MAX_COMFY_QUANT_PAYLOAD_BYTES:
            raise DataIntegrityError(
                f"invalid .comfy_quant byte size {info.nbytes} for {k!r}"
            )
        cq_entries.append(info)

    cq_entries.sort(key=lambda t: t.begin)
    out: dict[str, tuple[bytes, dict[str, Any]]] = {}
    for info in cq_entries:
        fh.seek(data_start + info.begin)
        raw = fh.read(info.nbytes)
        if len(raw) != info.nbytes:
            raise DataIntegrityError(f"truncated .comfy_quant payload for {info.name!r}")
        stripped = raw.rstrip(b"\x00")
        if not stripped:
            raise DataIntegrityError(f"empty or zero-filled .comfy_quant payload for {info.name!r}")
        if b"\x00" in stripped:
            raise DataIntegrityError(
                f"leading or embedded NUL byte in .comfy_quant payload for {info.name!r}"
            )
        try:
            text = stripped.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DataIntegrityError(f"invalid UTF-8 in {info.name!r}: {exc}") from exc
        obj = _strict_json_loads(text, info.name)
        if not isinstance(obj, dict):
            raise DataIntegrityError(f".comfy_quant payload must be a JSON object in {info.name!r}")
        _reject_nul_in_json_strings(obj, info.name)
        out[info.name] = (raw, obj)
    return out


# ---------------------------------------------------------------------------
# Quantization Descriptor Parsing & Forbidden Format Detection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantDescriptor:
    kind: str  # "int8" | "fp8"
    fmt: str
    convrot: bool = False
    convrot_groupsize: int | None = None
    block_size: tuple[int, int] | None = None
    source: str = ""


def _parse_block_size(raw: Any, source: str) -> tuple[int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise DataIntegrityError(f"invalid weight_block_size {raw!r} in {source}")
    bh, bw = raw[0], raw[1]
    if isinstance(bh, bool) or isinstance(bw, bool) or not (isinstance(bh, int) and isinstance(bw, int)):
        raise DataIntegrityError(f"weight_block_size entries must be positive ints in {source}")
    if bh <= 0 or bw <= 0:
        raise DataIntegrityError(f"weight_block_size must be positive in {source}, got {raw!r}")
    return (bh, bw)


def _parse_quant_descriptor(obj: Any, source: str) -> QuantDescriptor:
    if not isinstance(obj, dict):
        raise DataIntegrityError(f"malformed quant metadata entry in {source}")
    fmt = obj.get("format")
    if not isinstance(fmt, str) or not fmt:
        raise DataIntegrityError(f"missing quant 'format' in {source}")
    params = obj.get("params") if isinstance(obj.get("params"), dict) else {}

    def get_field(name: str, default: Any = None) -> Any:
        if name in obj:
            return obj[name]
        if name in params:
            return params[name]
        return default

    linear_dtype = get_field("linear_dtype")
    if linear_dtype == "int4":
        raise UnsupportedFormatError(f"ConvRot INT4 linear_dtype is not supported ({source})")

    fmt_low = fmt.lower()
    if fmt_low == "nvfp4":
        raise UnsupportedFormatError(f"NVFP4 quantization is not supported ({source})")
    if fmt_low in {"asym_w4a8_int8", "asym_w4a8"}:
        raise UnsupportedFormatError(f"A8W4 quantization is not supported ({source})")
    if hashlib.sha256(fmt_low.encode("utf-8")).hexdigest() == _CONVROT_MIXED_FMT_HASH or (
        hashlib.sha256(fmt.encode("utf-8")).hexdigest() == _CONVROT_MIXED_FMT_HASH
    ):
        raise UnsupportedFormatError(f"ConvRot mixed INT4 quantization is not supported ({source})")

    if fmt == "int8_tensorwise":
        convrot_raw = get_field("convrot", False)
        if not isinstance(convrot_raw, bool):
            raise DataIntegrityError(f"invalid non-bool convrot={convrot_raw!r} in {source}")
        gs: int | None = None
        if convrot_raw:
            gs_raw = get_field("convrot_groupsize", CONVROT_GROUPSIZE)
            if isinstance(gs_raw, bool) or not isinstance(gs_raw, int) or gs_raw <= 0:
                raise DataIntegrityError(
                    f"invalid convrot_groupsize={gs_raw!r} in {source} (must be positive int)"
                )
            if gs_raw not in VALID_CONVROT_GROUPSIZES:
                raise UnsupportedFormatError(
                    f"unsupported convrot_groupsize={gs_raw} in {source} "
                    f"(must be a power of 4 in {sorted(VALID_CONVROT_GROUPSIZES)})"
                )
            gs = gs_raw
        return QuantDescriptor(
            kind="int8",
            fmt=fmt,
            convrot=convrot_raw,
            convrot_groupsize=gs,
            source=source,
        )

    if fmt_low.startswith("float8_") or fmt_low.startswith("fp8"):
        wbs_raw = get_field("weight_block_size")
        if wbs_raw is None:
            wbs_raw = get_field("block_size")
        block_size = _parse_block_size(wbs_raw, source) if wbs_raw is not None else None
        return QuantDescriptor(
            kind="fp8",
            fmt=fmt,
            block_size=block_size,
            source=source,
        )

    raise UnsupportedFormatError(f"unsupported quant format {fmt!r} in {source}")


def _parse_metadata_quant_layers(
    metadata: dict[str, str],
) -> tuple[dict[str, QuantDescriptor], tuple[int, int] | None]:
    """Parse `_quantization_metadata` layers and optional global `quantization_config` block size."""
    layers_out: dict[str, QuantDescriptor] = {}
    if "_quantization_metadata" in metadata:
        qm = _strict_json_loads(metadata["_quantization_metadata"], "__metadata__._quantization_metadata")
        if not isinstance(qm, dict):
            raise DataIntegrityError("__metadata__._quantization_metadata must be a JSON object")
        layers = qm.get("layers")
        if not isinstance(layers, dict):
            raise DataIntegrityError("__metadata__._quantization_metadata.layers must be a JSON object")
        for layer_name, cfg in layers.items():
            layers_out[layer_name] = _parse_quant_descriptor(
                cfg, f"_quantization_metadata[{layer_name!r}]"
            )

    global_block_size: tuple[int, int] | None = None
    if "quantization_config" in metadata:
        qcfg = _strict_json_loads(metadata["quantization_config"], "__metadata__.quantization_config")
        if not isinstance(qcfg, dict):
            raise DataIntegrityError("__metadata__.quantization_config must be a JSON object")
        qmethod = str(qcfg.get("quant_method", "")).lower()
        if qmethod in {"gptq", "awq", "bitsandbytes", "nvfp4"}:
            raise UnsupportedFormatError(f"unsupported quantization_config method {qmethod!r}")
        wbs_raw = qcfg.get("weight_block_size")
        if wbs_raw is None:
            wbs_raw = qcfg.get("block_size")
        if wbs_raw is not None:
            global_block_size = _parse_block_size(wbs_raw, "__metadata__.quantization_config")

    return layers_out, global_block_size


def _strip_outer_wrapper(key: str) -> tuple[str, str]:
    """Strip outer wrapper prefix once, longest-first."""
    for pfx in OUTER_WRAPPERS:
        if key.startswith(pfx):
            return pfx, key[len(pfx):]
    return "", key


def _check_global_forbidden(
    raw_keys: list[str],
    stripped_keys: set[str],
    metadata: dict[str, str],
    cq_payloads: dict[str, tuple[bytes, dict[str, Any]]],
    qmeta_layers: dict[str, QuantDescriptor],
) -> None:
    """Fail-closed global rejections that CANNOT be bypassed by --family."""
    if metadata.get("quantfunc_metadata_kv") == "1":
        raise UnsupportedFormatError(
            "sealed/encrypted QuantFunc checkpoint (quantfunc_metadata_kv=1) is not supported"
        )

    # Validate all .comfy_quant descriptors (catches NVFP4, A8W4, ConvRot INT4, unsupported formats)
    for cq_key, (_raw_b, cq_obj) in cq_payloads.items():
        _parse_quant_descriptor(cq_obj, cq_key)
    _ = qmeta_layers  # Already validated during _parse_metadata_quant_layers

    # Check LoRA / LyCORIS
    for k in stripped_keys:
        kl = k.lower()
        if any(kl.startswith(p) for p in _LORA_KEY_PREFIXES) or any(
            s in kl for s in _LORA_KEY_SUBSTRS
        ):
            raise UnsupportedFormatError(
                "file contains LoRA/LyCORIS adapter weights, not a base model checkpoint"
            )

    # Check GPTQ / AWQ before packed INT4 (GPTQ/AWQ also use .qweight)
    if any(k.endswith(_GPTQ_AWQ_SUFFIXES) for k in raw_keys):
        raise UnsupportedFormatError(
            "GPTQ/AWQ quantized checkpoint (.qzeros/.g_idx) is not supported"
        )
    if any(k.endswith(_PACKED_INT4_SUFFIXES) for k in raw_keys):
        raise UnsupportedFormatError(
            "packed 4-bit quantized checkpoint is not supported"
        )
    if any(k.endswith(_BNB_SUFFIXES) or ".quant_state.bitsandbytes" in k for k in raw_keys):
        raise UnsupportedFormatError(
            "bitsandbytes quantized checkpoint (.absmax/.quant_map/.nested_absmax) is not supported"
        )
    if any(k.endswith(".weight_scale_2") for k in raw_keys):
        raise UnsupportedFormatError("NVFP4 quantized checkpoint (.weight_scale_2) is not supported")
    if any(k.endswith(".weight_s_rel") for k in raw_keys):
        raise UnsupportedFormatError("A8W4 quantized checkpoint is not supported")

    # Check unconditional legacy UNet / Wan 2.1 / unsupported VAE architectures
    if any(any(k.startswith(pfx) for pfx in _UNCONDITIONAL_LEGACY_PREFIXES) for k in stripped_keys):
        raise UnsupportedFormatError("legacy or non-QuantFunc model architecture detected")
    if any(any(h in k for h in _WAN21_EXCLUDED_HINTS) for k in stripped_keys):
        raise UnsupportedFormatError("legacy or unsupported Wan 2.1 / extension checkpoint architecture detected")
    if any(any(h in k for h in _UNSUPPORTED_VAE_HINTS) for k in stripped_keys):
        raise UnsupportedFormatError("unsupported VAE architecture (LTX/SeedVR2/SVD) is not supported")

    # Check Audio VAE (never convertible; cannot be bypassed by --family)
    if "minimax_h3_audio_vae" in metadata or any(
        k in _AUDIO_VAE_EXACT or k.startswith(("pre_block.attn.zero_k_bias", "decoder.pre_block.attn.zero_k_bias"))
        for k in stripped_keys
    ):
        raise UnsupportedFormatError("Audio VAE checkpoints are not supported for INT8 conversion")


# ---------------------------------------------------------------------------
# Family Detection, Whitelist Matching & Wrapper Planning
# ---------------------------------------------------------------------------

def _detect_transformer_family_from_stripped(keys: set[str]) -> str | None:
    """Mirror `qf_file_hints.detect_family_from_keys` across all 13 Transformer families."""
    if not keys:
        return None

    def has_exact(name: str) -> bool:
        return name in keys

    def has_prefix(pfx: str) -> bool:
        return any(k.startswith(pfx) for k in keys)

    def has_substr(sub: str) -> bool:
        return any(sub in k for k in keys)

    # Conditional FLUX.1 / Ideogram 4.0 / Lumina-2.0 rejections before matching
    if has_prefix("input_proj.") and has_prefix("llm_cond_proj.") and not (
        has_prefix("ref_latent_proj.") and has_prefix("reference_latent_indicator.")
    ):
        raise UnsupportedFormatError("unsupported Ideogram 4.0 checkpoint architecture detected")
    if (
        has_exact("dec_net.cond_embed.weight")
        or has_exact("clip_text_pooled_proj.0.weight")
        or has_substr("__ming_image__")
    ):
        raise UnsupportedFormatError("unsupported Lumina/PixelSpace/NewBie/MingImage checkpoint architecture detected")

    # Qwen-Image family MUST run BEFORE the FLUX.1 `time_text_embed.` probe because
    # real Diffusers Qwen-Image (60L) and Qwen-Image-2.1 checkpoints legitimately carry
    # `time_text_embed.timestep_embedder.*` and `time_text_embed.addition_t_embedding.*`.
    # Guard strictly against FLUX-exclusive keys so FLUX.1/2/3 & mixed FLUX layouts still
    # route deterministically to the FLUX.1 fail-closed rejection and FLUX.2/3 probes.
    has_flux_exclusive_block = (
        has_prefix("double_blocks.")
        or has_prefix("single_blocks.")
        or has_prefix("single_transformer_blocks.")
        or has_prefix("double_stream_modulation_img.")
        or has_prefix("double_stream_modulation_txt.")
        or has_prefix("single_stream_modulation.")
        or has_prefix("content_mode_blocks.")
        or has_prefix("vector_in.")
        or has_substr(".norm1.linear.")
    )
    if not has_flux_exclusive_block:
        if has_prefix("txt_in.text_norm.") and (
            has_prefix("modulation.1.") or has_prefix("transformer_blocks.0.img_mlp.gate_up.")
        ):
            return "qwenimage21"
        if (
            has_prefix("img_in.")
            and has_prefix("txt_norm.")
            and has_prefix("txt_in.")
            and (
                has_substr(".img_mod.")
                or has_substr(".txt_mod.")
                or has_substr(".attn.add_q_proj.")
                or has_prefix("transformer_blocks.0.img_mod.")
            )
            and not (has_prefix("txt_in.text_norm.") or has_prefix("modulation.1."))
        ):
            return "qwen-image"

    has_flux2_anchors = (
        (has_prefix("double_stream_modulation_img.lin.") or has_prefix("double_stream_modulation_img.linear."))
        and (has_prefix("double_stream_modulation_txt.lin.") or has_prefix("double_stream_modulation_txt.linear."))
        and (has_prefix("single_stream_modulation.lin.") or has_prefix("single_stream_modulation.linear."))
    )
    if (
        has_prefix("vector_in.")
        or has_prefix("single_blocks.0.modulation.")
        or (has_prefix("double_blocks.") and (has_substr(".img_mod.") or has_substr(".txt_mod.")))
        or has_prefix("transformer_blocks.0.norm1.linear.")
        or has_prefix("single_transformer_blocks.0.norm.linear.")
        or has_prefix("time_text_embed.")
    ) and not has_flux2_anchors:
        raise UnsupportedFormatError("legacy FLUX.1 or non-QuantFunc model architecture detected")

    # Stage 1: v0.0.27 7 new Transformer families (strict priority)
    if (
        has_prefix("content_mode_blocks.image.0.")
        and has_prefix("txt_mode_blocks.0.")
        and has_prefix("single_stream_modulations.txt.")
        and not has_prefix("double_stream_modulation_img.")
    ):
        return "flux3"

    if has_flux2_anchors and not (
        has_prefix("vector_in.")
        or has_substr(".img_mod.")
        or has_substr(".txt_mod.")
        or has_prefix("single_blocks.0.modulation.")
        or has_prefix("transformer_blocks.0.norm1.linear.")
        or has_prefix("single_transformer_blocks.0.norm.linear.")
        or has_prefix("time_text_embed.")
    ):
        return "flux2"

    if (
        has_exact("perceiver.latent_queries")
        and (has_prefix("layers.0.attention.qkv.") or has_prefix("layers.0.attention.to_q."))
        and has_prefix("final_layer.linear.")
        and not (
            has_prefix("cap_embedder.")
            or has_exact("cap_pad_token")
            or has_exact("x_pad_token")
            or has_prefix("context_refiner.")
            or has_prefix("shared_block_modulation.")
            or has_prefix("video_head_modulation.")
        )
    ):
        return "fibo2"

    if (
        has_exact("ref_latent_proj.weight")
        and has_exact("reference_latent_indicator.weight")
        and has_exact("embed_image_indicator.weight")
        and has_exact("input_proj.weight")
    ):
        return "ideogram46"

    if has_exact("cap_pad_token") and has_exact("x_pad_token"):
        if (
            has_prefix("noise_refiner.0.")
            and has_prefix("context_refiner.0.")
            and (has_prefix("layers.0.attention.qkv.") or has_prefix("layers.0.attention.to_q."))
        ):
            return "zimage"
        raise UnsupportedFormatError("unsupported Lumina-2.0 / non-Z-Image checkpoint architecture detected")

    if (has_exact("head.modulation") or has_exact("scale_shift_table")) and (
        has_prefix("blocks.0.self_attn.") or has_prefix("blocks.0.attn1.")
    ):
        return "wan"

    # Stage 2: Existing 6 Transformer families
    has_ltx_audio = (
        has_substr(".audio_attn1.")
        or has_substr(".audio_to_video_attn.")
        or has_substr(".video_to_audio_attn.")
        or has_prefix("av_cross_attn_video_scale_shift.")
        or has_prefix("av_ca_video_scale_shift_adaln_single.")
        or has_prefix("audio_patchify_proj.")
        or has_prefix("audio_proj_in.")
    )
    if has_prefix("transformer_blocks.0.") and has_ltx_audio:
        return "ltx2"

    has_h3 = (
        has_exact("adaln_t_table")
        or has_prefix("token_refiner.")
        or has_prefix("adaln_fold_basis.")
        or (
            has_prefix("blocks.0.attn.qkv_proj.")
            and (has_prefix("blocks.0.adaln_proj.") or has_prefix("blocks.0.mlp.fc1."))
        )
        or (
            has_prefix("transformer_blocks.0.attn.qkv_proj.")
            and (has_prefix("transformer_blocks.0.adaln_proj.") or has_prefix("transformer_blocks.0.mlp.fc1."))
        )
    )
    if has_h3:
        has_h3_audio = (
            has_prefix("audio_patch_proj.")
            or has_exact("final_layer.audio_out.weight")
            or has_prefix("final_layer.audio_out.")
        )
        return "minimax-h3" if has_h3_audio else "minimax-h3-image"

    if has_exact("shared_block_modulation.weight") and (
        has_exact("video_head_modulation.weight") or has_prefix("layers.0.proj.ffn_up_gate.")
    ):
        return "moss-image"

    if (
        has_prefix("text_fusion.projector.")
        or has_prefix("text_fusion.layerwise_blocks.")
        or has_prefix("txtfusion.projector.")
        or has_prefix("txtfusion.layerwise_blocks.")
        or (
            has_prefix("transformer_blocks.0.attn.to_gate.")
            and has_prefix("transformer_blocks.0.ff.gate.")
        )
        or (
            (has_prefix("blocks.0.attn.wq.") or has_prefix("blocks.0.attn.gate."))
            and has_prefix("blocks.0.mlp.gate.")
        )
    ):
        return "krea2"

    return None


def _infer_key_style(family: str, stripped_keys: set[str]) -> str:
    if family == "krea2":
        if any(k.startswith("blocks.") for k in stripped_keys):
            return "bfl_comfy"
        if any(k.startswith("transformer_blocks.") for k in stripped_keys):
            return "diffusers"
        return "default"
    if family == "moss-image":
        if any(".proj.qkv." in k for k in stripped_keys):
            return "fused"
        if any(".proj.q." in k for k in stripped_keys):
            return "unfused"
        return "default"
    if family == "h3-video-vae":
        if any(
            k.startswith("dwd_pixel_refiner.") or k == "feature_expand.weight"
            for k in stripped_keys
        ):
            return "dwd_vae"
        if any(
            k.startswith(("transformer_blocks.", "decoder.transformer_blocks."))
            for k in stripped_keys
        ):
            return "native_vae"
        return "sol_vae"
    return "default"


def match_quantizable_slot(family: str, normalized_slot: str) -> str | None:
    """Return 'main', 'refiner', or None if slot is NOT in the family's quantizable whitelist."""
    spec = FAMILY_SPECS[family]
    for rx in spec["main"]:
        if rx.match(normalized_slot):
            return "main"
    for rx in spec.get("refiner", ()):
        if rx.match(normalized_slot):
            return "refiner"
    return None


def _check_family_shape_guards(
    family: str,
    tensors: dict[str, TensorInfo] | None,
    stripped_map: dict[str, tuple[str, str]] | None = None,
) -> None:
    """Enforce fail-closed geometry guards for Wan 2.2 hidden dim and 2D Conv-ResNet VAEs."""
    if not tensors:
        return
    stripped_to_info: dict[str, TensorInfo] = {}
    if stripped_map is not None:
        for raw_k, info in tensors.items():
            entry = stripped_map.get(raw_k)
            stripped_to_info[entry[1] if entry is not None else _strip_outer_wrapper(raw_k)[1]] = info
    else:
        for raw_k, info in tensors.items():
            stripped_to_info[_strip_outer_wrapper(raw_k)[1]] = info

    if family == "wan":
        for anchor_k in _WAN22_DIM_ANCHOR_KEYS:
            info = stripped_to_info.get(anchor_k)
            if info is not None and info.shape:
                got_dim = int(info.shape[0])
                if got_dim not in _WAN22_ALLOWED_HIDDEN_DIMS:
                    raise UnsupportedFormatError(
                        f"legacy or unsupported Wan geometry dim={got_dim} on {anchor_k!r} "
                        f"(only Wan 2.2 hidden dims {sorted(_WAN22_ALLOWED_HIDDEN_DIMS)} are supported)"
                    )
                break

    if family in ("flux2-vae", "flux1-vae"):
        cin = stripped_to_info.get("decoder.conv_in.weight")
        if cin is not None:
            if len(cin.shape) != 4:
                raise UnsupportedFormatError(
                    f"unsupported tensor rank {len(cin.shape)} on 'decoder.conv_in.weight' "
                    f"for family {family!r} (expected 4D; 5D HunyuanVideo VAE is not supported)"
                )
            if family == "flux1-vae" and int(cin.shape[1]) == 64:
                raise UnsupportedFormatError(
                    "unsupported 64ch 32x HunyuanVideo VAE checkpoint on 'decoder.conv_in.weight' "
                    "for family 'flux1-vae'"
                )


def detect_family_and_style(
    stripped_keys: set[str],
    metadata: dict[str, str],
    explicit_family: str = "auto",
    *,
    tensors: dict[str, TensorInfo] | None = None,
    stripped_map: dict[str, tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Identify target model family & key_style, applying fail-closed `--family` override rules."""
    if explicit_family != "auto":
        _check_family_shape_guards(explicit_family, tensors, stripped_map)

    detected = _detect_transformer_family_from_stripped(stripped_keys)

    if detected is None:
        # 6. ltx2-connectors (must not have main DiT transformer_blocks.0.)
        if not any(k.startswith("transformer_blocks.0.") for k in stripped_keys) and any(
            _LTX2_CONN_ANCHOR_RE.match(k) for k in stripped_keys
        ):
            detected = "ltx2-connectors"

    if detected is None:
        # 7. h3-video-vae (refiner-prefixed or standard)
        for p in ("", "decoder.", "dwd_pixel_refiner."):
            if (p + "feature_expand.weight") in stripped_keys and (
                (p + "first_frame_proj_out.weight") in stripped_keys
                or (p + "blocks.0.attn.to_qkv.weight") in stripped_keys
            ):
                detected = "h3-video-vae"
                break
        if detected is None:
            for p in ("", "decoder.", "dwd_pixel_refiner."):
                has_blk = any(
                    k.startswith((p + "blocks.0.attn.to_qkv.", p + "transformer_blocks.0.attn.to_qkv."))
                    for k in stripped_keys
                )
                has_anchor = (
                    (p + "x_embedder.weight") in stripped_keys
                    or (p + "proj_out.weight") in stripped_keys
                    or (p + "norm_out.weight") in stripped_keys
                    or ("minimax_h3_video_vae" in metadata)
                )
                if has_blk and has_anchor:
                    detected = "h3-video-vae"
                    break

    if detected is None:
        # 8. Conv-ResNet VAEs (require both decoder entry & exit/stage anchors so stray partial fragments stay rejected)
        has_dec_io = "decoder.conv_in.weight" in stripped_keys and "decoder.conv_out.weight" in stripped_keys
        if "bn.running_mean" in stripped_keys and "bn.running_var" in stripped_keys and has_dec_io:
            detected = "flux2-vae"
        elif (
            "decoder.conv1.weight" in stripped_keys
            and any(k.startswith(("decoder.upsamples.", "decoder.middle.")) for k in stripped_keys)
        ) or (
            has_dec_io
            and any(k.startswith("decoder.up_blocks.") for k in stripped_keys)
            and (
                "decoder.up_blocks.0.resnets.0.norm1.gamma" in stripped_keys
                or any(k.startswith("decoder.up_blocks.") and k.endswith(".gamma") for k in stripped_keys)
                or any("time_conv" in k or "feat_cache" in k for k in stripped_keys)
            )
        ):
            detected = "wan-vae"
        elif has_dec_io and any(
            k.startswith(("decoder.up.", "decoder.up_blocks.")) for k in stripped_keys
        ):
            detected = "flux1-vae"

    if detected is None and explicit_family == "auto":
        if any(any(sub in k for sub in _LEGACY_KEY_SUBSTRS) for k in stripped_keys) or any(
            any(k.startswith(pfx) for pfx in _LEGACY_KEY_PREFIXES) for k in stripped_keys
        ):
            raise UnsupportedFormatError("legacy or non-QuantFunc model architecture detected")

    if explicit_family != "auto":
        if detected is not None and detected != explicit_family:
            raise UnsupportedFormatError(
                f"explicit --family={explicit_family!r} conflicts with detected architecture {detected!r}"
            )
        if explicit_family == "h3-video-vae" and any(k.startswith(_CONV_VAE_PREFIXES) for k in stripped_keys):
            raise UnsupportedFormatError(
                "convolutional/non-ViT VAE checkpoints (up_blocks/down_blocks/decoder.mid) are not valid h3-video-vae"
            )
        if detected is None:
            # Transformer families MUST still match qf_file_hints.detect_family_from_keys
            if explicit_family in TRANSFORMER_FAMILIES:
                raise UnsupportedFormatError(
                    f"checkpoint keys do not satisfy required architecture signature for --family={explicit_family!r}"
                )
            # Non-transformer families (ltx2-connectors / h3-video-vae / conv-vae): check layout + >=1 slot
            if explicit_family == "ltx2-connectors":
                if any(k.startswith("transformer_blocks.0.") for k in stripped_keys):
                    raise UnsupportedFormatError(
                        "checkpoint contains main DiT transformer_blocks.0.*, incompatible with --family=ltx2-connectors"
                    )
                if any(k.startswith(_NON_CPP_CONNECTOR_PREFIXES) for k in stripped_keys):
                    raise UnsupportedFormatError(
                        "non-native connector naming '*_embeddings_connector.transformer_blocks.' is not supported"
                    )
            has_slot = any(
                k.endswith(".weight") and match_quantizable_slot(explicit_family, k[:-len(".weight")]) is not None
                for k in stripped_keys
            )
            if not has_slot:
                raise UnsupportedFormatError(
                    f"no valid quantizable slot found for explicit --family={explicit_family!r}"
                )
            detected = explicit_family
    elif detected == "h3-video-vae" and any(k.startswith(_CONV_VAE_PREFIXES) for k in stripped_keys):
        raise UnsupportedFormatError(
            "convolutional/non-ViT VAE checkpoints (up_blocks/down_blocks/decoder.mid) are not valid h3-video-vae"
        )

    if detected is None:
        raise UnsupportedFormatError("unrecognized or unsupported model architecture")

    _check_family_shape_guards(detected, tensors, stripped_map)
    return detected, _infer_key_style(detected, stripped_keys)


def _select_wrapper(
    wrapper_arg: str,
    *,
    input_wrappers: list[str],
    is_uniform: bool,
    single_wrapper: str | None,
    legal_keep: frozenset[str],
    allowed_explicit: frozenset[str],
    context: str,
    warnings: list[str],
) -> str:
    if wrapper_arg == "auto":
        if is_uniform and single_wrapper in legal_keep:
            assert single_wrapper is not None
            return single_wrapper
        warnings.append(f"normalized outer wrapper(s) {input_wrappers} to '' for {context}")
        return ""
    if wrapper_arg == "strip":
        return ""
    if wrapper_arg == "keep":
        if is_uniform and single_wrapper in legal_keep:
            assert single_wrapper is not None
            return single_wrapper
        raise UsageError(
            f"--wrapper keep cannot preserve unsupported/mixed outer wrapper(s) {input_wrappers} "
            f"for {context}; use --wrapper auto or --wrapper strip"
        )
    if wrapper_arg in allowed_explicit:
        return wrapper_arg
    raise UsageError(f"--wrapper {wrapper_arg!r} is incompatible with {context}")


def resolve_wrapper_plan(
    family: str,
    key_style: str,
    raw_keys: list[str],
    wrapper_arg: str,
) -> tuple[list[str], str, bool, list[str]]:
    """Determine (input_wrappers, output_wrapper, rename_h3_tb_to_blocks, warnings).

    Excludes root `scaled_fp8` sentinel keys from wrapper uniformity checks.
    Raises UsageError (exit 2) for any incompatible explicit --wrapper.
    """
    warnings: list[str] = []
    observed_wrappers: set[str] = set()
    stripped_non_sentinel: set[str] = set()
    for k in raw_keys:
        pfx, stripped = _strip_outer_wrapper(k)
        if stripped == "scaled_fp8":
            continue
        observed_wrappers.add(pfx)
        stripped_non_sentinel.add(stripped)

    input_wrappers = sorted(observed_wrappers) if observed_wrappers else [""]
    is_uniform = len(input_wrappers) == 1
    single_wrapper = input_wrappers[0] if is_uniform else None

    has_short_alias_conn = family in {"ltx2", "ltx2-connectors"} and any(
        s.startswith(_SHORT_ALIAS_CONNECTOR_PREFIXES) for s in stripped_non_sentinel
    )
    has_dwd_segment = (
        family == "h3-video-vae"
        and bool(stripped_non_sentinel)
        and all(s.startswith("dwd_pixel_refiner.") for s in stripped_non_sentinel)
    )

    if family == "h3-video-vae":
        if has_dwd_segment:
            legal_keep, allowed_explicit, ctx = (
                DWD_LEGAL_OUTER_WRAPPERS,
                frozenset({"model.diffusion_model."}),
                "h3-video-vae (refiner-prefixed)",
            )
        else:
            legal_keep, allowed_explicit, ctx = (
                frozenset({""}),
                frozenset(),
                f"h3-video-vae ({key_style})",
            )
    elif family in CONV_VAE_FAMILIES:
        legal_keep, allowed_explicit, ctx = (
            frozenset({""}),
            frozenset(),
            family,
        )
    elif has_short_alias_conn:
        legal_keep, allowed_explicit, ctx = (
            frozenset({""}),
            frozenset(),
            "short-alias LTX2 connectors (video_connector.*/audio_connector.*)",
        )
    else:
        legal_keep, allowed_explicit, ctx = (
            CPP_NATIVE_WRAPPERS,
            frozenset({"model.diffusion_model.", "transformer."}),
            family,
        )

    out_wrapper = _select_wrapper(
        wrapper_arg,
        input_wrappers=input_wrappers,
        is_uniform=is_uniform,
        single_wrapper=single_wrapper,
        legal_keep=legal_keep,
        allowed_explicit=allowed_explicit,
        context=ctx,
        warnings=warnings,
    )

    rename_h3_tb = False
    if family in {"minimax-h3", "minimax-h3-image"}:
        has_tb = any(_H3_TRANSFORMER_BLOCK_RE.match(s) for s in stripped_non_sentinel)
        has_blk = any(_H3_BLOCK_RE.match(s) for s in stripped_non_sentinel)
        if has_tb and not has_blk:
            rename_h3_tb = True
            warnings.append("normalized MiniMax-H3 'transformer_blocks.<N>.' keys to 'blocks.<N>.'")

    return input_wrappers, out_wrapper, rename_h3_tb, warnings


# ---------------------------------------------------------------------------
# Planner Data Structures & build_conversion_plan
# ---------------------------------------------------------------------------

@dataclass
class SlotPlan:
    action: str  # canonical_passthrough | mode_a_float | mode_a_fp8 | mode_b_lossless | mode_b_unrotated | mode_b_other_gs
    raw_slot: str
    out_slot: str
    weight_info: TensorInfo
    scale_info: TensorInfo | None = None
    scale_suffix: str | None = None
    cq_info: TensorInfo | None = None
    src_convrot_gs: int | None = None
    explicit_block_size: tuple[int, int] | None = None
    layer_explicit_block_size: bool = False
    note: str = ""
    convrot: bool = True


@dataclass
class DensePlan:
    action: str  # passthrough | dequant_fp8 | dequant_int8
    in_info: TensorInfo
    out_key: str
    out_dtype: str
    scale_info: TensorInfo | None = None
    scale_suffix: str | None = None
    src_convrot: bool = False
    src_convrot_gs: int | None = None
    explicit_block_size: tuple[int, int] | None = None
    layer_explicit_block_size: bool = False


@dataclass
class OutputTensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int


@dataclass
class ConversionPlan:
    path: str
    file_size_bytes: int
    data_start: int
    family: str
    key_style: str
    input_wrappers: list[str]
    output_wrapper: str
    detected_input_formats: list[str]
    mode: str
    status: str
    slots: list[SlotPlan]
    denses: list[DensePlan]
    output_entries: list[OutputTensorEntry]
    output_metadata: dict[str, str]
    output_header_bytes: bytes
    estimated_output_bytes: int
    counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    re_quantized_layers: list[dict[str, str]] = field(default_factory=list)


def _normalize_stripped_key(stripped: str, rename_h3_tb: bool) -> str:
    if rename_h3_tb and _H3_TRANSFORMER_BLOCK_RE.match(stripped):
        return "blocks." + stripped[len("transformer_blocks."):]
    return stripped


def _resolve_bare_int8_assumption(
    weight_key: str,
    assume_unrotated: bool,
    assume_rotated_gs256: bool,
) -> tuple[bool, int | None]:
    """Fail-closed guard for bare INT8 weights lacking any convrot metadata."""
    if not assume_unrotated and not assume_rotated_gs256:
        raise UnsupportedFormatError(
            f"bare INT8 weight {weight_key!r} has no convrot metadata; "
            "specify --assume-unrotated or --assume-rotated-gs256 explicitly"
        )
    if assume_rotated_gs256:
        return True, CONVROT_GROUPSIZE
    return False, None


def _lookup_layer_descriptor(
    raw_slot: str,
    stripped_slot: str,
    norm_slot: str,
    cq_descs: dict[str, QuantDescriptor],
    qmeta_layers: dict[str, QuantDescriptor],
) -> tuple[QuantDescriptor | None, bool]:
    """Return (descriptor, from_comfy_quant). `.comfy_quant` strictly precedes `_quantization_metadata`."""
    cq_key = raw_slot + ".comfy_quant"
    if cq_key in cq_descs:
        return cq_descs[cq_key], True
    for candidate in (raw_slot, stripped_slot, norm_slot):
        if candidate in qmeta_layers:
            return qmeta_layers[candidate], False
    return None, False


def _empty_counts(total_input: int = 0) -> dict[str, int]:
    return {
        "total_input_tensors": total_input,
        "total_output_tensors": 0,
        "slots_quantize_from_float_or_fp8": 0,
        "slots_normalize_lossless_int8": 0,
        "slots_requantize_unrotated_int8": 0,
        "slots_requantize_other_gs_int8": 0,
        "slots_already_canonical_passthrough": 0,
        "dense_dequantize_from_fp8_or_int8": 0,
        "dense_passthrough": 0,
        "dropped_auxiliary_tensors": 0,
        "skipped_unaligned_k_slots": 0,
        "skipped_outlier_gamma_slots": 0,
    }


def _find_conv_predecessor_gamma_key(raw_slot: str, tensors: dict[str, TensorInfo]) -> str | None:
    """Return the safetensors key for a convolutional slot's predecessor norm ``.gamma``, if present."""
    for conv_sfx, gamma_sfx in _CONV_PREDECESSOR_GAMMA_SUFFIXES:
        if raw_slot.endswith(conv_sfx):
            cand = raw_slot[: -len(conv_sfx)] + gamma_sfx
            if cand in tensors:
                return cand
    return None


def _decode_norm_gamma_floats(raw: bytes, dtype: str, count: int) -> list[float]:
    """Decode a tiny floating-point norm ``.gamma`` payload using stdlib ``struct`` only."""
    if dtype == "F32":
        return list(struct.unpack(f"<{count}f", raw))
    if dtype == "F64":
        return list(struct.unpack(f"<{count}d", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{count}e", raw))
    if dtype == "BF16":
        u16 = struct.unpack(f"<{count}H", raw)
        return [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in u16]
    raise DataIntegrityError(f"unsupported norm gamma dtype {dtype!r}")


def _inspect_conv_predecessor_gamma_outlier(
    fh: Any,
    data_start: int,
    file_size: int,
    gamma_key: str,
    g_info: TensorInfo,
    c_in: int,
) -> tuple[bool, float, float, float]:
    """Inspect predecessor norm ``.gamma`` for channel outliers that blow up INT8 activations."""
    if g_info.dtype not in FLOAT_DTYPES:
        return False, 0.0, 0.0, 0.0
    n_elems = math.prod(g_info.shape)
    if (
        n_elems <= 0
        or n_elems != c_in
        or sum(1 for d in g_info.shape if d > 1) > 1
        or g_info.nbytes <= 0
        or g_info.nbytes > MAX_NORM_GAMMA_BYTES
    ):
        return False, 0.0, 0.0, 0.0
    if data_start + g_info.end > file_size:
        raise DataIntegrityError(
            f"norm gamma tensor {gamma_key!r} payload [{data_start + g_info.begin}, {data_start + g_info.end}) "
            f"exceeds file size {file_size}"
        )
    fh.seek(data_start + g_info.begin)
    raw = fh.read(g_info.nbytes)
    if len(raw) != g_info.nbytes:
        raise DataIntegrityError(f"truncated norm gamma payload for {gamma_key!r}")
    vals = _decode_norm_gamma_floats(raw, g_info.dtype, n_elems)
    abs_vals = [abs(x) for x in vals]
    if not all(math.isfinite(x) for x in abs_vals):
        return True, float("inf"), 0.0, float("inf")
    max_abs = max(abs_vals)
    med_abs = float(statistics.median(abs_vals))
    ratio = max_abs / max(med_abs, CONV_GAMMA_SCALE_EPS)
    is_outlier = max_abs > CONV_GAMMA_OUTLIER_MAX_ABS or (
        max_abs > CONV_GAMMA_OUTLIER_BORDER_MAX_ABS and ratio > CONV_GAMMA_OUTLIER_RATIO
    )
    return is_outlier, max_abs, med_abs, ratio


def _validate_scale_dtype(scale_info: TensorInfo, owner_name: str) -> None:
    if scale_info.dtype not in FLOAT_DTYPES:
        raise DataIntegrityError(
            f"companion scale tensor {scale_info.name!r} for {owner_name!r} must have floating-point dtype "
            f"{sorted(FLOAT_DTYPES)}, got {scale_info.dtype!r}"
        )


def _resolve_fp8_plan_info(
    info: TensorInfo,
    scale_info: TensorInfo | None,
    *,
    desc: QuantDescriptor | None,
    global_block_size: tuple[int, int] | None,
    detected_formats: set[str],
    warnings: list[str],
    raw_label: str,
) -> tuple[tuple[int, int] | None, bool]:
    """Classify FP8 tensor format, validate scale shape at plan time, and resolve explicit block size."""
    fp8_tag = "e4m3" if info.dtype == "F8_E4M3" else "e5m2"
    if scale_info is not None:
        detected_formats.add(f"fp8_scaled_{fp8_tag}")
    else:
        detected_formats.add(f"fp8_raw_{fp8_tag}")
        warnings.append(f"{raw_label} has no scale tensor; using unit scale 1.0")
    layer_bs = desc.block_size if (desc is not None and desc.kind == "fp8") else None
    eff_bs = layer_bs if layer_bs is not None else global_block_size
    if scale_info is not None:
        if len(info.shape) == 2:
            _validate_fp8_2d_scale_plan(
                info.shape,
                scale_info.shape,
                eff_bs,
                layer_explicit=(layer_bs is not None),
                layer_name=info.name,
            )
        elif math.prod(scale_info.shape) != 1 and scale_info.shape != info.shape:
            raise DataIntegrityError(
                f"incompatible scale shape {scale_info.shape} for non-2D FP8 tensor {info.name!r} shape {info.shape}"
            )
    return eff_bs, (layer_bs is not None)


def _resolve_int8_weight_convrot(
    wk: str,
    scale_info: TensorInfo | None,
    desc: QuantDescriptor | None,
    *,
    assume_unrotated: bool,
    assume_rotated_gs256: bool,
    detected_formats: set[str],
) -> tuple[bool, int | None]:
    if scale_info is None:
        raise DataIntegrityError(f"bare INT8 weight {wk!r} is missing companion scale tensor")
    if desc is not None and desc.kind == "int8":
        if assume_unrotated and desc.convrot:
            raise UnsupportedFormatError(
                f"--assume-unrotated contradicts explicit convrot=true metadata on {wk!r}"
            )
        if assume_rotated_gs256 and (not desc.convrot or desc.convrot_groupsize != CONVROT_GROUPSIZE):
            raise UnsupportedFormatError(
                f"--assume-rotated-gs256 contradicts explicit metadata on {wk!r}"
            )
        if desc.convrot and desc.convrot_groupsize == CONVROT_GROUPSIZE:
            detected_formats.add("int8_convrot_gs256")
        elif desc.convrot:
            detected_formats.add("int8_convrot_other_gs")
        else:
            detected_formats.add("int8_unrotated")
        return desc.convrot, desc.convrot_groupsize
    if desc is None:
        detected_formats.add("int8_bare")
        return _resolve_bare_int8_assumption(wk, assume_unrotated, assume_rotated_gs256)
    raise DataIntegrityError(
        f"INT8 weight {wk!r} has conflicting non-INT8 quant metadata format {desc.fmt!r}"
    )


def _plan_slot_weight(
    wk: str,
    raw_slot: str,
    out_slot: str,
    w_info: TensorInfo,
    scale_info: TensorInfo | None,
    scale_suffix: str | None,
    cq_key: str,
    cq_info: TensorInfo | None,
    aux_keys: list[str],
    layer_aux_total: int,
    desc: QuantDescriptor | None,
    cq_payloads: dict[str, tuple[bytes, dict[str, Any]]],
    *,
    eff_convrot: bool,
    eff_gs: int | None,
    scale_semantics: str,
    global_block_size: tuple[int, int] | None,
    detected_formats: set[str],
    counts: dict[str, int],
    warnings: list[str],
    re_quantized_layers: list[dict[str, str]],
) -> tuple[SlotPlan, int]:
    """Plan one whitelisted quantizable `.weight` slot. Returns (SlotPlan, dropped_aux)."""
    n_out = w_info.shape[0]
    if w_info.dtype in FLOAT_DTYPES:
        detected_formats.add(f"dense_{w_info.dtype.lower()}")
        counts["slots_quantize_from_float_or_fp8"] += 1
        return SlotPlan("mode_a_float", raw_slot, out_slot, w_info), layer_aux_total

    if w_info.dtype in FP8_DTYPES:
        eff_bs, layer_exp = _resolve_fp8_plan_info(
            w_info, scale_info, desc=desc, global_block_size=global_block_size,
            detected_formats=detected_formats, warnings=warnings, raw_label=f"raw FP8 weight {wk!r}",
        )
        counts["slots_quantize_from_float_or_fp8"] += 1
        return (
            SlotPlan(
                "mode_a_fp8", raw_slot, out_slot, w_info, scale_info, scale_suffix,
                explicit_block_size=eff_bs, layer_explicit_block_size=layer_exp,
            ),
            layer_aux_total,
        )

    if w_info.dtype == "I8":
        assert scale_info is not None
        _validate_int8_scale_shape(w_info.shape, scale_info.shape, wk)
        if eff_convrot and eff_gs == CONVROT_GROUPSIZE:
            is_canon = (
                cq_info is not None
                and cq_payloads[cq_key][0] == CANONICAL_COMFY_QUANT_BYTES
                and scale_suffix == ".weight_scale"
                and scale_info.dtype == "F32"
                and scale_info.shape == (n_out, 1)
                and scale_semantics != "inv"
                and not aux_keys
                and wk == out_slot + ".weight"
            )
            action = "canonical_passthrough" if is_canon else "mode_b_lossless"
            counts["slots_already_canonical_passthrough" if is_canon else "slots_normalize_lossless_int8"] += 1
            return (
                SlotPlan(action, raw_slot, out_slot, w_info, scale_info, scale_suffix, cq_info, CONVROT_GROUPSIZE),
                0 if is_canon else layer_aux_total,
            )
        action = "mode_b_unrotated" if not eff_convrot else "mode_b_other_gs"
        note = "re-quantized with ConvRot" if not eff_convrot else f"re-quantized from convrot_gs={eff_gs}"
        re_quantized_layers.append({"layer": out_slot, "reason": note})
        counts["slots_requantize_unrotated_int8" if not eff_convrot else "slots_requantize_other_gs_int8"] += 1
        return (
            SlotPlan(
                action, raw_slot, out_slot, w_info, scale_info, scale_suffix, cq_info,
                src_convrot_gs=eff_gs if eff_convrot else None, note=note,
            ),
            layer_aux_total,
        )

    raise DataIntegrityError(f"unsupported weight dtype {w_info.dtype!r} on quantizable slot {wk!r}")


def _plan_dense_weight(
    wk: str,
    out_wk: str,
    w_info: TensorInfo,
    scale_info: TensorInfo | None,
    scale_suffix: str | None,
    cq_info: TensorInfo | None,
    desc: QuantDescriptor | None,
    *,
    eff_convrot: bool,
    eff_gs: int | None,
    target_dense_dtype: str,
    global_block_size: tuple[int, int] | None,
    detected_formats: set[str],
    counts: dict[str, int],
    warnings: list[str],
) -> DensePlan:
    """Plan one must-stay-dense (or skipped unaligned-K) `.weight` tensor."""
    if w_info.dtype in FP8_DTYPES:
        eff_bs, layer_exp = _resolve_fp8_plan_info(
            w_info, scale_info, desc=desc, global_block_size=global_block_size,
            detected_formats=detected_formats, warnings=warnings,
            raw_label=f"raw FP8 must-stay-dense weight {wk!r}",
        )
        counts["dense_dequantize_from_fp8_or_int8"] += 1
        return DensePlan(
            "dequant_fp8", w_info, out_wk, target_dense_dtype, scale_info, scale_suffix,
            explicit_block_size=eff_bs, layer_explicit_block_size=layer_exp,
        )
    if w_info.dtype == "I8":
        assert scale_info is not None
        if len(w_info.shape) == 2:
            _validate_int8_scale_shape(w_info.shape, scale_info.shape, wk)
            if eff_convrot:
                assert eff_gs is not None
                k_in = w_info.shape[1]
                if k_in <= 0 or eff_gs > k_in or k_in % eff_gs != 0:
                    raise DataIntegrityError(
                        f"must-stay-dense convrot INT8 weight {wk!r} has invalid geometry K={k_in} for gs={eff_gs}"
                    )
        elif eff_convrot:
            raise DataIntegrityError(f"non-2D convrot INT8 weight {wk!r} cannot be unrotated")
        warnings.append(f"dequantizing must-stay-dense INT8 weight {wk!r} to {target_dense_dtype}")
        counts["dense_dequantize_from_fp8_or_int8"] += 1
        return DensePlan(
            "dequant_int8", w_info, out_wk, target_dense_dtype, scale_info, scale_suffix,
            src_convrot=eff_convrot, src_convrot_gs=eff_gs,
        )
    if w_info.dtype in FLOAT_DTYPES:
        detected_formats.add(f"dense_{w_info.dtype.lower()}")
    if cq_info is not None:
        warnings.append(f"dropping stale .comfy_quant on dense weight {wk!r}")
    counts["dense_passthrough"] += 1
    return DensePlan("passthrough", w_info, out_wk, w_info.dtype)


def _plan_weight_entries(
    weight_keys: list[str],
    tensors: dict[str, TensorInfo],
    stripped_map: dict[str, tuple[str, str]],
    cq_payloads: dict[str, tuple[bytes, dict[str, Any]]],
    cq_descs: dict[str, QuantDescriptor],
    qmeta_layers: dict[str, QuantDescriptor],
    *,
    family: str,
    out_wrapper: str,
    rename_h3_tb: bool,
    target_dense_dtype: str,
    scale_semantics: str,
    global_block_size: tuple[int, int] | None,
    assume_unrotated: bool,
    assume_rotated_gs256: bool,
    quantize_refiner: bool,
    strict_slots: bool,
    consumed_keys: set[str],
    detected_formats: set[str],
    counts: dict[str, int],
    warnings: list[str],
    re_quantized_layers: list[dict[str, str]],
    in_fh: Any | None = None,
    path: str = "",
    data_start: int = 0,
    file_size: int = 0,
) -> tuple[list[SlotPlan], list[DensePlan], int, bool]:
    """Plan all `.weight` tensors into quantizable SlotPlans or must-stay-dense DensePlans."""
    slots: list[SlotPlan] = []
    denses: list[DensePlan] = []
    dropped_aux = 0
    any_renamed = False
    owned_fh: Any | None = None
    eff_file_size = file_size

    try:
        for wk in weight_keys:
            w_info = tensors[wk]
            raw_slot = wk[:-len(".weight")]
            _pfx, stripped_wk = stripped_map[wk]
            stripped_slot = stripped_wk[:-len(".weight")]
            norm_slot = _normalize_stripped_key(stripped_slot, rename_h3_tb)
            out_slot = out_wrapper + norm_slot
            if wk != out_slot + ".weight":
                any_renamed = True

            found_scales = [(sfx, raw_slot + sfx) for sfx in SCALE_SUFFIXES if (raw_slot + sfx) in tensors]
            if len(found_scales) > 1:
                raise DataIntegrityError(
                    f"ambiguous multiple scale tensors for layer {raw_slot!r}: {[sk for _, sk in found_scales]}"
                )
            scale_suffix, scale_key = found_scales[0] if found_scales else (None, None)
            scale_info = tensors[scale_key] if scale_key is not None else None
            if scale_info is not None:
                _validate_scale_dtype(scale_info, wk)

            cq_key = raw_slot + ".comfy_quant"
            cq_info = tensors.get(cq_key)
            aux_keys = [raw_slot + sfx for sfx in DROP_AUX_SUFFIXES if (raw_slot + sfx) in tensors]
            layer_aux_total = (1 if scale_info is not None else 0) + (1 if cq_info is not None else 0) + len(aux_keys)

            consumed_keys.add(wk)
            if scale_key is not None:
                consumed_keys.add(scale_key)
            if cq_info is not None:
                consumed_keys.add(cq_key)
            consumed_keys.update(aux_keys)

            desc, _from_cq = _lookup_layer_descriptor(raw_slot, stripped_slot, norm_slot, cq_descs, qmeta_layers)
            if w_info.dtype == "I8":
                eff_convrot, eff_gs = _resolve_int8_weight_convrot(
                    wk, scale_info, desc, assume_unrotated=assume_unrotated,
                    assume_rotated_gs256=assume_rotated_gs256, detected_formats=detected_formats,
                )
            else:
                eff_convrot, eff_gs = False, None

            slot_kind = match_quantizable_slot(family, norm_slot)
            is_conv_vae = family in CONV_VAE_FAMILIES
            is_target_slot = (slot_kind == "main") or (
                slot_kind == "refiner" and (quantize_refiner or w_info.dtype == "I8")
            )
            if is_target_slot:
                if is_conv_vae:
                    if len(w_info.shape) not in (4, 5):
                        raise DataIntegrityError(
                            f"quantizable VAE conv slot {wk!r} must be 4D or 5D, got shape {w_info.shape}"
                        )
                    if any(d <= 0 for d in w_info.shape):
                        raise DataIntegrityError(
                            f"quantizable VAE conv slot {wk!r} has non-positive dimensions {w_info.shape}"
                        )
                    if w_info.dtype not in FLOAT_DTYPES:
                        raise UnsupportedFormatError(
                            f"VAE conv slot {wk!r} with dtype {w_info.dtype!r} is not supported (expected float)"
                        )
                    c_in = int(w_info.shape[1])
                    gamma_key = _find_conv_predecessor_gamma_key(raw_slot, tensors)
                    if gamma_key is not None:
                        gamma_fh = in_fh
                        if gamma_fh is None:
                            if owned_fh is None and path and os.path.isfile(path):
                                owned_fh, owned_st = open_regular_file_nonblock(path)
                                eff_file_size = max(eff_file_size, owned_st.st_size)
                            gamma_fh = owned_fh
                        if gamma_fh is not None:
                            is_outlier, max_abs, med_abs, ratio = _inspect_conv_predecessor_gamma_outlier(
                                gamma_fh,
                                data_start,
                                eff_file_size,
                                gamma_key,
                                tensors[gamma_key],
                                c_in,
                            )
                            if is_outlier:
                                counts["skipped_outlier_gamma_slots"] += 1
                                warnings.append(
                                    f"keeping whitelist conv slot {wk!r} dense due to predecessor norm gamma outlier "
                                    f"({gamma_key!r}: max_abs={max_abs:.4f}, med_abs={med_abs:.4f}, ratio={ratio:.2f})"
                                )
                                is_target_slot = False
                else:
                    if len(w_info.shape) != 2:
                        raise DataIntegrityError(f"quantizable slot {wk!r} must be 2D, got shape {w_info.shape}")
                    n_out, k_in = w_info.shape
                    if n_out <= 0 or k_in <= 0:
                        raise DataIntegrityError(f"quantizable slot {wk!r} has non-positive dimensions {w_info.shape}")
                    if w_info.dtype == "I8" and eff_convrot:
                        assert eff_gs is not None
                        if eff_gs > k_in or k_in % eff_gs != 0 or k_in % CONVROT_GROUPSIZE != 0:
                            raise DataIntegrityError(
                                f"convrot INT8 slot {wk!r} has incompatible geometry K={k_in} for convrot_groupsize={eff_gs}"
                            )
                    if k_in % CONVROT_GROUPSIZE != 0:
                        if strict_slots:
                            raise DataIntegrityError(
                                f"whitelist slot {wk!r} has K={k_in} not divisible by {CONVROT_GROUPSIZE} (--strict-slots)"
                            )
                        counts["skipped_unaligned_k_slots"] += 1
                        warnings.append(
                            f"keeping whitelist slot {wk!r} dense because K={k_in} is not divisible by {CONVROT_GROUPSIZE}"
                        )
                        is_target_slot = False

            if is_target_slot:
                sp, dropped = _plan_slot_weight(
                    wk, raw_slot, out_slot, w_info, scale_info, scale_suffix, cq_key, cq_info,
                    aux_keys, layer_aux_total, desc, cq_payloads,
                    eff_convrot=eff_convrot, eff_gs=eff_gs, scale_semantics=scale_semantics,
                    global_block_size=global_block_size, detected_formats=detected_formats,
                    counts=counts, warnings=warnings, re_quantized_layers=re_quantized_layers,
                )
                if is_conv_vae:
                    sp.convrot = False
                slots.append(sp)
                dropped_aux += dropped
            else:
                dropped_aux += layer_aux_total
                denses.append(
                    _plan_dense_weight(
                        wk, out_slot + ".weight", w_info, scale_info, scale_suffix, cq_info, desc,
                        eff_convrot=eff_convrot, eff_gs=eff_gs, target_dense_dtype=target_dense_dtype,
                        global_block_size=global_block_size, detected_formats=detected_formats,
                        counts=counts, warnings=warnings,
                    )
                )
    finally:
        if owned_fh is not None:
            owned_fh.close()

    return slots, denses, dropped_aux, any_renamed


def _plan_nonweight_entries(
    raw_keys: list[str],
    consumed_keys: set[str],
    tensors: dict[str, TensorInfo],
    stripped_map: dict[str, tuple[str, str]],
    *,
    out_wrapper: str,
    rename_h3_tb: bool,
    target_dense_dtype: str,
    global_block_size: tuple[int, int] | None,
    detected_formats: set[str],
    counts: dict[str, int],
    warnings: list[str],
) -> tuple[list[DensePlan], int, bool]:
    """Plan non-`.weight` tensors (biases, norms, embeddings, FP8 buffers & companion scales)."""
    remaining_keys = sorted(k for k in raw_keys if k not in consumed_keys)
    nonweight_fp8_scales: dict[str, tuple[str, TensorInfo]] = {}
    consumed_extra: set[str] = set()
    for rk in remaining_keys:
        if tensors[rk].dtype not in FP8_DTYPES:
            continue
        found = [
            (sfx, tensors[rk + sfx])
            for sfx in NONWEIGHT_SCALE_SUFFIXES
            if (rk + sfx) in tensors and (rk + sfx) not in consumed_keys
        ]
        if len(found) > 1:
            raise DataIntegrityError(
                f"ambiguous multiple scale tensors for non-weight FP8 buffer {rk!r}: {[t.name for _, t in found]}"
            )
        if found:
            s_sfx, s_info = found[0]
            _validate_scale_dtype(s_info, rk)
            nonweight_fp8_scales[rk] = (s_sfx, s_info)
            consumed_extra.add(s_info.name)

    denses: list[DensePlan] = []
    dropped_aux = 0
    any_renamed = False
    for rk in remaining_keys:
        if rk in consumed_extra:
            dropped_aux += 1
            continue
        info = tensors[rk]
        _pfx, stripped = stripped_map[rk]
        out_k = out_wrapper + _normalize_stripped_key(stripped, rename_h3_tb)
        if rk != out_k:
            any_renamed = True
        if info.dtype in FP8_DTYPES:
            s_sfx, s_info = nonweight_fp8_scales.get(rk, (None, None))
            eff_bs, layer_exp = _resolve_fp8_plan_info(
                info,
                s_info,
                desc=None,
                global_block_size=global_block_size,
                detected_formats=detected_formats,
                warnings=warnings,
                raw_label=f"raw FP8 non-weight buffer {rk!r}",
            )
            denses.append(
                DensePlan(
                    action="dequant_fp8",
                    in_info=info,
                    out_key=out_k,
                    out_dtype=target_dense_dtype,
                    scale_info=s_info,
                    scale_suffix=s_sfx,
                    explicit_block_size=eff_bs,
                    layer_explicit_block_size=layer_exp,
                )
            )
            counts["dense_dequantize_from_fp8_or_int8"] += 1
        else:
            if info.dtype in FLOAT_DTYPES:
                detected_formats.add(f"dense_{info.dtype.lower()}")
            denses.append(DensePlan(action="passthrough", in_info=info, out_key=out_k, out_dtype=info.dtype))
            counts["dense_passthrough"] += 1
    return denses, dropped_aux, any_renamed


def _finalize_output_header_plan(
    path: str,
    file_size: int,
    data_start: int,
    *,
    family: str,
    key_style: str,
    input_wrappers: list[str],
    out_wrapper: str,
    metadata: dict[str, str],
    slots: list[SlotPlan],
    denses: list[DensePlan],
    detected_formats: set[str],
    counts: dict[str, int],
    dropped_aux_count: int,
    any_key_renamed: bool,
    warnings: list[str],
    re_quantized_layers: list[dict[str, str]],
) -> ConversionPlan:
    """Sort outputs deterministically, compute byte offsets/header bytes, and classify status & mode."""
    slots.sort(key=lambda s: s.out_slot)
    denses.sort(key=lambda d: d.out_key)

    output_entries: list[OutputTensorEntry] = []
    out_hdr_dict: dict[str, Any] = {}
    output_metadata = {k: v for k, v in metadata.items() if k not in STRIP_META_KEYS}
    meta_stripped = len(output_metadata) != len(metadata)
    if output_metadata:
        out_hdr_dict["__metadata__"] = output_metadata

    cursor = 0
    for sp in slots:
        w_shape = sp.weight_info.shape
        n_out = w_shape[0]
        if sp.convrot:
            scale_shape: tuple[int, ...] = (n_out, 1)
            cq_bytes_len = len(CANONICAL_COMFY_QUANT_BYTES)
        else:
            scale_shape = (n_out,)
            cq_bytes_len = len(CANONICAL_VAE_COMFY_QUANT_BYTES)
        for name, dt, shp in (
            (sp.out_slot + ".weight", "I8", w_shape),
            (sp.out_slot + ".weight_scale", "F32", scale_shape),
            (sp.out_slot + ".comfy_quant", "U8", (cq_bytes_len,)),
        ):
            nb = math.prod(shp) * DTYPE_NBYTES[dt]
            entry = OutputTensorEntry(name=name, dtype=dt, shape=shp, begin=cursor, end=cursor + nb)
            output_entries.append(entry)
            out_hdr_dict[name] = {"dtype": dt, "shape": list(shp), "data_offsets": [entry.begin, entry.end]}
            cursor += nb

    for dp in denses:
        shp, dt = dp.in_info.shape, dp.out_dtype
        nb = math.prod(shp) * DTYPE_NBYTES[dt]
        if dp.out_key in out_hdr_dict:
            raise DataIntegrityError(f"output tensor key collision: {dp.out_key!r}")
        entry = OutputTensorEntry(name=dp.out_key, dtype=dt, shape=shp, begin=cursor, end=cursor + nb)
        output_entries.append(entry)
        out_hdr_dict[dp.out_key] = {"dtype": dt, "shape": list(shp), "data_offsets": [entry.begin, entry.end]}
        cursor += nb

    out_hdr_bytes = json.dumps(out_hdr_dict, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    estimated_output_bytes = 8 + len(out_hdr_bytes) + cursor
    counts["total_output_tensors"] = len(output_entries)
    counts["dropped_auxiliary_tensors"] = dropped_aux_count

    n_q = counts["slots_quantize_from_float_or_fp8"]
    n_lossless = counts["slots_normalize_lossless_int8"]
    n_req = counts["slots_requantize_unrotated_int8"] + counts["slots_requantize_other_gs_int8"]
    n_canon = counts["slots_already_canonical_passthrough"]
    n_deq = counts["dense_dequantize_from_fp8_or_int8"]

    is_already_canonical = (
        n_canon >= 1
        and n_q == 0
        and n_lossless == 0
        and n_req == 0
        and n_deq == 0
        and dropped_aux_count == 0
        and not meta_stripped
        and not any_key_renamed
    )
    if is_already_canonical:
        status, mode = "already_canonical", "canonical_noop"
    else:
        status = "ready"
        active_buckets = (
            (1 if n_q > 0 else 0)
            + (1 if (n_lossless > 0 or (n_canon > 0 and n_q == 0 and n_req == 0)) else 0)
            + (1 if n_req > 0 else 0)
        )
        if active_buckets > 1 or (n_canon > 0 and (n_q > 0 or n_req > 0)):
            mode = "mixed"
        elif n_q > 0:
            mode = "mode_a_quantize"
        elif n_req > 0:
            mode = "mode_b_requantize"
        else:
            mode = "mode_b_lossless"

    return ConversionPlan(
        path=os.path.abspath(path),
        file_size_bytes=file_size,
        data_start=data_start,
        family=family,
        key_style=key_style,
        input_wrappers=input_wrappers,
        output_wrapper=out_wrapper,
        detected_input_formats=sorted(detected_formats),
        mode=mode,
        status=status,
        slots=slots,
        denses=denses,
        output_entries=output_entries,
        output_metadata=output_metadata,
        output_header_bytes=out_hdr_bytes,
        estimated_output_bytes=estimated_output_bytes,
        counts=counts,
        warnings=warnings,
        re_quantized_layers=re_quantized_layers,
    )


def build_conversion_plan(
    path: str,
    file_size: int,
    data_start: int,
    tensors: dict[str, TensorInfo],
    metadata: dict[str, str],
    cq_payloads: dict[str, tuple[bytes, dict[str, Any]]],
    *,
    family_arg: str = "auto",
    wrapper_arg: str = "auto",
    dense_dtype_arg: str = "bf16",
    scale_semantics: str = "auto",
    assume_unrotated: bool = False,
    assume_rotated_gs256: bool = False,
    quantize_refiner: bool = False,
    strict_slots: bool = False,
    in_fh: Any | None = None,
) -> ConversionPlan:
    """Build complete deterministic conversion plan and precompute output byte offsets."""
    if assume_unrotated and assume_rotated_gs256:
        raise UsageError("--assume-unrotated and --assume-rotated-gs256 are mutually exclusive")

    qmeta_layers, global_block_size = _parse_metadata_quant_layers(metadata)
    raw_keys = list(tensors.keys())
    stripped_map = {k: _strip_outer_wrapper(k) for k in raw_keys}
    stripped_keys = {v[1] for v in stripped_map.values()}

    _check_global_forbidden(raw_keys, stripped_keys, metadata, cq_payloads, qmeta_layers)

    cq_descs: dict[str, QuantDescriptor] = {}
    for cq_key, (_raw_b, cq_obj) in cq_payloads.items():
        if (cq_key[:-len(".comfy_quant")] + ".weight") not in tensors:
            raise DataIntegrityError(f"orphaned .comfy_quant tensor {cq_key!r} lacks sibling .weight")
        cq_descs[cq_key] = _parse_quant_descriptor(cq_obj, cq_key)

    family, key_style = detect_family_and_style(
        stripped_keys,
        metadata,
        explicit_family=family_arg,
        tensors=tensors,
        stripped_map=stripped_map,
    )
    input_wrappers, out_wrapper, rename_h3_tb, warnings = resolve_wrapper_plan(
        family, key_style, raw_keys, wrapper_arg
    )
    if _SHARD_FILENAME_RE.search(os.path.basename(path)):
        warnings.append(
            f"filename {os.path.basename(path)!r} matches multi-shard pattern; "
            "ensure this checkpoint is complete and not a partial shard"
        )

    seen_norm_keys: dict[str, str] = {}
    root_sentinels: set[str] = set()
    for raw_k in raw_keys:
        _pfx, stripped = stripped_map[raw_k]
        if stripped == "scaled_fp8":
            root_sentinels.add(raw_k)
            continue
        out_k = out_wrapper + _normalize_stripped_key(stripped, rename_h3_tb)
        if out_k in seen_norm_keys:
            raise DataIntegrityError(
                f"key collision after wrapper normalization: {seen_norm_keys[out_k]!r} and {raw_k!r} -> {out_k!r}"
            )
        seen_norm_keys[out_k] = raw_k

    weight_keys = sorted(k for k in raw_keys if k.endswith(".weight") and k not in root_sentinels)
    consumed_keys: set[str] = set(root_sentinels)
    detected_formats: set[str] = set()
    counts = _empty_counts(len(raw_keys))
    re_quantized_layers: list[dict[str, str]] = []
    target_dense_dtype = DENSE_TARGET_DTYPES[dense_dtype_arg]

    slots, weight_denses, dropped_w, renamed_w = _plan_weight_entries(
        weight_keys,
        tensors,
        stripped_map,
        cq_payloads,
        cq_descs,
        qmeta_layers,
        family=family,
        out_wrapper=out_wrapper,
        rename_h3_tb=rename_h3_tb,
        target_dense_dtype=target_dense_dtype,
        scale_semantics=scale_semantics,
        global_block_size=global_block_size,
        assume_unrotated=assume_unrotated,
        assume_rotated_gs256=assume_rotated_gs256,
        quantize_refiner=quantize_refiner,
        strict_slots=strict_slots,
        consumed_keys=consumed_keys,
        detected_formats=detected_formats,
        counts=counts,
        warnings=warnings,
        re_quantized_layers=re_quantized_layers,
        in_fh=in_fh,
        path=path,
        data_start=data_start,
        file_size=file_size,
    )
    nonweight_denses, dropped_nw, renamed_nw = _plan_nonweight_entries(
        raw_keys,
        consumed_keys,
        tensors,
        stripped_map,
        out_wrapper=out_wrapper,
        rename_h3_tb=rename_h3_tb,
        target_dense_dtype=target_dense_dtype,
        global_block_size=global_block_size,
        detected_formats=detected_formats,
        counts=counts,
        warnings=warnings,
    )

    if not slots:
        raise UnsupportedFormatError(
            "effective quantizable/INT8 slot count is 0; refusing to emit an empty INT8 checkpoint"
        )
    if re_quantized_layers:
        warnings.append(
            f"{len(re_quantized_layers)} layer(s) will be re-quantized "
            f"(e.g. {re_quantized_layers[0]['layer']}: {re_quantized_layers[0]['reason']})"
        )

    return _finalize_output_header_plan(
        path,
        file_size,
        data_start,
        family=family,
        key_style=key_style,
        input_wrappers=input_wrappers,
        out_wrapper=out_wrapper,
        metadata=metadata,
        slots=slots,
        denses=weight_denses + nonweight_denses,
        detected_formats=detected_formats,
        counts=counts,
        dropped_aux_count=len(root_sentinels) + dropped_w + dropped_nw,
        any_key_renamed=(renamed_w or renamed_nw),
        warnings=warnings,
        re_quantized_layers=re_quantized_layers,
    )


def _validate_int8_scale_shape(w_shape: tuple[int, ...], s_shape: tuple[int, ...], layer: str) -> None:
    n_out = w_shape[0]
    if s_shape not in ((), (1,), (1, 1), (n_out,), (n_out, 1)):
        raise DataIntegrityError(
            f"unsupported INT8 scale shape {s_shape} for weight {layer!r} shape {w_shape}"
        )


def _resolve_fp8_2d_scale_layout(
    w_shape: tuple[int, int],
    s_shape: tuple[int, ...],
    explicit_block_size: tuple[int, int] | None,
    *,
    layer_explicit: bool,
    layer_name: str,
) -> tuple[str, tuple[int, int] | None]:
    """Return (layout_kind, block_hw) with explicit block_size taking strict priority over divisibility."""
    n_out, k_in = w_shape
    if layer_explicit and explicit_block_size is not None:
        bh, bw = explicit_block_size
        if len(s_shape) != 2 or math.ceil(n_out / bh) != s_shape[0] or math.ceil(k_in / bw) != s_shape[1]:
            raise DataIntegrityError(
                f"explicit weight_block_size={list(explicit_block_size)} mismatches scale shape {s_shape} "
                f"for weight {layer_name!r} shape {w_shape}"
            )
        return "blockwise_2d", (bh, bw)

    if s_shape in ((), (1,), (1, 1)):
        return "scalar", None
    if s_shape in ((n_out,), (n_out, 1)):
        return "per_row", None
    if s_shape == (1, k_in):
        return "per_col", None

    if len(s_shape) == 2:
        n_b, k_b = s_shape
        if n_b <= 0 or k_b <= 0:
            raise DataIntegrityError(
                f"non-positive 2D scale shape {s_shape} for weight {layer_name!r}"
            )
        # Priority 1: explicit block size from metadata / quantization_config
        if explicit_block_size is not None:
            bh, bw = explicit_block_size
            if math.ceil(n_out / bh) != n_b or math.ceil(k_in / bw) != k_b:
                raise DataIntegrityError(
                    f"explicit weight_block_size={list(explicit_block_size)} mismatches scale shape {s_shape} "
                    f"for weight {layer_name!r} shape {w_shape}"
                )
            return "blockwise_2d", (bh, bw)
        # Per-K-group [N, K_g]
        if n_b == n_out and k_in % k_b == 0:
            return "per_k_group", (1, k_in // k_b)
        # Priority 2: exact divisibility fallback ONLY when no explicit block_size exists
        if n_out % n_b == 0 and k_in % k_b == 0:
            return "blockwise_2d", (n_out // n_b, k_in // k_b)
        raise DataIntegrityError(
            f"2D blockwise FP8 scale shape {s_shape} does not evenly divide weight {layer_name!r} "
            f"shape {w_shape} and no explicit weight_block_size was provided"
        )

    raise DataIntegrityError(
        f"unsupported FP8 scale shape {s_shape} for 2D weight {layer_name!r} shape {w_shape}"
    )


def _validate_fp8_2d_scale_plan(
    w_shape: tuple[int, ...],
    s_shape: tuple[int, ...],
    explicit_block_size: tuple[int, int] | None,
    *,
    layer_explicit: bool,
    layer_name: str,
) -> None:
    if len(w_shape) == 2:
        _resolve_fp8_2d_scale_layout(
            (w_shape[0], w_shape[1]),
            s_shape,
            explicit_block_size,
            layer_explicit=layer_explicit,
            layer_name=layer_name,
        )


# ---------------------------------------------------------------------------
# Lazy Torch Math & Safe Serialization Primitives
# ---------------------------------------------------------------------------

def _require_torch() -> Any:
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise IoEnvError(
            "PyTorch (torch) is required for conversion and --verify (not needed for --inspect)"
        ) from exc
    return torch


def _torch_dtype(torch: Any, dtype_name: str) -> Any:
    mapping = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "I16": torch.int16,
        "U16": getattr(torch, "uint16", None),
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I32": torch.int32,
        "U32": getattr(torch, "uint32", None),
        "F32": torch.float32,
        "I64": torch.int64,
        "U64": getattr(torch, "uint64", None),
        "F64": torch.float64,
    }
    dt = mapping.get(dtype_name)
    if dt is None:
        raise DataIntegrityError(f"PyTorch does not support dtype {dtype_name!r}")
    return dt


def bytes_to_tensor(raw: bytes | bytearray, dtype_name: str, shape: tuple[int, ...]) -> Any:
    """Safe pure-torch deserialization (zero numpy, zero UserWarning, 0-numel & 0-D safe)."""
    torch = _require_torch()
    dt = _torch_dtype(torch, dtype_name)
    expected = math.prod(shape) * DTYPE_NBYTES[dtype_name]
    if len(raw) != expected:
        raise DataIntegrityError(f"byte length mismatch: got {len(raw)}, expected {expected}")
    if expected == 0:
        return torch.empty(shape, dtype=dt)
    buf = raw if isinstance(raw, bytearray) else bytearray(raw)
    return torch.frombuffer(buf, dtype=dt).reshape(shape)


def tensor_to_bytes(t: Any) -> bytes:
    """Safe pure-torch serialization (0-D multi-byte safe, slice-isolated, C-speed, zero numpy)."""
    torch = _require_torch()
    u = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    expected = u.numel()
    if expected == 0:
        return b""
    if u.storage_offset() != 0 or u.untyped_storage().nbytes() != expected:
        u = u.clone()
    ptr = u.data_ptr()
    if ptr == 0:
        raise DataIntegrityError("cannot serialize tensor with null data_ptr")
    raw = ctypes.string_at(ptr, expected)
    if len(raw) != expected:
        raise DataIntegrityError(f"serialized byte mismatch: got {len(raw)}, expected {expected}")
    return raw


def resolve_device(device_arg: str) -> Any:
    torch = _require_torch()
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise IoEnvError("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_convrot_basis(size: int, device: Any = "cpu") -> Any:
    """Build normalized regular orthogonal ConvRot basis matrix in FP32."""
    torch = _require_torch()
    if isinstance(size, bool) or not isinstance(size, int) or size not in VALID_CONVROT_GROUPSIZES:
        raise UnsupportedFormatError(
            f"unsupported ConvRot basis size {size!r} (expected power of 4 in {sorted(VALID_CONVROT_GROUPSIZES)})"
        )
    dev_str = str(device)
    cache_key = (size, dev_str)
    cached = _ROT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    h4 = torch.tensor(H4_ROWS, dtype=torch.float32, device=device)
    h = h4
    cur = 4
    while cur < size:
        h = torch.kron(h, h4)
        cur *= 4
    h_norm = h / math.sqrt(size)
    _ROT_CACHE[cache_key] = h_norm
    return h_norm


def _read_full_tensor(fh: Any, data_start: int, info: TensorInfo) -> Any:
    fh.seek(data_start + info.begin)
    raw = fh.read(info.nbytes)
    if len(raw) != info.nbytes:
        raise DataIntegrityError(f"truncated read for tensor {info.name!r}")
    return bytes_to_tensor(raw, info.dtype, info.shape)


def _read_2d_row_chunk(
    fh: Any,
    data_start: int,
    info: TensorInfo,
    r0: int,
    r1: int,
) -> Any:
    _n_out, k_in = info.shape
    row_bytes = k_in * DTYPE_NBYTES[info.dtype]
    fh.seek(data_start + info.begin + r0 * row_bytes)
    nbytes = (r1 - r0) * row_bytes
    raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise DataIntegrityError(f"truncated chunk read for tensor {info.name!r} rows [{r0}:{r1}]")
    return bytes_to_tensor(raw, info.dtype, (r1 - r0, k_in))


def _prepare_scale_f32(
    scale_t: Any,
    *,
    scale_suffix: str | None,
    scale_semantics: str,
    layer_name: str,
    warnings_out: list[str] | None = None,
) -> Any:
    torch = _require_torch()
    if not scale_t.is_floating_point():
        raise DataIntegrityError(
            f"scale tensor for {layer_name!r} must be floating-point, got {scale_t.dtype}"
        )
    s_f32 = scale_t.to(dtype=torch.float32)
    if not torch.isfinite(s_f32).all():
        raise DataIntegrityError(f"non-finite values in scale tensor for {layer_name!r}")
    if (s_f32 < 0.0).any():
        raise DataIntegrityError(f"negative values in scale tensor for {layer_name!r}")
    if scale_semantics == "inv":
        if (s_f32 == 0.0).any():
            raise DataIntegrityError(
                f"zero value in scale tensor for {layer_name!r} with --scale-semantics inv"
            )
        s_eff = 1.0 / s_f32
        if not torch.isfinite(s_eff).all():
            raise DataIntegrityError(f"non-finite inverted scale for {layer_name!r}")
        return s_eff
    if (
        scale_semantics == "auto"
        and scale_suffix in INV_SCALE_SUFFIXES
        and s_f32.numel() > 0
        and float(s_f32.median().item()) > SCALE_INV_MEDIAN_WARN_THRESHOLD
    ):
        msg = (
            f"scale tensor {layer_name!r}{scale_suffix} has median > {SCALE_INV_MEDIAN_WARN_THRESHOLD}; "
            "using multiplication semantics (pass --scale-semantics inv if it stores reciprocal scale)"
        )
        if warnings_out is not None:
            warnings_out.append(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    return s_f32


def _setup_fp8_2d_dequant(
    in_fh: Any,
    data_start: int,
    w_shape: tuple[int, int],
    scale_info: TensorInfo | None,
    *,
    scale_suffix: str | None,
    explicit_block_size: tuple[int, int] | None,
    layer_explicit: bool,
    layer_name: str,
    chunk_rows: int,
    scale_semantics: str,
    warnings_out: list[str] | None = None,
) -> tuple[str, tuple[int, int] | None, Any | None, int]:
    """Resolve 2D FP8 scale layout, read/prepare scale tensor, and align chunk_rows to bh."""
    if scale_info is None:
        return "scalar", None, None, chunk_rows
    layout, block_hw = _resolve_fp8_2d_scale_layout(
        w_shape,
        scale_info.shape,
        explicit_block_size,
        layer_explicit=layer_explicit,
        layer_name=layer_name,
    )
    s_raw = _read_full_tensor(in_fh, data_start, scale_info)
    s_eff = _prepare_scale_f32(
        s_raw,
        scale_suffix=scale_suffix,
        scale_semantics=scale_semantics,
        layer_name=layer_name,
        warnings_out=warnings_out,
    )
    eff_chunk_rows = chunk_rows
    if layout == "blockwise_2d" and block_hw is not None:
        bh = block_hw[0]
        eff_chunk_rows = max(bh, math.ceil(chunk_rows / bh) * bh)
    return layout, block_hw, s_eff, eff_chunk_rows


def dequantize_fp8_chunk(
    w_chunk: Any,
    s_eff: Any | None,
    *,
    w_full_shape: tuple[int, int],
    r0: int,
    r1: int,
    layout: str,
    block_hw: tuple[int, int] | None,
    device: Any,
    layer_name: str,
) -> Any:
    """Dequantize a 2D FP8 row slice [r0:r1, :] to finite FP32 on `device`."""
    torch = _require_torch()
    w_f32 = w_chunk.to(device=device, dtype=torch.float32)
    if not torch.isfinite(w_f32).all():
        raise DataIntegrityError(f"non-finite FP8 values in {layer_name!r} rows [{r0}:{r1}]")
    if s_eff is None:
        return w_f32

    _n_out, k_in = w_full_shape
    rows = r1 - r0
    if layout == "scalar":
        out = w_f32 * s_eff.reshape(()).to(device=device)
    elif layout == "per_row":
        s_slice = s_eff.reshape(-1)[r0:r1].unsqueeze(-1).to(device=device)
        out = w_f32 * s_slice
    elif layout == "per_col":
        out = w_f32 * s_eff.reshape(1, k_in).to(device=device)
    elif layout == "per_k_group":
        assert block_hw is not None
        g_k = block_hw[1]
        s_slice = s_eff[r0:r1, :].to(device=device).repeat_interleave(g_k, dim=-1)
        out = w_f32 * s_slice
    elif layout == "blockwise_2d":
        assert block_hw is not None
        bh, bw = block_hw
        b0 = r0 // bh
        b1 = math.ceil(r1 / bh)
        s_blk = s_eff[b0:b1, :].to(device=device)
        s_exp = s_blk.repeat_interleave(bh, dim=0)[:rows, :].repeat_interleave(bw, dim=1)[:, :k_in]
        out = w_f32 * s_exp
    else:
        raise DataIntegrityError(f"unknown FP8 scale layout {layout!r} for {layer_name!r}")

    if not torch.isfinite(out).all():
        raise DataIntegrityError(f"non-finite FP8 dequantization result in {layer_name!r}")
    return out


def _apply_convrot_transform_f32(w_f32: Any, group_size: int) -> Any:
    """Apply normalized regular orthogonal ConvRot basis H_g^T (= H_g) via factorized H4 butterfly.

    Exact algebraic identity for g = 4^m in {4, 16, 64, 256, 1024, 4096}; strictly
    bit-for-bit invariant across arbitrary chunk_rows and between CPU & CUDA.
    """
    torch = _require_torch()
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size not in VALID_CONVROT_GROUPSIZES:
        raise UnsupportedFormatError(
            f"unsupported ConvRot basis size {group_size!r} (expected power of 4 in {sorted(VALID_CONVROT_GROUPSIZES)})"
        )
    rows, k_in = w_f32.shape
    m = (group_size.bit_length() - 1) // 2
    y = w_f32.reshape(rows * (k_in // group_size), *([4] * m))
    r0, r1, r2, r3 = H4_ROWS
    for dim in range(m, 0, -1):
        a, b, c, d = y.unbind(dim=dim)
        p0 = r0[0] * a + r0[1] * b + r0[2] * c + r0[3] * d
        p1 = r1[0] * a + r1[1] * b + r1[2] * c + r1[3] * d
        p2 = r2[0] * a + r2[1] * b + r2[2] * c + r2[3] * d
        p3 = r3[0] * a + r3[1] * b + r3[2] * c + r3[3] * d
        y = torch.stack((p0, p1, p2, p3), dim=dim)
    return (y * (1.0 / math.sqrt(group_size))).reshape(rows, k_in)


def quantize_convrot256_chunk(w_chunk_f32: Any, device: Any) -> tuple[Any, Any]:
    """FP32 ConvRot 256 orthogonal rotation + per-channel symmetric INT8 quantization."""
    torch = _require_torch()
    w_f32 = w_chunk_f32.to(device=device, dtype=torch.float32)
    if not torch.isfinite(w_f32).all():
        raise DataIntegrityError("non-finite weight values before ConvRot quantization")
    w_rot = _apply_convrot_transform_f32(w_f32, CONVROT_GROUPSIZE)
    if not torch.isfinite(w_rot).all():
        raise DataIntegrityError("non-finite values after ConvRot rotation (overflow)")
    abs_peak = w_rot.abs().max(dim=-1, keepdim=True).values
    scale = (abs_peak / 127.0).clamp_(min=MIN_SCALE_CLAMP)
    q = (w_rot / scale).round_().clamp_(-127.0, 127.0).to(torch.int8)
    return q, scale


def unrotate_chunk(w_rot_f32: Any, group_size: int, device: Any) -> Any:
    """Inverse ConvRot orthogonal rotation: H_g^-1 = H_g^T = H_g."""
    torch = _require_torch()
    w_f32 = w_rot_f32.to(device=device, dtype=torch.float32)
    w_unrot = _apply_convrot_transform_f32(w_f32, group_size)
    if not torch.isfinite(w_unrot).all():
        raise DataIntegrityError(f"non-finite values after inverse ConvRot (gs={group_size})")
    return w_unrot


def normalize_scale_tensor(
    scale_t: Any,
    n_out: int,
    *,
    scale_suffix: str | None,
    scale_semantics: str,
    layer_name: str,
    in_fh: Any | None = None,
    data_start: int = 0,
    weight_info: TensorInfo | None = None,
    chunk_rows: int = 4096,
    enforce_positive: bool = True,
    warnings_out: list[str] | None = None,
) -> Any:
    """Normalize INT8 companion scale to F32 [N, 1], enforcing strict positivity when requested."""
    torch = _require_torch()
    s_eff = _prepare_scale_f32(
        scale_t,
        scale_suffix=scale_suffix,
        scale_semantics=scale_semantics,
        layer_name=layer_name,
        warnings_out=warnings_out,
    )
    if s_eff.shape in ((), (1,), (1, 1)):
        s_norm = s_eff.reshape(1, 1).expand(n_out, 1).clone()
    elif s_eff.shape == (n_out,):
        s_norm = s_eff.reshape(n_out, 1).contiguous()
    elif s_eff.shape == (n_out, 1):
        s_norm = s_eff.contiguous()
    else:
        raise DataIntegrityError(
            f"unsupported INT8 scale shape {tuple(s_eff.shape)} for {layer_name!r} (N={n_out})"
        )

    if enforce_positive and (s_norm == 0.0).any():
        zero_rows = (s_norm[:, 0] == 0.0)
        n_zero = int(zero_rows.sum().item())
        if in_fh is not None and weight_info is not None:
            for r0 in range(0, n_out, chunk_rows):
                r1 = min(n_out, r0 + chunk_rows)
                z_slice = zero_rows[r0:r1]
                if not z_slice.any():
                    continue
                w_chunk = _read_2d_row_chunk(in_fh, data_start, weight_info, r0, r1)
                if (w_chunk[z_slice] != 0).any():
                    raise DataIntegrityError(
                        f"zero weight_scale on non-zero INT8 row(s) in {layer_name!r}"
                    )
        s_norm = s_norm.clamp(min=MIN_SCALE_CLAMP)
        msg = (
            f"clamped {n_zero} zero-weight row scale(s) from 0.0 to {MIN_SCALE_CLAMP} on {layer_name!r}"
        )
        if warnings_out is not None:
            warnings_out.append(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    if enforce_positive and not ((s_norm > 0.0).all() and torch.isfinite(s_norm).all()):
        raise DataIntegrityError(f"normalized weight_scale is not strictly positive finite on {layer_name!r}")
    return s_norm


# ---------------------------------------------------------------------------
# Streaming Writer, Self-Check, --verify & Atomic Publish
# ---------------------------------------------------------------------------

def validate_out_target(
    in_path: str,
    in_stat: os.stat_result,
    out_path: str,
    *,
    overwrite: bool,
    estimated_output_bytes: int,
) -> str:
    """Pre-write safety guards on --out (exit 5 on any violation). Returns absolute out_dir."""
    abs_out = os.path.abspath(out_path)
    out_dir = os.path.dirname(abs_out) or "."
    if not os.path.isdir(out_dir):
        raise IoEnvError(f"output parent directory does not exist: {out_dir!r}")

    if os.path.realpath(in_path) == os.path.realpath(abs_out):
        raise IoEnvError("--in and --out refer to the same file")

    try:
        st_out = os.lstat(abs_out)
    except FileNotFoundError:
        st_out = None
    except OSError as exc:
        raise IoEnvError(f"cannot inspect output path {out_path!r}: {exc}") from exc

    if st_out is not None:
        if stat.S_ISLNK(st_out.st_mode):
            try:
                st_target = os.stat(abs_out)
            except OSError:
                st_target = None
            if st_target is not None and (
                st_target.st_dev == in_stat.st_dev and st_target.st_ino == in_stat.st_ino
            ):
                raise IoEnvError("--in and --out refer to the same file (via symlink)")
            if not overwrite:
                raise IoEnvError(
                    f"output path already exists (symlink): {out_path!r}; pass --overwrite to replace"
                )
        elif not stat.S_ISREG(st_out.st_mode):
            raise IoEnvError(
                f"output path exists and is not a regular file (dir/FIFO/device/socket): {out_path!r}"
            )
        else:
            if st_out.st_dev == in_stat.st_dev and st_out.st_ino == in_stat.st_ino:
                raise IoEnvError("--in and --out refer to the same file (same inode)")
            if not overwrite:
                raise IoEnvError(
                    f"output file already exists: {out_path!r}; pass --overwrite to replace"
                )

    try:
        free_bytes = shutil.disk_usage(out_dir).free
    except OSError as exc:
        raise IoEnvError(f"cannot check free disk space in {out_dir!r}: {exc}") from exc
    needed = estimated_output_bytes + DISK_SPACE_MARGIN_BYTES
    if free_bytes < needed:
        raise IoEnvError(
            f"insufficient disk space in {out_dir!r}: free={free_bytes} bytes, need>={needed} bytes"
        )
    return out_dir


def _stream_copy_passthrough(
    in_fh: Any,
    out_fh: Any,
    data_start: int,
    info: TensorInfo,
    *,
    check_float_finite: bool,
) -> None:
    torch = _require_torch() if check_float_finite else None
    elem_size = DTYPE_NBYTES[info.dtype]
    chunk_bytes = (STREAM_COPY_CHUNK_BYTES // elem_size) * elem_size
    in_fh.seek(data_start + info.begin)
    remaining = info.nbytes
    while remaining > 0:
        to_read = min(remaining, chunk_bytes)
        raw = in_fh.read(to_read)
        if len(raw) != to_read:
            raise DataIntegrityError(f"truncated read while streaming {info.name!r}")
        if check_float_finite:
            assert torch is not None
            t = bytes_to_tensor(raw, info.dtype, (to_read // elem_size,))
            if not torch.isfinite(t).all():
                raise DataIntegrityError(f"non-finite values in passthrough float tensor {info.name!r}")
        out_fh.write(raw)
        remaining -= to_read


def _write_slot(
    in_fh: Any,
    out_fh: Any,
    data_start: int,
    sp: SlotPlan,
    *,
    device: Any,
    chunk_rows: int,
    scale_semantics: str,
    warnings_out: list[str],
) -> None:
    torch = _require_torch()
    if not sp.convrot:
        # 4D/5D per-output-channel symmetric INT8 quantization (convrot=false) for Conv-ResNet VAEs
        orig_shape = sp.weight_info.shape
        n_out = orig_shape[0]
        raw_t = _read_full_tensor(in_fh, data_start, sp.weight_info)
        w_f32 = raw_t.to(device=device, dtype=torch.float32)
        if not torch.isfinite(w_f32).all():
            raise DataIntegrityError(f"non-finite values in VAE conv weight {sp.weight_info.name!r}")
        w_flat = w_f32.reshape(n_out, -1)
        absmax = w_flat.abs().max(dim=1).values
        scale_1d = (absmax / 127.0).clamp(min=MIN_SCALE_CLAMP)
        q_flat = (w_flat / scale_1d.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8)
        q_out = q_flat.reshape(orig_shape).detach().cpu()
        s_out = scale_1d.to(torch.float32).detach().cpu()
        if s_out.shape != (n_out,) or not ((s_out > 0.0).all() and torch.isfinite(s_out).all()):
            raise DataIntegrityError(f"invalid output VAE weight_scale on {sp.out_slot!r}")
        out_fh.write(tensor_to_bytes(q_out))
        out_fh.write(tensor_to_bytes(s_out))
        out_fh.write(CANONICAL_VAE_COMFY_QUANT_BYTES)
        return

    n_out, k_in = sp.weight_info.shape

    if sp.action in {"canonical_passthrough", "mode_b_lossless"}:
        assert sp.scale_info is not None
        # Validate scale finiteness & strict positivity (auto-clamp zero-weight rows to 1e-30); bit-exact I8 weight copy
        s_raw = _read_full_tensor(in_fh, data_start, sp.scale_info)
        s_norm = normalize_scale_tensor(
            s_raw,
            n_out,
            scale_suffix=sp.scale_suffix,
            scale_semantics=scale_semantics,
            layer_name=sp.weight_info.name,
            in_fh=in_fh,
            data_start=data_start,
            weight_info=sp.weight_info,
            chunk_rows=chunk_rows,
            enforce_positive=True,
            warnings_out=warnings_out,
        )
        _stream_copy_passthrough(in_fh, out_fh, data_start, sp.weight_info, check_float_finite=False)
        out_fh.write(tensor_to_bytes(s_norm))
        out_fh.write(CANONICAL_COMFY_QUANT_BYTES)
        return

    # Mode A (float/FP8) or Mode B requantize (unrotated / other gs)
    eff_chunk_rows = chunk_rows
    fp8_layout = "scalar"
    fp8_block_hw: tuple[int, int] | None = None
    s_eff: Any | None = None

    if sp.action == "mode_a_fp8":
        fp8_layout, fp8_block_hw, s_eff, eff_chunk_rows = _setup_fp8_2d_dequant(
            in_fh,
            data_start,
            (n_out, k_in),
            sp.scale_info,
            scale_suffix=sp.scale_suffix,
            explicit_block_size=sp.explicit_block_size,
            layer_explicit=sp.layer_explicit_block_size,
            layer_name=sp.weight_info.name,
            chunk_rows=chunk_rows,
            scale_semantics=scale_semantics,
            warnings_out=warnings_out,
        )
    elif sp.action in {"mode_b_unrotated", "mode_b_other_gs"}:
        assert sp.scale_info is not None
        s_raw = _read_full_tensor(in_fh, data_start, sp.scale_info)
        s_eff = normalize_scale_tensor(
            s_raw,
            n_out,
            scale_suffix=sp.scale_suffix,
            scale_semantics=scale_semantics,
            layer_name=sp.weight_info.name,
            enforce_positive=False,
            warnings_out=warnings_out,
        )
        print(f"INFO: {sp.out_slot}: {sp.note}", file=sys.stderr)

    scale_chunks: list[Any] = []
    for r0 in range(0, n_out, eff_chunk_rows):
        r1 = min(n_out, r0 + eff_chunk_rows)
        w_chunk = _read_2d_row_chunk(in_fh, data_start, sp.weight_info, r0, r1)
        if sp.action == "mode_a_float":
            w_f32 = w_chunk.to(device=device, dtype=torch.float32)
        elif sp.action == "mode_a_fp8":
            w_f32 = dequantize_fp8_chunk(
                w_chunk,
                s_eff,
                w_full_shape=(n_out, k_in),
                r0=r0,
                r1=r1,
                layout=fp8_layout,
                block_hw=fp8_block_hw,
                device=device,
                layer_name=sp.weight_info.name,
            )
        elif sp.action == "mode_b_unrotated":
            assert s_eff is not None
            w_f32 = w_chunk.to(device=device, dtype=torch.float32) * s_eff[r0:r1].to(device=device)
        elif sp.action == "mode_b_other_gs":
            assert s_eff is not None and sp.src_convrot_gs is not None
            w_rot_old = w_chunk.to(device=device, dtype=torch.float32) * s_eff[r0:r1].to(device=device)
            w_f32 = unrotate_chunk(w_rot_old, sp.src_convrot_gs, device=device)
        else:
            raise DataIntegrityError(f"unknown slot action {sp.action!r}")

        q_chunk, s_chunk = quantize_convrot256_chunk(w_f32, device=device)
        out_fh.write(tensor_to_bytes(q_chunk))
        scale_chunks.append(s_chunk.detach().cpu())
        del w_chunk, w_f32, q_chunk, s_chunk

    full_scale = torch.cat(scale_chunks, dim=0)
    if full_scale.shape != (n_out, 1) or not ((full_scale > 0.0).all() and torch.isfinite(full_scale).all()):
        raise DataIntegrityError(f"invalid output weight_scale on {sp.out_slot!r}")
    out_fh.write(tensor_to_bytes(full_scale))
    out_fh.write(CANONICAL_COMFY_QUANT_BYTES)


def _cast_and_write_dense(out_fh: Any, w_f32: Any, out_dt: Any, dp: DensePlan, kind: str) -> None:
    torch = _require_torch()
    out_t = w_f32.to(dtype=out_dt)
    if not torch.isfinite(out_t).all():
        raise DataIntegrityError(f"overflow casting dequantized {kind} tensor {dp.in_info.name!r} to {dp.out_dtype}")
    out_fh.write(tensor_to_bytes(out_t))


def _write_dense(
    in_fh: Any,
    out_fh: Any,
    data_start: int,
    dp: DensePlan,
    *,
    device: Any,
    chunk_rows: int,
    scale_semantics: str,
    warnings_out: list[str],
) -> None:
    torch = _require_torch()
    if dp.action == "passthrough":
        _stream_copy_passthrough(
            in_fh, out_fh, data_start, dp.in_info, check_float_finite=(dp.in_info.dtype in FLOAT_DTYPES),
        )
        return

    out_dt = _torch_dtype(torch, dp.out_dtype)
    shape = dp.in_info.shape
    if dp.action == "dequant_fp8":
        if len(shape) == 2 and shape[0] > 0:
            n_out, k_in = shape
            layout, block_hw, s_eff, eff_chunk_rows = _setup_fp8_2d_dequant(
                in_fh, data_start, (n_out, k_in), dp.scale_info,
                scale_suffix=dp.scale_suffix, explicit_block_size=dp.explicit_block_size,
                layer_explicit=dp.layer_explicit_block_size, layer_name=dp.in_info.name,
                chunk_rows=chunk_rows, scale_semantics=scale_semantics, warnings_out=warnings_out,
            )
            for r0 in range(0, n_out, eff_chunk_rows):
                r1 = min(n_out, r0 + eff_chunk_rows)
                w_chunk = _read_2d_row_chunk(in_fh, data_start, dp.in_info, r0, r1)
                w_f32 = dequantize_fp8_chunk(
                    w_chunk, s_eff, w_full_shape=(n_out, k_in), r0=r0, r1=r1,
                    layout=layout, block_hw=block_hw, device=device, layer_name=dp.in_info.name,
                )
                _cast_and_write_dense(out_fh, w_f32, out_dt, dp, "FP8")
        else:
            raw_t = _read_full_tensor(in_fh, data_start, dp.in_info)
            w_f32 = raw_t.to(device=device, dtype=torch.float32)
            if not torch.isfinite(w_f32).all():
                raise DataIntegrityError(f"non-finite FP8 values in {dp.in_info.name!r}")
            if dp.scale_info is not None:
                s_raw = _read_full_tensor(in_fh, data_start, dp.scale_info)
                s_eff = _prepare_scale_f32(
                    s_raw, scale_suffix=dp.scale_suffix, scale_semantics=scale_semantics,
                    layer_name=dp.in_info.name, warnings_out=warnings_out,
                )
                if s_eff.numel() == 1:
                    w_f32 = w_f32 * s_eff.reshape(()).to(device=device)
                elif len(shape) >= 2 and tuple(s_eff.shape) == (shape[0],):
                    w_f32 = w_f32 * s_eff.reshape((-1,) + (1,) * (len(shape) - 1)).to(device=device)
                elif tuple(s_eff.shape) == shape:
                    w_f32 = w_f32 * s_eff.to(device=device)
                else:
                    raise DataIntegrityError(
                        f"incompatible scale shape {tuple(s_eff.shape)} for non-2D FP8 tensor {dp.in_info.name!r} shape {shape}"
                    )
                if not torch.isfinite(w_f32).all():
                    raise DataIntegrityError(f"non-finite dequantized non-2D FP8 tensor {dp.in_info.name!r}")
            _cast_and_write_dense(out_fh, w_f32, out_dt, dp, "FP8")
        return

    if dp.action == "dequant_int8":
        assert dp.scale_info is not None
        s_raw = _read_full_tensor(in_fh, data_start, dp.scale_info)
        if len(shape) == 2 and shape[0] > 0:
            n_out = shape[0]
            s_eff = normalize_scale_tensor(
                s_raw, n_out, scale_suffix=dp.scale_suffix, scale_semantics=scale_semantics,
                layer_name=dp.in_info.name, enforce_positive=False, warnings_out=warnings_out,
            )
            for r0 in range(0, n_out, chunk_rows):
                r1 = min(n_out, r0 + chunk_rows)
                w_chunk = _read_2d_row_chunk(in_fh, data_start, dp.in_info, r0, r1)
                w_f32 = w_chunk.to(device=device, dtype=torch.float32) * s_eff[r0:r1].to(device=device)
                if dp.src_convrot:
                    assert dp.src_convrot_gs is not None
                    w_f32 = unrotate_chunk(w_f32, dp.src_convrot_gs, device=device)
                _cast_and_write_dense(out_fh, w_f32, out_dt, dp, "INT8")
        else:
            raw_t = _read_full_tensor(in_fh, data_start, dp.in_info)
            s_eff = _prepare_scale_f32(
                s_raw, scale_suffix=dp.scale_suffix, scale_semantics=scale_semantics,
                layer_name=dp.in_info.name, warnings_out=warnings_out,
            )
            w_f32 = raw_t.to(device=device, dtype=torch.float32)
            if s_eff.numel() == 1:
                w_f32 = w_f32 * s_eff.reshape(()).to(device=device)
            elif len(shape) >= 2 and tuple(s_eff.shape) == (shape[0],):
                w_f32 = w_f32 * s_eff.reshape((-1,) + (1,) * (len(shape) - 1)).to(device=device)
            elif tuple(s_eff.shape) == shape:
                w_f32 = w_f32 * s_eff.to(device=device)
            else:
                raise DataIntegrityError(
                    f"incompatible scale shape {tuple(s_eff.shape)} for non-2D INT8 tensor {dp.in_info.name!r} shape {shape}"
                )
            _cast_and_write_dense(out_fh, w_f32, out_dt, dp, "INT8")
        return

    raise DataIntegrityError(f"unknown dense action {dp.action!r}")


def self_check_output_header(out_path: str, expected_family: str) -> None:
    """Built-in Phase 5.1 self-check on the written temp file before atomic publish (exit 4 on fail)."""
    fh, st = open_regular_file_nonblock(out_path)
    with fh:
        tensors, meta, data_start = read_safetensors_header(fh, st.st_size, path=out_path)
        max_end = max(t.end for t in tensors.values())
        if st.st_size != data_start + max_end:
            raise DataIntegrityError(
                f"self-check failed: file size {st.st_size} != expected {data_start + max_end}"
            )
        for forbidden_mk in STRIP_META_KEYS:
            if forbidden_mk in meta:
                raise DataIntegrityError(
                    f"self-check failed: forbidden metadata key {forbidden_mk!r} leaked into output"
                )
        fp8_found = [k for k, info in tensors.items() if info.dtype in FP8_DTYPES]
        if fp8_found:
            raise DataIntegrityError(
                f"self-check failed: FP8 tensor(s) leaked into output: {fp8_found[:5]}"
            )
        sentinels = [k for k in tensors if _strip_outer_wrapper(k)[1] == "scaled_fp8"]
        if sentinels:
            raise DataIntegrityError(
                f"self-check failed: scaled_fp8 sentinel leaked into output: {sentinels}"
            )

        cq_payloads = read_comfy_quant_payloads(fh, tensors, data_start)
        if not cq_payloads:
            raise DataIntegrityError("self-check failed: output contains 0 quantized slots")

        scale_infos: list[TensorInfo] = []
        is_conv_vae = expected_family in CONV_VAE_FAMILIES
        want_cq = CANONICAL_VAE_COMFY_QUANT_BYTES if is_conv_vae else CANONICAL_COMFY_QUANT_BYTES
        for cq_key, (raw_cq, _obj) in cq_payloads.items():
            if raw_cq != want_cq:
                raise DataIntegrityError(
                    f"self-check failed: non-canonical .comfy_quant bytes on {cq_key!r}"
                )
            slot = cq_key[:-len(".comfy_quant")]
            w_info = tensors.get(slot + ".weight")
            ws_info = tensors.get(slot + ".weight_scale")
            if is_conv_vae:
                if w_info is None or w_info.dtype != "I8" or len(w_info.shape) not in (4, 5):
                    raise DataIntegrityError(f"self-check failed: invalid quantized VAE .weight for {slot!r}")
                n_out = w_info.shape[0]
                if any(d <= 0 for d in w_info.shape):
                    raise DataIntegrityError(
                        f"self-check failed: invalid quantized VAE shape {w_info.shape} for {slot!r}"
                    )
                if ws_info is None or ws_info.dtype != "F32" or ws_info.shape != (n_out,):
                    raise DataIntegrityError(
                        f"self-check failed: invalid VAE .weight_scale metadata for {slot!r}"
                    )
            else:
                if w_info is None or w_info.dtype != "I8" or len(w_info.shape) != 2:
                    raise DataIntegrityError(f"self-check failed: invalid quantized .weight for {slot!r}")
                n_out, k_in = w_info.shape
                if n_out <= 0 or k_in <= 0 or k_in % CONVROT_GROUPSIZE != 0:
                    raise DataIntegrityError(
                        f"self-check failed: invalid quantized shape {w_info.shape} for {slot!r}"
                    )
                if ws_info is None or ws_info.dtype != "F32" or ws_info.shape != (n_out, 1):
                    raise DataIntegrityError(
                        f"self-check failed: invalid .weight_scale metadata for {slot!r}"
                    )
            scale_infos.append(ws_info)

        # Verify every output .weight_scale element is strictly positive and finite (> 0.0)
        scale_infos.sort(key=lambda t: t.begin)
        for ws_info in scale_infos:
            fh.seek(data_start + ws_info.begin)
            raw_s = fh.read(ws_info.nbytes)
            if len(raw_s) != ws_info.nbytes:
                raise DataIntegrityError(f"self-check failed: truncated .weight_scale {ws_info.name!r}")
            n_floats = ws_info.nbytes // 4
            vals = struct.unpack(f"<{n_floats}f", raw_s)
            for v in vals:
                if not math.isfinite(v) or v <= 0.0:
                    raise DataIntegrityError(
                        f"self-check failed: non-positive or non-finite weight_scale {v!r} in {ws_info.name!r}"
                    )

        stripped_keys = {_strip_outer_wrapper(k)[1] for k in tensors}
        if expected_family in TRANSFORMER_FAMILIES:
            det = _detect_transformer_family_from_stripped(stripped_keys)
            if det != expected_family:
                raise DataIntegrityError(
                    f"self-check failed: output transformer signature resolved to {det!r}, expected {expected_family!r}"
                )
        elif expected_family == "h3-video-vae":
            for k in tensors:
                pfx, stripped = _strip_outer_wrapper(k)
                if stripped.startswith("dwd_pixel_refiner."):
                    if pfx not in DWD_LEGAL_OUTER_WRAPPERS:
                        raise DataIntegrityError(
                            f"self-check failed: illegal outer wrapper {pfx!r} on h3-video-vae (refiner-prefixed) key {k!r}"
                        )
                elif pfx:
                    raise DataIntegrityError(
                        f"self-check failed: illegal outer wrapper {pfx!r} on h3-video-vae key {k!r}"
                    )
        elif expected_family == "ltx2-connectors":
            has_short_alias = any(s.startswith(_SHORT_ALIAS_CONNECTOR_PREFIXES) for s in stripped_keys)
            for cq_key in cq_payloads:
                _pfx, stripped_cq = _strip_outer_wrapper(cq_key)
                if stripped_cq.startswith(_NON_CPP_CONNECTOR_PREFIXES):
                    raise DataIntegrityError(
                        f"self-check failed: non-native connector slot quantized: {cq_key!r}"
                    )
            if has_short_alias:
                for k in tensors:
                    pfx, _s = _strip_outer_wrapper(k)
                    if pfx:
                        raise DataIntegrityError(
                            f"self-check failed: illegal outer wrapper {pfx!r} on short-alias connector key {k!r}"
                        )


def verify_converted_checkpoint(
    in_fh: Any,
    plan: ConversionPlan,
    out_path: str,
    *,
    device: Any,
    verify_samples: int,
    verify_seed: int,
    chunk_rows: int,
    scale_semantics: str,
) -> dict[str, Any]:
    """Deterministic dual-path (FP32-act & W8A8) numerical verification before atomic publish."""
    torch = _require_torch()
    n_slots = len(plan.slots)
    s_count = min(verify_samples, n_slots)
    if s_count == n_slots:
        sampled = list(plan.slots)
    elif s_count == 1:
        sampled = [plan.slots[0]]
    else:
        idxs = [round(i * (n_slots - 1) / (s_count - 1)) for i in range(s_count)]
        sampled = [plan.slots[i] for i in idxs]

    out_fh, out_st = open_regular_file_nonblock(out_path)
    min_cos_fp32 = 1.0
    max_rel_fp32 = 0.0
    min_cos_w8a8 = 1.0
    max_rel_w8a8 = 0.0
    max_abs_err = 0.0

    with out_fh:
        out_tensors, _out_meta, out_data_start = read_safetensors_header(
            out_fh, out_st.st_size, path=out_path
        )
        gen = torch.Generator(device="cpu").manual_seed(verify_seed)
        h256 = build_convrot_basis(CONVROT_GROUPSIZE, device=device)

        for sp in sampled:
            if not sp.convrot:
                orig_shape = sp.weight_info.shape
                n_out = orig_shape[0]
                k_flat = math.prod(orig_shape[1:])
                w_out_info = out_tensors[sp.out_slot + ".weight"]
                s_out_info = out_tensors[sp.out_slot + ".weight_scale"]
                s_out_cpu = _read_full_tensor(out_fh, out_data_start, s_out_info)
                if s_out_cpu.dtype != torch.float32 or s_out_cpu.shape != (n_out,):
                    raise DataIntegrityError(f"--verify failed: bad VAE weight_scale shape/dtype on {sp.out_slot!r}")
                if not (torch.isfinite(s_out_cpu).all() and (s_out_cpu > 0.0).all()):
                    raise DataIntegrityError(f"--verify failed: non-positive/non-finite scale on {sp.out_slot!r}")
                w_out_full = _read_full_tensor(out_fh, out_data_start, w_out_info)
                if int(w_out_full.min().item()) < -127 or int(w_out_full.max().item()) > 127:
                    raise DataIntegrityError(
                        f"--verify failed: quantized VAE weights out of [-127, 127] on {sp.out_slot!r}"
                    )
                w_src_full = _read_full_tensor(in_fh, plan.data_start, sp.weight_info).to(
                    device=device, dtype=torch.float32
                ).reshape(n_out, k_flat)
                w_deq = w_out_full.to(device=device, dtype=torch.float32).reshape(n_out, k_flat) * s_out_cpu.to(
                    device=device
                ).unsqueeze(1)
                x_f32 = torch.randn((VERIFY_BATCH_ROWS, k_flat), generator=gen, dtype=torch.float32).to(device)
                y_ref = torch.matmul(x_f32, w_src_full.T)
                y_fp32 = torch.matmul(x_f32, w_deq.T)
                ref_norm = float(torch.linalg.norm(y_ref).item())
                layer_max_abs = float((y_fp32 - y_ref).abs().max().item())
                max_abs_err = max(max_abs_err, layer_max_abs)
                if ref_norm > 0.0:
                    fp32_norm = float(torch.linalg.norm(y_fp32).item())
                    cos_fp32 = float(torch.sum(y_ref * y_fp32).item()) / (ref_norm * fp32_norm) if fp32_norm > 0.0 else 0.0
                    rel_fp32 = float(torch.linalg.norm(y_fp32 - y_ref).item()) / ref_norm
                    min_cos_fp32 = min(min_cos_fp32, cos_fp32)
                    max_rel_fp32 = max(max_rel_fp32, rel_fp32)
                    if cos_fp32 < 0.999 or rel_fp32 > 0.04:
                        raise DataIntegrityError(
                            f"--verify failed on VAE slot {sp.out_slot!r}: "
                            f"cos_fp32={cos_fp32:.6f} (rel={rel_fp32:.4f})"
                        )
                continue

            n_out, k_in = sp.weight_info.shape
            w_out_info = out_tensors[sp.out_slot + ".weight"]
            s_out_info = out_tensors[sp.out_slot + ".weight_scale"]

            s_out_cpu = _read_full_tensor(out_fh, out_data_start, s_out_info)
            if s_out_cpu.dtype != torch.float32 or s_out_cpu.shape != (n_out, 1):
                raise DataIntegrityError(f"--verify failed: bad weight_scale shape/dtype on {sp.out_slot!r}")
            if not (torch.isfinite(s_out_cpu).all() and (s_out_cpu > 0.0).all()):
                raise DataIntegrityError(f"--verify failed: non-positive/non-finite scale on {sp.out_slot!r}")

            x_f32 = torch.randn((VERIFY_BATCH_ROWS, k_in), generator=gen, dtype=torch.float32).to(device)
            x_rot = torch.matmul(
                x_f32.reshape(VERIFY_BATCH_ROWS, k_in // CONVROT_GROUPSIZE, CONVROT_GROUPSIZE),
                h256,
            ).reshape(VERIFY_BATCH_ROWS, k_in)
            sx = (x_rot.abs().max(dim=-1, keepdim=True).values / 127.0).clamp(min=MIN_SCALE_CLAMP)
            x_q = (x_rot / sx).round().clamp(-127.0, 127.0)

            # Prepare source scale if applicable
            eff_chunk_rows = chunk_rows
            fp8_layout = "scalar"
            fp8_block_hw: tuple[int, int] | None = None
            s_src_eff: Any | None = None
            if sp.action == "mode_a_fp8":
                fp8_layout, fp8_block_hw, s_src_eff, eff_chunk_rows = _setup_fp8_2d_dequant(
                    in_fh,
                    plan.data_start,
                    (n_out, k_in),
                    sp.scale_info,
                    scale_suffix=sp.scale_suffix,
                    explicit_block_size=sp.explicit_block_size,
                    layer_explicit=sp.layer_explicit_block_size,
                    layer_name=sp.weight_info.name,
                    chunk_rows=chunk_rows,
                    scale_semantics=scale_semantics,
                )
            elif sp.action in {"canonical_passthrough", "mode_b_lossless", "mode_b_unrotated", "mode_b_other_gs"}:
                assert sp.scale_info is not None
                s_src_raw = _read_full_tensor(in_fh, plan.data_start, sp.scale_info)
                s_src_eff = normalize_scale_tensor(
                    s_src_raw,
                    n_out,
                    scale_suffix=sp.scale_suffix,
                    scale_semantics=scale_semantics,
                    layer_name=sp.weight_info.name,
                    enforce_positive=False,
                )
                if sp.action in {"canonical_passthrough", "mode_b_lossless"}:
                    pos_mask = s_src_eff > 0.0
                    zero_mask = ~pos_mask
                    if pos_mask.any():
                        rel_s = float(
                            ((s_out_cpu[pos_mask] - s_src_eff[pos_mask]).abs() / s_src_eff[pos_mask])
                            .max()
                            .item()
                        )
                        if rel_s > 1e-5:
                            raise DataIntegrityError(
                                f"--verify failed: lossless scale drift {rel_s:.3e} > 1e-5 on {sp.out_slot!r}"
                            )
                    if zero_mask.any():
                        if not (s_out_cpu[zero_mask] == MIN_SCALE_CLAMP).all():
                            raise DataIntegrityError(
                                f"--verify failed: zero-row scale not clamped to {MIN_SCALE_CLAMP} on {sp.out_slot!r}"
                            )

            y_ref_parts: list[Any] = []
            y_fp32_parts: list[Any] = []
            y_w8a8_parts: list[Any] = []

            for r0 in range(0, n_out, eff_chunk_rows):
                r1 = min(n_out, r0 + eff_chunk_rows)
                w_out_chunk = _read_2d_row_chunk(out_fh, out_data_start, w_out_info, r0, r1)
                if int(w_out_chunk.min().item()) < -127 or int(w_out_chunk.max().item()) > 127:
                    raise DataIntegrityError(
                        f"--verify failed: quantized weights out of [-127, 127] on {sp.out_slot!r}"
                    )
                w_src_chunk = _read_2d_row_chunk(in_fh, plan.data_start, sp.weight_info, r0, r1)

                if sp.action == "mode_a_float":
                    w_ref = w_src_chunk.to(device=device, dtype=torch.float32)
                elif sp.action == "mode_a_fp8":
                    w_ref = dequantize_fp8_chunk(
                        w_src_chunk,
                        s_src_eff,
                        w_full_shape=(n_out, k_in),
                        r0=r0,
                        r1=r1,
                        layout=fp8_layout,
                        block_hw=fp8_block_hw,
                        device=device,
                        layer_name=sp.weight_info.name,
                    )
                elif sp.action in {"canonical_passthrough", "mode_b_lossless"}:
                    assert s_src_eff is not None
                    q_diff = int(
                        (w_out_chunk.to(torch.int32) - w_src_chunk.to(torch.int32)).abs().max().item()
                    )
                    if q_diff != 0:
                        raise DataIntegrityError(
                            f"--verify failed: lossless INT8 weight diff={q_diff} on {sp.out_slot!r}"
                        )
                    w_rot_src = w_src_chunk.to(device=device, dtype=torch.float32) * s_src_eff[r0:r1].to(
                        device=device
                    )
                    w_ref = unrotate_chunk(w_rot_src, CONVROT_GROUPSIZE, device=device)
                elif sp.action == "mode_b_unrotated":
                    assert s_src_eff is not None
                    w_ref = w_src_chunk.to(device=device, dtype=torch.float32) * s_src_eff[r0:r1].to(
                        device=device
                    )
                elif sp.action == "mode_b_other_gs":
                    assert s_src_eff is not None and sp.src_convrot_gs is not None
                    w_rot_src = w_src_chunk.to(device=device, dtype=torch.float32) * s_src_eff[r0:r1].to(
                        device=device
                    )
                    w_ref = unrotate_chunk(w_rot_src, sp.src_convrot_gs, device=device)
                else:
                    raise DataIntegrityError(f"unknown slot action {sp.action!r}")

                w_out_f32 = w_out_chunk.to(device=device, dtype=torch.float32)
                s_out_dev = s_out_cpu[r0:r1].to(device=device).T
                y_ref_parts.append(torch.matmul(x_f32, w_ref.T))
                y_fp32_parts.append(torch.matmul(x_rot, w_out_f32.T) * s_out_dev)
                y_w8a8_parts.append(torch.matmul(x_q, w_out_f32.T) * (sx * s_out_dev))

            y_ref = torch.cat(y_ref_parts, dim=1)
            y_fp32 = torch.cat(y_fp32_parts, dim=1)
            y_w8a8 = torch.cat(y_w8a8_parts, dim=1)
            if not (torch.isfinite(y_ref).all() and torch.isfinite(y_fp32).all() and torch.isfinite(y_w8a8).all()):
                raise DataIntegrityError(f"--verify failed: non-finite output on {sp.out_slot!r}")

            ref_norm = float(torch.linalg.norm(y_ref).item())
            layer_max_abs = float((y_fp32 - y_ref).abs().max().item())
            max_abs_err = max(max_abs_err, layer_max_abs)

            if ref_norm == 0.0:
                fp32_norm = float(torch.linalg.norm(y_fp32).item())
                w8a8_norm = float(torch.linalg.norm(y_w8a8).item())
                if fp32_norm > 1e-6 or w8a8_norm > 1e-6 or layer_max_abs > 1e-6:
                    raise DataIntegrityError(
                        f"--verify failed on zero-ref layer {sp.out_slot!r}: "
                        f"fp32_norm={fp32_norm:.3e}, w8a8_norm={w8a8_norm:.3e}, max_abs={layer_max_abs:.3e}"
                    )
                continue

            fp32_norm = float(torch.linalg.norm(y_fp32).item())
            w8a8_norm = float(torch.linalg.norm(y_w8a8).item())
            cos_fp32 = (
                float(torch.sum(y_ref * y_fp32).item()) / (ref_norm * fp32_norm)
                if fp32_norm > 0.0
                else 0.0
            )
            rel_fp32 = float(torch.linalg.norm(y_fp32 - y_ref).item()) / ref_norm
            cos_w8a8 = (
                float(torch.sum(y_ref * y_w8a8).item()) / (ref_norm * w8a8_norm)
                if w8a8_norm > 0.0
                else 0.0
            )
            rel_w8a8 = float(torch.linalg.norm(y_w8a8 - y_ref).item()) / ref_norm

            min_cos_fp32 = min(min_cos_fp32, cos_fp32)
            max_rel_fp32 = max(max_rel_fp32, rel_fp32)
            min_cos_w8a8 = min(min_cos_w8a8, cos_w8a8)
            max_rel_w8a8 = max(max_rel_w8a8, rel_w8a8)

            if sp.action in {"canonical_passthrough", "mode_b_lossless"}:
                if cos_fp32 < 0.99999 or rel_fp32 > 1e-4:
                    raise DataIntegrityError(
                        f"--verify failed on lossless slot {sp.out_slot!r}: "
                        f"cos_fp32={cos_fp32:.6f}, rel_fp32={rel_fp32:.3e}"
                    )
            else:
                if cos_fp32 < 0.999 or rel_fp32 > 0.04 or cos_w8a8 < 0.995 or rel_w8a8 > 0.08:
                    raise DataIntegrityError(
                        f"--verify failed on {sp.out_slot!r}: "
                        f"cos_fp32={cos_fp32:.6f} (rel={rel_fp32:.4f}), "
                        f"cos_w8a8={cos_w8a8:.6f} (rel={rel_w8a8:.4f})"
                    )

    return {
        "samples": s_count,
        "min_cos_sim_fp32_act": round(min_cos_fp32, 6),
        "max_rel_l2_fp32_act": round(max_rel_fp32, 6),
        "min_cos_sim_w8a8": round(min_cos_w8a8, 6),
        "max_rel_l2_w8a8": round(max_rel_w8a8, 6),
        "max_abs_err": round(max_abs_err, 6),
        "passed": True,
    }


def _read_process_umask() -> int:
    """Read current process umask without mutating global umask (Linux /proc/self/status)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Umask:"):
                    return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    return 0o022


def atomic_publish(tmp_path: str, out_path: str, *, overwrite: bool) -> None:
    """Publish tmp_path to out_path atomically without clobbering existing targets unless --overwrite."""
    abs_out = os.path.abspath(out_path)
    out_dir = os.path.dirname(abs_out) or "."

    # Normalize permissions from mkstemp's 0600 to standard umask-filtered 0666 without global os.umask mutation
    cur_umask = _read_process_umask()
    try:
        os.chmod(tmp_path, 0o666 & ~cur_umask)
    except OSError:
        pass

    if overwrite:
        try:
            st_out = os.lstat(abs_out)
        except FileNotFoundError:
            st_out = None
        if st_out is not None and not (stat.S_ISREG(st_out.st_mode) or stat.S_ISLNK(st_out.st_mode)):
            raise IoEnvError(
                f"refusing to overwrite non-regular output path: {out_path!r}"
            )
        try:
            os.replace(tmp_path, abs_out)
        except OSError as exc:
            raise IoEnvError(f"failed to publish output file {out_path!r}: {exc}") from exc
    else:
        hardlink_fallback_errnos = {
            errno.ENOTSUP,
            getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
            errno.EPERM,
            errno.EXDEV,
            errno.EMLINK,
        }
        try:
            os.link(tmp_path, abs_out)
        except FileExistsError as exc:
            raise IoEnvError(
                f"output file already exists: {out_path!r}; pass --overwrite to replace"
            ) from exc
        except OSError as exc:
            if exc.errno not in hardlink_fallback_errnos:
                raise IoEnvError(f"failed to link output file {out_path!r}: {exc}") from exc
            # Hardlink unsupported FS fallback: MUST use lexists (never exists!) to protect dangling symlinks
            if os.path.lexists(abs_out):
                raise IoEnvError(
                    f"output path already exists: {out_path!r}; pass --overwrite to replace"
                ) from exc
            try:
                os.replace(tmp_path, abs_out)
            except OSError as rep_exc:
                raise IoEnvError(f"failed to publish output file {out_path!r}: {rep_exc}") from rep_exc
        else:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # Best-effort directory fsync
    try:
        dir_fd = os.open(out_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


class _WinProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_peak_rss_mb() -> float:
    """Return peak RSS / working-set size in MiB across POSIX and Windows (0.0 fallback)."""
    if _resource is not None:
        ru_rss = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        return (ru_rss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru_rss / 1024.0)
    if sys.platform == "win32":
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return 0.0
            k32 = windll.kernel32
            psapi = getattr(windll, "psapi", None)
            get_mem = getattr(k32, "K32GetProcessMemoryInfo", None) or (
                getattr(psapi, "GetProcessMemoryInfo", None) if psapi is not None else None
            )
            if get_mem is None:
                return 0.0
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            get_mem.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_WinProcessMemoryCounters),
                ctypes.c_uint32,
            ]
            get_mem.restype = ctypes.c_int
            counters = _WinProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if get_mem(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def write_converted_checkpoint(
    in_fh: Any,
    in_stat: os.stat_result,
    plan: ConversionPlan,
    out_path: str,
    *,
    device_arg: str = "auto",
    chunk_rows: int = 4096,
    scale_semantics: str = "auto",
    overwrite: bool = False,
    verify: bool = False,
    verify_samples: int = 8,
    verify_seed: int = 0,
) -> dict[str, Any]:
    """Execute Phases 3-6: preflight guards, streaming write to mkstemp, self-check, --verify, atomic publish."""
    torch = _require_torch()
    device = resolve_device(device_arg)
    out_dir = validate_out_target(
        plan.path,
        in_stat,
        out_path,
        overwrite=overwrite,
        estimated_output_bytes=plan.estimated_output_bytes,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.monotonic()
    tmp_fd = -1
    tmp_path: str | None = None
    published = False
    out_fh: Any = None

    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    prev_sigterm = None

    def _handle_signal(signum: int, _frame: Any) -> None:
        raise InterruptedConvertError(f"interrupted by signal {signum}")

    if in_main_thread:
        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    try:
        tmp_fd, tmp_path = tempfile.mkstemp(prefix=".qf_convert_", suffix=".tmp", dir=out_dir)
        out_fh = os.fdopen(tmp_fd, "wb")
        tmp_fd = -1

        out_fh.write(struct.pack("<Q", len(plan.output_header_bytes)))
        out_fh.write(plan.output_header_bytes)
        out_data_start = 8 + len(plan.output_header_bytes)

        entry_idx = 0
        for sp in plan.slots:
            _write_slot(
                in_fh,
                out_fh,
                plan.data_start,
                sp,
                device=device,
                chunk_rows=chunk_rows,
                scale_semantics=scale_semantics,
                warnings_out=plan.warnings,
            )
            entry_idx += 3
            expected_pos = out_data_start + plan.output_entries[entry_idx - 1].end
            if out_fh.tell() != expected_pos:
                raise DataIntegrityError(
                    f"stream position mismatch after slot {sp.out_slot!r}: "
                    f"got {out_fh.tell()}, expected {expected_pos}"
                )

        for dp in plan.denses:
            _write_dense(
                in_fh,
                out_fh,
                plan.data_start,
                dp,
                device=device,
                chunk_rows=chunk_rows,
                scale_semantics=scale_semantics,
                warnings_out=plan.warnings,
            )
            entry_idx += 1
            expected_pos = out_data_start + plan.output_entries[entry_idx - 1].end
            if out_fh.tell() != expected_pos:
                raise DataIntegrityError(
                    f"stream position mismatch after dense tensor {dp.out_key!r}: "
                    f"got {out_fh.tell()}, expected {expected_pos}"
                )

        out_fh.flush()
        os.fsync(out_fh.fileno())
        out_fh.close()
        out_fh = None

        # Phase 5.1: Built-in output header & strict-positive weight_scale self-check
        self_check_output_header(tmp_path, plan.family)

        # Phase 5.2: Optional --verify dual-path numerical check
        verify_report: dict[str, Any] | None = None
        if verify:
            verify_report = verify_converted_checkpoint(
                in_fh,
                plan,
                tmp_path,
                device=device,
                verify_samples=verify_samples,
                verify_seed=verify_seed,
                chunk_rows=chunk_rows,
                scale_semantics=scale_semantics,
            )

        # Phase 6: Atomic publish
        atomic_publish(tmp_path, out_path, overwrite=overwrite)
        published = True

        elapsed = time.monotonic() - t0
        peak_rss_mb = _get_peak_rss_mb()
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )

        report = plan_to_report_dict(plan, command="convert")
        report.update({
            "output_path": os.path.abspath(out_path),
            "elapsed_seconds": round(elapsed, 4),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "re_quantized_layers": {
                "count": len(plan.re_quantized_layers),
                "sample": plan.re_quantized_layers[:20],
            },
            "header_self_check": "pass",
            "verify": verify_report,
        })
        return report
    except KeyboardInterrupt as exc:
        raise InterruptedConvertError("interrupted by user") from exc
    except OSError as exc:
        raise IoEnvError(f"I/O error while writing {out_path!r}: {exc}") from exc
    finally:
        if in_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if out_fh is not None:
            try:
                out_fh.close()
            except OSError:
                pass
        elif tmp_fd >= 0:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if not published and tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Reporting & CLI Entrypoint
# ---------------------------------------------------------------------------

def plan_to_report_dict(plan: ConversionPlan, *, command: str = "inspect") -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "command": command,
        "path": plan.path,
        "file_size_bytes": plan.file_size_bytes,
        "status": plan.status,
        "convertible": True,
        "mode": plan.mode,
        "family": plan.family,
        "key_style": plan.key_style,
        "input_wrappers": plan.input_wrappers,
        "output_wrapper": plan.output_wrapper,
        "detected_input_formats": plan.detected_input_formats,
        "counts": dict(plan.counts),
        "estimated_output_bytes": plan.estimated_output_bytes,
        "warnings": list(plan.warnings),
        "block_reasons": [],
    }


def blocked_report_dict(path: str, file_size: int, reason: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "inspect",
        "path": os.path.abspath(path),
        "file_size_bytes": file_size,
        "status": "blocked",
        "convertible": False,
        "mode": "unsupported",
        "family": None,
        "key_style": None,
        "input_wrappers": [],
        "output_wrapper": None,
        "detected_input_formats": [],
        "counts": _empty_counts(0),
        "estimated_output_bytes": 0,
        "warnings": [],
        "block_reasons": [reason],
    }


def format_human_report(report: dict[str, Any]) -> str:
    lines = [
        f"Command:      {report['command']}",
        f"Input:        {report['path']} ({report['file_size_bytes']} bytes)",
        f"Status:       {report['status']} (convertible={report['convertible']})",
        f"Mode:         {report['mode']}",
        f"Family:       {report['family']} (key_style={report['key_style']})",
        f"Wrappers:     in={report['input_wrappers']} -> out={report['output_wrapper']!r}",
        f"InputFormats: {report['detected_input_formats']}",
    ]
    c = report["counts"]
    lines.append(
        "Counts:       "
        f"in={c['total_input_tensors']} out={c['total_output_tensors']} "
        f"quantize={c['slots_quantize_from_float_or_fp8']} "
        f"lossless_int8={c['slots_normalize_lossless_int8']} "
        f"requant_unrot={c['slots_requantize_unrotated_int8']} "
        f"requant_gs={c['slots_requantize_other_gs_int8']} "
        f"canonical={c['slots_already_canonical_passthrough']} "
        f"dense_deq={c['dense_dequantize_from_fp8_or_int8']} "
        f"dense_pass={c['dense_passthrough']} "
        f"dropped_aux={c['dropped_auxiliary_tensors']} "
        f"skipped_k={c['skipped_unaligned_k_slots']} "
        f"skipped_gamma={c.get('skipped_outlier_gamma_slots', 0)}"
    )
    if report.get("estimated_output_bytes"):
        lines.append(f"EstOutBytes:  {report['estimated_output_bytes']}")
    if "output_path" in report:
        lines.append(f"Output:       {report['output_path']}")
        lines.append(
            f"Timing/Mem:   elapsed={report['elapsed_seconds']}s "
            f"peak_rss={report['peak_rss_mb']}MB peak_vram={report['peak_vram_mb']}MB"
        )
        lines.append(f"SelfCheck:    {report['header_self_check']}")
        if report.get("verify"):
            v = report["verify"]
            lines.append(
                f"Verify:       passed={v['passed']} samples={v['samples']} "
                f"min_cos_fp32={v['min_cos_sim_fp32_act']} max_rel_fp32={v['max_rel_l2_fp32_act']} "
                f"min_cos_w8a8={v['min_cos_sim_w8a8']} max_rel_w8a8={v['max_rel_l2_w8a8']}"
            )
    for w in report.get("warnings", []):
        lines.append(f"Warning:      {w}")
    for b in report.get("block_reasons", []):
        lines.append(f"Blocked:      {b}")
    return "\n".join(lines)


class _StrictArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise UsageError(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _StrictArgumentParser(
        prog="qf_checkpoint_convert.py",
        description="Standalone QuantFunc INT8 ConvRot checkpoint inspector & streaming converter.",
    )
    parser.add_argument("--in", dest="in_path", required=True, help="Input .safetensors checkpoint path")
    parser.add_argument("--out", dest="out_path", default=None, help="Output .safetensors checkpoint path")
    parser.add_argument("--inspect", action="store_true", help="Inspect header only without torch/writing")
    parser.add_argument("--family", choices=("auto",) + ALL_FAMILIES, default="auto")
    parser.add_argument(
        "--wrapper",
        choices=("auto", "strip", "keep", "model.diffusion_model.", "transformer."),
        default="auto",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dense-dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--scale-semantics", choices=("auto", "mul", "inv"), default="auto")
    parser.add_argument("--assume-unrotated", action="store_true")
    parser.add_argument("--assume-rotated-gs256", action="store_true")
    parser.add_argument("--quantize-refiner", action="store_true")
    parser.add_argument("--strict-slots", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-samples", type=int, default=8)
    parser.add_argument("--verify-seed", type=int, default=0)
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--json", dest="as_json", action="store_true")

    args = parser.parse_args(argv)
    if not args.inspect and not args.out_path:
        raise UsageError("--out is required unless --inspect is specified")
    if args.assume_unrotated and args.assume_rotated_gs256:
        raise UsageError("--assume-unrotated and --assume-rotated-gs256 are mutually exclusive")
    if args.verify_samples <= 0:
        raise UsageError("--verify-samples must be >= 1")
    if args.chunk_rows <= 0:
        raise UsageError("--chunk-rows must be >= 1")
    return args


def _emit_report(report: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        print(format_human_report(report))


def main(argv: list[str] | None = None) -> int:
    # Ensure non-UTF-8 Windows console code pages never raise UnicodeEncodeError (#738).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except Exception:
                pass

    try:
        args = parse_args(argv)
    except UsageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0

    file_size = 0
    try:
        in_fh, in_stat = open_regular_file_nonblock(args.in_path)
        file_size = in_stat.st_size
        with in_fh:
            tensors, metadata, data_start = read_safetensors_header(
                in_fh, file_size, path=args.in_path
            )
            cq_payloads = read_comfy_quant_payloads(in_fh, tensors, data_start)
            plan = build_conversion_plan(
                args.in_path,
                file_size,
                data_start,
                tensors,
                metadata,
                cq_payloads,
                family_arg=args.family,
                wrapper_arg=args.wrapper,
                dense_dtype_arg=args.dense_dtype,
                scale_semantics=args.scale_semantics,
                assume_unrotated=args.assume_unrotated,
                assume_rotated_gs256=args.assume_rotated_gs256,
                quantize_refiner=args.quantize_refiner,
                strict_slots=args.strict_slots,
                in_fh=in_fh,
            )

            if args.inspect:
                report = plan_to_report_dict(plan, command="inspect")
                _emit_report(report, as_json=args.as_json)
                return 0

            report = write_converted_checkpoint(
                in_fh,
                in_stat,
                plan,
                args.out_path,
                device_arg=args.device,
                chunk_rows=args.chunk_rows,
                scale_semantics=args.scale_semantics,
                overwrite=args.overwrite,
                verify=args.verify,
                verify_samples=args.verify_samples,
                verify_seed=args.verify_seed,
            )
            _emit_report(report, as_json=args.as_json)
            return 0
    except UnsupportedFormatError as exc:
        if args.inspect:
            _emit_report(
                blocked_report_dict(args.in_path, file_size, str(exc)),
                as_json=args.as_json,
            )
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except ConvertError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
