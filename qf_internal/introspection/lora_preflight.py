"""L1 LoRA safetensors header preflight constants and bounded header validator."""
from __future__ import annotations

import json
import os
import struct
from typing import Any

from . import safetensors_header as _qfh

_MAX_LORA_HEADER_BYTES = 128 * 1024 * 1024


def read_lora_header_bounded(
    path: str,
    *,
    max_bytes: int = _MAX_LORA_HEADER_BYTES,
    strict: bool = True,
) -> dict[str, Any]:
    """Read and validate a LoRA safetensors JSON header within `max_bytes` and fstat bounds."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"LoRA file not found: {path!r}")
    with open(path, "rb") as fh:
        st = os.fstat(fh.fileno())
        if st.st_size < 8:
            raise ValueError(f"file too small for safetensors header ({st.st_size} bytes)")
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            raise ValueError("truncated safetensors header length prefix")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > max_bytes:
            raise ValueError(f"implausible safetensors header size ({hdr_len} bytes)")
        if hdr_len > st.st_size - 8:
            raise ValueError(f"safetensors header length ({hdr_len}) exceeds file size ({st.st_size})")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) < hdr_len:
            raise ValueError(f"truncated safetensors header (read {len(raw_hdr)} of {hdr_len} bytes)")
    raw_txt = raw_hdr.decode("utf-8")
    hdr = _qfh.strict_json_loads(raw_txt) if strict else json.loads(raw_txt)
    if not isinstance(hdr, dict):
        raise ValueError(f"safetensors header must be a JSON object, got {type(hdr).__name__}")
    return hdr
