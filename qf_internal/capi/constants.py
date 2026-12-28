"""Additive v0.0.30 C-API status codes, bitflags, and optional introspection signatures.

Frozen v0.0.24 25-symbol `_CAPI_SIGNATURES` and 35-symbol `__all__` stay untouched in
root `qf_capi.py`. Additive v0.0.30 constants live here (L0) and are exposed via
`qf_engine` so older host libraries remain 100% ABI-compatible.
"""
from __future__ import annotations

import ctypes

QF_ERR_CANCELLED = 9
QF_ERR_BUFFER_TOO_SMALL = 10

QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK = 1 << 3
QF_VSR_STEP_FLAGS_KNOWN_MASK = 0x0F

_OPTIONAL_INTROSPECTION_CAPI_SIGNATURES = (
    (
        "qf_probe_checkpoint_capabilities_json",
        ctypes.c_int,
        [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
    ),
    (
        "qf_query_model_runtime_policy_json",
        ctypes.c_int,
        [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
    ),
)

_INTROSPECTION_INIT_CAP = 16384
_INTROSPECTION_MAX_CAP = 1 << 20
_INTROSPECTION_CACHE_TTL_SEC = 30.0
_INTROSPECTION_CACHE_MAX_ENTRIES = 128

# Independent v0.0.31 #97 telemetry binding group (kept separate from #95/#96 so
# 96-symbol v0.0.30 engines preserve #95/#96 introspection intact).
_OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES = (
    (
        "qf_get_vram_telemetry_json",
        ctypes.c_int,
        [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ],
    ),
)

_VRAM_TELEMETRY_INIT_CAP = 32768
_VRAM_TELEMETRY_RETRY_HEADROOM = 4096
_VRAM_TELEMETRY_MAX_CAP = _INTROSPECTION_MAX_CAP
_VRAM_TELEMETRY_MAX_RETRIES = 4
_VRAM_TELEMETRY_MAX_COMPONENTS = 256
_VRAM_TELEMETRY_VALID_FORMATS = ("json", "summary")
_VRAM_TELEMETRY_INT32_MAX = 0x7FFFFFFF
