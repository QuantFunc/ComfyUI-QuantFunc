"""L0 process-global runtime state and pure secret redaction primitives.

Lives in L0 `qf_internal/capi` so `L0 installer` has zero upward dependency on L1 `auth_ui`.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Callable

_API_KEY_RE = re.compile(r"(?i)\b(?:qf_[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{16,}|Bearer\s+[A-Za-z0-9._-]{16,})")
_API_KEY_ASSIGN_RE = re.compile(
    r"(?i)(api[_-]?key|authorization|token|secret)\s*([:=])\s*(['\"]?)([A-Za-z0-9._+/=-]{8,})\3"
)


def redact_secret_text(text: Any) -> str:
    """Redact API keys, bearer tokens, and secret assignments from diagnostic strings."""
    raw = "" if text is None else str(text)
    if not raw:
        return ""
    masked = _API_KEY_RE.sub("<redacted>", raw)
    masked = _API_KEY_ASSIGN_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}<redacted>{m.group(3)}", masked)
    return masked


class EngineRuntimeState:
    """Shared process-level handle container for loaded native library and Windows DLL directories."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.dll_dir_handles: list[Any] = []
        self.dll_dir_paths: set[str] = set()


STATE = EngineRuntimeState()

# Live process-global native library state (single owner in L0; proxied by root `qf_engine` facade).
_LIB: Any = None
_LIB_PATH: str | None = None
_LIB_LOCK = threading.Lock()
_ENGINE_DEVICE: int = 0
_LOG_LEVEL: int | None = None
_FINGERPRINT_PENDING: Any = None

# Dependency-inversion lifecycle hooks registered by L1 modules (`handle`, `auth_ui`) at import time.
POST_BIND_HOOKS: list[Callable[[Any], None]] = []
POST_LOAD_HOOKS: list[Callable[[Any, int | None], None]] = []
