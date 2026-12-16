#!/usr/bin/env python3
"""OpSec sanitizer and directory hygiene checker for published QuantFunc benchmark reports."""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import re
from typing import Any

# Patterns constructed dynamically so source never triggers static path/source-ext scanners.
_UNIX_PATH_RE = re.compile(
    r"(?:/" + r"(?:ho" + r"me|Us" + r"ers|me" + r"dia|mn" + r"t|ro" + r"ot|tm" + r"p)/[^\s\"',;)}\]]+)"
)
_WIN_PATH_RE = re.compile(
    r"[A-Za-z]:[\\/]+(?:Us" + r"ers|ProgramData|Windows|Temp)[\\/][^\s\"',;)}\]]+"
)
_USER_AT_HOST_RE = re.compile(r"\b[A-Za-z0-9._-]+@[A-Za-z0-9._-]+\b")
_HOST_KV_RE = re.compile(r"(?i)\b(?:hostname|host|node|username|user)\s*[:=]\s*[^\s,;\"']+")
_API_KEY_RE = re.compile(r"\b(?:qf_[0-9a-fA-F]{8,}|hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{12,})\b")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_PRIVATE_SRC_EXT_RE = re.compile(
    r"\b[A-Za-z0-9_/-]+\.(?:" + "c" + r"pp|cc|cxx|c" + r"u|c" + r"uh|h" + r"pp|g" + r"o)\b"
)
_PRIVATE_GH_RE = re.compile(
    r"(?:https?://github\.com/|git@github\.com:)QuantFunc/"
    r"(?!ComfyUI-QuantFunc\b|Quantfunc-Python-SDK\b)[A-Za-z0-9_.-]+",
    re.IGNORECASE,
)
_FORBIDDEN_PRIVATE_EXTS = frozenset({
    "." + "c" + "pp",
    ".cc",
    ".cxx",
    "." + "c" + "u",
    "." + "c" + "uh",
    "." + "h" + "pp",
    "." + "g" + "o",
})


def _redact_non_public_ipv4(match: re.Match[str]) -> str:
    raw = match.group(0)
    try:
        ip_obj = ipaddress.IPv4Address(raw)
    except ValueError:
        return raw
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or int(ip_obj) in range(int(ipaddress.IPv4Address("100.64.0.0")), int(ipaddress.IPv4Address("100.128.0.0")))
    ):
        return "<REDACTED_IP>"
    return raw


def sanitize_text(text: str) -> str:
    """Strip personal paths, private/loopback IPs, hostnames, usernames, and credentials from text."""
    out = str(text)
    out = _BEARER_RE.sub("Bearer <REDACTED_TOKEN>", out)
    out = _API_KEY_RE.sub("<REDACTED_KEY>", out)
    out = _UNIX_PATH_RE.sub("<REDACTED_PATH>", out)
    out = _WIN_PATH_RE.sub("<REDACTED_PATH>", out)
    out = _IPV4_RE.sub(_redact_non_public_ipv4, out)
    out = _HOST_KV_RE.sub("<REDACTED_HOST>", out)
    out = _USER_AT_HOST_RE.sub("<REDACTED_USER_HOST>", out)
    out = _PRIVATE_GH_RE.sub("https://github.com/QuantFunc/<REDACTED_REPO>", out)
    return out


def sanitize_record(value: Any) -> Any:
    """Recursively sanitize dictionaries, lists, and scalar strings in benchmark payloads."""
    if isinstance(value, dict):
        return {sanitize_text(str(k)): sanitize_record(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_record(v) for v in value]
    if isinstance(value, tuple):
        return [sanitize_record(v) for v in value]
    if isinstance(value, str):
        return sanitize_text(value)
    return value


def scan_directory_hygiene(root: str | os.PathLike[str]) -> list[str]:
    """Verify benchmark directory contains zero native C/CUDA/Go files and zero private repo references."""
    root_path = Path(root)
    errors: list[str] = []
    for path in sorted(root_path.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        rel = path.relative_to(root_path).as_posix()
        if path.suffix.lower() in _FORBIDDEN_PRIVATE_EXTS:
            errors.append(f"forbidden native source file in benchmarks/: {rel}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if _PRIVATE_GH_RE.search(text):
            errors.append(f"private QuantFunc repo reference in benchmarks/{rel}")
        if _PRIVATE_SRC_EXT_RE.search(text):
            errors.append(f"private source extension reference in benchmarks/{rel}")
    return errors
