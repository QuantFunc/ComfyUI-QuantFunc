#!/usr/bin/env python3
"""Cross-platform manual updater for ComfyUI-QuantFunc (Linux & Windows).

Two-phase architecture (pure stdlib in Phase 1; zero heavy imports before Phase 2):
  Phase 1: Validate all CLI/env arguments strictly before any Git or filesystem
           side effects, verify standalone plugin Git repository containment,
           fast-forward pull via ``git pull --ff-only`` (``shell=False``), and
           re-exec Phase 2 in a fresh subprocess so newly pulled ``update.py``,
           ``qf_engine.py``, and ``bin/<os>/version.json`` take effect.
  Phase 2: (``--engine-only`` / ``--skip-git`` / ``_QF_UPDATE_PHASE=engine``)
           Import the latest on-disk ``qf_engine.py`` and run check / dry-run /
           engine installation with strict single-JSON stdout isolation.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import inspect
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import urllib.parse

# Pure string/regex module-level constants only (no named numeric constants).
_PHASE_ENV_VAR = "_QF_UPDATE_PHASE"
_PHASE_ENGINE = "engine"
_ENV_ENGINE_BASE_URL = "QF_ENGINE_BASE_URL"
_ENV_ALLOW_PRIVATE_MIRROR = "QF_ALLOW_PRIVATE_MIRROR"
_ENV_SO_OVERRIDE = "QF_NATIVE_SO_PATH"
_ENGINE_LOCAL_BUILD_LOCK = ".dev_lib_lock"
_ENGINE_PLUGIN_VERSION_FILE = "version.json"

_VALID_SOURCES = ("auto", "modelscope", "github")
_ENGINE_SOURCES = {
    "modelscope": "https://www.modelscope.cn/models/QuantFunc/Plugin/resolve/master",
    "github": "https://github.com/QuantFunc/ComfyUI-QuantFunc/releases/download/engine-artifacts",
}
_ENGINE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$", re.ASCII)
_CUDA_ARG_RE = re.compile(r"^(?:cu(12|13)\d{0,2}|(12|13)(?:\.\d+){0,2})$", re.ASCII)
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.ASCII)

_CLOUD_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_TRUTHY_ENV = frozenset({"1", "true", "yes"})

_PLATFORM_ARCHES = {
    "linux": ("x86_64",),
    "windows": ("AMD64",),
}


def _git_timeout_s(is_network: bool = False) -> int:
    return 300 if is_network else 60


def _bin_subdir() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "windows"
    if sys_name == "Darwin":
        return "darwin"
    return "linux"


def _console_safe(text: str) -> str:
    """Escape characters that the active console code page cannot encode."""
    out = str(text)
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        if enc:
            try:
                out = out.encode(enc, "backslashreplace").decode(enc)
            except LookupError:
                out = out.encode("ascii", "backslashreplace").decode("ascii")
    return out


def _write_line(text: str, *, stream=None, flush: bool = True) -> None:
    """Write a console-safe line without raw print() (safe under GBK/C/CP932 code pages)."""
    target = sys.stdout if stream is None else stream
    target.write(_console_safe(text) + "\n")
    if flush:
        target.flush()


def _normalize_cuda_major(raw: object) -> int:
    """Normalize supported CUDA major strings (12/13, cu12*, cu13*, 12.*, 13.*) to 12 or 13."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported CUDA version: {raw!r}; expected 12 or 13")
    text = str(raw).strip().lower()
    m = _CUDA_ARG_RE.fullmatch(text)
    if m is None:
        raise ValueError(
            f"Unsupported CUDA version {raw!r}; supported CUDA major versions: 12, 13"
        )
    return int(m.group(1) or m.group(2))


def _normalize_sm(raw: object) -> int:
    """Normalize consumer GPU SM targets (75, 86, 89, 120) and reject all other values."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported GPU SM: {raw!r}")
    text = str(raw).strip().lower()
    dotted = {"7.5": 75, "8.6": 86, "8.9": 89, "12.0": 120}
    if text in dotted:
        return dotted[text]
    if text.startswith("sm_"):
        text = text[3:]
    elif text.startswith("sm"):
        text = text[2:]
    digits = {"75": 75, "86": 86, "89": 89, "120": 120, "120a": 120}
    if text in digits:
        return digits[text]
    raise ValueError(
        f"Unsupported GPU architecture {raw!r}; supported consumer SM targets: 75, 86, 89, 120"
    )


def _assert_allowed_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_private_mirror: bool = False,
) -> None:
    """Enforce IP-level Anti-SSRF with mapped/tunnelled IPv4 unpacking and unconditional IMDS block."""
    alibaba_imds = ipaddress.ip_address("100.100.100.200")
    aws_v6_imds = ipaddress.ip_address("fd00:ec2::254")
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)

    for eff in candidates:
        if (
            eff.is_link_local
            or eff == alibaba_imds
            or eff == aws_v6_imds
            or eff.is_multicast
            or eff.is_unspecified
        ):
            raise ValueError(f"Refusing blocked metadata/link-local/unspecified IP address: {ip}")
        if not allow_private_mirror:
            if (
                not eff.is_global
                or eff.is_private
                or eff.is_loopback
                or eff.is_reserved
            ):
                raise ValueError(
                    f"Refusing non-global IP address {ip}; pass --allow-private-mirror with "
                    f"--base-url for an enterprise HTTPS mirror"
                )
        else:
            if not (eff.is_global or eff.is_private or eff.is_loopback):
                raise ValueError(f"Refusing non-routable IP address for private mirror: {ip}")


def _validate_https_url(url: str, *, allow_private_mirror: bool = False) -> str:
    """Validate an HTTPS base URL with Anti-SSRF host/IP rules (pure stdlib)."""
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(f"Invalid HTTPS URL: {url!r}")
    if "?" in url or "#" in url:
        raise ValueError(f"Refusing HTTPS URL with query or fragment: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS URL: {url!r}")
    if not parts.hostname:
        raise ValueError(f"HTTPS URL missing hostname: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"Refusing HTTPS URL containing userinfo: {url!r}")
    if parts.query or parts.fragment:
        raise ValueError(f"Refusing HTTPS URL with query or fragment: {url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in HTTPS URL: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Invalid port in HTTPS URL: {url!r}")

    raw_host = parts.hostname.lower()
    if "%" in raw_host:
        raise ValueError(f"Refusing IPv6 zone identifier in URL host: {url!r}")
    host = raw_host.rstrip(".")
    if not host:
        raise ValueError(f"HTTPS URL missing hostname: {url!r}")
    if host in _CLOUD_METADATA_HOSTS:
        raise ValueError(f"Refusing cloud metadata hostname: {host!r}")

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        _assert_allowed_ip(ip_obj, allow_private_mirror=allow_private_mirror)
    else:
        labels = host.split(".")
        if labels and all(_NUMERIC_LABEL_RE.fullmatch(lbl) for lbl in labels):
            raise ValueError(f"Refusing non-canonical numeric IP hostname: {host!r}")
        if not allow_private_mirror:
            if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
                raise ValueError(
                    f"Refusing local/private hostname {host!r}; pass --allow-private-mirror with "
                    f"--base-url for an enterprise HTTPS mirror"
                )
    return url.rstrip("/")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ComfyUI-QuantFunc manual updates."""
    parser = argparse.ArgumentParser(
        prog="update.py",
        description="Manually update the ComfyUI-QuantFunc plugin and/or QuantFunc PC Engine.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Read-only check for plugin and native engine updates without modifying disk.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Show the planned Git and engine update actions without writing to disk.",
    )
    phase_group = parser.add_mutually_exclusive_group()
    phase_group.add_argument(
        "--engine-only",
        "--skip-git",
        dest="engine_only",
        action="store_true",
        default=False,
        help="Skip Git plugin update and only update/check the native engine binaries.",
    )
    phase_group.add_argument(
        "--git-only",
        action="store_true",
        default=False,
        help="Only check/pull the plugin Git repository and skip native engine updates.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Target engine version (X.Y.Z); default selects the latest compatible release.",
    )
    parser.add_argument(
        "--source",
        choices=_VALID_SOURCES,
        default="auto",
        help="Official release source: auto (ModelScope with GitHub fallback), modelscope, or github.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Explicit HTTPS mirror root URL (overrides --source).",
    )
    parser.add_argument(
        "--allow-private-mirror",
        action="store_true",
        default=False,
        help="Allow --base-url / QF_ENGINE_BASE_URL to target an enterprise private/loopback HTTPS mirror.",
    )
    parser.add_argument(
        "--cuda",
        default=None,
        help="Override target CUDA major version (12 or 13; e.g. 12, 13, cu128, cu130).",
    )
    parser.add_argument(
        "--sm",
        default=None,
        help="Override target consumer GPU SM architecture (75, 86, 89, 120).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index used to probe GPU architecture (default: 0, must be >= 0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force re-download and atomic replacement even if the same engine version is installed.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Non-interactive confirmation compatibility flag.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit a single structured JSON object to stdout (diagnostics go to stderr).",
    )
    return parser


def _preflight_validate_args(
    args: argparse.Namespace,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    """Validate all CLI/env arguments strictly before any Git, filesystem, or network call."""
    env_map = os.environ if env is None else env

    if isinstance(args.device, bool) or not isinstance(args.device, int) or args.device < 0:
        raise ValueError(f"--device must be a non-negative integer, got {args.device!r}")

    if args.source not in _VALID_SOURCES:
        raise ValueError(f"Unsupported --source {args.source!r}; expected one of {_VALID_SOURCES}")

    cuda_major = _normalize_cuda_major(args.cuda) if args.cuda is not None else None
    sm = _normalize_sm(args.sm) if args.sm is not None else None

    version: str | None = None
    if args.version is not None:
        if not isinstance(args.version, str) or args.version != args.version.strip():
            raise ValueError(f"Invalid --version {args.version!r}; expected X.Y.Z")
        if _ENGINE_VERSION_RE.fullmatch(args.version) is None:
            raise ValueError(f"Invalid --version {args.version!r}; expected X.Y.Z")
        version = args.version

    env_private = env_map.get(_ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    requested_private = bool(args.allow_private_mirror or env_private)

    raw_base: str | None
    if args.base_url is not None:
        raw_base = args.base_url
    else:
        env_base = env_map.get(_ENV_ENGINE_BASE_URL, "")
        raw_base = env_base if env_base.strip() else None

    base_url: str | None = None
    allow_private_mirror = False
    if raw_base is not None:
        allow_private_mirror = requested_private
        base_url = _validate_https_url(raw_base, allow_private_mirror=allow_private_mirror)

    return {
        "device": args.device,
        "cuda_major": cuda_major,
        "sm": sm,
        "version": version,
        "source": args.source,
        "base_url": base_url,
        "allow_private_mirror": allow_private_mirror,
    }


def _run_git(
    repo_root: Path,
    git_args: list[str],
    *,
    is_network: bool = False,
    no_optional_locks: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute git with shell=False, GIT_TERMINAL_PROMPT=0, and captured UTF-8 output."""
    cmd = ["git"]
    if no_optional_locks:
        cmd.append("--no-optional-locks")
    cmd.extend(["-C", str(repo_root), *git_args])
    git_env = dict(os.environ)
    git_env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        return subprocess.run(
            cmd,
            env=git_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_git_timeout_s(is_network=is_network),
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"git {' '.join(git_args)} timed out after {_git_timeout_s(is_network=is_network)}s; "
            f"re-run with --engine-only to update only the native engine"
        ) from exc


def _verify_git_toplevel(repo_root: Path, reported_toplevel: str) -> None:
    """Refuse operating on a parent Git repository when this plugin dir is not the repo root."""
    expected = os.path.realpath(str(repo_root))
    actual = os.path.realpath(reported_toplevel)
    if actual != expected:
        raise RuntimeError(
            f"This plugin directory ({expected}) is inside a parent Git repository ({actual}), "
            f"not a standalone plugin checkout; refusing to modify the parent repository. "
            f"Re-run with: python update.py --engine-only"
        )
    if not (Path(expected) / ".git").exists():
        raise RuntimeError(
            f"Standalone plugin .git metadata not found at {expected}; refusing Git update. "
            f"Re-run with: python update.py --engine-only"
        )


def _check_git_repo(repo_root: Path) -> dict[str, object]:
    """Verify git binary availability and standalone plugin Git checkout containment."""
    if shutil.which("git") is None:
        raise RuntimeError(
            "git executable not found in PATH; install Git or re-run with: "
            "python update.py --engine-only"
        )
    top = _run_git(repo_root, ["rev-parse", "--show-toplevel"], no_optional_locks=True)
    if top.returncode != 0 or not top.stdout.strip():
        raise RuntimeError(
            "This plugin directory is not a Git repository (e.g. ZIP install). "
            "Re-run with: python update.py --engine-only"
        )
    _verify_git_toplevel(repo_root, top.stdout.strip())

    head = _run_git(repo_root, ["rev-parse", "HEAD"], no_optional_locks=True)
    if head.returncode != 0 or not head.stdout.strip():
        raise RuntimeError(
            "Unable to determine current Git HEAD commit. "
            "Re-run with: python update.py --engine-only"
        )

    branch_proc = _run_git(
        repo_root,
        ["symbolic-ref", "--quiet", "--short", "HEAD"],
        no_optional_locks=True,
    )
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None

    upstream_proc = _run_git(
        repo_root,
        ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        no_optional_locks=True,
    )
    upstream = upstream_proc.stdout.strip() if upstream_proc.returncode == 0 else None

    dirty_proc = _run_git(
        repo_root,
        ["status", "--porcelain", "--untracked-files=no"],
        no_optional_locks=True,
    )
    if dirty_proc.returncode != 0:
        raise RuntimeError(
            f"Failed to inspect Git working tree status: {(dirty_proc.stderr or dirty_proc.stdout).strip()}"
        )
    dirty_lines = [ln for ln in dirty_proc.stdout.splitlines() if ln.strip()]

    return {
        "head": head.stdout.strip(),
        "branch": branch,
        "upstream": upstream,
        "dirty": bool(dirty_lines),
        "dirty_files": dirty_lines,
    }


def _require_tracking_branch(repo_root: Path, info: dict[str, object]) -> tuple[str, str, str]:
    """Ensure checkout is on a named branch with an upstream tracking branch configured."""
    branch = info.get("branch")
    if not isinstance(branch, str) or not branch:
        raise RuntimeError(
            "Repository is in detached HEAD state; checkout a branch before updating or "
            "re-run with: python update.py --engine-only"
        )
    upstream = info.get("upstream")
    if not isinstance(upstream, str) or not upstream:
        raise RuntimeError(
            f"Branch {branch!r} has no upstream tracking branch configured; set an upstream or "
            f"re-run with: python update.py --engine-only"
        )
    remote_proc = _run_git(
        repo_root,
        ["config", "--get", f"branch.{branch}.remote"],
        no_optional_locks=True,
    )
    merge_proc = _run_git(
        repo_root,
        ["config", "--get", f"branch.{branch}.merge"],
        no_optional_locks=True,
    )
    remote = remote_proc.stdout.strip() if remote_proc.returncode == 0 else ""
    merge_ref = merge_proc.stdout.strip() if merge_proc.returncode == 0 else ""
    if not remote or not merge_ref:
        raise RuntimeError(
            f"Upstream tracking configuration for branch {branch!r} is incomplete; "
            f"re-run with: python update.py --engine-only"
        )
    return branch, remote, merge_ref


def _git_check_remote(repo_root: Path) -> dict[str, object]:
    """Read-only remote check via ``git ls-remote`` (zero writes to .git)."""
    info = _check_git_repo(repo_root)
    branch, remote, merge_ref = _require_tracking_branch(repo_root, info)
    ls_proc = _run_git(
        repo_root,
        ["ls-remote", "--exit-code", remote, merge_ref],
        is_network=True,
        no_optional_locks=True,
    )
    if ls_proc.returncode != 0 or not ls_proc.stdout.strip():
        detail = (ls_proc.stderr or ls_proc.stdout).strip() or "remote ref unavailable"
        raise RuntimeError(
            f"Unable to query remote Git ref {remote}/{merge_ref}: {detail}. "
            f"Re-run with: python update.py --engine-only"
        )
    remote_head = ls_proc.stdout.splitlines()[0].split()[0]
    local_head = str(info["head"])
    update_available = local_head != remote_head
    return {
        "status": "update_available" if update_available else "up_to_date",
        "branch": branch,
        "upstream": info["upstream"],
        "local_head": local_head,
        "remote_head": remote_head,
        "update_available": update_available,
        "dirty": bool(info["dirty"]),
    }


def _git_update(repo_root: Path, *, dry_run: bool = False) -> dict[str, object]:
    """Validate clean tracked working tree and fast-forward pull (never destructive)."""
    info = _check_git_repo(repo_root)
    if info["dirty"]:
        raise RuntimeError(
            "Local tracked files have uncommitted modifications; commit or stash your changes "
            "before updating (update.py never discards local edits), or re-run with: "
            "python update.py --engine-only"
        )
    branch, _remote, _merge_ref = _require_tracking_branch(repo_root, info)
    before_head = str(info["head"])
    if dry_run:
        return {
            "status": "dry_run",
            "branch": branch,
            "upstream": info["upstream"],
            "before_head": before_head,
            "after_head": before_head,
            "updated": False,
            "command": ["git", "pull", "--ff-only"],
        }

    pull_proc = _run_git(repo_root, ["pull", "--ff-only"], is_network=True)
    if pull_proc.returncode != 0:
        detail = (pull_proc.stderr or pull_proc.stdout).strip() or f"exit code {pull_proc.returncode}"
        lower = detail.lower()
        if "fast-forward" in lower or "diverg" in lower:
            raise RuntimeError(
                f"Git branch {branch!r} has diverged from {info['upstream']} and cannot "
                f"fast-forward cleanly ({detail}). Resolve or rebase manually, or re-run with: "
                f"python update.py --engine-only"
            )
        raise RuntimeError(
            f"git pull --ff-only failed: {detail}. "
            f"Re-run with: python update.py --engine-only"
        )

    after_proc = _run_git(repo_root, ["rev-parse", "HEAD"], no_optional_locks=True)
    after_head = after_proc.stdout.strip() if after_proc.returncode == 0 else before_head
    updated = after_head != before_head
    return {
        "status": "updated" if updated else "up_to_date",
        "branch": branch,
        "upstream": info["upstream"],
        "before_head": before_head,
        "after_head": after_head,
        "updated": updated,
    }


def _build_reexec_argv(script_path: Path, args: argparse.Namespace) -> list[str]:
    """Build deterministic argv for Phase 2 subprocess re-exec."""
    cmd = [sys.executable, str(script_path), "--engine-only"]
    if args.check:
        cmd.append("--check")
    if args.dry_run:
        cmd.append("--dry-run")
    if args.force:
        cmd.append("--force")
    if args.yes:
        cmd.append("--yes")
    if args.json:
        cmd.append("--json")
    if args.source is not None:
        cmd.extend(["--source", str(args.source)])
    if args.base_url is not None:
        cmd.extend(["--base-url", str(args.base_url)])
    if args.allow_private_mirror:
        cmd.append("--allow-private-mirror")
    if args.cuda is not None:
        cmd.extend(["--cuda", str(args.cuda)])
    if args.sm is not None:
        cmd.extend(["--sm", str(args.sm)])
    if args.version is not None:
        cmd.extend(["--version", str(args.version)])
    cmd.extend(["--device", str(args.device)])
    return cmd


def _reexec_engine_phase(
    repo_root: Path,
    script_path: Path,
    args: argparse.Namespace,
    git_info: dict[str, object],
    mode: str,
) -> int:
    """Spawn Phase 2 in a fresh Python subprocess so newly pulled disk files execute."""
    cmd = _build_reexec_argv(script_path, args)
    child_env = dict(os.environ)
    child_env[_PHASE_ENV_VAR] = _PHASE_ENGINE

    if args.json:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=child_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            shell=False,
        )
        if proc.stderr:
            sys.stderr.write(_console_safe(proc.stderr))
            sys.stderr.flush()
        raw_out = (proc.stdout or "").strip()
        try:
            child_payload = json.loads(raw_out) if raw_out else None
        except ValueError as exc:
            _emit_json(
                {
                    "ok": False,
                    "mode": mode,
                    "git": git_info,
                    "engine": None,
                    "error": f"Phase 2 engine updater returned invalid JSON: {exc}",
                }
            )
            return proc.returncode or 1

        if not isinstance(child_payload, dict):
            _emit_json(
                {
                    "ok": False,
                    "mode": mode,
                    "git": git_info,
                    "engine": None,
                    "error": "Phase 2 engine updater returned a non-object JSON payload",
                }
            )
            return proc.returncode or 1

        child_ok = bool(child_payload.get("ok")) and proc.returncode == 0
        merged = {
            "ok": child_ok,
            "mode": mode,
            "git": git_info,
            "engine": child_payload.get("engine"),
            "error": None if child_ok else (child_payload.get("error") or f"Engine phase failed (rc={proc.returncode})"),
        }
        _emit_json(merged)
        return 0 if child_ok else (proc.returncode or 1)

    _print_git_summary(git_info, mode)
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=child_env,
        check=False,
        shell=False,
    )
    return int(proc.returncode)


def _load_qf_engine(repo_root: Path):
    """Import the latest on-disk qf_engine.py (strictly called in Phase 2 only)."""
    target_path = (repo_root / "qf_engine.py").resolve()
    existing = sys.modules.get("qf_engine")
    if existing is not None:
        existing_file = getattr(existing, "__file__", None)
        if existing_file is None:
            return existing
        try:
            if Path(existing_file).resolve() == target_path:
                return existing
        except OSError:
            pass

    if not target_path.is_file():
        raise RuntimeError(f"qf_engine.py not found at {target_path}")

    repo_str = str(repo_root.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    spec = importlib.util.spec_from_file_location("qf_engine", str(target_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load qf_engine module spec from {target_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qf_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _redirect_engine_say_to_stderr(engine_mod, enabled: bool):
    """Route qf_engine.say and stdout prints to stderr during --json Phase 2 execution."""
    if not enabled:
        yield
        return
    orig_say = getattr(engine_mod, "say", None)
    safe_fn = getattr(engine_mod, "console_safe", _console_safe)

    def _stderr_say(msg, flush=True):
        _write_line(safe_fn(str(msg)), stream=sys.stderr, flush=flush)

    if orig_say is not None:
        engine_mod.say = _stderr_say
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if orig_say is not None:
            engine_mod.say = orig_say


def _read_plugin_version(repo_root: Path) -> str | None:
    vpath = repo_root / "bin" / _bin_subdir() / _ENGINE_PLUGIN_VERSION_FILE
    try:
        data = json.loads(vpath.read_text(encoding="utf-8"))
        ver = data.get("comfy") if isinstance(data, dict) else None
        if isinstance(ver, str) and _ENGINE_VERSION_RE.fullmatch(ver):
            return ver
    except (OSError, ValueError, TypeError):
        return None
    return None


def _detect_local_override(engine_mod, repo_root: Path) -> str | None:
    fn = getattr(engine_mod, "_engine_local_choice", None)
    if callable(fn):
        why = fn()
        if why:
            return str(why)
    override = os.environ.get(_ENV_SO_OVERRIDE, "").strip()
    if override:
        return f"{_ENV_SO_OVERRIDE} names the engine library"
    lock_path = repo_root / "bin" / _bin_subdir() / _ENGINE_LOCAL_BUILD_LOCK
    if lock_path.exists():
        return f"bin/{_bin_subdir()}/{_ENGINE_LOCAL_BUILD_LOCK} keeps the local build"
    return None


def _filter_supported_kwargs(
    fn,
    desired: dict[str, object],
    *,
    explicit_non_default: set[str],
    fn_label: str,
) -> dict[str, object]:
    """Inspect callable signature and pass only supported kwargs; fail closed on unsupported explicit flags."""
    sig = inspect.signature(fn)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_varkw:
        return dict(desired)
    accepted: dict[str, object] = {}
    unsupported_explicit: list[str] = []
    for key, val in desired.items():
        if key in sig.parameters:
            accepted[key] = val
        elif key in explicit_non_default:
            unsupported_explicit.append(key)
    if unsupported_explicit:
        joined = ", ".join(sorted(unsupported_explicit))
        raise RuntimeError(
            f"Installed qf_engine.{fn_label} does not yet support option(s): {joined}; "
            f"update the plugin files first with: python update.py"
        )
    return accepted


def _call_installed_pair(engine_mod, device_idx: int, cuda_major: int | None, sm: int | None):
    fn = getattr(engine_mod, "_installed_pair", None)
    if callable(fn):
        sig = inspect.signature(fn)
        accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        supports_overrides = accepts_varkw or ("cuda_major" in sig.parameters and "sm" in sig.parameters)
        if supports_overrides or (cuda_major is None and sm is None):
            kwargs = _filter_supported_kwargs(
                fn,
                {"device_id": device_idx, "cuda_major": cuda_major, "sm": sm},
                explicit_non_default=set(),
                fn_label="_installed_pair",
            )
            try:
                res = fn(**kwargs)
            except Exception:  # noqa: BLE001
                return None
            if isinstance(res, tuple) and len(res) >= 2:
                return res[1]
            return res if isinstance(res, dict) else None
    markers_fn = getattr(engine_mod, "_markers", None)
    if callable(markers_fn) and cuda_major is not None and sm is not None:
        try:
            mine = [
                m
                for _p, m in markers_fn()
                if isinstance(m, dict) and m.get("cuda") == cuda_major and sm in (m.get("sms") or ())
            ]
            if mine:
                return max(mine, key=lambda m: tuple(int(x) for x in str(m.get("version", "0.0.0")).split(".")))
        except Exception:  # noqa: BLE001
            return None
    return None


def _coerce_check_result(raw, plugin_version: str | None) -> dict[str, object]:
    if isinstance(raw, dict):
        out = dict(raw)
    elif dataclasses.is_dataclass(raw):
        out = dataclasses.asdict(raw)
    else:
        out = {
            "installed_version": getattr(raw, "installed_version", None),
            "latest_version": getattr(raw, "latest_version", None),
            "update_available": bool(getattr(raw, "update_available", False)),
            "gpu_set": getattr(raw, "gpu_set", None),
            "cuda_major": getattr(raw, "cuda_major", None),
            "detail": str(getattr(raw, "detail", "")),
        }
    if "status" not in out:
        if out.get("update_available"):
            out["status"] = "update_available"
        elif out.get("installed_version") is not None:
            out["status"] = "up_to_date"
        else:
            out["status"] = "unavailable"
    if plugin_version is not None and "plugin_version" not in out:
        out["plugin_version"] = plugin_version
    return out


def _run_dry_run_engine(
    engine_mod,
    args: argparse.Namespace,
    validated: dict[str, object],
    repo_root: Path,
    plugin_version: str | None,
) -> dict[str, object]:
    plat_subdir = _bin_subdir()
    arches = _PLATFORM_ARCHES.get(plat_subdir)
    machine = platform.machine() or "unknown"
    if arches is None:
        raise RuntimeError(
            f"QuantFunc engines are published for Linux and Windows only (current OS: {platform.system()})"
        )
    if machine not in arches:
        raise RuntimeError(
            f"QuantFunc engines are published for {'/'.join(arches)} only (current arch: {machine})"
        )

    cuda_major = validated["cuda_major"]
    sm = validated["sm"]
    if cuda_major is None or sm is None:
        choice_fn = getattr(engine_mod, "engine_choice", None)
        if not callable(choice_fn):
            raise RuntimeError("qf_engine.engine_choice is unavailable")
        choice_kw = _filter_supported_kwargs(
            choice_fn,
            {"device_idx": args.device, "cuda_major": cuda_major, "sm": sm},
            explicit_non_default=set(),
            fn_label="engine_choice",
        )
        det_cuda, det_sm = choice_fn(**choice_kw)
        if cuda_major is None:
            cuda_major = det_cuda
        if sm is None:
            sm = det_sm

    installed = _call_installed_pair(engine_mod, args.device, int(cuda_major), int(sm))
    installed_ver = installed.get("version") if isinstance(installed, dict) else None

    base_url = validated["base_url"]
    if isinstance(base_url, str):
        sources = [base_url]
    elif args.source == "auto":
        sources = [_ENGINE_SOURCES["modelscope"], _ENGINE_SOURCES["github"]]
    else:
        sources = [_ENGINE_SOURCES[args.source]]

    bin_dir = repo_root / "bin" / plat_subdir
    target_ver = validated["version"]
    return {
        "status": "dry_run",
        "plugin_version": plugin_version,
        "platform": plat_subdir,
        "arch": machine,
        "cuda_major": int(cuda_major),
        "sm": int(sm),
        "installed_version": installed_ver,
        "target_version": target_ver,
        "source": args.source,
        "sources": sources,
        "allow_private_mirror": bool(validated["allow_private_mirror"]),
        "force": bool(args.force),
        "bin_dir": str(bin_dir),
        "detail": (
            f"Planned engine update (CUDA {cuda_major}, SM {sm}, "
            f"target={target_ver or 'latest'}, installed={installed_ver or 'none'})"
        ),
    }


def _run_engine_phase(
    args: argparse.Namespace,
    validated: dict[str, object],
    repo_root: Path,
) -> dict[str, object]:
    """Execute Phase 2 using the latest on-disk qf_engine.py."""
    engine_mod = _load_qf_engine(repo_root)
    plugin_version = _read_plugin_version(repo_root)

    with _redirect_engine_say_to_stderr(engine_mod, enabled=bool(args.json)):
        local_why = _detect_local_override(engine_mod, repo_root)
        if local_why:
            result: dict[str, object] = {
                "status": "local",
                "detail": local_why,
                "plugin_version": plugin_version,
            }
            if args.check:
                result["update_available"] = False
            return result

        if args.check:
            check_fn = getattr(engine_mod, "check_engine_update", None)
            if not callable(check_fn):
                raise RuntimeError(
                    "qf_engine.check_engine_update is not available in this qf_engine.py; "
                    "update the plugin files first or pass --dry-run"
                )
            explicit_non_default = set()
            if validated["version"] is not None:
                explicit_non_default.add("version")
            if args.source != "auto":
                explicit_non_default.add("source")
            if validated["base_url"] is not None:
                explicit_non_default.add("base_url")
            if validated["allow_private_mirror"]:
                explicit_non_default.add("allow_private_mirror")
            if validated["cuda_major"] is not None:
                explicit_non_default.add("cuda_major")
            if validated["sm"] is not None:
                explicit_non_default.add("sm")
            call_kw = _filter_supported_kwargs(
                check_fn,
                {
                    "device_idx": args.device,
                    "version": validated["version"],
                    "source": args.source,
                    "base_url": validated["base_url"],
                    "allow_private_mirror": bool(validated["allow_private_mirror"]),
                    "cuda_major": validated["cuda_major"],
                    "sm": validated["sm"],
                },
                explicit_non_default=explicit_non_default,
                fn_label="check_engine_update",
            )
            return _coerce_check_result(check_fn(**call_kw), plugin_version)

        if args.dry_run:
            return _run_dry_run_engine(engine_mod, args, validated, repo_root, plugin_version)

        install_fn = getattr(engine_mod, "install_engine", None)
        if not callable(install_fn):
            raise RuntimeError("qf_engine.install_engine is unavailable")
        explicit_non_default = set()
        if args.force:
            explicit_non_default.add("force")
        if validated["version"] is not None:
            explicit_non_default.add("version")
        if args.source != "auto":
            explicit_non_default.add("source")
        if validated["base_url"] is not None:
            explicit_non_default.add("base_url")
        if validated["allow_private_mirror"]:
            explicit_non_default.add("allow_private_mirror")
        if validated["cuda_major"] is not None:
            explicit_non_default.add("cuda_major")
        if validated["sm"] is not None:
            explicit_non_default.add("sm")
        call_kw = _filter_supported_kwargs(
            install_fn,
            {
                "device_idx": args.device,
                "force": bool(args.force),
                "version": validated["version"],
                "source": args.source,
                "base_url": validated["base_url"],
                "allow_private_mirror": bool(validated["allow_private_mirror"]),
                "cuda_major": validated["cuda_major"],
                "sm": validated["sm"],
            },
            explicit_non_default=explicit_non_default,
            fn_label="install_engine",
        )
        try:
            installed = install_fn(**call_kw)
        except PermissionError as exc:
            raise RuntimeError(
                f"Engine files are locked by another process ({exc}). "
                f"Close ComfyUI completely and re-run: python update.py --engine-only"
            ) from exc

        if isinstance(installed, dict):
            out = dict(installed)
            out.setdefault("status", "installed")
            if plugin_version is not None and "plugin_version" not in out:
                out["plugin_version"] = plugin_version
            return out

        status_fn = getattr(engine_mod, "engine_install_status", None)
        state, detail = status_fn() if callable(status_fn) else ("skipped", "")
        return {
            "status": str(state or "skipped"),
            "detail": str(detail or ""),
            "plugin_version": plugin_version,
        }


def _emit_json(payload: dict[str, object]) -> None:
    _write_line(json.dumps(payload, ensure_ascii=True), stream=sys.stdout, flush=True)


def _print_git_summary(git_info: dict[str, object], mode: str) -> None:
    status = git_info.get("status", "unknown")
    branch = git_info.get("branch", "")
    if mode == "check":
        local_h = str(git_info.get("local_head", ""))[:10]
        remote_h = str(git_info.get("remote_head", ""))[:10]
        _write_line(f"[update] git ({branch}): {status} (local={local_h}, remote={remote_h})")
    elif mode == "dry_run":
        _write_line(f"[update] git ({branch}): dry-run (would run: git pull --ff-only)")
    else:
        before_h = str(git_info.get("before_head", ""))[:10]
        after_h = str(git_info.get("after_head", ""))[:10]
        _write_line(f"[update] git ({branch}): {status} ({before_h} -> {after_h})")


def _print_engine_summary(engine_info: dict[str, object]) -> None:
    status = engine_info.get("status", "unknown")
    detail = engine_info.get("detail")
    ver = engine_info.get("version") or engine_info.get("latest_version")
    parts = [f"[update] engine: {status}"]
    if ver:
        parts.append(f"version={ver}")
    if detail:
        parts.append(f"({detail})")
    _write_line(" ".join(parts))


def _emit_error(
    args: argparse.Namespace,
    mode: str,
    message: str,
    *,
    git_info: dict[str, object] | None = None,
    engine_info: dict[str, object] | None = None,
) -> int:
    if args.json:
        _emit_json(
            {
                "ok": False,
                "mode": mode,
                "git": git_info,
                "engine": engine_info,
                "error": str(message),
            }
        )
    else:
        _write_line(f"[update] ERROR: {message}", stream=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ComfyUI-QuantFunc manual updates."""
    parser = build_parser()
    args = parser.parse_args(argv)
    mode = "check" if args.check else ("dry_run" if args.dry_run else "update")

    # 1. Preflight validation strictly BEFORE any Git, filesystem, or network side effects.
    try:
        validated = _preflight_validate_args(args)
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, mode, str(exc))

    script_path = Path(__file__).resolve()
    repo_root = script_path.parent
    in_engine_phase = bool(args.engine_only or os.environ.get(_PHASE_ENV_VAR) == _PHASE_ENGINE)

    # 2. Phase 2: engine-only (or re-exec'd child with _QF_UPDATE_PHASE=engine).
    if in_engine_phase:
        if args.git_only:
            return _emit_error(
                args,
                mode,
                f"Cannot combine --git-only with {_PHASE_ENV_VAR}={_PHASE_ENGINE}",
            )
        try:
            engine_info = _run_engine_phase(args, validated, repo_root)
        except Exception as exc:  # noqa: BLE001
            return _emit_error(args, mode, str(exc))

        if args.json:
            _emit_json(
                {
                    "ok": True,
                    "mode": mode,
                    "git": None,
                    "engine": engine_info,
                    "error": None,
                }
            )
        else:
            _print_engine_summary(engine_info)
        return 0

    # 3. Phase 1: standalone Git repository verification & read-only check / dry-run / ff-only pull.
    try:
        if args.check:
            git_info = _git_check_remote(repo_root)
        else:
            git_info = _git_update(repo_root, dry_run=bool(args.dry_run))
    except Exception as exc:  # noqa: BLE001
        return _emit_error(args, mode, str(exc))

    if args.git_only:
        engine_skipped: dict[str, object] = {
            "status": "skipped",
            "detail": "skipped by --git-only",
        }
        if args.json:
            _emit_json(
                {
                    "ok": True,
                    "mode": mode,
                    "git": git_info,
                    "engine": engine_skipped,
                    "error": None,
                }
            )
        else:
            _print_git_summary(git_info, mode)
            _print_engine_summary(engine_skipped)
        return 0

    # 4. Re-exec Phase 2 in a fresh subprocess to load freshly pulled update.py / qf_engine.py / version.json.
    return _reexec_engine_phase(repo_root, script_path, args, git_info, mode)


if __name__ == "__main__":
    sys.exit(main())
