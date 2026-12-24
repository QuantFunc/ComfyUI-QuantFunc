"""CWE-22/CWE-427-hardened immutable engine release store & non-blocking install lock (L0).

Implements Sec.4.5.3:
  - `active.json` strict containment validation preserving `gpu_set` in `releases/<ver>-<gpu_set>-cu<maj>-<pid[:12]>/`.
  - `_install_lock(path, *, nonblocking=False)` returning `False` in < 1 ms on contention when `nonblocking=True`.
  - 5-attempt exponential backoff on `PermissionError` for Windows `os.replace`.
  - Startup GC of stale unreferenced `releases/` directories older than `INSTALL_GC_GRACE_SEC = 600`.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import time
from typing import Any, Callable

ACTIVE_JSON_NAME = "active.json"
INSTALL_LOCK_NAME = ".install.lock"
RELEASES_SUBDIR = "releases"
INSTALL_GC_GRACE_SEC = 600
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_LOCK_RETRY_SLEEP_SEC = 1
_LOCK_DEFAULT_TIMEOUT_SEC = 300.0
_REPLACE_RETRY_DELAYS_SEC = (0.01, 0.02, 0.04, 0.08, 0.16)

_ACTIVE_REL_DIR_RE = re.compile(
    r"^releases/[0-9]+\.[0-9]+\.[0-9]+(?:\+[A-Za-z0-9._-]+)?-[a-z][a-z0-9_]{0,31}-cu(?:12|13)-[0-9a-f]{12}$"
)
_PAIR_ID_RE = re.compile(r"^[0-9a-f]{12,64}$")


def is_link_or_reparse(path: str | os.PathLike[str]) -> bool:
    """Return True iff path is a POSIX symlink OR a Windows NTFS reparse point / junction (0x0400)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _sha256_file_atomic(path: Path) -> str:
    if is_link_or_reparse(path):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse file at {path}")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def install_lock(
    path: str | os.PathLike[str],
    *,
    nonblocking: bool = False,
    is_windows: bool | None = None,
    timeout_sec: float | None = _LOCK_DEFAULT_TIMEOUT_SEC,
):
    """Acquire exclusive install lock; yields True if acquired, or False immediately if nonblocking and contended."""
    use_win = (os.name == "nt") if is_windows is None else bool(is_windows)
    parent = os.path.dirname(os.path.abspath(str(path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a+b") as fh:
        if use_win:
            import msvcrt  # noqa: PLC0415

            fh.seek(0)
            acquired = False
            if nonblocking:
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                        acquired = False
                    else:
                        raise
            else:
                deadline = (
                    time.monotonic() + float(timeout_sec)
                    if timeout_sec is not None and float(timeout_sec) > 0
                    else None
                )
                while True:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        acquired = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EDEADLK, errno.EAGAIN):
                            raise
                        if deadline is not None and time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"qf_native: timed out waiting for Windows install lock {path} after {timeout_sec}s"
                            ) from exc
                        time.sleep(_LOCK_RETRY_SLEEP_SEC)
            try:
                yield acquired
            finally:
                if acquired:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
        else:
            import fcntl  # noqa: PLC0415

            if nonblocking:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    acquired = False
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                        acquired = False
                    else:
                        raise
            else:
                fcntl.flock(fh, fcntl.LOCK_EX)
                acquired = True
            try:
                yield acquired
            finally:
                if acquired:
                    try:
                        fcntl.flock(fh, fcntl.LOCK_UN)
                    except OSError:
                        pass


def atomic_replace_with_retry(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    *,
    replace_fn: Callable[[Any, Any], Any] = os.replace,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> None:
    """Atomically replace `dst` with `src`, retrying 5 times with exponential backoff on PermissionError."""
    delays = _REPLACE_RETRY_DELAYS_SEC
    last_exc: PermissionError | None = None
    for idx in range(len(delays) + 1):
        try:
            replace_fn(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            if idx >= len(delays):
                raise
            sleep_fn(delays[idx])
    if last_exc is not None:
        raise last_exc


def validate_active_json_release(
    bin_plat_dir: str | os.PathLike[str],
    *,
    host_filenames: tuple[str, ...] = (),
    read_pair_id_fn: Callable[[str], str | None] | None = None,
) -> tuple[Path, dict[str, Any]] | None:
    """Validate `bin/<plat>/active.json` with strict CWE-22/CWE-427 containment & pair_id checks.

    Returns `(resolved_release_dir, parsed_meta)` if `active.json` exists and passes all checks,
    or `None` when `active.json` does not exist. Raises `RuntimeError` fail-closed on any
    traversal, symlink, malformed schema, or pair_id mismatch.
    """
    base = Path(bin_plat_dir)
    if is_link_or_reparse(base.parent) or is_link_or_reparse(base):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse bin directory at {base}")
    active_path = base / ACTIVE_JSON_NAME
    if is_link_or_reparse(active_path):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse {ACTIVE_JSON_NAME} at {active_path}")
    if not active_path.exists():
        return None
    try:
        doc = json.loads(active_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"qf_native: invalid {ACTIVE_JSON_NAME} JSON at {active_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"qf_native: {ACTIVE_JSON_NAME} must be a JSON object")
    rel_dir = doc.get("rel_dir")
    if not isinstance(rel_dir, str) or not _ACTIVE_REL_DIR_RE.fullmatch(rel_dir):
        raise RuntimeError(f"qf_native: refusing unsafe active.json rel_dir={rel_dir!r} (CWE-22 containment)")
    if "\\" in rel_dir or ".." in rel_dir or rel_dir.startswith(("/", "\\")):
        raise RuntimeError(f"qf_native: refusing unsafe active.json rel_dir={rel_dir!r}")

    releases_root = base / RELEASES_SUBDIR
    if is_link_or_reparse(releases_root) or not releases_root.is_dir():
        raise RuntimeError(f"qf_native: missing or symlinked releases directory under {base}")
    target_dir = base / rel_dir
    if is_link_or_reparse(target_dir) or not target_dir.is_dir():
        raise RuntimeError(f"qf_native: active.json target {rel_dir!r} is missing or a symlink/reparse point")

    resolved_releases = releases_root.resolve(strict=True)
    resolved_target = target_dir.resolve(strict=True)
    if not resolved_target.is_relative_to(resolved_releases) or resolved_target == resolved_releases:
        raise RuntimeError(f"qf_native: active.json target {rel_dir!r} escapes {resolved_releases}")

    expected_pid = doc.get("pair_id")
    if not isinstance(expected_pid, str) or not _PAIR_ID_RE.fullmatch(expected_pid.strip().lower()):
        raise RuntimeError(f"qf_native: missing or malformed pair_id in {ACTIVE_JSON_NAME}: {expected_pid!r}")
    expected_pid_norm = expected_pid.strip().lower()
    if not rel_dir.endswith(f"-{expected_pid_norm[:12]}"):
        raise RuntimeError(
            f"qf_native: active.json rel_dir={rel_dir!r} does not match pair_id prefix {expected_pid_norm[:12]!r}"
        )
    sha_doc = doc.get("sha256")
    if isinstance(sha_doc, dict):
        for fn in sha_doc:
            if not isinstance(fn, str) or not fn or "/" in fn or "\\" in fn or ".." in fn or fn in (".", ".."):
                raise RuntimeError(f"qf_native: unsafe filename {fn!r} in {ACTIVE_JSON_NAME} sha256 map")
            entry_path = resolved_target / fn
            if is_link_or_reparse(entry_path):
                raise RuntimeError(f"qf_native: refusing symlinked or reparse release file {entry_path}")
    if callable(read_pair_id_fn) and host_filenames:
        host_path = None
        for fn in host_filenames:
            cand = resolved_target / fn
            if is_link_or_reparse(cand):
                raise RuntimeError(f"qf_native: refusing symlinked or reparse host binary {cand}")
            if cand.is_file():
                host_path = cand
                break
        if host_path is None:
            raise RuntimeError(f"qf_native: active.json target {rel_dir!r} contains no host binary")
        actual_pid = read_pair_id_fn(str(host_path))
        if not actual_pid or actual_pid.lower() != expected_pid_norm:
            raise RuntimeError(
                f"qf_native: active.json pair_id mismatch ({actual_pid!r} != {expected_pid_norm!r})"
            )
    return resolved_target, doc


def write_active_json_atomic(
    bin_plat_dir: str | os.PathLike[str],
    *,
    rel_dir: str,
    version: str,
    gpu_set: str,
    cuda_major: int,
    pair_id: str,
    sha256_map: dict[str, str] | None = None,
    replace_fn: Callable[[Any, Any], Any] = os.replace,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> Path:
    """Atomically write validated `bin/<plat>/active.json` using retry-hardened os.replace."""
    pid_norm = str(pair_id or "").strip().lower()
    if not _PAIR_ID_RE.fullmatch(pid_norm):
        raise ValueError(f"qf_native: invalid pair_id for {ACTIVE_JSON_NAME}: {pair_id!r}")
    if not isinstance(rel_dir, str) or not _ACTIVE_REL_DIR_RE.fullmatch(rel_dir):
        raise ValueError(f"qf_native: invalid rel_dir for {ACTIVE_JSON_NAME}: {rel_dir!r}")
    if not rel_dir.endswith(f"-{pid_norm[:12]}"):
        raise ValueError(f"qf_native: rel_dir={rel_dir!r} does not match pair_id prefix {pid_norm[:12]!r}")
    base = Path(bin_plat_dir)
    base.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "rel_dir": rel_dir,
        "version": str(version),
        "gpu_set": str(gpu_set),
        "cuda_major": int(cuda_major),
        "pair_id": pid_norm,
    }
    if isinstance(sha256_map, dict) and sha256_map:
        doc["sha256"] = dict(sha256_map)
    active_path = base / ACTIVE_JSON_NAME
    tmp_path = base / f".{ACTIVE_JSON_NAME}.tmp-{os.getpid()}-{secrets.token_hex(6)}"
    try:
        tmp_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        atomic_replace_with_retry(str(tmp_path), str(active_path), replace_fn=replace_fn, sleep_fn=sleep_fn)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return active_path


def stage_and_commit_immutable_release(
    bin_plat_dir: str | os.PathLike[str],
    *,
    version: str,
    gpu_set: str,
    cuda_major: int,
    pair_id: str,
    file_map: dict[str, str | os.PathLike[str]],
    sha256_map: dict[str, str] | None = None,
    replace_fn: Callable[[Any, Any], Any] = os.replace,
    sleep_fn: Callable[[float], Any] = time.sleep,
) -> tuple[Path, str]:
    """Stage verified files in `.staging-<pid>-<nonce>/`, promote to `releases/`, and flip `active.json`."""
    pid_norm = str(pair_id or "").strip().lower()
    if not _PAIR_ID_RE.fullmatch(pid_norm):
        raise ValueError(f"qf_native: invalid pair_id for immutable release: {pair_id!r}")
    rel_name = f"{version}-{gpu_set}-cu{int(cuda_major)}-{pid_norm[:12]}"
    rel_dir = f"{RELEASES_SUBDIR}/{rel_name}"
    if not _ACTIVE_REL_DIR_RE.fullmatch(rel_dir):
        raise ValueError(f"qf_native: unsafe immutable release dir {rel_dir!r}")
    base = Path(bin_plat_dir)
    if is_link_or_reparse(base.parent) or is_link_or_reparse(base):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse bin dir at {base}")
    releases_root = base / RELEASES_SUBDIR
    if is_link_or_reparse(releases_root):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse {RELEASES_SUBDIR} dir at {releases_root}")
    releases_root.mkdir(parents=True, exist_ok=True)
    target_dir = releases_root / rel_name
    if is_link_or_reparse(target_dir):
        raise RuntimeError(f"qf_native: refusing symlinked or reparse release target at {target_dir}")
    staging_dir = base / f".staging-{os.getpid()}-{secrets.token_hex(6)}"
    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        for fname, src_path in file_map.items():
            if not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
                raise ValueError(f"qf_native: unsafe release filename {fname!r}")
            shutil.copy2(str(src_path), str(staging_dir / fname))
        if not target_dir.exists():
            atomic_replace_with_retry(str(staging_dir), str(target_dir), replace_fn=replace_fn, sleep_fn=sleep_fn)
        else:
            # Immutable target exists: keep valid intact DLLs (avoid mutating locked valid DLLs),
            # but deterministically repair missing or SHA-256-mismatched files on --force / recovery.
            for fname in file_map:
                dst = target_dir / fname
                if is_link_or_reparse(dst):
                    raise RuntimeError(f"qf_native: refusing symlinked or reparse release file at {dst}")
                need_replace = not dst.exists()
                if not need_replace:
                    want_sha = sha256_map.get(fname) if isinstance(sha256_map, dict) else None
                    try:
                        if isinstance(want_sha, str) and want_sha:
                            need_replace = _sha256_file_atomic(dst) != want_sha
                        else:
                            need_replace = _sha256_file_atomic(dst) != _sha256_file_atomic(staging_dir / fname)
                    except OSError:
                        need_replace = True
                if need_replace:
                    atomic_replace_with_retry(
                        str(staging_dir / fname), str(dst), replace_fn=replace_fn, sleep_fn=sleep_fn
                    )
            shutil.rmtree(staging_dir, ignore_errors=True)
        write_active_json_atomic(
            base,
            rel_dir=rel_dir,
            version=version,
            gpu_set=gpu_set,
            cuda_major=cuda_major,
            pair_id=pid_norm,
            sha256_map=sha256_map,
            replace_fn=replace_fn,
            sleep_fn=sleep_fn,
        )
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return target_dir, rel_dir


def gc_stale_releases(
    bin_plat_dir: str | os.PathLike[str],
    *,
    active_rel_dir: str | None = None,
    grace_sec: float = INSTALL_GC_GRACE_SEC,
    now: float | None = None,
    is_windows: bool | None = None,
) -> int:
    """Non-blocking startup GC of unreferenced `releases/` directories older than `grace_sec`."""
    base = Path(bin_plat_dir)
    releases_root = base / RELEASES_SUBDIR
    if is_link_or_reparse(base) or is_link_or_reparse(releases_root) or not releases_root.is_dir():
        return 0
    lock_path = base / INSTALL_LOCK_NAME
    with install_lock(lock_path, nonblocking=True, is_windows=is_windows) as acquired:
        if not acquired:
            return 0
        keep_name = None
        if active_rel_dir:
            keep_name = Path(active_rel_dir).name
        else:
            try:
                res = validate_active_json_release(base)
                if res is not None:
                    keep_name = res[0].name
            except RuntimeError:
                return 0
        cur_time = time.time() if now is None else float(now)
        removed = 0
        for child in sorted(releases_root.iterdir()):
            if child.name == keep_name or is_link_or_reparse(child) or not child.is_dir():
                continue
            try:
                age = cur_time - child.stat().st_mtime
            except OSError:
                continue
            if age < grace_sec:
                continue
            try:
                shutil.rmtree(child)
                removed += 1
            except OSError:
                pass
        return removed
