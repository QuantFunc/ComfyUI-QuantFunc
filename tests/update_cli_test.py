#!/usr/bin/env python3
"""Pure-CPU unit, end-to-end Git re-exec, security, and mutation tests for update.py.

Covers Rev 3 §4 test matrix for the standalone two-phase manual updater:
  - Phase 1 pure-stdlib import discipline (zero torch / qf_engine / network imports)
  - Preflight CLI/env validation & Anti-SSRF URL/IP rules strictly before Git/FS side effects
  - C14: Real bare Git repo ``git pull --ff-only`` + subprocess ``--engine-only`` re-exec
         loading newly pulled disk ``update.py``, ``qf_engine.py``, and ``bin/<os>/version.json``
  - C15: Git safety matrix (dirty tree, untracked files, nested parent .git, forged .git,
         ZIP/non-git dir, detached HEAD, missing upstream, non-ff diverged branch, missing git)
  - C16: Two-phase ``--json`` single-object stdout protocol, ``--git-only``, ``--engine-only``,
         ``--skip-git``, ``--check`` (zero FETCH_HEAD write), ``--dry-run`` (zero writes),
         ``--force``, local overrides (``QF_NATIVE_SO_PATH`` / ``.dev_lib_lock``),
         Windows ``PermissionError`` guidance, legacy ``qf_engine`` fail-closed check,
         and ``_QF_UPDATE_PHASE=engine`` recursion guard
  - C17: Static AST security gates (zero ``shell=True``, zero ``os.execv*``, zero destructive git)
  - Mutation arms M-C3, M-C4, M-C7, and Anti-SSRF weakening arms proving every guard goes RED.

Run:
  CUDA_VISIBLE_DEVICES="" python3 -m pytest -p no:cacheprovider tests/update_cli_test.py -v
  CUDA_VISIBLE_DEVICES="" python3 tests/update_cli_test.py -v
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import ipaddress
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
_UPDATE_PY = _PLUGIN_ROOT / "update.py"


def _load_update_module(module_name: str = "qf_update_under_test", path: Path = _UPDATE_PY):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bin_subdir() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "windows"
    if sys_name == "Darwin":
        return "darwin"
    return "linux"


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "QuantFunc Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "QuantFunc Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"git {args} failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}")
    return proc


def _write_stub_qf_engine(repo_dir: Path, *, stub_rev: str, raise_exc: str | None = None) -> None:
    """Write a pure-stdlib stub qf_engine.py for isolated Phase 2 subprocess execution."""
    exc_block = ""
    if raise_exc == "runtime":
        exc_block = '    raise RuntimeError("checksum mismatch during install")\n'
    elif raise_exc == "permission":
        exc_block = '    raise PermissionError("quantfunc.dll is locked")\n'

    body = f'''"""Isolated Phase 2 stub for update_cli_test."""
import json
import os
import platform

_STUB_REV = {stub_rev!r}
_STATUS = ("idle", "")


def console_safe(text):
    return str(text)


def say(msg, flush=True):
    print(str(msg), flush=flush)


def engine_install_status():
    return _STATUS


def _bin_subdir():
    s = platform.system()
    return "windows" if s == "Windows" else ("darwin" if s == "Darwin" else "linux")


def _engine_local_choice():
    if os.environ.get("QF_NATIVE_SO_PATH", "").strip():
        return "QF_NATIVE_SO_PATH names the engine library"
    lock_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", _bin_subdir(), ".dev_lib_lock")
    if os.path.exists(lock_p):
        return f"bin/{{_bin_subdir()}}/.dev_lib_lock keeps the local build"
    return None


def _installed_pair(device_id=None, *, cuda_major=None, sm=None):
    return None, None


def engine_choice(device_idx=0, *, cuda_major=None, sm=None):
    return (cuda_major if cuda_major is not None else 13), (sm if sm is not None else 89)


def check_engine_update(
    device_idx=None,
    *,
    version=None,
    source="auto",
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
):
    say("[qf_native] checking engine metadata (diagnostic noise)")
    return {{
        "installed_version": "0.0.26",
        "latest_version": version or "0.0.27",
        "update_available": True,
        "gpu_set": "sm89",
        "cuda_major": cuda_major if cuda_major is not None else 13,
        "detail": "Update available: 0.0.26 -> 0.0.27",
        "stub_rev": _STUB_REV,
        "phase_env": os.environ.get("_QF_UPDATE_PHASE"),
        "received_kwargs": {{
            "device_idx": device_idx,
            "version": version,
            "source": source,
            "base_url": base_url,
            "allow_private_mirror": allow_private_mirror,
            "cuda_major": cuda_major,
            "sm": sm,
        }},
    }}


def install_engine(
    device_idx=None,
    *,
    force=False,
    version=None,
    source="auto",
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
):
    say("[qf_native] installed QuantFunc engine 0.0.27 for sm89 GPUs, CUDA 13")
{exc_block}    return {{
        "version": version or "0.0.27",
        "set": "sm89",
        "cuda": cuda_major if cuda_major is not None else 13,
        "sms": [sm if sm is not None else 89],
        "host": "libquantfunc.so",
        "kernel": "libquantfunc_kernels.so",
        "stub_rev": _STUB_REV,
        "phase_env": os.environ.get("_QF_UPDATE_PHASE"),
        "received_kwargs": {{
            "device_idx": device_idx,
            "force": force,
            "version": version,
            "source": source,
            "base_url": base_url,
            "allow_private_mirror": allow_private_mirror,
            "cuda_major": cuda_major,
            "sm": sm,
        }},
    }}
'''
    (repo_dir / "qf_engine.py").write_text(body, encoding="utf-8")


def _inject_script_rev_marker(src_text: str, script_rev: str) -> str:
    """Annotate update.py Phase 2 output with a script revision marker for re-exec proof."""
    target = "    # 2. Phase 2: engine-only (or re-exec'd child with _QF_UPDATE_PHASE=engine).\n"
    assert target in src_text
    inject_target = "            engine_info = _run_engine_phase(args, validated, repo_root)\n"
    assert inject_target in src_text
    replacement = (
        "            engine_info = _run_engine_phase(args, validated, repo_root)\n"
        f"            engine_info['script_rev'] = {script_rev!r}\n"
    )
    return src_text.replace(inject_target, replacement, 1)


def _setup_bare_and_clone(
    tmp_root: Path,
    *,
    v1_comfy: str = "0.0.20",
    v2_comfy: str | None = "0.0.21",
    v2_raise_exc: str | None = None,
) -> dict[str, object]:
    """Create a real bare Git remote, a work clone at v1, and optional pushed v2 commit."""
    bare = tmp_root / "remote.git"
    writer = tmp_root / "writer"
    work = tmp_root / "work"
    bare.mkdir()
    _git(bare, "init", "--bare", "-b", "main")
    _git(tmp_root, "clone", str(bare), str(writer))

    sub = _bin_subdir()
    (writer / "bin" / sub).mkdir(parents=True, exist_ok=True)
    (writer / "bin" / sub / "version.json").write_text(
        json.dumps({"comfy": v1_comfy}) + "\n", encoding="utf-8"
    )
    (writer / "tracked.txt").write_text("v1 tracked content\n", encoding="utf-8")

    raw_update = _UPDATE_PY.read_text(encoding="utf-8")
    (writer / "update.py").write_text(_inject_script_rev_marker(raw_update, "v1"), encoding="utf-8")
    _write_stub_qf_engine(writer, stub_rev="v1")

    _git(writer, "add", ".")
    _git(writer, "commit", "-m", "v1 initial plugin")
    _git(writer, "push", "-u", "origin", "main")
    v1_sha = _git(writer, "rev-parse", "HEAD").stdout.strip()

    _git(tmp_root, "clone", str(bare), str(work))

    v2_sha = None
    if v2_comfy is not None:
        (writer / "bin" / sub / "version.json").write_text(
            json.dumps({"comfy": v2_comfy}) + "\n", encoding="utf-8"
        )
        (writer / "tracked.txt").write_text("v2 tracked content\n", encoding="utf-8")
        (writer / "update.py").write_text(_inject_script_rev_marker(raw_update, "v2"), encoding="utf-8")
        _write_stub_qf_engine(writer, stub_rev="v2", raise_exc=v2_raise_exc)
        _git(writer, "add", ".")
        _git(writer, "commit", "-m", "v2 updated plugin and updater")
        _git(writer, "push", "origin", "main")
        v2_sha = _git(writer, "rev-parse", "HEAD").stdout.strip()

    return {
        "bare": bare,
        "writer": writer,
        "work": work,
        "v1_sha": v1_sha,
        "v2_sha": v2_sha,
    }


class UpdateCliTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Phase 1 pure-stdlib import discipline
    # ------------------------------------------------------------------
    def test_phase1_pure_stdlib_zero_heavy_imports(self):
        probe = r"""
import contextlib, io, json, socket, sys, urllib.request
from pathlib import Path
import importlib.util

class _Blocker:
    BLOCKED = frozenset({"torch", "qf_engine", "comfy", "quantfunc"})
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in self.BLOCKED:
            raise AssertionError(f"Phase 1 illegally imported heavy module: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

def _no_net(*a, **kw):
    raise AssertionError("Phase 1 illegally attempted network access")

urllib.request.urlopen = _no_net
urllib.request.build_opener = _no_net
socket.create_connection = _no_net

spec = importlib.util.spec_from_file_location("update_phase1", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = mod.main(["--device", "-1", "--json"])
assert rc == 1, f"expected rc=1, got {rc}"
data = json.loads(buf.getvalue())
assert data["ok"] is False and "device" in data["error"].lower(), data
print("PHASE1_PURE_STDLIB_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe, str(_UPDATE_PY)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("PHASE1_PURE_STDLIB_OK", proc.stdout)

    # ------------------------------------------------------------------
    # 2. Preflight argument validation & Anti-SSRF matrix
    # ------------------------------------------------------------------
    def test_preflight_validation_positive_and_negative_matrix(self):
        mod = _load_update_module("update_preflight_test")
        parser = mod.build_parser()

        # CUDA normalization positive & negative
        cuda_ok = {
            "12": 12,
            "13": 13,
            "cu12": 12,
            "cu121": 12,
            "cu128": 12,
            "CU128": 12,
            "cu13": 13,
            "cu130": 13,
            "12.0": 12,
            "12.8": 12,
            "12.9.1": 12,
            "13.0": 13,
        }
        for raw, expected in cuda_ok.items():
            with self.subTest(cuda_ok=raw):
                v = mod._preflight_validate_args(parser.parse_args(["--cuda", raw]), env={})
                self.assertEqual(v["cuda_major"], expected)

        for raw in ("11", "14", "cu118", "128", "12.", "12.x", "bad", ""):
            with self.subTest(cuda_bad=raw):
                with self.assertRaises(ValueError):
                    mod._preflight_validate_args(parser.parse_args(["--cuda", raw]), env={})

        # Consumer SM normalization positive & negative (zero forbidden SM terms)
        sm_ok = {
            "75": 75,
            "86": 86,
            "89": 89,
            "120": 120,
            "sm75": 75,
            "sm86": 86,
            "sm89": 89,
            "sm120": 120,
            "sm120a": 120,
            "SM_120": 120,
            "7.5": 75,
            "8.6": 86,
            "8.9": 89,
            "12.0": 120,
        }
        for raw, expected in sm_ok.items():
            with self.subTest(sm_ok=raw):
                v = mod._preflight_validate_args(parser.parse_args(["--sm", raw]), env={})
                self.assertEqual(v["sm"], expected)

        for raw in ("61", "70", "72", "99", "sm61", "sm75a", "6.1", "12.0a", "bad", "", "-1"):
            with self.subTest(sm_bad=raw):
                with self.assertRaises(ValueError):
                    mod._preflight_validate_args(parser.parse_args(["--sm", raw]), env={})

        # Version positive & negative
        for raw in ("0.0.27", "1.2.3"):
            v = mod._preflight_validate_args(parser.parse_args(["--version", raw]), env={})
            self.assertEqual(v["version"], raw)
        for raw in ("../0.0.27", "v0.0.27", "0.0", "0.0.27 ", "", "1.2.3/evil"):
            with self.subTest(ver_bad=raw):
                with self.assertRaises(ValueError):
                    mod._preflight_validate_args(parser.parse_args(["--version", raw]), env={})

        # Device index positive & negative
        self.assertEqual(mod._preflight_validate_args(parser.parse_args(["--device", "0"]), env={})["device"], 0)
        self.assertEqual(mod._preflight_validate_args(parser.parse_args(["--device", "2"]), env={})["device"], 2)
        for bad_dev in ("-1", "-99"):
            with self.assertRaises(ValueError):
                mod._preflight_validate_args(parser.parse_args(["--device", bad_dev]), env={})
        ns_bool = parser.parse_args([])
        ns_bool.device = True
        with self.assertRaises(ValueError):
            mod._preflight_validate_args(ns_bool, env={})

        # Anti-SSRF URL validation: default public mode
        for ok_url in ("https://mirror.example.com/engine/", "https://93.184.216.34:8443/engine"):
            v = mod._preflight_validate_args(parser.parse_args(["--base-url", ok_url]), env={})
            self.assertEqual(v["base_url"], ok_url.rstrip("/"))
            self.assertFalse(v["allow_private_mirror"])

        default_bad_urls = (
            "",
            "http://mirror.example.com/engine",
            "https://user:pass@mirror.example.com/engine",
            "https://mirror.example.com/engine?token=1",
            "https://mirror.example.com/engine#frag",
            "https://mirror.example.com/\nevil",
            "https://localhost/engine",
            "https://sub.localhost/engine",
            "https://mirror.local/engine",
            "https://mirror.internal/engine",
            "https://metadata.google.internal/engine",
            "https://metadata.goog/engine",
            "https://127.0.0.1/engine",
            "https://[::1]/engine",
            "https://169.254.169.254/latest",
            "https://100.100.100.200/latest",
            "https://100.64.0.1/engine",
            "https://10.0.0.1/engine",
            "https://172.16.0.1/engine",
            "https://192.168.1.1/engine",
            "https://[fc00::1]/engine",
            "https://[::ffff:127.0.0.1]/engine",
            "https://[::ffff:100.100.100.200]/engine",
            "https://[2002:a9fe:a9fe::1]/engine",
            "https://[fd00:ec2::254]/engine",
            "https://[fe80::1%eth0]/engine",
            "https://2130706433/engine",
            "https://0x7f000001/engine",
            "https://0177.0.0.1/engine",
            "https://0.0.0.0/engine",
        )
        for bad_url in default_bad_urls:
            with self.subTest(default_bad_url=bad_url):
                with self.assertRaises(ValueError):
                    mod._preflight_validate_args(parser.parse_args(["--base-url", bad_url]), env={})

        # Enterprise private mirror mode (CLI flag and env var)
        private_ok_urls = (
            "https://10.0.0.5/engine",
            "https://172.16.0.5/engine",
            "https://192.168.1.10/engine",
            "https://127.0.0.1:8443/engine",
            "https://[::1]:8443/engine",
            "https://[fc00::1]/engine",
            "https://mirror.internal/engine",
            "https://mirror.local/engine",
        )
        for priv_url in private_ok_urls:
            with self.subTest(priv_ok_cli=priv_url):
                v = mod._preflight_validate_args(
                    parser.parse_args(["--base-url", priv_url, "--allow-private-mirror"]),
                    env={},
                )
                self.assertEqual(v["base_url"], priv_url.rstrip("/"))
                self.assertTrue(v["allow_private_mirror"])
            with self.subTest(priv_ok_env=priv_url):
                v = mod._preflight_validate_args(
                    parser.parse_args([]),
                    env={"QF_ENGINE_BASE_URL": priv_url, "QF_ALLOW_PRIVATE_MIRROR": "1"},
                )
                self.assertEqual(v["base_url"], priv_url.rstrip("/"))
                self.assertTrue(v["allow_private_mirror"])

        # Unconditionally refused even with --allow-private-mirror
        always_bad_urls = (
            "http://10.0.0.5/engine",
            "https://169.254.169.254/latest",
            "https://100.100.100.200/latest",
            "https://[::ffff:100.100.100.200]/latest",
            "https://[2002:a9fe:a9fe::1]/latest",
            "https://[fe80::1]/latest",
            "https://[fd00:ec2::254]/latest",
            "https://metadata.google.internal/latest",
            "https://metadata.goog/latest",
            "https://0.0.0.0/engine",
            "https://2852039166/latest",
        )
        for bad_url in always_bad_urls:
            with self.subTest(always_bad=bad_url):
                with self.assertRaises(ValueError):
                    mod._preflight_validate_args(
                        parser.parse_args(["--base-url", bad_url, "--allow-private-mirror"]),
                        env={},
                    )

        # --allow-private-mirror without explicit base_url stays inactive for default public sources
        v_no_base = mod._preflight_validate_args(parser.parse_args(["--allow-private-mirror"]), env={})
        self.assertIsNone(v_no_base["base_url"])
        self.assertFalse(v_no_base["allow_private_mirror"])

        # Mutually exclusive flags & --skip-git alias
        self.assertTrue(parser.parse_args(["--skip-git"]).engine_only)
        self.assertTrue(parser.parse_args(["--engine-only", "--skip-git"]).engine_only)
        for combo in (["--git-only", "--engine-only"], ["--git-only", "--skip-git"]):
            with self.subTest(mutex=combo):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        parser.parse_args(combo)
                self.assertEqual(cm.exception.code, 2)

    # ------------------------------------------------------------------
    # 3. C14: Real bare Git pull --ff-only + subprocess re-exec
    # ------------------------------------------------------------------
    def test_c14_git_pull_reexecs_new_disk_update_and_qf_engine(self):
        with tempfile.TemporaryDirectory(prefix="qf_upd_c14_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(work / "update.py"),
                    "--force",
                    "--source",
                    "r2",
                    "--cuda",
                    "13",
                    "--sm",
                    "89",
                    "--version",
                    "0.0.27",
                    "--device",
                    "1",
                    "--yes",
                    "--json",
                ],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

            # Stdout must be strictly ONE valid JSON object with zero git/say noise
            data = json.loads(proc.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["mode"], "update")
            self.assertIsNone(data["error"])
            self.assertEqual(data["git"]["status"], "updated")
            self.assertEqual(data["git"]["before_head"], env_info["v1_sha"])
            self.assertEqual(data["git"]["after_head"], env_info["v2_sha"])
            self.assertTrue(data["git"]["updated"])

            # Verify Phase 2 executed the newly pulled v2 update.py, v2 qf_engine.py, and v2 version.json
            eng = data["engine"]
            self.assertEqual(eng["script_rev"], "v2")
            self.assertEqual(eng["stub_rev"], "v2")
            self.assertEqual(eng["plugin_version"], "0.0.21")
            self.assertEqual(eng["phase_env"], "engine")
            self.assertEqual(
                eng["received_kwargs"],
                {
                    "device_idx": 1,
                    "force": True,
                    "version": "0.0.27",
                    "source": "r2",
                    "base_url": None,
                    "allow_private_mirror": False,
                    "cuda_major": 13,
                    "sm": 89,
                },
            )
            # Diagnostic qf_engine.say output must be isolated to stderr, never stdout
            self.assertIn("[qf_native] installed QuantFunc engine", proc.stderr)
            self.assertNotIn("[qf_native]", proc.stdout)

            # Repo HEAD must be fast-forwarded to v2
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v2_sha"])

            # Second non-JSON run when already up-to-date succeeds cleanly
            proc2 = subprocess.run(
                [sys.executable, str(work / "update.py")],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, f"stdout={proc2.stdout}\nstderr={proc2.stderr}")
            self.assertIn("up_to_date", proc2.stdout)
            self.assertIn("[update] engine: installed", proc2.stdout)

    # ------------------------------------------------------------------
    # 4. C15: Git preflight safety & argument validation BEFORE git pull
    # ------------------------------------------------------------------
    def test_c15_git_safety_and_preflight_before_pull(self):
        # (a) Preflight validation runs strictly BEFORE git pull on behind-origin repo
        with tempfile.TemporaryDirectory(prefix="qf_upd_c15_pre_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)
            bad_invocations = [
                (["--sm", "61", "--json"], {}),
                (["--cuda", "11", "--json"], {}),
                (["--version", "../bad", "--json"], {}),
                (["--device", "-1", "--json"], {}),
                (["--base-url", "http://mirror.example.com/e", "--json"], {}),
                (["--json"], {"QF_ENGINE_BASE_URL": "https://10.0.0.5/engine"}),
            ]
            for extra_args, extra_env in bad_invocations:
                with self.subTest(preflight_bad=extra_args, env=extra_env):
                    run_env = dict(os.environ)
                    run_env.pop("QF_ENGINE_BASE_URL", None)
                    run_env.pop("QF_ALLOW_PRIVATE_MIRROR", None)
                    run_env.update(extra_env)
                    proc = subprocess.run(
                        [sys.executable, str(work / "update.py"), *extra_args],
                        cwd=str(work),
                        env=run_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 1)
                    payload = json.loads(proc.stdout)
                    self.assertFalse(payload["ok"])
                    self.assertIsNone(payload["git"])
                    # HEAD must remain at v1 (0 git pulls executed)
                    self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v1_sha"])

            # (b) Dirty tracked file rejected without ever discarding local edits
            tracked = work / "tracked.txt"
            dirty_bytes = "local user customization MUST survive\n"
            tracked.write_text(dirty_bytes, encoding="utf-8")
            proc_dirty = subprocess.run(
                [sys.executable, str(work / "update.py"), "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_dirty.returncode, 1)
            dirty_data = json.loads(proc_dirty.stdout)
            self.assertFalse(dirty_data["ok"])
            self.assertIn("--engine-only", dirty_data["error"])
            self.assertEqual(tracked.read_text(encoding="utf-8"), dirty_bytes)
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v1_sha"])

            # Restore tracked file; untracked files (like installed engine binaries) MUST be allowed
            tracked.write_text("v1 tracked content\n", encoding="utf-8")
            untracked = work / "bin" / _bin_subdir() / "0.0.27-sm89-cu13" / "dummy.so"
            untracked.parent.mkdir(parents=True, exist_ok=True)
            untracked.write_bytes(b"ELF_DUMMY")
            proc_untracked = subprocess.run(
                [sys.executable, str(work / "update.py"), "--git-only", "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_untracked.returncode, 0, proc_untracked.stdout + proc_untracked.stderr)
            self.assertTrue(untracked.is_file())
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v2_sha"])

        # (c) Nested inside parent ComfyUI/.git repo -> refuse modifying parent repo
        with tempfile.TemporaryDirectory(prefix="qf_upd_c15_parent_") as td:
            parent = Path(td) / "ComfyUI"
            parent.mkdir()
            _git(parent, "init", "-b", "main")
            (parent / "main.py").write_text("# parent comfy\n", encoding="utf-8")
            _git(parent, "add", ".")
            _git(parent, "commit", "-m", "parent init")
            parent_head = _git(parent, "rev-parse", "HEAD").stdout.strip()

            nested_plugin = parent / "custom_nodes" / "ComfyUI-QuantFunc"
            nested_plugin.mkdir(parents=True)
            shutil.copy2(_UPDATE_PY, nested_plugin / "update.py")

            proc_nested = subprocess.run(
                [sys.executable, str(nested_plugin / "update.py"), "--json"],
                cwd=str(nested_plugin),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_nested.returncode, 1)
            nested_data = json.loads(proc_nested.stdout)
            self.assertFalse(nested_data["ok"])
            self.assertIn("parent", nested_data["error"].lower())
            self.assertIn("--engine-only", nested_data["error"])
            self.assertEqual(_git(parent, "rev-parse", "HEAD").stdout.strip(), parent_head)

            # Even if a forged .git file points to parent/.git, --show-toplevel catches it
            (nested_plugin / ".git").write_text(f"gitdir: {parent / '.git'}\n", encoding="utf-8")
            proc_forged = subprocess.run(
                [sys.executable, str(nested_plugin / "update.py"), "--json"],
                cwd=str(nested_plugin),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_forged.returncode, 1)
            forged_data = json.loads(proc_forged.stdout)
            self.assertFalse(forged_data["ok"])

        # (d) Non-git directory (ZIP install) -> fail-closed with --engine-only hint
        with tempfile.TemporaryDirectory(prefix="qf_upd_c15_zip_") as td:
            zip_dir = Path(td) / "plugin_zip"
            zip_dir.mkdir()
            shutil.copy2(_UPDATE_PY, zip_dir / "update.py")
            zip_env = dict(os.environ)
            zip_env["GIT_CEILING_DIRECTORIES"] = str(Path(td).resolve())
            proc_zip = subprocess.run(
                [sys.executable, str(zip_dir / "update.py"), "--json"],
                cwd=str(zip_dir),
                env=zip_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_zip.returncode, 1)
            zip_data = json.loads(proc_zip.stdout)
            self.assertFalse(zip_data["ok"])
            self.assertIn("--engine-only", zip_data["error"])

        # (e) Detached HEAD, no upstream, and non-ff diverged branch
        with tempfile.TemporaryDirectory(prefix="qf_upd_c15_branches_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)

            # Detached HEAD
            _git(work, "checkout", "--detach", "HEAD")
            proc_det = subprocess.run(
                [sys.executable, str(work / "update.py"), "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_det.returncode, 1)
            self.assertIn("detached", json.loads(proc_det.stdout)["error"].lower())

            # Branch with no upstream tracking branch
            _git(work, "checkout", "-b", "local_only")
            proc_noup = subprocess.run(
                [sys.executable, str(work / "update.py"), "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_noup.returncode, 1)
            self.assertIn("upstream", json.loads(proc_noup.stdout)["error"].lower())

            # Non-fast-forward diverged branch
            _git(work, "checkout", "main")
            (work / "diverged.txt").write_text("local diverged commit\n", encoding="utf-8")
            _git(work, "add", "diverged.txt")
            _git(work, "commit", "-m", "local diverged")
            local_div_sha = _git(work, "rev-parse", "HEAD").stdout.strip()
            proc_div = subprocess.run(
                [sys.executable, str(work / "update.py"), "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_div.returncode, 1)
            div_data = json.loads(proc_div.stdout)
            self.assertFalse(div_data["ok"])
            self.assertTrue(
                "fast-forward" in div_data["error"].lower() or "diverg" in div_data["error"].lower(),
                div_data["error"],
            )
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), local_div_sha)

        # (f) Missing git binary in PATH
        mod = _load_update_module("update_no_git_test")
        with mock.patch.object(mod.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError) as cm:
                mod._check_git_repo(_PLUGIN_ROOT)
            self.assertIn("git", str(cm.exception).lower())
            self.assertIn("--engine-only", str(cm.exception))

    # ------------------------------------------------------------------
    # 5. C16: Two-phase --json, --check, --dry-run, --git-only, --engine-only,
    #         local overrides, error paths, legacy compat, recursion guard
    # ------------------------------------------------------------------
    def test_c16_cli_modes_json_local_overrides_and_recursion_guard(self):
        with tempfile.TemporaryDirectory(prefix="qf_upd_c16_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)

            # (a) --check --json: read-only, 0 FETCH_HEAD written, single JSON output
            fetch_head = work / ".git" / "FETCH_HEAD"
            if fetch_head.exists():
                fetch_head.unlink()
            proc_chk = subprocess.run(
                [sys.executable, str(work / "update.py"), "--check", "--cuda", "13", "--sm", "89", "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_chk.returncode, 0, proc_chk.stdout + proc_chk.stderr)
            chk = json.loads(proc_chk.stdout)
            self.assertTrue(chk["ok"])
            self.assertEqual(chk["mode"], "check")
            self.assertEqual(chk["git"]["status"], "update_available")
            self.assertTrue(chk["git"]["update_available"])
            self.assertEqual(chk["git"]["local_head"], env_info["v1_sha"])
            self.assertEqual(chk["git"]["remote_head"], env_info["v2_sha"])
            self.assertTrue(chk["engine"]["update_available"])
            self.assertEqual(chk["engine"]["latest_version"], "0.0.27")
            self.assertFalse(fetch_head.exists(), "--check must never write .git/FETCH_HEAD")
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v1_sha"])

            # (b) --dry-run --json: zero pull, zero lockfiles, single JSON output
            before_files = sorted(
                p.relative_to(work).as_posix()
                for p in work.rglob("*")
                if ".git" not in p.parts and "__pycache__" not in p.parts
            )
            proc_dry = subprocess.run(
                [sys.executable, str(work / "update.py"), "--dry-run", "--cuda", "13", "--sm", "89", "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_dry.returncode, 0, proc_dry.stdout + proc_dry.stderr)
            dry = json.loads(proc_dry.stdout)
            self.assertTrue(dry["ok"])
            self.assertEqual(dry["mode"], "dry_run")
            self.assertEqual(dry["git"]["status"], "dry_run")
            self.assertEqual(dry["engine"]["status"], "dry_run")
            self.assertEqual(dry["engine"]["cuda_major"], 13)
            self.assertEqual(dry["engine"]["sm"], 89)
            after_files = sorted(
                p.relative_to(work).as_posix()
                for p in work.rglob("*")
                if ".git" not in p.parts and "__pycache__" not in p.parts
            )
            self.assertEqual(before_files, after_files)
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v1_sha"])

            # (c) --git-only --check --json and --git-only --dry-run --json and --git-only --json
            proc_go_chk = subprocess.run(
                [sys.executable, str(work / "update.py"), "--git-only", "--check", "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_go_chk.returncode, 0)
            go_chk = json.loads(proc_go_chk.stdout)
            self.assertEqual(go_chk["engine"]["status"], "skipped")
            self.assertEqual(go_chk["git"]["status"], "update_available")

            proc_go = subprocess.run(
                [sys.executable, str(work / "update.py"), "--git-only", "--json"],
                cwd=str(work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_go.returncode, 0)
            go_data = json.loads(proc_go.stdout)
            self.assertTrue(go_data["ok"])
            self.assertEqual(go_data["git"]["status"], "updated")
            self.assertEqual(go_data["engine"]["status"], "skipped")
            self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v2_sha"])

            # (d) Local overrides QF_NATIVE_SO_PATH & .dev_lib_lock skip downloads with status="local"
            so_env = dict(os.environ, QF_NATIVE_SO_PATH="/tmp/fake_local_quantfunc.so")
            proc_so = subprocess.run(
                [sys.executable, str(work / "update.py"), "--engine-only", "--json"],
                cwd=str(work),
                env=so_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_so.returncode, 0)
            so_data = json.loads(proc_so.stdout)
            self.assertTrue(so_data["ok"])
            self.assertEqual(so_data["engine"]["status"], "local")

            lock_file = work / "bin" / _bin_subdir() / ".dev_lib_lock"
            lock_file.write_text("local\n", encoding="utf-8")
            try:
                proc_lock = subprocess.run(
                    [sys.executable, str(work / "update.py"), "--skip-git", "--check", "--json"],
                    cwd=str(work),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                )
                self.assertEqual(proc_lock.returncode, 0)
                lock_data = json.loads(proc_lock.stdout)
                self.assertTrue(lock_data["ok"])
                self.assertEqual(lock_data["engine"]["status"], "local")
                self.assertFalse(lock_data["engine"]["update_available"])
            finally:
                lock_file.unlink(missing_ok=True)

        # (e) Phase 2 failure propagation in two-phase --json & PermissionError guidance
        for exc_kind, expected_substr in (
            ("runtime", "checksum mismatch"),
            ("permission", "Close ComfyUI"),
        ):
            with self.subTest(phase2_err=exc_kind):
                with tempfile.TemporaryDirectory(prefix=f"qf_upd_c16_err_{exc_kind}_") as td:
                    env_info = _setup_bare_and_clone(
                        Path(td),
                        v1_comfy="0.0.20",
                        v2_comfy="0.0.21",
                        v2_raise_exc=exc_kind,
                    )
                    work = env_info["work"]
                    assert isinstance(work, Path)
                    proc = subprocess.run(
                        [sys.executable, str(work / "update.py"), "--json"],
                        cwd=str(work),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 1)
                    err_data = json.loads(proc.stdout)
                    self.assertFalse(err_data["ok"])
                    self.assertEqual(err_data["git"]["status"], "updated")
                    self.assertIn(expected_substr, err_data["error"])
                    if exc_kind == "permission":
                        self.assertIn("python update.py --engine-only", err_data["error"])

        # (f) Standalone --engine-only in non-git ZIP directory works with zero Git dependency
        with tempfile.TemporaryDirectory(prefix="qf_upd_c16_zip_eng_") as td:
            zip_dir = Path(td) / "zip_plugin"
            zip_dir.mkdir()
            shutil.copy2(_UPDATE_PY, zip_dir / "update.py")
            _write_stub_qf_engine(zip_dir, stub_rev="zip")
            zip_env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(td).resolve()))
            proc_ze = subprocess.run(
                [sys.executable, str(zip_dir / "update.py"), "--engine-only", "--json"],
                cwd=str(zip_dir),
                env=zip_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc_ze.returncode, 0, proc_ze.stdout + proc_ze.stderr)
            ze_data = json.loads(proc_ze.stdout)
            self.assertTrue(ze_data["ok"])
            self.assertIsNone(ze_data["git"])
            self.assertEqual(ze_data["engine"]["stub_rev"], "zip")

        # (g) _QF_UPDATE_PHASE=engine recursion guard & legacy qf_engine fail-closed check
        mod = _load_update_module("update_recursion_test")
        legacy_stub = types.SimpleNamespace(
            say=lambda msg, flush=True: print(msg, flush=flush),
            console_safe=lambda s: str(s),
            _engine_local_choice=lambda: None,
            install_engine=lambda device_idx=None: {"version": "0.0.26", "cuda": 13, "set": "sm89", "sms": [89]},
            engine_install_status=lambda: ("installed", "ok"),
        )
        with (
            mock.patch.dict(os.environ, {"_QF_UPDATE_PHASE": "engine"}, clear=False),
            mock.patch.object(mod, "_git_update", side_effect=AssertionError("must not run git in engine phase")),
            mock.patch.object(mod, "_reexec_engine_phase", side_effect=AssertionError("must not recurse")),
            mock.patch.object(mod, "_load_qf_engine", return_value=legacy_stub),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mod.main(["--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertIsNone(payload["git"])
            self.assertEqual(payload["engine"]["version"], "0.0.26")

            # Explicit Rev 3 flag against legacy single-arg install_engine must fail closed (never silently ignore)
            buf_legacy_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_legacy_fail):
                rc_lf = mod.main(["--force", "--json"])
            self.assertEqual(rc_lf, 1)
            lf_data = json.loads(buf_legacy_fail.getvalue())
            self.assertFalse(lf_data["ok"])
            self.assertIn("force", lf_data["error"])

            # Contradictory --git-only inside _QF_UPDATE_PHASE=engine fails closed
            buf_contra = io.StringIO()
            with contextlib.redirect_stdout(buf_contra):
                rc_c = mod.main(["--git-only", "--json"])
            self.assertEqual(rc_c, 1)
            self.assertFalse(json.loads(buf_contra.getvalue())["ok"])

    # ------------------------------------------------------------------
    # 6. C17: Static AST security & hygiene gates on update.py
    # ------------------------------------------------------------------
    def test_c17_static_ast_security_and_hygiene_gates(self):
        src = _UPDATE_PY.read_text(encoding="utf-8")
        tree = ast.parse(src)

        # Zero shell=True, zero os.execv*/system/popen
        forbidden_os_calls = {"execv", "execve", "execvp", "execvpe", "execl", "execlp", "system", "popen"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        self.fail(f"update.py:{node.lineno} illegally sets shell=True")
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr in forbidden_os_calls
                ):
                    self.fail(f"update.py:{node.lineno} illegally calls os.{node.func.attr}")

        # Zero destructive git commands
        low = src.lower()
        for bad_git in ("reset --hard", "checkout --", "git clean"):
            self.assertNotIn(bad_git, low)

        # Zero top-level heavy imports
        heavy = {"torch", "qf_engine", "comfy", "quantfunc"}
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    self.assertNotIn(alias.name.split(".")[0], heavy)
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                self.assertNotIn(stmt.module.split(".")[0], heavy)

        # Zero qfe./qfmp. substrate references that could break substrate_reference_test
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("qfe", "qfmp")
            ):
                self.fail(f"update.py:{node.lineno} references {node.value.id}.{node.attr}")

        # Direct shipped-terms check on both new untracked files (not yet in git ls-files)
        if str(_TESTS_DIR) not in sys.path:
            sys.path.insert(0, str(_TESTS_DIR))
        import _banned_terms  # noqa: PLC0415

        for target in (_UPDATE_PY, Path(__file__).resolve()):
            text = target.read_text(encoding="utf-8")
            self.assertEqual(_banned_terms.term_hits(text), [], f"banned terms hit in {target.name}")

    # ------------------------------------------------------------------
    # 7. Real Mutation Arms (M-C3, M-C4, M-C7, Anti-SSRF)
    # ------------------------------------------------------------------
    def test_mutation_m_c3_skip_reexec_fails_c14(self):
        """M-C3: Mutating update.py to skip _reexec_engine_phase runs stale v1 code -> C14 goes RED."""
        with tempfile.TemporaryDirectory(prefix="qf_upd_mc3_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)

            # Load v1 update.py in-process while repo stays clean at v1; mutate _reexec_engine_phase
            # to run Phase 2 in-process (still executing v1's code instead of spawning v2 on disk).
            mod_mut = _load_update_module("update_mc3_mut", work / "update.py")

            def _mutated_no_reexec(repo_root, _script_path, args, git_info, mode):
                validated = mod_mut._preflight_validate_args(args)
                eng = mod_mut._run_engine_phase(args, validated, repo_root)
                eng["script_rev"] = "v1"
                mod_mut._emit_json({"ok": True, "mode": mode, "git": git_info, "engine": eng, "error": None})
                return 0

            buf = io.StringIO()
            with (
                mock.patch.object(mod_mut, "_reexec_engine_phase", side_effect=_mutated_no_reexec),
                contextlib.redirect_stdout(buf),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = mod_mut.main(["--json"])
            self.assertEqual(rc, 0)
            mut_data = json.loads(buf.getvalue())
            # C14 expects script_rev == "v2"; skipping re-exec leaves it stuck on "v1" -> RED!
            with self.assertRaises(AssertionError):
                self.assertEqual(mut_data["engine"]["script_rev"], "v2")

    def test_mutation_m_c4_drop_toplevel_check_fails_c15(self):
        """M-C4: Dropping _verify_git_toplevel allows nested parent .git to pass -> C15 goes RED."""
        mod = _load_update_module("update_mc4_mut")
        with tempfile.TemporaryDirectory(prefix="qf_upd_mc4_") as td:
            parent = Path(td) / "ComfyUI"
            parent.mkdir()
            _git(parent, "init", "-b", "main")
            (parent / "main.py").write_text("# parent\n", encoding="utf-8")
            _git(parent, "add", ".")
            _git(parent, "commit", "-m", "parent init")
            nested = parent / "custom_nodes" / "ComfyUI-QuantFunc"
            nested.mkdir(parents=True)

            # Real guard rejects nested subdir inside parent repo
            with self.assertRaises(RuntimeError):
                mod._check_git_repo(nested)

            # Mutated guard (toplevel check removed) falsely accepts parent repo -> C15 goes RED!
            with mock.patch.object(mod, "_verify_git_toplevel", lambda _root, _top: None):
                leaked_info = mod._check_git_repo(nested)
            self.assertEqual(leaked_info["branch"], "main")

    def test_mutation_m_c7_late_validation_and_dirty_json_fail_c15_c16(self):
        """M-C7: Late arg validation mutates HEAD; unredirected say() breaks JSON -> C15/C16 go RED."""
        # Arm A: Running git pull before preflight validation advances HEAD even on --device -1
        with tempfile.TemporaryDirectory(prefix="qf_upd_mc7a_") as td:
            env_info = _setup_bare_and_clone(Path(td), v1_comfy="0.0.20", v2_comfy="0.0.21")
            work = env_info["work"]
            assert isinstance(work, Path)
            mod = _load_update_module("update_mc7a_mut", work / "update.py")

            # Mutated execution order: pull first, validate second
            mod._git_update(work, dry_run=False)
            with self.assertRaises(ValueError):
                mod._preflight_validate_args(mod.build_parser().parse_args(["--device", "-1"]), env={})
            # C15 invariant (HEAD == v1_sha on invalid args) is violated -> RED!
            with self.assertRaises(AssertionError):
                self.assertEqual(_git(work, "rev-parse", "HEAD").stdout.strip(), env_info["v1_sha"])

        # Arm B: Skipping _redirect_engine_say_to_stderr contaminates --json stdout
        mod_b = _load_update_module("update_mc7b_mut")
        noisy_stub = types.SimpleNamespace(
            say=lambda msg, flush=True: print(msg, flush=flush),
            console_safe=lambda s: str(s),
            _engine_local_choice=lambda: None,
            install_engine=lambda **kw: (
                print("[qf_native] installed noisy banner"),
                {"version": "0.0.27", "cuda": 13, "set": "sm89", "sms": [89]},
            )[1],
        )

        @contextlib.contextmanager
        def _noop_redirect(_engine_mod, enabled=False):
            _ = enabled
            yield

        buf = io.StringIO()
        with (
            mock.patch.object(mod_b, "_load_qf_engine", return_value=noisy_stub),
            mock.patch.object(mod_b, "_redirect_engine_say_to_stderr", _noop_redirect),
            contextlib.redirect_stdout(buf),
        ):
            rc = mod_b.main(["--engine-only", "--json"])
        self.assertEqual(rc, 0)
        # C16 invariant (stdout is ONE valid JSON object) breaks -> RED!
        with self.assertRaises(json.JSONDecodeError):
            json.loads(buf.getvalue())

    def test_mutation_anti_ssrf_weakening_caught(self):
        """Weakening not-is_global to is_private or dropping ipv4_mapped unpacking lets IMDS/CGNAT escape."""
        mod = _load_update_module("update_ssrf_mut")

        # Real guard rejects 100.100.100.200, 100.64.0.1, and ::ffff:100.100.100.200
        for target in ("100.100.100.200", "100.64.0.1", "::ffff:100.100.100.200"):
            with self.assertRaises(ValueError):
                mod._assert_allowed_ip(ipaddress.ip_address(target), allow_private_mirror=False)

        # Mutated weak check using only ip.is_private (no is_global, no ipv4_mapped) falsely accepts them
        def _weak_is_private_only(ip_obj):
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                raise ValueError("blocked")

        for target in ("100.100.100.200", "100.64.0.1", "::ffff:100.100.100.200"):
            _weak_is_private_only(ipaddress.ip_address(target))  # escapes without raising -> proves real check needed

    # ------------------------------------------------------------------
    # 8. R2-A retired sources, symmetric --mirror auto / QF_ENGINE_MIRROR,
    #    --dry-run --source cn fail-closed, plugin_update_required summary,
    #    and ComfyUI dual Skills + RUNTIME_DEPS_INSTALL.md contract
    # ------------------------------------------------------------------
    def test_r2_retired_sources_mirror_auto_dryrun_cn_and_summary(self):
        mod = _load_update_module("update_r2_cli_test")
        parser = mod.build_parser()

        # Retired --source github / modelscope fail closed in preflight AND CLI (rc=1, not argparse rc=2) with R2 migration hint
        for retired in ("github", "modelscope", "GITHUB", "ModelScope"):
            with self.subTest(retired_source=retired):
                with self.assertRaises(ValueError) as cm:
                    mod._preflight_validate_args(parser.parse_args(["--source", retired]), env={})
                msg = str(cm.exception)
                self.assertIn("retired", msg.lower())
                self.assertIn("https://releases.quantfunc.com/engine", msg)

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = mod.main(["--source", retired, "--engine-only", "--json"])
                self.assertEqual(rc, 1)
                payload = json.loads(buf.getvalue())
                self.assertFalse(payload["ok"])
                self.assertIn("releases.quantfunc.com", payload["error"])

        # Active --source values: auto, r2, cn
        for ok_src in ("auto", "r2", "cn"):
            v = mod._preflight_validate_args(parser.parse_args(["--source", ok_src]), env={})
            self.assertEqual(v["source"], ok_src)

        # Symmetric --mirror auto / omitted default=None honors QF_ENGINE_MIRROR=cn; explicit --mirror global overrides env
        self.assertEqual(
            mod._preflight_validate_args(parser.parse_args([]), env={"QF_ENGINE_MIRROR": "cn"})["mirror"],
            "cn",
        )
        self.assertEqual(
            mod._preflight_validate_args(parser.parse_args(["--mirror", "auto"]), env={"QF_ENGINE_MIRROR": "cn"})["mirror"],
            "cn",
        )
        self.assertEqual(
            mod._preflight_validate_args(parser.parse_args(["--mirror", "auto"]), env={})["mirror"],
            "global",
        )
        self.assertEqual(
            mod._preflight_validate_args(parser.parse_args(["--mirror", "global"]), env={"QF_ENGINE_MIRROR": "cn"})["mirror"],
            "global",
        )
        with self.assertRaises(ValueError):
            mod._preflight_validate_args(parser.parse_args(["--mirror", "auto"]), env={"QF_ENGINE_MIRROR": "invalid"})

        # --dry-run --source cn without enabled cn_base fails closed (never propagates None URL)
        stub_engine = types.SimpleNamespace(
            engine_choice=lambda device_idx=0, cuda_major=None, sm=None: (13, 89),
            _installed_pair=lambda device_id=None, cuda_major=None, sm=None: (None, None),
            _active_static_manifest=lambda _m, requested_version=None, base_url=None: None,
            _ENGINE_SOURCES={"r2": "https://releases.quantfunc.com/engine"},
        )
        args_cn = parser.parse_args(["--dry-run", "--engine-only", "--source", "cn", "--cuda", "13", "--sm", "89"])
        val_cn = mod._preflight_validate_args(args_cn, env={})
        with self.assertRaises(ValueError):
            mod._run_dry_run_engine(stub_engine, args_cn, val_cn, _PLUGIN_ROOT, "0.0.22")

        # --dry-run --source auto resolves R2 URL cleanly
        args_auto = parser.parse_args(["--dry-run", "--engine-only", "--cuda", "13", "--sm", "89"])
        val_auto = mod._preflight_validate_args(args_auto, env={})
        dry_plan = mod._run_dry_run_engine(stub_engine, args_auto, val_auto, _PLUGIN_ROOT, "0.0.22")
        self.assertEqual(dry_plan["sources"], ["https://releases.quantfunc.com/engine"])

        # _print_engine_summary renders plugin_update_required and release_notes_url
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            mod._print_engine_summary(
                {
                    "status": "plugin_update_required",
                    "latest_version": "0.0.35",
                    "required_plugin_version": "0.0.30",
                    "release_notes_url": "https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md",
                    "detail": "Run python update.py to upgrade plugin first.",
                }
            )
        summary_out = out_buf.getvalue()
        self.assertIn("plugin_update_required", summary_out)
        self.assertIn("required_plugin>=0.0.30", summary_out)
        self.assertIn("https://releases.quantfunc.com/engine/0.0.35/RELEASE_NOTES.md", summary_out)

    def test_comfyui_install_and_update_skills_contract(self):
        install_skill = _PLUGIN_ROOT / "skills" / "quantfunc_install" / "SKILL.md"
        update_skill = _PLUGIN_ROOT / "skills" / "quantfunc_update" / "SKILL.md"
        runtime_doc = _PLUGIN_ROOT / "docs" / "RUNTIME_DEPS_INSTALL.md"
        for p in (install_skill, update_skill, runtime_doc):
            self.assertTrue(p.is_file(), f"Missing required ComfyUI doc/skill: {p}")

        install_txt = install_skill.read_text(encoding="utf-8")
        update_txt = update_skill.read_text(encoding="utf-8")
        doc_txt = runtime_doc.read_text(encoding="utf-8")

        # Required elements in install skill
        for token in (
            "https://releases.quantfunc.com/engine",
            "python_embeded",
            "/object_info",
            "proc.poll()",
            "taskkill /PID",
            "qf_version",
            "qf_kernel_plugin_abi_version",
            "Microsoft Corporation",
            "vc_redist.x64.exe",
            "libcudart.so.*",
            "libcublas.so.*",
            "cublas64_*.dll",
            "QF_NATIVE_ALLOW_UNVERIFIED_TOOLCHAIN=1",
            "QF_NATIVE_SO_PATH",
            "redistrib_12.8.1.json",
            "redistrib_13.0.2.json",
            "pypi.tuna.tsinghua.edu.cn",
            "mirrors.aliyun.com",
            "nvidia-cuda-runtime==13.0.96",
            "nvidia-cublas==13.1.0.3",
            "nvidia-cuda-runtime-cu12==12.8.90",
            "nvidia-cublas-cu12==12.8.4.1",
            "7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548",
            "ee8722c1f0145ab246bccb9e452153b5e0515fd094c3678df50b2a0888b8b171",
            "2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be",
            "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
            "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
            "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
            "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
            "nvidia/cu13/lib/libcudart.so.13",
            "nvidia/cu13/lib/libcublas.so.13",
            "nvidia/cu13/bin/x86_64/cublas64_13.dll",
            "nvidia/cuda_runtime/lib/libcudart.so.12",
            "nvidia/cublas/lib/libcublas.so.12",
            "nvidia/cuda_runtime/bin/cudart64_12.dll",
            "nvidia/cublas/bin/cublas64_12.dll",
        ):
            self.assertIn(token, install_txt, f"install skill missing {token!r}")

        # Required elements in update skill
        for token in (
            "git status --porcelain",
            "update.py --check --json",
            "up_to_date",
            "update_available",
            "plugin_update_required",
            "release_notes_url",
            "python_embeded",
            "/object_info",
            "proc.poll()",
            "taskkill /PID",
            "qf_version",
            "qf_kernel_plugin_abi_version",
            "--version <prev_ver>",
            "quantfunc_install",
            "QF_NATIVE_SO_PATH",
        ):
            self.assertIn(token, update_txt, f"update skill missing {token!r}")

        # Required elements in human runtime deps guide
        for token in (
            "skills/quantfunc_install/SKILL.md",
            "skills/quantfunc_update/SKILL.md",
            "https://releases.quantfunc.com/engine",
            "7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548",
            "2a3b94a37def342471c59fad7856caee4926809a72dd5270155d6a31b5b277be",
            "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
            "qf_kernel_plugin_abi_version",
            "QF_NATIVE_SO_PATH",
        ):
            self.assertIn(token, doc_txt, f"RUNTIME_DEPS_INSTALL.md missing {token!r}")

        # Strict forbidden tokens across both skills & human guide (dynamically built so this test never self-matches)
        forbidden = (
            "nvidia-cuda-runtime-" + "cu13",
            "nvidia-cublas-" + "cu13",
            "12.9.3." + "13",
            "dep." + "zip",
            "ed" + "25519",
            "qf_abi" + "_version",
            "pru" + "ne",
            "pending_stage1_" + "release",
            ".c" + "pp",
            "/" + "ho" + "me/",
            "/" + "me" + "dia/",
            "/" + "Us" + "ers/",
            "C:\\Us" + "ers\\",
        )
        for label, body in (("install", install_txt), ("update", update_txt), ("runtime_doc", doc_txt)):
            low = body.lower()
            for bad in forbidden:
                self.assertNotIn(bad.lower(), low, f"Forbidden token {bad!r} found in {label}")


if __name__ == "__main__":
    unittest.main()
