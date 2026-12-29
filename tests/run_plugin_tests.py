#!/usr/bin/env python3
"""Single run entry point for the qf_native plugin's death-rule and contract tests.

CONTRACT:
  * ENUMERATES the tests (glob tests/test_*.py + *_test.py + *_completeness.py -- NOT a
    hardcoded list, so any NEW test file is picked up automatically; this runner excluded);
  * per-child exit convention: 0=pass, 1(or any other)=fail, 77=skip (automake SKIP);
  * ANY child failing -> the runner exits NON-ZERO (1);
  * counts + REPORTS in-test '[SKIP]' arm count AND skipped files;
  * `--strict`: makes ANY SKIP/skipped-arm a FAIL (full-env CI);
  * `--allow-skip-only <csv>`: fail-closed (rc=1) if ANY file outside the exact comma-separated
    allowlist exits 77 or emits any [SKIP] / pytest skipped / unittest skipped= count;
  * `--skip-no-comfy-files <csv>`: pre-skips listed legacy zero-SKIP `COMFY_ROOT is required`
    RuntimeError test files ONLY when neither COMFY_ROOT nor a sibling/ancestor ComfyUI checkout
    exists; FAILS CLOSED (rc=1) if ComfyUI IS present so local zero-SKIP contracts are never bypassed;
  * `--selftest`: proves RED/GREEN behavior across all modes in both directions.
"""
from __future__ import annotations

import ast
import glob
import os
from pathlib import Path
import re
import subprocess
import sys

_PYTEST_SKIP_RE = re.compile(r"(?:^|[,\s])([1-9]\d*)\s+skipped\b")
_UNITTEST_SKIP_RE = re.compile(r"\bskipped=([1-9]\d*)\b")

_HERE = os.environ.get("QF_NATIVE_TEST_ROOT") or os.path.dirname(os.path.abspath(__file__))
_PY = os.environ.get("PY", sys.executable)
_SKIP_RC = 77
_SELF = os.path.basename(os.path.abspath(__file__))


def _discover(root: str) -> list[str]:
    pats = ("test_*.py", "*_test.py", "*_completeness.py")
    files = sorted({f for p in pats for f in glob.glob(os.path.join(root, p))})
    return [f for f in files if os.path.basename(f) != _SELF]


def _parse_csv_names(raw: str | None) -> set[str]:
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _has_comfy_checkout(root: str) -> bool:
    """Return True if COMFY_ROOT or a sibling/ancestor ComfyUI checkout is present."""
    env_comfy = os.environ.get("COMFY_ROOT", "").strip()
    if env_comfy and (Path(env_comfy) / "comfy" / "model_management.py").is_file():
        return True
    p = Path(root).resolve()
    repo_dir = p.parent if p.name == "tests" else p
    if (repo_dir.parent.parent / "comfy" / "model_management.py").is_file():
        return True
    if (repo_dir.parent / "ComfyUI" / "comfy" / "model_management.py").is_file():
        return True
    return False


def _count_skips(text: str) -> int:
    literal = text.count("[SKIP]")
    pytest_skips = sum(int(m.group(1)) for m in _PYTEST_SKIP_RE.finditer(text))
    unittest_skips = sum(int(m.group(1)) for m in _UNITTEST_SKIP_RE.finditer(text))
    return literal + pytest_skips + unittest_skips


def _is_main_guard_if(node: ast.AST) -> bool:
    """Return True iff `node` is a top-level `if __name__ == '__main__':` (or reversed) statement."""
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    lhs, rhs = test.left, test.comparators[0]
    is_name_main = (
        isinstance(lhs, ast.Name)
        and lhs.id == "__name__"
        and isinstance(rhs, ast.Constant)
        and rhs.value == "__main__"
    )
    is_main_name = (
        isinstance(rhs, ast.Name)
        and rhs.id == "__name__"
        and isinstance(lhs, ast.Constant)
        and lhs.value == "__main__"
    )
    return is_name_main or is_main_name


def _is_top_level_sys_exit(node: ast.AST) -> bool:
    """Return True if `node` is a top-level `sys.exit(...)` or `raise SystemExit(...)` expression/statement."""
    if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
        fn = node.exc.func
        if isinstance(fn, ast.Name) and fn.id == "SystemExit":
            return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        fn = node.value.func
        if isinstance(fn, ast.Attribute) and fn.attr == "exit" and isinstance(fn.value, ast.Name) and fn.value.id == "sys":
            return True
    return False


def _has_unrun_pytest_targets(path: str) -> bool:
    """Return True if a test file defines pytest test_* functions / Test* classes with no real top-level __main__ guard."""
    try:
        src = Path(path).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=path)
    except Exception:  # noqa: BLE001
        return False
    has_targets = False
    for node in tree.body:
        if _is_main_guard_if(node) or _is_top_level_sys_exit(node):
            return False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            has_targets = True
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            has_targets = True
    return has_targets


def _run_one(path: str) -> tuple[int, str, int]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if _has_unrun_pytest_targets(path):
        r = subprocess.run(
            [_PY, "-m", "pytest", "-p", "no:cacheprovider", "-q", path],
            cwd=os.path.dirname(path),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        text = (r.stdout or "") + (r.stderr or "")
        return r.returncode, text, _count_skips(text)
    r = subprocess.run(
        [_PY, path],
        cwd=os.path.dirname(path),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    text = (r.stdout or "") + (r.stderr or "")
    return r.returncode, text, _count_skips(text)


def run(
    root: str,
    *,
    strict: bool = False,
    allow_skip_only: set[str] | None = None,
    skip_no_comfy_files: set[str] | None = None,
) -> int:
    tests = _discover(root)
    if not tests:
        print(f"QF_NATIVE TESTS: NO test files under {root} -- refusing (fail-closed)")
        return 1

    no_comfy_set = set(skip_no_comfy_files or ())
    discovered_names = {os.path.basename(t) for t in tests}
    matching_no_comfy = sorted(no_comfy_set & discovered_names)
    if matching_no_comfy and _has_comfy_checkout(root):
        print(
            "QF_NATIVE TESTS: FAIL-CLOSED: --skip-no-comfy-files was requested for "
            f"{len(matching_no_comfy)} file(s), but a ComfyUI checkout is present! "
            "Refusing to bypass local zero-SKIP ComfyUI tests."
        )
        return 1

    npass = nfail = nskip = n_nocomfy = arms = 0
    failed: list[str] = []
    unallowed_skips: list[str] = []

    for t in tests:
        name = os.path.basename(t)
        if name in no_comfy_set:
            n_nocomfy += 1
            print(f"=== {name} ===")
            print("  -> NO-COMFY-SKIP (headless CI without COMFY_ROOT)")
            continue
        print(f"=== {name} ===")
        rc, text, sk = _run_one(t)
        if text.strip():
            print(text.rstrip())
        arms += sk
        if rc == 0:
            npass += 1
            print(f"  -> PASS (rc=0){f' [{sk} in-test SKIP arm(s)]' if sk else ''}")
            if sk > 0 and allow_skip_only is not None and name not in allow_skip_only:
                unallowed_skips.append(f"{name}({sk} in-test SKIP arm(s))")
        elif rc == _SKIP_RC:
            nskip += 1
            print(f"  -> SKIP (rc={_SKIP_RC})")
            if allow_skip_only is not None and name not in allow_skip_only:
                unallowed_skips.append(f"{name}(rc={_SKIP_RC})")
        else:
            nfail += 1
            failed.append(f"{name}(rc={rc})")
            print(f"  -> FAIL (rc={rc})")

    print("=" * 70)
    print(
        f"QF_NATIVE TESTS: {len(tests)} files | pass={npass} fail={nfail} "
        f"skip={nskip} no_comfy_skip={n_nocomfy} | in-test SKIP arms={arms}"
    )
    if arms or nskip or n_nocomfy:
        print(
            f"  [WARN] {arms} in-test SKIP arm(s) + {nskip} skipped file(s) + "
            f"{n_nocomfy} no-comfy pre-skipped file(s) NOT executed (env-gated)."
        )
    if nfail:
        print(f"  [FAIL] FAILED: {', '.join(failed)}")
        return 1
    if strict and (arms or nskip or n_nocomfy):
        print("  [FAIL] STRICT: a SKIP / skipped arm is treated as FAILURE (--strict full-env mode)")
        return 1
    if unallowed_skips:
        print(f"  [FAIL] UNALLOWED SKIP (--allow-skip-only fail-closed): {', '.join(unallowed_skips)}")
        return 1
    print("  [OK] all runnable tests passed")
    return 0


def _parse_cli_args(argv: list[str]) -> tuple[bool, bool, set[str] | None, set[str] | None]:
    selftest = False
    strict = False
    allow_skip_only: set[str] | None = None
    skip_no_comfy_files: set[str] | None = None

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--selftest":
            selftest = True
        elif arg == "--strict":
            strict = True
        elif arg == "--allow-skip-only":
            if i + 1 >= len(argv):
                raise SystemExit("ERROR: --allow-skip-only requires a comma-separated value")
            i += 1
            allow_skip_only = _parse_csv_names(argv[i])
        elif arg.startswith("--allow-skip-only="):
            allow_skip_only = _parse_csv_names(arg.split("=", 1)[1])
        elif arg == "--skip-no-comfy-files":
            if i + 1 >= len(argv):
                raise SystemExit("ERROR: --skip-no-comfy-files requires a comma-separated value")
            i += 1
            skip_no_comfy_files = _parse_csv_names(argv[i])
        elif arg.startswith("--skip-no-comfy-files="):
            skip_no_comfy_files = _parse_csv_names(arg.split("=", 1)[1])
        else:
            raise SystemExit(f"ERROR: unknown option {arg!r}")
        i += 1
    return selftest, strict, allow_skip_only, skip_no_comfy_files


def _selftest() -> int:
    """Both-directions proof across default, --strict, test_*.py discovery, --allow-skip-only, and --skip-no-comfy-files."""
    import tempfile

    bad = 0

    def _mk(d: str, name: str, body: str) -> None:
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(body)

    def _invoke(root: str, *extra_args: str, env_override: dict[str, str | None] | None = None) -> int:
        env = dict(os.environ, QF_NATIVE_TEST_ROOT=root)
        env.pop("COMFY_ROOT", None)
        if env_override:
            for k, v in env_override.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return subprocess.run(
            [_PY, os.path.abspath(__file__), *extra_args],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        ).returncode

    # (A) RED: a known-red test file must drive the runner to non-zero.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "known_green_test.py", "import sys\nsys.exit(0)\n")
        _mk(d, "known_red_test.py", "import sys\nprint('[FAIL] deliberate known-red arm')\nsys.exit(1)\n")
        _mk(d, "known_skip_test.py", "import sys\nprint('[SKIP] env-gated')\nsys.exit(77)\n")
        rc = _invoke(d)
        ok = rc != 0
        print(f"[{'OK ' if ok else 'FAIL'}] selftest RED: red-child tree -> runner rc={rc} (must be non-zero)")
        bad += 0 if ok else 1

    # (B) GREEN: a green-only tree must return zero (no false-red).
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "known_green_test.py", "import sys\nsys.exit(0)\n")
        rc = _invoke(d)
        ok = rc == 0
        print(f"[{'OK ' if ok else 'FAIL'}] selftest GREEN: green-only tree -> runner rc={rc} (must be 0)")
        bad += 0 if ok else 1

    # (C) STRICT: a skip under --strict must fail; without --strict it must pass.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "known_skip_test.py", "import sys\nprint('[SKIP] env-gated')\nsys.exit(77)\n")
        rc_default = _invoke(d)
        rc_strict = _invoke(d, "--strict")
        ok = rc_default == 0 and rc_strict != 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest STRICT: skip-only tree -> default rc={rc_default} (0), "
            f"--strict rc={rc_strict} (non-zero)"
        )
        bad += 0 if ok else 1

    # (D) EMPTY: no test files -> fail-closed (never a vacuous green).
    with tempfile.TemporaryDirectory() as d:
        rc = _invoke(d)
        ok = rc != 0
        print(f"[{'OK ' if ok else 'FAIL'}] selftest EMPTY: no-tests tree -> runner rc={rc} (must be non-zero, fail-closed)")
        bad += 0 if ok else 1

    # (E) PYTEST SKIP: pytest "1 skipped" summary must also fail --strict.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "pytest_skip_test.py", "import sys\nprint('20 passed, 1 skipped in 0.12s')\nsys.exit(0)\n")
        rc_default = _invoke(d)
        rc_strict = _invoke(d, "--strict")
        ok = rc_default == 0 and rc_strict != 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest PYTEST_SKIP: pytest skipped -> default rc={rc_default} (0), "
            f"--strict rc={rc_strict} (non-zero)"
        )
        bad += 0 if ok else 1

    # (F) UNITTEST SKIP: unittest "OK (skipped=1)" summary must also fail --strict.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "unittest_skip_test.py", "import sys\nprint('OK (skipped=1)')\nsys.exit(0)\n")
        rc_default = _invoke(d)
        rc_strict = _invoke(d, "--strict")
        ok = rc_default == 0 and rc_strict != 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest UNITTEST_SKIP: unittest skipped=1 -> default rc={rc_default} (0), "
            f"--strict rc={rc_strict} (non-zero)"
        )
        bad += 0 if ok else 1

    # (G) TEST_* DISCOVERY: pytest-style test_*.py files must be discovered automatically.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "test_gate_red.py", "import sys\nsys.exit(1)\n")
        rc_red = _invoke(d)
        _mk(d, "test_gate_red.py", "import sys\nsys.exit(0)\n")
        rc_green = _invoke(d)
        ok = rc_red != 0 and rc_green == 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest TEST_PREFIX: test_*.py -> red rc={rc_red} (!=0), "
            f"green rc={rc_green} (0)"
        )
        bad += 0 if ok else 1

    # (H) ALLOW-SKIP-ONLY: allowlisted skip passes; unallowlisted skip fails closed.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "allowed_skip_test.py", "import sys\nprint('[SKIP] ok')\nsys.exit(77)\n")
        _mk(d, "test_zero_skip_gate.py", "import sys\nsys.exit(0)\n")
        rc_ok = _invoke(d, "--allow-skip-only", "allowed_skip_test.py")
        _mk(d, "test_zero_skip_gate.py", "import sys\nprint('1 passed, 1 skipped in 0.01s')\nsys.exit(0)\n")
        rc_bad = _invoke(d, "--allow-skip-only", "allowed_skip_test.py")
        ok = rc_ok == 0 and rc_bad != 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest ALLOW_SKIP_ONLY: allowed rc={rc_ok} (0), "
            f"unallowed gate skip rc={rc_bad} (non-zero)"
        )
        bad += 0 if ok else 1

    # (I) SKIP-NO-COMFY-FILES: pre-skips when COMFY_ROOT absent; FAILS CLOSED when COMFY_ROOT or sibling ComfyUI present.
    with tempfile.TemporaryDirectory() as d:
        _mk(d, "needs_comfy_test.py", "raise RuntimeError('COMFY_ROOT is required')\n")
        _mk(d, "test_cpu_gate.py", "import sys\nsys.exit(0)\n")
        rc_headless = _invoke(d, "--skip-no-comfy-files", "needs_comfy_test.py")
        with tempfile.TemporaryDirectory() as fake_comfy:
            os.makedirs(os.path.join(fake_comfy, "comfy"), exist_ok=True)
            _mk(os.path.join(fake_comfy, "comfy"), "model_management.py", "# fake comfy\n")
            rc_with_comfy = _invoke(
                d,
                "--skip-no-comfy-files",
                "needs_comfy_test.py",
                env_override={"COMFY_ROOT": fake_comfy},
            )
        with tempfile.TemporaryDirectory() as sibling_parent:
            plug_tests = os.path.join(sibling_parent, "plugin_repo", "tests")
            os.makedirs(plug_tests, exist_ok=True)
            _mk(plug_tests, "needs_comfy_test.py", "raise RuntimeError('COMFY_ROOT is required')\n")
            os.makedirs(os.path.join(sibling_parent, "ComfyUI", "comfy"), exist_ok=True)
            _mk(os.path.join(sibling_parent, "ComfyUI", "comfy"), "model_management.py", "# fake sibling comfy\n")
            rc_sibling = _invoke(plug_tests, "--skip-no-comfy-files", "needs_comfy_test.py")
        ok = rc_headless == 0 and rc_with_comfy != 0 and rc_sibling != 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest SKIP_NO_COMFY: headless rc={rc_headless} (0), "
            f"with COMFY_ROOT rc={rc_with_comfy} (!=0), sibling ComfyUI rc={rc_sibling} (!=0, fail-closed)"
        )
        bad += 0 if ok else 1

    # (J) PYTEST-ONLY FALLBACK: a pytest-style file without real __main__ guard (even with '# no __main__ guard'
    #     comment, stderr FutureWarning, AND stdout import-time print!) MUST NOT silently pass with 0 tests run!
    with tempfile.TemporaryDirectory() as d:
        _mk(
            d,
            "test_no_main_red.py",
            "# no __main__ guard\nimport sys\nprint('loading fixture')\nsys.stderr.write('FutureWarning: noisy import\\n')\n"
            "def test_must_fail():\n    assert False\n",
        )
        rc_py_red = _invoke(d)
        _mk(
            d,
            "test_no_main_red.py",
            "# no __main__ guard\nimport sys\nprint('loading fixture')\nsys.stderr.write('FutureWarning: noisy import\\n')\n"
            "def test_must_pass():\n    assert True\n",
        )
        rc_py_green = _invoke(d)
        ok = rc_py_red != 0 and rc_py_green == 0
        print(
            f"[{'OK ' if ok else 'FAIL'}] selftest PYTEST_NO_MAIN: red rc={rc_py_red} (!=0), "
            f"green rc={rc_py_green} (0)"
        )
        bad += 0 if ok else 1

    print("RUN_TESTS_SELFTEST: " + ("PASS" if bad == 0 else f"FAIL ({bad} wrong)"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    is_selftest, is_strict, allow_skips, skip_nocomfy = _parse_cli_args(sys.argv[1:])
    if is_selftest:
        sys.exit(_selftest())
    sys.exit(
        run(
            _HERE,
            strict=is_strict,
            allow_skip_only=allow_skips,
            skip_no_comfy_files=skip_nocomfy,
        )
    )
