#!/usr/bin/env python3
"""Generate frozen append-only ComfyUI node schema lock from a git ref (e.g. 0eaac2d).

Pure read-only git object inspection (uses `git archive` into a TemporaryDirectory;
never touches the working tree or git HEAD) and extracts all registered ComfyUI
nodes' exact INPUT_TYPES widget orders and FUNCTION/VALIDATE_INPUTS positional
signatures via headless ComfyUI stubs (with static AST fallback).

Usage:
  python3 scripts/gen_schema_lock.py --git-ref 0eaac2d --out tests/canonical_schema_lock_v0024.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

_LIVE_EXTRACT_SNIPPET = r'''
import importlib.util, inspect, json, os, pathlib, sys
tree_root = pathlib.Path(sys.argv[1]).resolve()
repo_tests = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(repo_tests))
import _source_map as sm

with sm.install_comfy_stubs():
    spec = importlib.util.spec_from_file_location(
        "qf_schema_snapshot_pkg",
        str(tree_root / "__init__.py"),
        submodule_search_locations=[str(tree_root)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["qf_schema_snapshot_pkg"] = pkg
    spec.loader.exec_module(pkg)
    ncm = dict(getattr(pkg, "NODE_CLASS_MAPPINGS", {}) or {})
    nodes = {}
    for reg_name in sorted(ncm):
        cls = ncm[reg_name]
        req_keys, opt_keys = [], []
        input_specs = {}
        def _spec_of(raw_spec):
            if not isinstance(raw_spec, (list, tuple)) or not raw_spec:
                return {"type": str(raw_spec)}
            first = raw_spec[0]
            opts = raw_spec[1] if len(raw_spec) > 1 and isinstance(raw_spec[1], dict) else {}
            info = {}
            if isinstance(first, (list, tuple)):
                info["type"] = "COMBO"
                choices = [str(x) for x in first]
                if choices and not any(c.startswith("(no ") for c in choices):
                    info["choices"] = choices
            else:
                info["type"] = str(first)
            if "default" in opts:
                d = opts["default"]
                if isinstance(d, (bool, int, float, str)) or d is None:
                    info["default"] = d
            return info
        if hasattr(cls, "INPUT_TYPES"):
            it = cls.INPUT_TYPES() or {}
            req_map = it.get("required") or {}
            opt_map = it.get("optional") or {}
            req_keys = list(req_map.keys())
            opt_keys = list(opt_map.keys())
            for k, v in req_map.items():
                input_specs[k] = _spec_of(v)
            for k, v in opt_map.items():
                input_specs[k] = _spec_of(v)
        elif hasattr(cls, "define_schema"):
            sc = cls.define_schema()
            req_keys = [getattr(i, "id", "") for i in getattr(sc, "inputs", ()) if getattr(i, "id", "")]
        fn_name = getattr(cls, "FUNCTION", None)
        def _sig_of(method_name):
            if not method_name or not hasattr(cls, method_name):
                return None
            raw = getattr(cls, method_name)
            try:
                sig = inspect.signature(raw)
            except (TypeError, ValueError):
                return None
            pos, kwonly = [], []
            has_vararg = has_kwarg = False
            for idx, (pname, p) in enumerate(sig.parameters.items()):
                if idx == 0 and pname in ("self", "cls"):
                    continue
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                    pos.append(pname)
                elif p.kind == inspect.Parameter.KEYWORD_ONLY:
                    kwonly.append(pname)
                elif p.kind == inspect.Parameter.VAR_POSITIONAL:
                    has_vararg = True
                elif p.kind == inspect.Parameter.VAR_KEYWORD:
                    has_kwarg = True
            return {
                "positional": pos,
                "kwonly": kwonly,
                "has_vararg": has_vararg,
                "has_kwarg": has_kwarg,
            }
        nodes[reg_name] = {
            "class_name": cls.__name__,
            "function": fn_name,
            "required_inputs": req_keys,
            "optional_inputs": opt_keys,
            "input_specs": input_specs,
            "function_params": _sig_of(fn_name),
            "validate_inputs_params": _sig_of("VALIDATE_INPUTS"),
        }
print(json.dumps({"node_count": len(nodes), "nodes": nodes}, sort_keys=True))
'''


def extract_live_schema_subprocess(tree_root: Path) -> dict[str, Any]:
    """Extract live INPUT_TYPES and signatures from `tree_root` in an isolated pure-CPU subprocess."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, "-c", _LIVE_EXTRACT_SNIPPET, str(tree_root), str(REPO_ROOT / "tests")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Live schema extraction failed for {tree_root} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    # Parse last JSON line (ignoring any third-party warnings printed earlier)
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"No JSON payload in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_lock_from_git_ref(repo_root: Path, git_ref: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qf_schema_lock_") as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "archive", "--format=tar", git_ref],
            check=True,
            capture_output=True,
        )
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
            tf.extractall(tmp_path, filter="data")
        extracted = extract_live_schema_subprocess(tmp_path)
    commit_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--short=7", git_ref],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()
    payload: dict[str, Any] = {
        "schema_lock_version": 2,
        "git_ref": git_ref,
        "commit_sha": commit_sha,
        "node_count": extracted["node_count"],
        "nodes": extracted["nodes"],
    }
    payload["sha256"] = canonical_payload_sha256(payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate ComfyUI-QuantFunc append-only schema lock.")
    ap.add_argument("--git-ref", default="0eaac2d", help="Git ref/tag to snapshot (default: 0eaac2d)")
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "tests" / "canonical_schema_lock_v0024.json"),
        help="Output JSON lock file path",
    )
    args = ap.parse_args(argv)
    payload = build_lock_from_git_ref(REPO_ROOT, args.git_ref)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({payload['node_count']} nodes, sha256={payload['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
