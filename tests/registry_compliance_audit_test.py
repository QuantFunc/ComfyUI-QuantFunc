#!/usr/bin/env python3
"""ComfyUI Registry compliance, pyproject.toml, workflow, and AST security audit gates."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        class _MiniToml:
            """Minimal stdlib TOML reader covering pyproject.toml sections for Python 3.10."""

            @staticmethod
            def _parse_val(raw_val: str) -> object:
                val = raw_val.strip()
                if val == "true":
                    return True
                if val == "false":
                    return False
                if val.startswith("{") and val.endswith("}"):
                    inner = val[1:-1].strip()
                    tbl: dict[str, object] = {}
                    if inner:
                        for item in inner.split(","):
                            ek, ev = item.split("=", 1)
                            tbl[ek.strip().strip('"').strip("'")] = _MiniToml._parse_val(ev)
                    return tbl
                return ast.literal_eval(val)

            @staticmethod
            def loads(text: str) -> dict[str, object]:
                root: dict[str, object] = {}
                cur: dict[str, object] = root
                buf = ""
                for raw_line in text.splitlines():
                    stripped = raw_line.split("#", 1)[0].strip()
                    if not stripped:
                        continue
                    buf = f"{buf} {stripped}".strip() if buf else stripped
                    if buf.count("[") > buf.count("]"):
                        continue
                    line, buf = buf, ""
                    if line.startswith("[") and line.endswith("]"):
                        sec = line[1:-1].strip()
                        node = root
                        for part in sec.split("."):
                            node = node.setdefault(part.strip().strip('"').strip("'"), {})  # type: ignore[assignment]
                        cur = node  # type: ignore[assignment]
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        cur[k.strip()] = _MiniToml._parse_val(v)
                return root

        tomllib = _MiniToml()  # type: ignore[assignment]
import unittest

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
_FORBIDDEN_PROMO_RE = re.compile(r"quantfunc\.com/(?:pricing|playground)\b", re.IGNORECASE)


def audit_python_tree_ast(root: Path) -> list[str]:
    """Verify zero eval/exec, zero runtime pip install subprocesses, and zero PowerShell calls."""
    errors: list[str] = []
    for py_file in sorted(root.rglob("*.py")):
        if any(p in py_file.parts for p in (".git", "__pycache__", ".pytest_cache", "tests")):
            continue
        rel = py_file.relative_to(root).as_posix()
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                errors.append(f"forbidden {node.func.id}() call in {rel}:{node.lineno}")
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr in ("Popen", "run", "call", "check_call", "check_output"):
                    seg = (ast.get_source_segment(src, node) or "").lower()
                    if "pip" in seg and "install" in seg:
                        errors.append(f"forbidden runtime pip install in {rel}:{node.lineno}")
                    if "powershell" in seg or "pwsh" in seg:
                        errors.append(f"forbidden PowerShell invocation in {rel}:{node.lineno}")
    return errors


def audit_manifests_and_workflows(root: Path) -> list[str]:
    """Verify static manifests and GitHub workflows avoid api.github.com and unsafe patterns."""
    errors: list[str] = []
    manifest = root / "configs" / "engine_manifest.json"
    if not manifest.is_file():
        errors.append("missing configs/engine_manifest.json")
    else:
        raw = manifest.read_text(encoding="utf-8")
        if "api.github.com" in raw.lower():
            errors.append("configs/engine_manifest.json references api.github.com")
        doc = json.loads(raw)
        if doc.get("schema") != 2:
            errors.append(f"unexpected engine_manifest.json schema: {doc.get('schema')!r}")

    wf = root / ".github" / "workflows" / "publish-registry.yml"
    if not wf.is_file():
        errors.append("missing .github/workflows/publish-registry.yml")
    else:
        wf_text = wf.read_text(encoding="utf-8")
        if "api.github.com" in wf_text.lower():
            errors.append("publish-registry.yml references api.github.com")
        if "Comfy-Org/publish-node-action" not in wf_text:
            errors.append("publish-registry.yml missing Comfy-Org/publish-node-action")
        if "REGISTRY_ACCESS_TOKEN" not in wf_text:
            errors.append("publish-registry.yml missing REGISTRY_ACCESS_TOKEN")
        if "steps.registry_token.outputs.configured == 'true'" not in wf_text:
            errors.append("publish-registry.yml missing optional REGISTRY_ACCESS_TOKEN presence guard")
    return errors


class RegistryComplianceAuditTests(unittest.TestCase):
    def test_pyproject_comfy_registry_metadata(self) -> None:
        pp_path = _PLUGIN_ROOT / "pyproject.toml"
        self.assertTrue(pp_path.is_file(), "missing pyproject.toml")
        raw = pp_path.read_text(encoding="utf-8")
        self.assertIsNone(_FORBIDDEN_PROMO_RE.search(raw))
        meta = tomllib.loads(raw)
        proj = meta.get("project") or {}
        comfy = (meta.get("tool") or {}).get("comfy") or {}
        self.assertEqual(proj.get("name"), "comfyui-quantfunc")
        self.assertEqual(proj.get("version"), "0.0.24")
        self.assertEqual(proj.get("dependencies"), [])
        self.assertEqual(comfy.get("PublisherId"), "quantfunc")
        self.assertEqual(comfy.get("DisplayName"), "ComfyUI-QuantFunc")

    def test_ast_and_workflow_compliance_clean(self) -> None:
        self.assertEqual(audit_python_tree_ast(_PLUGIN_ROOT), [])
        self.assertEqual(audit_manifests_and_workflows(_PLUGIN_ROOT), [])

    def test_mutation_m11_catches_eval_pip_and_api_github(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "configs").mkdir()
            (root / ".github" / "workflows").mkdir(parents=True)
            (root / "bad_eval.py").write_text("x = eval('1 + 1')\n", encoding="utf-8")
            (root / "bad_pip.py").write_text(
                "import subprocess\nsubprocess.run(['python3', '-m', 'pip', 'install', 'pkg'])\n",
                encoding="utf-8",
            )
            (root / "configs" / "engine_manifest.json").write_text(
                json.dumps({"schema": 2, "url": "https://api.github.com/repos/x/y"}),
                encoding="utf-8",
            )
            (root / ".github" / "workflows" / "publish-registry.yml").write_text(
                "name: bad\n",
                encoding="utf-8",
            )
            ast_errs = audit_python_tree_ast(root)
            mf_errs = audit_manifests_and_workflows(root)
            self.assertTrue(any("eval()" in e for e in ast_errs), ast_errs)
            self.assertTrue(any("pip install" in e for e in ast_errs), ast_errs)
            self.assertTrue(any("api.github.com" in e for e in mf_errs), mf_errs)
            self.assertTrue(any("presence guard" in e for e in mf_errs), mf_errs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
