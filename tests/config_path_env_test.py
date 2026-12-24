#!/usr/bin/env python3
"""Unit and mutation tests for QF_CONFIG_PATH > QF_NATIVE_KEYFILE > bin/<plat>/config.json precedence."""
from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

import qf_capi as qfc  # noqa: E402
import qf_engine as qfe  # noqa: E402
from qf_internal.capi import structs as _cs  # noqa: E402
from qf_internal.enhance import crop_stitch as _crop  # noqa: E402
from qf_internal.nodes import utility_nodes as _util  # noqa: E402
from qf_internal.runtime_policy import auth_ui as _au  # noqa: E402

_KEY_A = "qf_" + ("a" * 64)
_KEY_B = "qf_" + ("b" * 64)
_KEY_DEF = "qf_" + ("d" * 64)
_URL_A = "https://cfg-a.invalid"
_URL_B = "https://cfg-b.invalid"
_URL_DEF = "https://default.invalid"


def _clean_env(**overrides: str):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("QF_CONFIG_PATH", "QF_NATIVE_KEYFILE", "QUANTFUNC_API_KEY", "QF_SERVER_URL")
    }
    env.update(overrides)
    return mock.patch.dict(os.environ, env, clear=True)


def _write_cfg(path: str, payload: dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def _mutate(func, transform):
    src = inspect.getsource(func)
    mutated = transform(src)
    assert mutated != src, f"mutation had no effect on {func.__name__}"
    ns = dict(func.__globals__)
    exec(compile(mutated, f"<mutant:{func.__name__}>", "exec"), ns)  # noqa: S102
    return ns[func.__name__]


def _make_auth_capture_lib():
    captured: list[dict[str, str]] = []

    def _on_auth(cfg_ptr):
        obj = cfg_ptr._obj
        captured.append({
            "api_key": (obj.api_key or b"").decode("utf-8"),
            "server_url": (obj.server_url or b"").decode("utf-8"),
        })
        return qfc.QF_OK

    lib = SimpleNamespace(
        qf_auth_configure=_on_auth,
        qf_upscale_plan_tiles=lambda *_args, **_kw: qfc.QF_OK,
    )
    return lib, captured


class ConfigPathEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qf_cfg_env_")
        self.root = self._tmp.name
        self.dir_a = os.path.join(self.root, "a")
        self.dir_b = os.path.join(self.root, "b")
        self.dir_default = os.path.join(self.root, "bin", _cs._BIN_SUBDIR)
        self.cfg_a = os.path.join(self.dir_a, "config.json")
        self.cfg_b = os.path.join(self.dir_b, "config.json")
        self.cfg_default = os.path.join(self.dir_default, "config.json")
        _write_cfg(self.cfg_a, {"api_key": _KEY_A, "server_url": _URL_A})
        _write_cfg(os.path.join(self.dir_a, "config.default.json"), {"api_key": "", "server_url": _URL_A})
        _write_cfg(self.cfg_b, {"api_key": _KEY_B, "server_url": _URL_B})
        _write_cfg(os.path.join(self.dir_b, "config.default.json"), {"api_key": "", "server_url": _URL_B})
        _write_cfg(self.cfg_default, {"api_key": _KEY_DEF, "server_url": _URL_DEF})
        _write_cfg(os.path.join(self.dir_default, "config.default.json"), {"api_key": "", "server_url": _URL_DEF})
        self.cache_dir = os.path.join(self.root, "cache")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_reexports_and_constants(self) -> None:
        self.assertEqual(_cs._ENV_CONFIG_PATH, "QF_CONFIG_PATH")
        self.assertEqual(_cs._ENV_KEYFILE_OVERRIDE, "QF_NATIVE_KEYFILE")
        self.assertEqual(qfe._ENV_CONFIG_PATH, "QF_CONFIG_PATH")
        self.assertEqual(qfe._ENV_KEYFILE_OVERRIDE, "QF_NATIVE_KEYFILE")
        self.assertIs(qfe._resolve_keyfile_override_env, _cs._resolve_keyfile_override_env)

    def test_helper_precedence_and_whitespace_boundaries(self) -> None:
        with _clean_env(QF_CONFIG_PATH=f"  {self.cfg_a}\t"):
            self.assertEqual(_cs._resolve_keyfile_override_env(), self.cfg_a)
        with _clean_env(QF_CONFIG_PATH=self.cfg_a, QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertEqual(_cs._resolve_keyfile_override_env(), self.cfg_a)
        with _clean_env(QF_NATIVE_KEYFILE=f" {self.cfg_b} "):
            self.assertEqual(_cs._resolve_keyfile_override_env(), self.cfg_b)
        with _clean_env(QF_CONFIG_PATH="   \t\n", QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertEqual(_cs._resolve_keyfile_override_env(), self.cfg_b)
        with _clean_env(QF_CONFIG_PATH="", QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertEqual(_cs._resolve_keyfile_override_env(), self.cfg_b)
        with _clean_env(QF_CONFIG_PATH="   ", QF_NATIVE_KEYFILE="\t"):
            self.assertEqual(_cs._resolve_keyfile_override_env(), "")
        with _clean_env():
            self.assertEqual(_cs._resolve_keyfile_override_env(), "")

    def test_auth_ui_reads_config_with_precedence_and_default_fallback(self) -> None:
        cases = (
            ({"QF_CONFIG_PATH": self.cfg_a}, _KEY_A, _URL_A),
            ({"QF_CONFIG_PATH": self.cfg_a, "QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_A, _URL_A),
            ({"QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_B, _URL_B),
            ({"QF_CONFIG_PATH": "   \t", "QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_B, _URL_B),
            ({"QF_CONFIG_PATH": "", "QF_NATIVE_KEYFILE": ""}, _KEY_DEF, _URL_DEF),
            ({}, _KEY_DEF, _URL_DEF),
        )
        with mock.patch.object(_au._mu, "_engine_bin_dir", return_value=self.dir_default):
            for env_vars, want_key, want_url in cases:
                with self.subTest(env_vars=env_vars), _clean_env(QF_CACHE_DIR=self.cache_dir, **env_vars):
                    user_doc, default_doc = _au._read_auth_config_docs()
                    self.assertEqual(user_doc["api_key"], want_key)
                    self.assertEqual(default_doc["server_url"], want_url)
                    eff_key, eff_url, _ = _au._read_auth_config_defaults()
                    self.assertEqual(eff_key, want_key)
                    self.assertEqual(eff_url, want_url)

    def test_utility_nodes_resolve_keyfile_precedence_and_default_fallback(self) -> None:
        expected_default = os.path.join(_util._qf_fac_n.PLUGIN_ROOT, "bin", qfe._BIN_SUBDIR, qfe._KEYFILE_BASENAME)
        cases = (
            ({"QF_CONFIG_PATH": self.cfg_a}, self.cfg_a),
            ({"QF_CONFIG_PATH": self.cfg_a, "QF_NATIVE_KEYFILE": self.cfg_b}, self.cfg_a),
            ({"QF_NATIVE_KEYFILE": self.cfg_b}, self.cfg_b),
            ({"QF_CONFIG_PATH": "   ", "QF_NATIVE_KEYFILE": self.cfg_b}, self.cfg_b),
            ({"QF_CONFIG_PATH": "", "QF_NATIVE_KEYFILE": ""}, expected_default),
            ({}, expected_default),
        )
        for env_vars, want in cases:
            with self.subTest(env_vars=env_vars), _clean_env(**env_vars):
                self.assertEqual(_util._resolve_keyfile(), want)

    def test_crop_stitch_direct_auth_precedence_and_default_fallback(self) -> None:
        cases = (
            ({"QF_CONFIG_PATH": self.cfg_a}, _KEY_A, _URL_A),
            ({"QF_CONFIG_PATH": self.cfg_a, "QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_A, _URL_A),
            ({"QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_B, _URL_B),
            ({"QF_CONFIG_PATH": "   ", "QF_NATIVE_KEYFILE": self.cfg_b}, _KEY_B, _URL_B),
            ({"QF_CONFIG_PATH": "", "QF_NATIVE_KEYFILE": ""}, _KEY_DEF, _URL_DEF),
            ({}, _KEY_DEF, _URL_DEF),
        )
        with mock.patch.object(_crop._qf_fac_enh, "PLUGIN_ROOT", self.root):
            for env_vars, want_key, want_url in cases:
                with self.subTest(env_vars=env_vars), _clean_env(QF_CACHE_DIR=self.cache_dir, **env_vars):
                    lib, captured = _make_auth_capture_lib()
                    _crop._enforce_multigpu_entitlement_direct(lib, 2, device_id=0)
                    self.assertEqual(len(captured), 1)
                    self.assertEqual(captured[0]["api_key"], want_key)
                    self.assertEqual(captured[0]["server_url"], want_url)

    def test_single_source_routing_in_prod_modules(self) -> None:
        offenders: list[str] = []
        candidates = list(_PLUGIN_ROOT.glob("qf_*.py")) + list((_PLUGIN_ROOT / "qf_internal").rglob("*.py"))
        for path in sorted(candidates):
            rel = path.relative_to(_PLUGIN_ROOT).as_posix()
            if rel == "qf_internal/capi/structs.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                if not (isinstance(node.func, ast.Attribute) and node.func.attr == "get"):
                    continue
                if not node.args:
                    continue
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and arg.value in ("QF_CONFIG_PATH", "QF_NATIVE_KEYFILE"):
                    offenders.append(f"{rel}:{node.lineno} literal {arg.value!r}")
                elif isinstance(arg, ast.Attribute) and arg.attr in ("_ENV_CONFIG_PATH", "_ENV_KEYFILE_OVERRIDE"):
                    offenders.append(f"{rel}:{node.lineno} attr {arg.attr}")
                elif isinstance(arg, ast.Name) and arg.id in ("_ENV_CONFIG_PATH", "_ENV_KEYFILE_OVERRIDE"):
                    offenders.append(f"{rel}:{node.lineno} name {arg.id}")
        self.assertEqual(offenders, [])

    def test_windows_install_e2e_strips_both_config_env_vars(self) -> None:
        e2e_path = _PLUGIN_ROOT / "tests" / "windows_install_e2e.py"
        tree = ast.parse(e2e_path.read_text(encoding="utf-8"), filename=str(e2e_path))
        stripped_sets: list[set[str]] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.DictComp):
                continue
            for gen in node.generators:
                for if_node in gen.ifs:
                    if (
                        isinstance(if_node, ast.Compare)
                        and len(if_node.ops) == 1
                        and isinstance(if_node.ops[0], ast.NotIn)
                        and isinstance(if_node.comparators[0], (ast.Tuple, ast.List, ast.Set))
                    ):
                        vals = {
                            elt.value
                            for elt in if_node.comparators[0].elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        }
                        if "QF_NATIVE_KEYFILE" in vals:
                            stripped_sets.append(vals)
        self.assertTrue(stripped_sets, "expected env-stripping comprehension in windows_install_e2e.py")
        for vals in stripped_sets:
            self.assertIn("QF_CONFIG_PATH", vals)
            self.assertIn("QF_NATIVE_KEYFILE", vals)

    def test_mutations_fail_expected_assertions(self) -> None:
        mut_reversed = _mutate(
            _cs._resolve_keyfile_override_env,
            lambda s: s.replace("(_ENV_CONFIG_PATH, _ENV_KEYFILE_OVERRIDE)", "(_ENV_KEYFILE_OVERRIDE, _ENV_CONFIG_PATH)"),
        )
        with _clean_env(QF_CONFIG_PATH=self.cfg_a, QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertNotEqual(mut_reversed(), self.cfg_a)

        mut_no_strip = _mutate(
            _cs._resolve_keyfile_override_env,
            lambda s: s.replace('.strip()', ''),
        )
        with _clean_env(QF_CONFIG_PATH="   ", QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertNotEqual(mut_no_strip(), self.cfg_b)

        mut_drop_legacy = _mutate(
            _cs._resolve_keyfile_override_env,
            lambda s: s.replace("(_ENV_CONFIG_PATH, _ENV_KEYFILE_OVERRIDE)", "(_ENV_CONFIG_PATH,)"),
        )
        with _clean_env(QF_NATIVE_KEYFILE=self.cfg_b):
            self.assertNotEqual(mut_drop_legacy(), self.cfg_b)


if __name__ == "__main__":
    unittest.main()
