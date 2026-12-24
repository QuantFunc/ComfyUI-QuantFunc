#!/usr/bin/env python3
"""Unit and mutation tests for transparent config-driven `fallback_endpoints` (v0.0.25 / Engine 0.0.30)."""
from __future__ import annotations

import ctypes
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

import qf_api_key as ak  # noqa: E402
import qf_capi as qfc  # noqa: E402
import qf_engine as qfe  # noqa: E402
import qf_region_refine as qfr  # noqa: E402
from qf_internal.runtime_policy import auth_ui as qf_au  # noqa: E402

_EXPECTED_PRIMARY = "https://service.quantfunc.com"
_EXPECTED_RELAY = "https://service.quantfunc.cn"
_BANNED_OPSEC_TOKENS = ("us-east-" + "2", "execute-" + "api", "ed" + "25519", "sp" + "ki")
_ZH_AWS_US = "AWS \u7f8e\u56fd\u670d\u52a1\u5668"
_ZH_README_HEADING = "\u7f51\u7edc\u7aef\u70b9\u4e0e\u533a\u57df\u4e2d\u7ee7\u8bf4\u660e"


class _UnboundCFuncPtr(ctypes._CFuncPtr):
    _flags_ = ctypes.CFUNCTYPE(ctypes.c_int)._flags_
    _restype_ = ctypes.c_int


def _make_cdll(
    auth_struct_cls,
    *,
    version_bytes: bytes | None,
    with_upscale_plan: bool = False,
    marker_version=None,
):
    captured: list[dict[str, object]] = []
    keep_refs: list[object] = []

    def _on_auth(cfg_ptr):
        cfg = cfg_ptr.contents
        captured.append({
            "struct_size": int(cfg.struct_size),
            "server_url": cfg.server_url,
            "api_key": cfg.api_key,
            "cache_dir": cfg.cache_dir,
            "device_id": int(cfg.device_id),
            "plugin_promo_code": getattr(cfg, "plugin_promo_code", None),
            "fallback_endpoints": getattr(cfg, "fallback_endpoints", None),
        })
        return qfc.QF_OK

    auth_cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(auth_struct_cls))(_on_auth)
    keep_refs.append(auth_cb)
    auth_addr = ctypes.cast(auth_cb, ctypes.c_void_p).value
    unbound_auth = _UnboundCFuncPtr(auth_addr)

    unbound_ver = None
    if version_bytes is not None:
        ver_buf = ctypes.create_string_buffer(version_bytes)
        ver_ptr = ctypes.cast(ver_buf, ctypes.c_void_p).value
        ver_cb = ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: ver_ptr)
        keep_refs.extend([ver_buf, ver_cb])
        ver_addr = ctypes.cast(ver_cb, ctypes.c_void_p).value
        unbound_ver = _UnboundCFuncPtr(ver_addr)

    class _FakeCDLL(ctypes.CDLL):
        def __init__(self):
            self._keep_refs = keep_refs
            self.captured = captured
            self.qf_auth_configure = unbound_auth
            if unbound_ver is not None:
                self.qf_version = unbound_ver
            if marker_version is not None:
                self._qf_marker_version = marker_version
            if with_upscale_plan:
                self.qf_upscale_plan_tiles = lambda _p: qfc.QF_OK
                self.qf_default_upscale_tile_plan_params = lambda: qfc.QFUpscaleTilePlanParams(
                    struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams)
                )

        def __getattr__(self, name):
            raise AttributeError(name)

        def qf_last_error(self):
            return b""

    return _FakeCDLL()


def _compile_mutated(func, transform, *, extra_globals=None):
    src = inspect.getsource(func)
    mutated = transform(src)
    assert mutated != src, f"mutation had no effect on {func.__name__}"
    ns = dict(func.__globals__)
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mutated, f"<mutant:{func.__name__}>", "exec"), ns)  # noqa: S102
    return ns[func.__name__]


class FallbackEndpointsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="qf_fb_ep_")
        self.keyfile = os.path.join(self._tmpdir.name, "config.json")
        self.default_file = os.path.join(self._tmpdir.name, "config.default.json")
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "QF_NATIVE_KEYFILE": self.keyfile,
                "QF_CACHE_DIR": os.path.join(self._tmpdir.name, "cache"),
                "QF_SERVER_URL": _EXPECTED_PRIMARY,
                "QUANTFUNC_API_KEY": "",
                "QUANTFUNC_PLUGIN_CODE": "",
                "QF_PLUGIN_CODE": "",
            },
            clear=False,
        )
        self._env_patch.start()
        os.environ.pop("QF_FALLBACK_ENDPOINTS", None)
        qfe.set_plugin_code(None)

    def tearDown(self) -> None:
        qfe.set_plugin_code(None)
        os.environ.pop("QF_FALLBACK_ENDPOINTS", None)
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def _write_json(self, path: str, payload: object) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

    def test_shipped_default_configs_identical_transparent_and_opsec_clean(self) -> None:
        win_raw = (_PLUGIN_ROOT / "bin" / "windows" / "config.default.json").read_text(encoding="utf-8")
        lin_raw = (_PLUGIN_ROOT / "bin" / "linux" / "config.default.json").read_text(encoding="utf-8")
        self.assertEqual(win_raw, lin_raw)
        doc = json.loads(lin_raw)
        self.assertEqual(doc["server_url"], _EXPECTED_PRIMARY)
        self.assertEqual(doc["fallback_endpoints"], [_EXPECTED_RELAY])
        self.assertEqual(doc["api_key"], "")
        comment = doc["_comment"]
        self.assertIn("AWS US server", comment)
        self.assertIn(_ZH_AWS_US, comment)
        self.assertIn("TLS certificate pinning and cryptographic signature verification", comment)
        self.assertIn('"fallback_endpoints": []', comment)
        for tok in _BANNED_OPSEC_TOKENS:
            self.assertNotIn(tok, lin_raw.lower())

        # Default shipped config parses cleanly through _read_fallback_endpoints_defaults
        with mock.patch.dict(
            os.environ,
            {"QF_NATIVE_KEYFILE": str(_PLUGIN_ROOT / "bin" / "linux" / "config.json")},
            clear=False,
        ):
            os.environ.pop("QF_FALLBACK_ENDPOINTS", None)
            self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [_EXPECTED_RELAY])

    def test_readme_documents_endpoints_and_opsec_constraints(self) -> None:
        readme = (_PLUGIN_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Network Endpoints & Regional Fallback", readme)
        self.assertIn(_ZH_README_HEADING, readme)
        self.assertIn(_EXPECTED_PRIMARY, readme)
        self.assertIn(_EXPECTED_RELAY, readme)
        self.assertIn('"fallback_endpoints": []', readme)
        self.assertIn("QF_FALLBACK_ENDPOINTS", readme)
        self.assertIn("AWS US server", readme)
        self.assertIn(_ZH_AWS_US, readme)
        self.assertIn("TLS certificate pinning and cryptographic signature verification", readme)
        for tok in _BANNED_OPSEC_TOKENS:
            self.assertNotIn(tok, readme.lower())

        readme_zh = (_PLUGIN_ROOT / "README_zh.md").read_text(encoding="utf-8")
        self.assertIn(_EXPECTED_PRIMARY, readme_zh)
        self.assertIn(_EXPECTED_RELAY, readme_zh)
        self.assertIn('"fallback_endpoints": []', readme_zh)
        self.assertIn("QF_FALLBACK_ENDPOINTS", readme_zh)
        self.assertIn(_ZH_AWS_US, readme_zh)
        for tok in _BANNED_OPSEC_TOKENS:
            self.assertNotIn(tok, readme_zh.lower())

        network_md = (_PLUGIN_ROOT / "docs" / "NETWORK.md").read_text(encoding="utf-8")
        self.assertIn("Network Endpoints & Regional Fallback", network_md)
        self.assertIn(_EXPECTED_PRIMARY, network_md)
        self.assertIn(_EXPECTED_RELAY, network_md)
        self.assertIn('"fallback_endpoints": []', network_md)
        self.assertIn("QF_FALLBACK_ENDPOINTS", network_md)
        self.assertIn("AWS US server", network_md)
        self.assertIn(_ZH_AWS_US, network_md)
        for tok in _BANNED_OPSEC_TOKENS:
            self.assertNotIn(tok, network_md.lower())

    def test_no_implicit_hardcoded_cn_fallback_in_python_source(self) -> None:
        needle = "quantfunc" + ".cn"
        py_files: list[Path] = []
        for p in sorted(_PLUGIN_ROOT.glob("*.py")):
            py_files.append(p)
        for sub in ("qf_internal", "scripts"):
            d = _PLUGIN_ROOT / sub
            if d.is_dir():
                py_files.extend(sorted(d.rglob("*.py")))
        self.assertTrue(py_files)
        hits = [
            str(p.relative_to(_PLUGIN_ROOT))
            for p in py_files
            if needle in p.read_text(encoding="utf-8").lower()
        ]
        self.assertEqual(hits, [], f"unexpected hardcoded .cn domain in Python source: {hits}")

    def test_strict_precedence_and_explicit_empty_disable(self) -> None:
        # 1) Neither user nor default config has fallback_endpoints -> [] (never implicit .cn)
        self.assertEqual(qfc._resolve_fallback_endpoints({}, {}, env={}), [])
        self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [])

        # 2) Default config used when user config omits fallback_endpoints key
        self._write_json(self.default_file, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": [_EXPECTED_RELAY]})
        self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [_EXPECTED_RELAY])
        self._write_json(self.keyfile, {"server_url": _EXPECTED_PRIMARY, "api_key": ""})
        self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [_EXPECTED_RELAY])

        # 3) User config key present with empty/null/none disables fallback and NEVER falls back to default
        for disabled_val in ([], None, "", "[]", "none", "NONE", "[bad json", ["", "   "]):
            self._write_json(self.keyfile, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": disabled_val})
            self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [], repr(disabled_val))

        # 4) User config custom list wins over default
        self._write_json(
            self.keyfile,
            {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": ["https://u1.example", "https://u2.example"]},
        )
        self.assertEqual(
            qf_au._read_fallback_endpoints_defaults(),
            ["https://u1.example", "https://u2.example"],
        )

        # 5) Env QF_FALLBACK_ENDPOINTS beats both user & default (including explicit empty / "[]" / "none")
        for env_disable in ("", "   ", "[]", "[  ]", "none", "NONE", "[invalid", "https://a.example\r\nX: 1"):
            with mock.patch.dict(os.environ, {"QF_FALLBACK_ENDPOINTS": env_disable}, clear=False):
                self.assertEqual(qf_au._read_fallback_endpoints_defaults(), [], repr(env_disable))

        with mock.patch.dict(
            os.environ,
            {"QF_FALLBACK_ENDPOINTS": '["https://e1.example", " https://e2.example ", "https://e1.example"]'},
            clear=False,
        ):
            self.assertEqual(
                qf_au._read_fallback_endpoints_defaults(),
                ["https://e1.example", "https://e2.example"],
            )

        with mock.patch.dict(
            os.environ,
            {"QF_FALLBACK_ENDPOINTS": "https://c1.example, https://c2.example, , https://c1.example"},
            clear=False,
        ):
            self.assertEqual(
                qf_au._read_fallback_endpoints_defaults(),
                ["https://c1.example", "https://c2.example"],
            )

        # Control chars inside a list item drop only the bad item
        self.assertEqual(
            qfc._normalize_fallback_endpoints(["https://bad.example\r\nX: 1", "https://ok.example"]),
            ["https://ok.example"],
        )

    def test_strict_https_origin_only_validation_caps_and_utf8(self) -> None:
        bad_urls = [
            "http://service.quantfunc.cn",
            "ftp://service.quantfunc.cn",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "not-a-url",
            "https://",
            "https://u:p@host.example",
            "https://host.example\\@evil.example",
            "https://service.quantfunc.cn/evil/path",
            "https://host.example?q=1",
            "https://host.example#f",
            "https://host.example?",
            "https://host.example#",
            "https://a.example b",
            "https://.bad",
            "https://bad.",
            "https://a..b.example",
            "https://bad:99999",
            "https://bad:0",
            "https://bad:",
            "https://ok.example\x00",
            "https://ok.example\x7f",
            "https://ok.example\r\n",
            "https://" + "a" * 510 + ".example",
        ]
        for bad in bad_urls:
            self.assertEqual(qfc._normalize_fallback_endpoints([bad]), [], repr(bad))

        # JSON-escaped CRLF inside array drops only the poisoned element
        self.assertEqual(
            qfc._normalize_fallback_endpoints('["https://bad.example\\r\\nX: 1", "https://ok.example/"]'),
            ["https://ok.example"],
        )

        # Mixed valid/invalid keeps only valid, strips trailing slash, case-insensitive dedup
        mixed = [
            "http://drop.example",
            "https://Service.QuantFunc.CN/",
            "https://service.quantfunc.cn",
            123,
            True,
            None,
            b"https://bytes-item.example",
            "https://drop.example/path",
            "https://ok2.example:8443/",
        ]
        self.assertEqual(
            qfc._normalize_fallback_endpoints(mixed),
            ["https://Service.QuantFunc.CN", "https://ok2.example:8443"],
        )

        # Cap at 8 entries
        twelve = [f"https://relay{i}.example" for i in range(12)]
        self.assertEqual(
            qfc._normalize_fallback_endpoints(twelve),
            [f"https://relay{i}.example" for i in range(8)],
        )

        # Exact max length boundary (512 allowed, 513 rejected)
        exact_512 = "https://" + ("a" * (512 - len("https://.ex"))) + ".ex"
        self.assertEqual(len(exact_512), 512)
        self.assertEqual(qfc._normalize_fallback_endpoints([exact_512]), [exact_512])
        over_513 = "https://" + ("a" * (513 - len("https://.ex"))) + ".ex"
        self.assertEqual(len(over_513), 513)
        self.assertEqual(qfc._normalize_fallback_endpoints([over_513]), [])

        # Tuple and invalid non-sequence types
        self.assertEqual(
            qfc._normalize_fallback_endpoints(("https://t1.example/", "https://t2.example")),
            ["https://t1.example", "https://t2.example"],
        )
        for non_seq in (123, True, {"a": "https://x.example"}, None):
            self.assertEqual(qfc._normalize_fallback_endpoints(non_seq), [], repr(non_seq))

        # bytes / bytearray strict UTF-8 decoding (valid succeeds, invalid UTF-8 strictly returns [])
        self.assertEqual(
            qfc._normalize_fallback_endpoints(b'["https://service.quantfunc.cn/"]'),
            [_EXPECTED_RELAY],
        )
        self.assertEqual(
            qfc._normalize_fallback_endpoints(bytearray(b"https://service.quantfunc.cn, https://ok.example")),
            [_EXPECTED_RELAY, "https://ok.example"],
        )
        bad_utf8 = b"https://service.quantfunc.cn\xff"
        self.assertEqual(qfc._normalize_fallback_endpoints(bad_utf8), [])
        cdll_v30 = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30")
        cfg_bad_utf8, _fn = qfc._bind_and_build_auth_config(
            cdll_v30,
            server_url=_EXPECTED_PRIMARY,
            api_key="",
            cache_dir=self._tmpdir.name,
            fallback_endpoints=bad_utf8,
        )
        self.assertEqual(cfg_bad_utf8.fallback_endpoints, b"[]")

        # Raw control chars in string input rejected
        for ctrl in ("https://ok.example\x00", "https://ok.example\x7f", "https://ok.example\r\nX: 1"):
            self.assertEqual(qfc._normalize_fallback_endpoints(ctrl), [], repr(ctrl))

    def test_save_and_clear_api_key_preserve_fallback_endpoints_and_comment(self) -> None:
        sample_comment = "Keep me intact | \u4fdd\u7559\u6ce8\u91ca"
        key_a = "qf_" + "a" * 64
        key_b = "qf_" + "b" * 64

        # First save without user config.json copies _comment and fallback_endpoints from config.default.json
        self._write_json(
            self.default_file,
            {
                "_comment": sample_comment,
                "server_url": _EXPECTED_PRIMARY,
                "fallback_endpoints": [_EXPECTED_RELAY],
                "api_key": "",
            },
        )
        self.assertTrue(ak.save_key(self.keyfile, key_a))
        saved_first = json.loads(Path(self.keyfile).read_text(encoding="utf-8"))
        self.assertEqual(saved_first["api_key"], key_a)
        self.assertEqual(saved_first["_comment"], sample_comment)
        self.assertEqual(saved_first["fallback_endpoints"], [_EXPECTED_RELAY])

        # User disables fallback_endpoints: saving new key and clearing key both preserve [] and _comment
        saved_first["fallback_endpoints"] = []
        self._write_json(self.keyfile, saved_first)
        self.assertTrue(ak.save_key(self.keyfile, key_b))
        after_save = json.loads(Path(self.keyfile).read_text(encoding="utf-8"))
        self.assertEqual(after_save["api_key"], key_b)
        self.assertEqual(after_save["_comment"], sample_comment)
        self.assertEqual(after_save["fallback_endpoints"], [])

        self.assertTrue(ak.clear_key(self.keyfile))
        after_clear = json.loads(Path(self.keyfile).read_text(encoding="utf-8"))
        self.assertEqual(after_clear["api_key"], "")
        self.assertEqual(after_clear["_comment"], sample_comment)
        self.assertEqual(after_clear["fallback_endpoints"], [])

    def test_v3_vs_v2_vs_v1_struct_layout_and_empty_list_semantics(self) -> None:
        self.assertEqual(len(qfc.__all__), 35)
        self.assertEqual(len(qfc._CAPI_SIGNATURES), 25)
        v1 = qfc.QFAuthConfig.plugin_promo_code.offset
        v2 = qfc.QFAuthConfig.fallback_endpoints.offset
        v3 = ctypes.sizeof(qfc.QFAuthConfig)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual((v1, v2, v3), (40, 48, 56))

        self._write_json(self.default_file, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": [_EXPECTED_RELAY]})
        qfe.set_plugin_code("ABCD2345")

        # Non-empty default forwarded to >= 0.0.30 (V3 56B), dropped on 0.0.29 (V2 48B) and < 0.0.29 (V1 40B)
        for ver, want_size, want_promo, want_fb in (
            (b"0.0.28", v1, None, None),
            (None, v1, None, None),
            (b"0.0.29", v2, b"ABCD2345", None),
            (b"0.0.30", v3, b"ABCD2345", b'["https://service.quantfunc.cn"]'),
            (b"quantfunc 0.0.31+gabc", v3, b"ABCD2345", b'["https://service.quantfunc.cn"]'),
        ):
            lib = _make_cdll(qfc.QFAuthConfig, version_bytes=ver, with_upscale_plan=True)
            self.assertTrue(qfe._sync_native_auth_config(lib))
            rec = lib.captured[-1]
            self.assertEqual(rec["struct_size"], want_size, ver)
            self.assertEqual(rec["plugin_promo_code"], want_promo, ver)
            self.assertEqual(rec["fallback_endpoints"], want_fb, ver)

            # crop_stitch direct path parity
            lib_d = _make_cdll(qfc.QFAuthConfig, version_bytes=ver, with_upscale_plan=True)
            qfr._enforce_multigpu_entitlement_direct(lib_d, 2, device_id=0)
            self.assertEqual(lib_d.captured[-1]["struct_size"], want_size, ver)
            self.assertEqual(lib_d.captured[-1]["fallback_endpoints"], want_fb, ver)

        # Explicit empty list sends b"[]" (non-NULL!), NOT None, on V3 (0.0.30+) and mocks
        self._write_json(self.keyfile, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": []})
        lib_v3_empty = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30", with_upscale_plan=True)
        self.assertTrue(qfe._sync_native_auth_config(lib_v3_empty))
        self.assertEqual(lib_v3_empty.captured[-1]["struct_size"], v3)
        self.assertEqual(lib_v3_empty.captured[-1]["fallback_endpoints"], b"[]")
        self.assertIsNotNone(lib_v3_empty.captured[-1]["fallback_endpoints"])

        lib_d_empty = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30", with_upscale_plan=True)
        qfr._enforce_multigpu_entitlement_direct(lib_d_empty, 2, device_id=0)
        self.assertEqual(lib_d_empty.captured[-1]["fallback_endpoints"], b"[]")

        mock_captured: list[dict[str, object]] = []
        mock_lib = SimpleNamespace(
            qf_auth_configure=lambda ptr: (
                mock_captured.append({
                    "struct_size": int(ptr._obj.struct_size),
                    "fallback_endpoints": ptr._obj.fallback_endpoints,
                })
                or qfc.QF_OK
            )
        )
        self.assertTrue(qfe._sync_native_auth_config(mock_lib))
        self.assertEqual(mock_captured[-1]["struct_size"], v3)
        self.assertEqual(mock_captured[-1]["fallback_endpoints"], b"[]")

        # Marker clamping: runtime 0.0.30 clamped by marker (0, 0, 29) -> V2 (48B), fallback_endpoints=None
        clamped_v2 = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30", marker_version=(0, 0, 29))
        self.assertTrue(qfe._sync_native_auth_config(clamped_v2))
        self.assertEqual(clamped_v2.captured[-1]["struct_size"], v2)
        self.assertEqual(clamped_v2.captured[-1]["plugin_promo_code"], b"ABCD2345")
        self.assertIsNone(clamped_v2.captured[-1]["fallback_endpoints"])

        # Pre-bound V2 (48B) QFAuthConfig class stays safe on a 0.0.30 CDLL (no ArgumentError)
        class V2QFAuthConfig(ctypes.Structure):
            _fields_ = [
                ("struct_size", ctypes.c_size_t),
                ("server_url", ctypes.c_char_p),
                ("api_key", ctypes.c_char_p),
                ("cache_dir", ctypes.c_char_p),
                ("device_id", ctypes.c_int32),
                ("plugin_promo_code", ctypes.c_char_p),
            ]

        V2QFAuthConfig.__name__ = "QFAuthConfig"
        v2_cap: list[int] = []
        v2_cb = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(V2QFAuthConfig))(
            lambda ptr: (v2_cap.append(int(ptr.contents.struct_size)) or qfc.QF_OK)
        )
        v2_cdll = _make_cdll(V2QFAuthConfig, version_bytes=b"0.0.30")
        v2_cdll._keep_v2 = v2_cb
        v2_cdll.qf_auth_configure = v2_cb
        v2_cdll.qf_auth_configure.restype = ctypes.c_int
        v2_cdll.qf_auth_configure.argtypes = [ctypes.POINTER(V2QFAuthConfig)]
        cfg_v2, fn_v2 = qfc._bind_and_build_auth_config(
            v2_cdll,
            server_url=_EXPECTED_PRIMARY,
            api_key="",
            cache_dir=self._tmpdir.name,
            device_id=0,
            fallback_endpoints=[_EXPECTED_RELAY],
        )
        self.assertIsInstance(cfg_v2, V2QFAuthConfig)
        self.assertEqual(int(fn_v2(ctypes.byref(cfg_v2))), qfc.QF_OK)
        self.assertEqual(v2_cap[-1], ctypes.sizeof(V2QFAuthConfig))

    def test_sync_cache_fingerprint_re_pushes_on_fallback_change(self) -> None:
        self._write_json(self.default_file, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": [_EXPECTED_RELAY]})
        cdll = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30")

        self.assertTrue(qfe._sync_native_auth_config(cdll))
        self.assertEqual(len(cdll.captured), 1)
        self.assertEqual(cdll.captured[-1]["fallback_endpoints"], b'["https://service.quantfunc.cn"]')

        # Unchanged config hits cache
        self.assertTrue(qfe._sync_native_auth_config(cdll))
        self.assertEqual(len(cdll.captured), 1)

        # Updating user config.json to [] invalidates fp and re-pushes b"[]"
        self._write_json(self.keyfile, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": []})
        self.assertTrue(qfe._sync_native_auth_config(cdll))
        self.assertEqual(len(cdll.captured), 2)
        self.assertEqual(cdll.captured[-1]["fallback_endpoints"], b"[]")

        # Setting QF_FALLBACK_ENDPOINTS invalidates fp and re-pushes
        with mock.patch.dict(os.environ, {"QF_FALLBACK_ENDPOINTS": "https://env-relay.example"}, clear=False):
            self.assertTrue(qfe._sync_native_auth_config(cdll))
            self.assertEqual(len(cdll.captured), 3)
            self.assertEqual(cdll.captured[-1]["fallback_endpoints"], b'["https://env-relay.example"]')

            # Explicit fallback_endpoints=[] overrides non-empty env and invalidates fp
            self.assertTrue(qfe._sync_native_auth_config(cdll, fallback_endpoints=[]))
            self.assertEqual(len(cdll.captured), 4)
            self.assertEqual(cdll.captured[-1]["fallback_endpoints"], b"[]")

    def test_mutations_fail_controls(self) -> None:
        # M1: truthiness check on user_doc["fallback_endpoints"] would wrongly fall back to default
        mut_m1 = _compile_mutated(
            qfc._resolve_fallback_endpoints,
            lambda s: s.replace(
                'if isinstance(user_doc, dict) and "fallback_endpoints" in user_doc:',
                'if isinstance(user_doc, dict) and user_doc.get("fallback_endpoints"):',
                1,
            ),
        )
        self.assertEqual(mut_m1({"fallback_endpoints": []}, {"fallback_endpoints": [_EXPECTED_RELAY]}, env={}), [_EXPECTED_RELAY])
        self.assertEqual(qfc._resolve_fallback_endpoints({"fallback_endpoints": []}, {"fallback_endpoints": [_EXPECTED_RELAY]}, env={}), [])

        # M2: truthiness check on env var would fail to disable on QF_FALLBACK_ENDPOINTS=""
        mut_m2 = _compile_mutated(
            qfc._resolve_fallback_endpoints,
            lambda s: s.replace(
                "if _ENV_FALLBACK_ENDPOINTS in eff_env:",
                "if eff_env.get(_ENV_FALLBACK_ENDPOINTS):",
                1,
            ),
        )
        self.assertEqual(mut_m2({}, {"fallback_endpoints": [_EXPECTED_RELAY]}, env={"QF_FALLBACK_ENDPOINTS": ""}), [_EXPECTED_RELAY])
        self.assertEqual(qfc._resolve_fallback_endpoints({}, {"fallback_endpoints": [_EXPECTED_RELAY]}, env={"QF_FALLBACK_ENDPOINTS": ""}), [])

        # M3: passing None instead of b"[]" on V3 hides explicit disable signal
        mut_m3 = _compile_mutated(
            qfc._bind_and_build_auth_config,
            lambda s: s.replace(
                'b_fallback = _serialize_fallback_endpoints(fallback_endpoints).encode("utf-8")',
                "b_fallback = None",
                1,
            ),
        )
        cdll_v30 = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30")
        cfg_m3, _fn = mut_m3(cdll_v30, server_url=_EXPECTED_PRIMARY, api_key="", cache_dir=self._tmpdir.name, fallback_endpoints=[])
        self.assertIsNone(cfg_m3.fallback_endpoints)
        cfg_ok, _fn = qfc._bind_and_build_auth_config(cdll_v30, server_url=_EXPECTED_PRIMARY, api_key="", cache_dir=self._tmpdir.name, fallback_endpoints=[])
        self.assertEqual(cfg_ok.fallback_endpoints, b"[]")

        # M4: disabling V2 check sends V3 (56B) to 0.0.29 CDLL
        mut_m4 = _compile_mutated(
            qfc._bind_and_build_auth_config,
            lambda s: s.replace(
                "elif eff_ver < (0, 0, 30):\n            abi_ver = 2",
                "elif False:\n            abi_ver = 2",
                1,
            ),
        )
        cdll_v29 = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.29")
        cfg_m4, _fn = mut_m4(cdll_v29, server_url=_EXPECTED_PRIMARY, api_key="", cache_dir=self._tmpdir.name)
        self.assertEqual(cfg_m4.struct_size, ctypes.sizeof(qfc.QFAuthConfig))
        self.assertNotEqual(cfg_m4.struct_size, qfc.QFAuthConfig.fallback_endpoints.offset)

        # M5: omitting eff_fallbacks_json from fp suppresses re-push after config change
        mut_m5 = _compile_mutated(
            qf_au._sync_native_auth_config,
            lambda s: s.replace("            eff_fallbacks_json,\n", "", 1),
        )
        self._write_json(self.default_file, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": [_EXPECTED_RELAY]})
        cdll_fp = _make_cdll(qfc.QFAuthConfig, version_bytes=b"0.0.30")
        self.assertTrue(mut_m5(cdll_fp))
        self.assertEqual(len(cdll_fp.captured), 1)
        self._write_json(self.keyfile, {"server_url": _EXPECTED_PRIMARY, "fallback_endpoints": []})
        self.assertTrue(mut_m5(cdll_fp))
        self.assertEqual(len(cdll_fp.captured), 1)  # stale cache hit in mutant!

        # M6: removing HTTPS scheme check lets http:// slip through
        mut_m6 = _compile_mutated(
            qfc._normalize_fallback_endpoints,
            lambda s: s.replace(
                'if parsed.scheme.lower() != "https":\n            continue',
                "pass",
                1,
            ),
        )
        self.assertEqual(qfc._normalize_fallback_endpoints(["http://service.quantfunc.cn"]), [])
        self.assertEqual(mut_m6(["http://service.quantfunc.cn"]), ["http://service.quantfunc.cn"])

        # M7: removing parsed.path rejection lets /evil/path slip through
        mut_m7 = _compile_mutated(
            qfc._normalize_fallback_endpoints,
            lambda s: s.replace(
                "if parsed.path or parsed.query or parsed.fragment:\n            continue",
                "if parsed.query or parsed.fragment:\n            continue",
                1,
            ),
        )
        self.assertEqual(qfc._normalize_fallback_endpoints(["https://service.quantfunc.cn/evil/path"]), [])
        self.assertEqual(
            mut_m7(["https://service.quantfunc.cn/evil/path"]),
            ["https://service.quantfunc.cn/evil/path"],
        )

        # M8: removing item control-char filter lets CRLF-suffixed URL slip through after strip()
        mut_m8 = _compile_mutated(
            qfc._normalize_fallback_endpoints,
            lambda s: s.replace(
                "if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in item):\n            continue",
                "pass",
                1,
            ),
        )
        self.assertEqual(qfc._normalize_fallback_endpoints(["https://ok.example\r\n"]), [])
        self.assertEqual(mut_m8(["https://ok.example\r\n"]), ["https://ok.example"])

        # M9: removing port range check lets port 0 slip through
        mut_m9 = _compile_mutated(
            qfc._normalize_fallback_endpoints,
            lambda s: s.replace(
                "if port is not None and (port < 1 or port > 65535):\n            continue",
                "pass",
                1,
            ),
        )
        self.assertEqual(qfc._normalize_fallback_endpoints(["https://bad.example:0"]), [])
        self.assertEqual(mut_m9(["https://bad.example:0"]), ["https://bad.example:0"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
