#!/usr/bin/env python3
"""Unit, ABI-compatibility, concurrency, and mutation tests for plugin promo code forwarding (C01-C05).

Covers:
  - C01: qf_engine.set_plugin_code / get_plugin_code positive/negative/CRLF/non-string/8-thread
         concurrency, frozen 35-symbol qf_capi.__all__, 40B/48B/56B QFAuthConfig layout, and zero
         __init__.py pollution.
  - C02: qf_engine._sync_native_auth_config 4-level precedence, real unbound ctypes._CFuncPtr
         lazy binding (qf_version & qf_auth_configure), _DummyCDLL(ctypes.CDLL) bound-method
         safety, and 40B/48B/56B fail-safe downgrade (<0.0.29 / 0.0.29 / *-pc / None / >=0.0.30).
  - C03: qf_region_refine._enforce_multigpu_entitlement_direct standalone path with both
         qfe_mod is None (pure-ctypes fallback) and qfe_mod loaded, 0.0.28 / *-pc / None / 0.0.29 / 0.0.30,
         _UnboundCFuncPtr, and _DummyCDLL(ctypes.CDLL) bound-method safety.
  - C05 (M6): Mutation arms catching skipped V1 downgrade, removed ctypes._CFuncPtr guard,
         reversed QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE precedence, removed CRLF guard, and
         removed qf_version restype lazy binding.
"""

from __future__ import annotations

import ast
import ctypes
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
import unittest
from unittest import mock

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402

import qf_capi as qfc  # noqa: E402
import qf_engine as qfe  # noqa: E402

if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
    sys.modules["numpy"] = types.ModuleType("numpy")

import qf_region_refine as qfr  # noqa: E402

_VALID_PROMO_RE = re.compile(r"^[A-HJ-NP-Z2-9]{8}$", re.ASCII)


class _UnboundCFuncPtr(ctypes._CFuncPtr):
    """Real ctypes._CFuncPtr matching an unbound CDLL function (restype=c_int, argtypes=None)."""

    _flags_ = ctypes.CFUNCTYPE(ctypes.c_int)._flags_
    _restype_ = ctypes.c_int


def _make_unbound_cdll(
    auth_struct_cls,
    *,
    version_bytes: bytes | None,
    with_upscale_plan: bool = False,
    marker_version=None,
    override_version=None,
):
    """Build a ctypes.CDLL subclass exposing real unbound ctypes._CFuncPtr symbols."""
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
            "plugin_promo_code": cfg.plugin_promo_code,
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

    class _RealLikeCDLL(ctypes.CDLL):
        def __init__(self):
            self._keep_refs = keep_refs
            self.captured = captured
            self.qf_auth_configure = unbound_auth
            if unbound_ver is not None:
                self.qf_version = unbound_ver
            if marker_version is not None:
                self._qf_marker_version = marker_version
            if override_version is not None:
                self._qf_engine_version = override_version
            if with_upscale_plan:
                self.qf_upscale_plan_tiles = lambda _p: qfc.QF_OK
                self.qf_default_upscale_tile_plan_params = lambda: qfc.QFUpscaleTilePlanParams(
                    struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams)
                )

        def __getattr__(self, name):
            raise AttributeError(name)

        def qf_last_error(self):
            return b""

    return _RealLikeCDLL()


def _make_dummy_bound_method_cdll(
    *,
    version_bytes: bytes | None = None,
    with_upscale_plan: bool = False,
):
    """Build a _DummyCDLL(ctypes.CDLL) whose qf_auth_configure/qf_version are Python bound methods."""
    captured: list[dict[str, object]] = []

    class _DummyCDLL(ctypes.CDLL):
        def __init__(self):
            self.captured = captured

        def __getattr__(self, name):
            raise AttributeError(name)

        def qf_auth_configure(self, cfg_ptr):
            cfg = getattr(cfg_ptr, "_obj", cfg_ptr)
            captured.append({
                "struct_size": int(cfg.struct_size),
                "server_url": cfg.server_url,
                "api_key": cfg.api_key,
                "cache_dir": cfg.cache_dir,
                "device_id": int(cfg.device_id),
                "plugin_promo_code": cfg.plugin_promo_code,
                "fallback_endpoints": getattr(cfg, "fallback_endpoints", None),
            })
            return qfc.QF_OK

        def qf_last_error(self):
            return b""

    if version_bytes is not None:
        def _qf_version(self):
            return version_bytes

        _DummyCDLL.qf_version = _qf_version

    if with_upscale_plan:
        def _qf_upscale_plan_tiles(self, _p):
            return qfc.QF_OK

        _DummyCDLL.qf_upscale_plan_tiles = _qf_upscale_plan_tiles

    return _DummyCDLL()


def _make_mock_lib():
    """Non-CDLL mock library recording QFAuthConfig calls."""
    captured: list[dict[str, object]] = []

    def _auth_configure(cfg_ptr):
        cfg = getattr(cfg_ptr, "_obj", cfg_ptr)
        captured.append({
            "struct_size": int(cfg.struct_size),
            "server_url": cfg.server_url,
            "api_key": cfg.api_key,
            "cache_dir": cfg.cache_dir,
            "device_id": int(cfg.device_id),
            "plugin_promo_code": cfg.plugin_promo_code,
            "fallback_endpoints": getattr(cfg, "fallback_endpoints", None),
        })
        return qfc.QF_OK

    return SimpleNamespace(
        captured=captured,
        qf_auth_configure=_auth_configure,
        qf_upscale_plan_tiles=lambda _p: qfc.QF_OK,
        qf_default_upscale_tile_plan_params=lambda: qfc.QFUpscaleTilePlanParams(
            struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams)
        ),
        qf_last_error=lambda: b"",
    )


def _compile_mutated_func(func, transform, extra_globals=None):
    """Compile an in-memory mutated copy of `func` without touching files on disk."""
    src = inspect.getsource(func)
    mutated = transform(src)
    assert mutated != src, f"mutation had no effect on {func.__name__}"
    ns = dict(func.__globals__)
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mutated, f"<mutant:{func.__name__}>", "exec"), ns)  # noqa: S102
    return ns[func.__name__]


class PluginPromoCodeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="qf_promo_test_")
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "QUANTFUNC_PLUGIN_CODE": "",
                "QF_PLUGIN_CODE": "",
                "QUANTFUNC_API_KEY": "",
                "QF_SERVER_URL": "https://service.quantfunc.com",
                "QF_CACHE_DIR": os.path.join(self._tmpdir.name, "cache"),
                "QF_NATIVE_KEYFILE": os.path.join(self._tmpdir.name, "missing_config.json"),
            },
            clear=False,
        )
        self._env_patch.start()
        qfe.set_plugin_code(None)

    def tearDown(self) -> None:
        qfe.set_plugin_code(None)
        self._env_patch.stop()
        self._tmpdir.cleanup()

    # ── C01 ────────────────────────────────────────────────────────────────────
    def test_c01_set_get_validation_matrix_and_abi_freeze(self) -> None:
        # Frozen 35-symbol qf_capi.__all__ & 25-symbol _CAPI_SIGNATURES
        self.assertEqual(len(qfc.__all__), 35)
        self.assertEqual(len(qfc._CAPI_SIGNATURES), 25)
        for priv in (
            "_normalize_plugin_promo_code",
            "_resolve_env_plugin_promo_code",
            "_normalize_fallback_endpoints",
            "_resolve_fallback_endpoints",
            "_serialize_fallback_endpoints",
            "_probe_cdll_engine_version_tuple",
            "_bind_and_build_auth_config",
        ):
            self.assertNotIn(priv, qfc.__all__)
            self.assertTrue(callable(getattr(qfc, priv)))

        # 40B -> 48B -> 56B layout on 64-bit; offsetof strictly precedes sizeof on all platforms
        v1_offset = qfc.QFAuthConfig.plugin_promo_code.offset
        v2_size = qfc.QFAuthConfig.fallback_endpoints.offset
        v3_size = ctypes.sizeof(qfc.QFAuthConfig)
        self.assertLess(v1_offset, v2_size)
        self.assertLess(v2_size, v3_size)
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(v1_offset, 40)
            self.assertEqual(v2_size, 48)
            self.assertEqual(v3_size, 56)
            self.assertEqual(qfe.QFAuthConfig.plugin_promo_code.offset, 40)
            self.assertEqual(qfe.QFAuthConfig.fallback_endpoints.offset, 48)
            self.assertEqual(ctypes.sizeof(qfe.QFAuthConfig), 56)

        # Target engine version & UA sync
        self.assertEqual(qfe._TARGET_ENGINE_VERSION, "0.0.30")
        self.assertEqual(qfe._ENGINE_HTTP_USER_AGENT, "QuantFunc-ComfyUI/0.0.30")

        # __init__.py must remain untouched (no set_plugin_code / get_plugin_code exports)
        init_tree = ast.parse(read_logical_source(_PLUGIN_ROOT, "__init__.py"))
        top_defs = {
            n.name for n in init_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertNotIn("set_plugin_code", top_defs)
        self.assertNotIn("get_plugin_code", top_defs)

        # Positive normalization matrix (full 32-char alphabet, incl. 'L', spaces/tabs, mixed case)
        for raw, expected in (
            ("abcdefgh", "ABCDEFGH"),
            ("jklmnpqr", "JKLMNPQR"),
            ("stuvwxyz", "STUVWXYZ"),
            ("23456789", "23456789"),
            (" abcd2345 ", "ABCD2345"),
            ("\tHjKmNp29\t", "HJKMNP29"),
            (" al234567\t", "AL234567"),
        ):
            self.assertEqual(qfc._normalize_plugin_promo_code(raw), expected)
            self.assertEqual(qfe.set_plugin_code(raw), expected)
            self.assertEqual(qfe.get_plugin_code(), expected)

        # Negative / malformed / CRLF / homoglyph / non-string inputs silently return None
        invalid_samples = (
            None,
            "",
            "   \t  ",
            "ABCD234",
            "ABCD23456",
            "A" * 65536,
            "0BCD2345",
            "1BCD2345",
            "IBCD2345",
            "iBCD2345",
            "OBCD2345",
            "oBCD2345",
            "ABCD2345\r\nX-Injected: 1",
            "\r\nABCD2345",
            "ABCD2345\n",
            "ABCD2345\r",
            "ABCD2345\0EVIL",
            "\vABCD2345",
            "\fABCD2345",
            "\x7fABCD2345",
            "ABCD:234",
            "ABCD 234",
            "\u0410BCD2345",  # Cyrillic A
            "ABCD234\u0131",  # Turkish dotless i
            "\u017fBCD2345",  # Latin small long s (uppercases to ASCII 'S' if isascii() omitted!)
            "\u212aBCD2345",  # Kelvin sign (uppercases to ASCII 'K' if isascii() omitted!)
            "\uff21BCD2345",  # Fullwidth A
            12345678,
            b"ABCD2345",
            ["ABCD2345"],
            object(),
        )
        for bad in invalid_samples:
            self.assertEqual(qfc._normalize_plugin_promo_code(bad), "", repr(bad))
            self.assertIsNone(qfe.set_plugin_code(bad), repr(bad))
            self.assertIsNone(qfe.get_plugin_code(), repr(bad))

        # Clearing explicit code falls back to environment precedence (QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE)
        with mock.patch.dict(
            os.environ,
            {"QUANTFUNC_PLUGIN_CODE": "efgh6789", "QF_PLUGIN_CODE": "jklm2345"},
            clear=False,
        ):
            self.assertEqual(qfe.set_plugin_code("abcd2345"), "ABCD2345")
            self.assertEqual(qfe.get_plugin_code(), "ABCD2345")
            # Invalid explicit value clears stored code and falls back to env
            self.assertIsNone(qfe.set_plugin_code("00000000"))
            self.assertEqual(qfe.get_plugin_code(), "EFGH6789")
            # Explicit None also falls back to env
            self.assertEqual(qfe.set_plugin_code("abcd2345"), "ABCD2345")
            self.assertIsNone(qfe.set_plugin_code(None))
            self.assertEqual(qfe.get_plugin_code(), "EFGH6789")

        # Invalid QUANTFUNC_PLUGIN_CODE falls back to valid QF_PLUGIN_CODE
        with mock.patch.dict(
            os.environ,
            {"QUANTFUNC_PLUGIN_CODE": "BAD\r\nCODE", "QF_PLUGIN_CODE": " \tjklm2345 "},
            clear=False,
        ):
            self.assertEqual(qfe.get_plugin_code(), "JKLM2345")

    def test_c01_eight_thread_concurrency_stress(self) -> None:
        errors: list[BaseException] = []
        valid_pool = ("ABCD2345", "EFGH6789", "JKLM2345", "NPQR6789")
        inputs = (*valid_pool, None, "", "00000000", "ABCD2345\r\nX-Evil: 1", 999)
        barrier = threading.Barrier(8)

        def _worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for i in range(500):
                    raw = inputs[(tid + i) % len(inputs)]
                    out_set = qfe.set_plugin_code(raw)
                    if out_set is not None and not _VALID_PROMO_RE.fullmatch(out_set):
                        raise AssertionError(f"unexpected set_plugin_code result: {out_set!r}")
                    out_get = qfe.get_plugin_code()
                    if out_get is not None and not _VALID_PROMO_RE.fullmatch(out_get):
                        raise AssertionError(f"unexpected get_plugin_code result: {out_get!r}")
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
            self.assertFalse(th.is_alive())
        self.assertEqual(errors, [])

    # ── C02 ────────────────────────────────────────────────────────────────────
    def test_c02_sync_native_auth_precedence_and_four_quadrant_cdll_compat(self) -> None:
        v1_size = qfe.QFAuthConfig.plugin_promo_code.offset
        v2_size = qfe.QFAuthConfig.fallback_endpoints.offset
        v3_size = ctypes.sizeof(qfe.QFAuthConfig)

        # 1) 4-level precedence on non-CDLL mock: explicit arg > set_plugin_code > QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE
        mock_lib = _make_mock_lib()
        with mock.patch.dict(
            os.environ,
            {"QUANTFUNC_PLUGIN_CODE": "pqrs6789", "QF_PLUGIN_CODE": "tuvw2345"},
            clear=False,
        ):
            qfe.set_plugin_code("jklm2345")
            self.assertTrue(qfe._sync_native_auth_config(mock_lib, plugin_promo_code=" abcd2345 "))
            self.assertEqual(mock_lib.captured[-1]["struct_size"], v3_size)
            self.assertEqual(mock_lib.captured[-1]["plugin_promo_code"], b"ABCD2345")
            self.assertEqual(mock_lib.captured[-1]["fallback_endpoints"], b"[]")

            # Invalid explicit arg falls back to set_plugin_code()
            self.assertTrue(qfe._sync_native_auth_config(mock_lib, plugin_promo_code="BAD!\r\n"))
            self.assertEqual(mock_lib.captured[-1]["plugin_promo_code"], b"JKLM2345")

            # Clear set_plugin_code -> falls back to QUANTFUNC_PLUGIN_CODE
            qfe.set_plugin_code(None)
            self.assertTrue(qfe._sync_native_auth_config(mock_lib))
            self.assertEqual(mock_lib.captured[-1]["plugin_promo_code"], b"PQRS6789")

        # Invalid QUANTFUNC_PLUGIN_CODE -> falls back to QF_PLUGIN_CODE
        with mock.patch.dict(
            os.environ,
            {"QUANTFUNC_PLUGIN_CODE": "INVALID0", "QF_PLUGIN_CODE": "tuvw2345"},
            clear=False,
        ):
            self.assertTrue(qfe._sync_native_auth_config(mock_lib))
            self.assertEqual(mock_lib.captured[-1]["plugin_promo_code"], b"TUVW2345")

        # All invalid / empty -> NULL pointer (None), never dirty bytes
        with mock.patch.dict(
            os.environ,
            {"QUANTFUNC_PLUGIN_CODE": "ABCD2345\r\nX: 1", "QF_PLUGIN_CODE": "00000000"},
            clear=False,
        ):
            self.assertTrue(qfe._sync_native_auth_config(mock_lib, plugin_promo_code="O1I0BAD!"))
            self.assertEqual(mock_lib.captured[-1]["struct_size"], v3_size)
            self.assertIsNone(mock_lib.captured[-1]["plugin_promo_code"])
            self.assertEqual(mock_lib.captured[-1]["fallback_endpoints"], b"[]")

        # 2) Real unbound ctypes._CFuncPtr lazy binding & 40B/48B/56B CDLL fail-safe
        qfe.set_plugin_code("ABCD2345")
        for ver_bytes, want_size, want_promo, want_fb in (
            (b"0.0.28", v1_size, None, None),
            (b"quantfunc 0.0.25-pc", v1_size, None, None),
            (None, v1_size, None, None),
            (b"not-a-version", v1_size, None, None),
            (b"0.0.29", v2_size, b"ABCD2345", None),
            (b"quantfunc 0.0.30+g1234", v3_size, b"ABCD2345", b"[]"),
        ):
            cdll_lib = _make_unbound_cdll(qfe.QFAuthConfig, version_bytes=ver_bytes)
            self.assertIsInstance(cdll_lib, ctypes.CDLL)
            self.assertIsInstance(cdll_lib.qf_auth_configure, ctypes._CFuncPtr)
            self.assertIsNone(cdll_lib.qf_auth_configure.argtypes)
            if ver_bytes is not None:
                self.assertIsInstance(cdll_lib.qf_version, ctypes._CFuncPtr)
                self.assertIs(cdll_lib.qf_version.restype, ctypes.c_int)

            self.assertTrue(qfe._sync_native_auth_config(cdll_lib))
            self.assertEqual(cdll_lib.qf_auth_configure.argtypes, [ctypes.POINTER(qfe.QFAuthConfig)])
            self.assertIs(cdll_lib.qf_auth_configure.restype, ctypes.c_int)
            if ver_bytes is not None:
                self.assertIs(cdll_lib.qf_version.restype, ctypes.c_char_p)
                self.assertEqual(cdll_lib.qf_version.argtypes, [])
            self.assertEqual(cdll_lib.captured[-1]["struct_size"], want_size, ver_bytes)
            self.assertEqual(cdll_lib.captured[-1]["plugin_promo_code"], want_promo, ver_bytes)
            self.assertEqual(cdll_lib.captured[-1]["fallback_endpoints"], want_fb, ver_bytes)

        # Marker-version clamping (runtime 0.0.29 clamped by marker 0.0.28 -> fail-safe 40B)
        clamped_cdll = _make_unbound_cdll(
            qfe.QFAuthConfig, version_bytes=b"0.0.29", marker_version=(0, 0, 28)
        )
        self.assertTrue(qfe._sync_native_auth_config(clamped_cdll))
        self.assertEqual(clamped_cdll.captured[-1]["struct_size"], v1_size)
        self.assertIsNone(clamped_cdll.captured[-1]["plugin_promo_code"])

        # 3) _DummyCDLL(ctypes.CDLL) with Python bound methods -> zero AttributeError & 40B/48B/56B safe
        for ver_bytes, want_size, want_promo in (
            (None, v1_size, None),
            (b"0.0.28", v1_size, None),
            (b"0.0.29", v2_size, b"ABCD2345"),
            (b"0.0.30", v3_size, b"ABCD2345"),
        ):
            dummy = _make_dummy_bound_method_cdll(version_bytes=ver_bytes)
            self.assertIsInstance(dummy, ctypes.CDLL)
            self.assertNotIsInstance(dummy.qf_auth_configure, ctypes._CFuncPtr)
            self.assertTrue(qfe._sync_native_auth_config(dummy))
            self.assertEqual(dummy.captured[-1]["struct_size"], want_size, ver_bytes)
            self.assertEqual(dummy.captured[-1]["plugin_promo_code"], want_promo, ver_bytes)

    # ── C03 ────────────────────────────────────────────────────────────────────
    def test_c03_region_refine_direct_entitlement_with_and_without_qfe_mod(self) -> None:
        v1_size = qfc.QFAuthConfig.plugin_promo_code.offset
        v2_size = qfc.QFAuthConfig.fallback_endpoints.offset
        v3_size = ctypes.sizeof(qfc.QFAuthConfig)

        # (a) qfe_mod is None: pure-ctypes fallback resolves env promo code & 40B/48B/56B fail-safe
        orig_sibling_import = qfr._sibling_import

        def _no_qfe_sibling(name):
            if name == "qf_engine":
                return None
            return orig_sibling_import(name)

        with (
            mock.patch.object(qfr, "_sibling_import", side_effect=_no_qfe_sibling),
            mock.patch.dict(
                os.environ,
                {"QUANTFUNC_PLUGIN_CODE": "abcd2345", "QF_PLUGIN_CODE": "efgh6789"},
                clear=False,
            ),
        ):
            for ver_bytes, want_size, want_promo in (
                (b"0.0.28", v1_size, None),
                (b"quantfunc 0.0.25-pc", v1_size, None),
                (None, v1_size, None),
                (b"0.0.29", v2_size, b"ABCD2345"),
                (b"0.0.30", v3_size, b"ABCD2345"),
            ):
                cdll_lib = _make_unbound_cdll(
                    qfc.QFAuthConfig, version_bytes=ver_bytes, with_upscale_plan=True
                )
                qfr._enforce_multigpu_entitlement_direct(cdll_lib, 2, device_id=0)
                self.assertEqual(cdll_lib.qf_auth_configure.argtypes, [ctypes.POINTER(qfc.QFAuthConfig)])
                if ver_bytes is not None:
                    self.assertIs(cdll_lib.qf_version.restype, ctypes.c_char_p)
                self.assertEqual(cdll_lib.captured[-1]["struct_size"], want_size, ver_bytes)
                self.assertEqual(cdll_lib.captured[-1]["plugin_promo_code"], want_promo, ver_bytes)

            # _DummyCDLL lacking qf_upscale_plan_tiles: passes qf_auth_configure with 40B & zero AttributeError
            dummy_no_plan = _make_dummy_bound_method_cdll(version_bytes=None, with_upscale_plan=False)
            with self.assertRaisesRegex(RuntimeError, "qf_upscale_plan_tiles"):
                qfr._enforce_multigpu_entitlement_direct(dummy_no_plan, 2, device_id=0)
            self.assertEqual(dummy_no_plan.captured[-1]["struct_size"], v1_size)
            self.assertIsNone(dummy_no_plan.captured[-1]["plugin_promo_code"])

            # _DummyCDLL with bound-method qf_version == 0.0.29 & qf_upscale_plan_tiles
            dummy_v29 = _make_dummy_bound_method_cdll(version_bytes=b"0.0.29", with_upscale_plan=True)
            qfr._enforce_multigpu_entitlement_direct(dummy_v29, 2, device_id=0)
            self.assertEqual(dummy_v29.captured[-1]["struct_size"], v2_size)
            self.assertEqual(dummy_v29.captured[-1]["plugin_promo_code"], b"ABCD2345")

            # Marker clamping inside pure-ctypes probe fallback
            clamped = _make_unbound_cdll(
                qfc.QFAuthConfig,
                version_bytes=b"0.0.29",
                marker_version=(0, 0, 28),
                with_upscale_plan=True,
            )
            qfr._enforce_multigpu_entitlement_direct(clamped, 2, device_id=0)
            self.assertEqual(clamped.captured[-1]["struct_size"], v1_size)
            self.assertIsNone(clamped.captured[-1]["plugin_promo_code"])

            # Non-CDLL mock receives 56B + promo code + b"[]"
            mock_lib = _make_mock_lib()
            qfr._enforce_multigpu_entitlement_direct(mock_lib, 2, device_id=0)
            self.assertEqual(mock_lib.captured[-1]["struct_size"], v3_size)
            self.assertEqual(mock_lib.captured[-1]["plugin_promo_code"], b"ABCD2345")
            self.assertEqual(mock_lib.captured[-1]["fallback_endpoints"], b"[]")

        # (b) qfe_mod present: picks up qfe.set_plugin_code() over env
        qfe.set_plugin_code("hjkL2345")
        with mock.patch.dict(os.environ, {"QUANTFUNC_PLUGIN_CODE": "efgh6789"}, clear=False):
            cdll_v29 = _make_unbound_cdll(
                qfc.QFAuthConfig, version_bytes=b"0.0.29", with_upscale_plan=True
            )
            qfr._enforce_multigpu_entitlement_direct(cdll_v29, 2, device_id=0)
            self.assertEqual(cdll_v29.captured[-1]["struct_size"], v2_size)
            self.assertEqual(cdll_v29.captured[-1]["plugin_promo_code"], b"HJKL2345")

            cdll_v28 = _make_unbound_cdll(
                qfc.QFAuthConfig, version_bytes=b"0.0.28", with_upscale_plan=True
            )
            qfr._enforce_multigpu_entitlement_direct(cdll_v28, 2, device_id=0)
            self.assertEqual(cdll_v28.captured[-1]["struct_size"], v1_size)
            self.assertIsNone(cdll_v28.captured[-1]["plugin_promo_code"])

    def test_c03_shared_cdll_cross_module_standalone_and_package_mode(self) -> None:
        """Shared real ctypes.CDLL across qf_engine & qf_region_refine has zero ArgumentError in both modes."""
        # 1) Standalone canonicalization: qf_engine and qf_capi share the exact same QFAuthConfig class
        self.assertIs(qfe.QFAuthConfig, qfc.QFAuthConfig)
        v1_size = qfc.QFAuthConfig.plugin_promo_code.offset
        v2_size = qfc.QFAuthConfig.fallback_endpoints.offset
        v3_size = ctypes.sizeof(qfc.QFAuthConfig)

        qfe.set_plugin_code("ABCD2345")
        for ver_bytes, want_size, want_promo in (
            (b"0.0.30", v3_size, b"ABCD2345"),
            (b"0.0.29", v2_size, b"ABCD2345"),
            (b"0.0.28", v1_size, None),
        ):
            # Forward order: qf_engine -> qf_region_refine on the SAME real ctypes.CDLL
            shared_fwd = _make_unbound_cdll(
                qfc.QFAuthConfig, version_bytes=ver_bytes, with_upscale_plan=True
            )
            self.assertTrue(qfe._sync_native_auth_config(shared_fwd))
            qfr._enforce_multigpu_entitlement_direct(shared_fwd, 2, device_id=0)
            self.assertEqual(len(shared_fwd.captured), 2)
            for rec in shared_fwd.captured:
                self.assertEqual(rec["struct_size"], want_size, ver_bytes)
                self.assertEqual(rec["plugin_promo_code"], want_promo, ver_bytes)

            # Reverse order: qf_region_refine -> qf_engine on the SAME real ctypes.CDLL
            shared_rev = _make_unbound_cdll(
                qfc.QFAuthConfig, version_bytes=ver_bytes, with_upscale_plan=True
            )
            qfr._enforce_multigpu_entitlement_direct(shared_rev, 2, device_id=0)
            self.assertTrue(qfe._sync_native_auth_config(shared_rev))
            self.assertEqual(len(shared_rev.captured), 2)
            for rec in shared_rev.captured:
                self.assertEqual(rec["struct_size"], want_size, ver_bytes)
                self.assertEqual(rec["plugin_promo_code"], want_promo, ver_bytes)

        # 2) Simulated package mode (__package__ != ""): pkg.qf_engine & pkg.qf_region_refine share pkg.qf_capi
        pkg_name = "qf_pkg_promo_shared_test"
        pkg_mod = types.ModuleType(pkg_name)
        pkg_mod.__path__ = [str(_PLUGIN_ROOT)]
        pkg_mod.__package__ = pkg_name
        sys.modules[pkg_name] = pkg_mod
        pkg_qfe = None
        try:
            pkg_qfc = importlib.import_module(f"{pkg_name}.qf_capi")
            pkg_qfe = importlib.import_module(f"{pkg_name}.qf_engine")
            pkg_qfr = importlib.import_module(f"{pkg_name}.qf_region_refine")
            self.assertIs(pkg_qfe.QFAuthConfig, pkg_qfc.QFAuthConfig)
            pkg_v1 = pkg_qfc.QFAuthConfig.plugin_promo_code.offset
            pkg_v2 = pkg_qfc.QFAuthConfig.fallback_endpoints.offset
            pkg_v3 = ctypes.sizeof(pkg_qfc.QFAuthConfig)
            pkg_qfe.set_plugin_code("EFGH6789")

            for ver_bytes, want_size, want_promo in (
                (b"0.0.30", pkg_v3, b"EFGH6789"),
                (b"0.0.29", pkg_v2, b"EFGH6789"),
                (b"0.0.28", pkg_v1, None),
            ):
                # Forward order: pkg.qf_engine -> pkg.qf_region_refine
                pkg_fwd = _make_unbound_cdll(
                    pkg_qfc.QFAuthConfig, version_bytes=ver_bytes, with_upscale_plan=True
                )
                self.assertTrue(pkg_qfe._sync_native_auth_config(pkg_fwd))
                pkg_qfr._enforce_multigpu_entitlement_direct(pkg_fwd, 2, device_id=0)
                self.assertEqual(len(pkg_fwd.captured), 2)
                for rec in pkg_fwd.captured:
                    self.assertEqual(rec["struct_size"], want_size, ver_bytes)
                    self.assertEqual(rec["plugin_promo_code"], want_promo, ver_bytes)

                # Reverse order: pkg.qf_region_refine -> pkg.qf_engine
                pkg_rev = _make_unbound_cdll(
                    pkg_qfc.QFAuthConfig, version_bytes=ver_bytes, with_upscale_plan=True
                )
                pkg_qfr._enforce_multigpu_entitlement_direct(pkg_rev, 2, device_id=0)
                self.assertTrue(pkg_qfe._sync_native_auth_config(pkg_rev))
                self.assertEqual(len(pkg_rev.captured), 2)
                for rec in pkg_rev.captured:
                    self.assertEqual(rec["struct_size"], want_size, ver_bytes)
                    self.assertEqual(rec["plugin_promo_code"], want_promo, ver_bytes)
        finally:
            if pkg_qfe is not None:
                pkg_qfe.set_plugin_code(None)
            for mod_name in [k for k in sys.modules if k == pkg_name or k.startswith(f"{pkg_name}.")]:
                sys.modules.pop(mod_name, None)

        # 3) Defensive existing_argtypes guard when a caller pre-bound a duplicate QFAuthConfig class
        dup_spec = importlib.util.spec_from_file_location("qf_capi_dup_guard_test", _PLUGIN_ROOT / "qf_capi.py")
        dup_capi = importlib.util.module_from_spec(dup_spec)
        dup_spec.loader.exec_module(dup_capi)
        self.assertIsNot(dup_capi.QFAuthConfig, qfc.QFAuthConfig)
        dup_cdll = _make_unbound_cdll(dup_capi.QFAuthConfig, version_bytes=b"0.0.29", with_upscale_plan=True)
        dup_cdll.qf_auth_configure.restype = ctypes.c_int
        dup_cdll.qf_auth_configure.argtypes = [ctypes.POINTER(dup_capi.QFAuthConfig)]
        cfg, fn = qfc._bind_and_build_auth_config(
            dup_cdll,
            server_url="https://service.quantfunc.com",
            api_key="",
            cache_dir=self._tmpdir.name,
            device_id=0,
            plugin_promo_code="ABCD2345",
            engine_version_fn=None,
        )
        self.assertIsInstance(cfg, dup_capi.QFAuthConfig)
        self.assertEqual(int(fn(ctypes.byref(cfg))), qfc.QF_OK)
        self.assertEqual(dup_cdll.captured[-1]["struct_size"], dup_capi.QFAuthConfig.fallback_endpoints.offset)
        self.assertEqual(dup_cdll.captured[-1]["plugin_promo_code"], b"ABCD2345")

        # Pre-bound legacy 40B QFAuthConfig (no plugin_promo_code field) must not raise ArgumentError
        class LegacyQFAuthConfig(ctypes.Structure):
            _fields_ = [
                ("struct_size", ctypes.c_size_t),
                ("server_url", ctypes.c_char_p),
                ("api_key", ctypes.c_char_p),
                ("cache_dir", ctypes.c_char_p),
                ("device_id", ctypes.c_int),
            ]

        LegacyQFAuthConfig.__name__ = "QFAuthConfig"
        legacy_captured = []
        legacy_cb_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(LegacyQFAuthConfig))

        def _legacy_auth_cb(cfg_ptr):
            c = cfg_ptr.contents
            legacy_captured.append({"struct_size": int(c.struct_size), "device_id": int(c.device_id)})
            return qfc.QF_OK

        legacy_cb = legacy_cb_type(_legacy_auth_cb)
        legacy_cdll = _make_unbound_cdll(LegacyQFAuthConfig, version_bytes=b"0.0.29", with_upscale_plan=True)
        legacy_cdll._keep_legacy_cb = legacy_cb
        legacy_cdll.qf_auth_configure = legacy_cb
        legacy_cdll.qf_auth_configure.restype = ctypes.c_int
        legacy_cdll.qf_auth_configure.argtypes = [ctypes.POINTER(LegacyQFAuthConfig)]
        cfg_leg, fn_leg = qfc._bind_and_build_auth_config(
            legacy_cdll,
            server_url="https://service.quantfunc.com",
            api_key="",
            cache_dir=self._tmpdir.name,
            device_id=0,
            plugin_promo_code="ABCD2345",
            engine_version_fn=None,
        )
        self.assertIsInstance(cfg_leg, LegacyQFAuthConfig)
        self.assertEqual(int(fn_leg(ctypes.byref(cfg_leg))), qfc.QF_OK)
        self.assertEqual(legacy_captured[-1]["struct_size"], ctypes.sizeof(LegacyQFAuthConfig))

    def test_c03_probe_cdll_engine_version_tuple_direct_edge_cases(self) -> None:
        """Direct unit tests for _probe_cdll_engine_version_tuple edge cases."""
        # lib is None -> None
        self.assertIsNone(qfc._probe_cdll_engine_version_tuple(None))

        # _qf_engine_version override (tuple & string) via override_version param
        cdll_ov_tup = _make_unbound_cdll(
            qfc.QFAuthConfig, version_bytes=b"0.0.28", override_version=(0, 0, 29)
        )
        self.assertEqual(qfc._probe_cdll_engine_version_tuple(cdll_ov_tup), (0, 0, 29))

        cdll_ov_str = _make_unbound_cdll(
            qfc.QFAuthConfig, version_bytes=b"0.0.29", override_version="0.0.28"
        )
        self.assertEqual(qfc._probe_cdll_engine_version_tuple(cdll_ov_str), (0, 0, 28))

        # Bool-tuple override is rejected (does not bypass runtime version check)
        cdll_bool_ov = _make_unbound_cdll(
            qfc.QFAuthConfig, version_bytes=b"0.0.28", override_version=(True, 0, 29)
        )
        self.assertEqual(qfc._probe_cdll_engine_version_tuple(cdll_bool_ov), (0, 0, 28))

        # Bool-tuple override with no qf_version -> None
        cdll_bool_only = _make_unbound_cdll(
            qfc.QFAuthConfig, version_bytes=None, override_version=(False, 0, 29)
        )
        self.assertIsNone(qfc._probe_cdll_engine_version_tuple(cdll_bool_only))

        # qf_version raising exception -> None
        def _boom():
            raise RuntimeError("qf_version boom")

        self.assertIsNone(qfc._probe_cdll_engine_version_tuple(SimpleNamespace(qf_version=_boom)))

        # qf_version returning unparseable string, empty bytes, or non-string -> None
        for bad_ret in (b"garbage-ver", b"", "", "not.a.ver", 12345, None):
            lib_bad = SimpleNamespace(qf_version=lambda _r=bad_ret: _r)
            self.assertIsNone(qfc._probe_cdll_engine_version_tuple(lib_bad), repr(bad_ret))

    # ── C05 (M6 Mutations) ─────────────────────────────────────────────────────
    def test_c05_m6_mutations_fail_controls(self) -> None:
        v1_size = qfc.QFAuthConfig.plugin_promo_code.offset
        v2_size = qfc.QFAuthConfig.fallback_endpoints.offset

        # M6a: Skipping V1 downgrade (sending V2 48B to 0.0.28) breaks 40B contract on qf_region_refine
        mut_no_v1 = _compile_mutated_func(
            qfc._bind_and_build_auth_config,
            lambda s: s.replace(
                "if eff_ver is None or eff_ver < (0, 0, 29):\n            abi_ver = 1",
                "if False:\n            abi_ver = 1",
                1,
            ),
        )
        with mock.patch.object(qfc, "_bind_and_build_auth_config", mut_no_v1):
            cdll_v28 = _make_unbound_cdll(
                qfc.QFAuthConfig, version_bytes=b"0.0.28", with_upscale_plan=True
            )
            qfr._enforce_multigpu_entitlement_direct(cdll_v28, 2, device_id=0)
            self.assertEqual(cdll_v28.captured[-1]["struct_size"], v2_size)
            self.assertNotEqual(cdll_v28.captured[-1]["struct_size"], v1_size)

        # M6b: Removing isinstance(fn, ctypes._CFuncPtr) guard crashes _DummyCDLL(ctypes.CDLL) with AttributeError
        mut_no_cfunc_guard = _compile_mutated_func(
            qfc._bind_and_build_auth_config,
            lambda s: s.replace(
                "if is_real_cdll and isinstance(fn, ctypes._CFuncPtr):",
                "if is_real_cdll:",
                1,
            ),
        )
        dummy = _make_dummy_bound_method_cdll(version_bytes=b"0.0.28", with_upscale_plan=True)
        with mock.patch.object(qfc, "_bind_and_build_auth_config", mut_no_cfunc_guard):
            with self.assertRaises(AttributeError):
                qfr._enforce_multigpu_entitlement_direct(dummy, 2, device_id=0)

        # M6c: Reversing QUANTFUNC_PLUGIN_CODE > QF_PLUGIN_CODE env precedence turns C02 assertion RED
        with (
            mock.patch.object(qfc, "_ENV_PLUGIN_CODE_VARS", ("QF_PLUGIN_CODE", "QUANTFUNC_PLUGIN_CODE")),
            mock.patch.dict(
                os.environ,
                {"QUANTFUNC_PLUGIN_CODE": "ABCD2345", "QF_PLUGIN_CODE": "EFGH6789"},
                clear=False,
            ),
        ):
            self.assertEqual(qfc._resolve_env_plugin_promo_code(), "EFGH6789")
            self.assertNotEqual(qfc._resolve_env_plugin_promo_code(), "ABCD2345")

        # M6d: Removing CRLF / control-char rejection lets "\r\nABCD2345" slip through (turns C01 RED)
        mut_no_crlf = _compile_mutated_func(
            qfc._normalize_plugin_promo_code,
            lambda s: s.replace(
                '    for ch in raw:\n        code = ord(ch)\n        if (code < 0x20 and code != 0x09) or code == 0x7F:\n            return ""\n    trimmed = raw.strip(" \\t")',
                "    trimmed = raw.strip()",
                1,
            ),
        )
        self.assertEqual(qfc._normalize_plugin_promo_code("\r\nABCD2345"), "")
        self.assertEqual(mut_no_crlf("\r\nABCD2345"), "ABCD2345")

        # M6e: Removing qf_version ctypes._CFuncPtr restype=c_char_p binding breaks unbound CDLL version probe
        mut_no_ver_bind = _compile_mutated_func(
            qfe._raw_engine_version_str,
            lambda s: s.replace(
                "    if isinstance(fn, ctypes._CFuncPtr):\n"
                "        try:\n"
                "            fn.restype = ctypes.c_char_p\n"
                "            fn.argtypes = []\n"
                "        except (AttributeError, TypeError):\n"
                "            pass\n",
                "",
                1,
            ),
        )
        unbound_v28 = _make_unbound_cdll(qfe.QFAuthConfig, version_bytes=b"0.0.28")
        # Mutated call reads c_int (pointer truncated to int) -> fails to return "0.0.28"
        self.assertIsNone(mut_no_ver_bind(unbound_v28))
        # Production call lazily binds restype=c_char_p -> succeeds
        self.assertEqual(qfe._raw_engine_version_str(unbound_v28), "0.0.28")


if __name__ == "__main__":
    unittest.main(verbosity=2)
