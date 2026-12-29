#!/usr/bin/env python3
"""The API key field of the QuantFunc loaders (a valid key typed there wins and is saved to
user config.json; a field with nothing typed defaults empty ("") and shows only user config.json's personal key
shortened, never config.default.json's starter key; clearing a saved personal key sends clear: true).

ComfyUI saves every widget value into the workflow and every prompt input into each image and video it saves, and it
has no secret widget a custom node can use. So the key is never a widget value or a prompt value: the field
(web/quantfunc_api_key.js) is a native text row that is never saved and only ever holds "" or the shortened key, and a
queued prompt carries a reference
(POST /quantfunc/api_key) that only this ComfyUI process turns back into the key.

  A  qf_api_key, pure Python
    A1 a field key is what the QuantFunc service mints (qf_ + 64 lowercase hex); anything else is refused loud and
       never echoed
    A2 an empty field (or none: the script is absent) is "no field key"
    A3 a key written into a prompt directly is refused, never echoed; so is a non-string value
    A4 a reference this process never issued is refused (never read as empty)
    A5 a reference holds no key material; it is stable within a process (ComfyUI's node cache) and differs across
       processes
    A6 the route: {"key": k} -> {"ref": r} resolving to k (surrounding whitespace dropped); empty without clear -> ""
       without touching config.json; {"key": "", "clear": true} -> clears existing config.json keeping every other
       field (no-op when absent or unreadable); contradictory {"key": non-empty, "clear": true} or non-bool clear or
       anything else -> 400 without echoing. GET shows user config.json's key only shortened ("" when absent, whitespace,
       or non-string); a well-formed POSTed key is saved to config.json keeping every other field (created, from the
       defaults, when missing); a malformed key, or an unreadable config.json, is never written
    A7 add_api_key_input gives ANY loader class the hidden input: the key is published only while the loader runs (reset
       after, also on an exception), the loader never receives the api_key argument, an unusable value fails before
       the loader runs, the class's own spec dicts are untouched and the signature gains a keyword-only api_key
  B  the plugin (needs COMFY_ROOT)
    B1 every registered QuantFunc*Loader (derived from NODE_CLASS_MAPPINGS, not a list) takes api_key as a HIDDEN input
       (ComfyUI never makes a plain, saved widget for it), and ComfyUI hands a hidden input's prompt value to it
    B2 precedence: a field key wins, and neither QUANTFUNC_API_KEY nor config.json is read; no field key reads
       QUANTFUNC_API_KEY > user config.json > shipped config.default.json (including fallback when config.json has an
       empty/whitespace/non-string api_key, preserving user server_url); the plugin ships config.default.json and never
       config.json (a git update would stash a saved key away)
    B3 each loader hands its field key to the models its build makes (a LoRA rebuild too); an unusable field fails the
       loader before its builder runs
    B4 the key reaches the create, never the pipeline cache key: two keys share one prepared pipeline
    B5 another key on a live pipeline switches it in place (quantfunc_set_api_key) once, without a create; an emptied
       field switches back to the config.json / default key; with no key there it is refused, never set_api_key(""); a
       switch the engine refuses fails the run without the key in the message, and the next run retries it
    B6 no field key anywhere: config.json is read once, at the create, and nothing is ever switched
    B7 no key reaches a log line or an error message
    B8 ComfyUI can serve the field's script (WEB_DIRECTORY), and a serving ComfyUI gets the route
  C  web/quantfunc_api_key.js under Node (skipped without node)
    C1 exactly the QuantFunc nodes that declare the hidden api_key input (the four loaders, and a loader added later)
       get one native text row named api_key, never saved into a workflow, placed with the value inputs just above the
       first switch (last when the node has none), with placeholder "Optional (leave empty)" and banned-vocab-clean
       tooltip; another pack's node never does
    C2 a fresh empty field sends nothing and queues ""; a key is POSTed to /quantfunc/api_key and only the reference is
       queued, also when the prompt is queued while the field is still being edited
    C3 a refused POST fails the queue (including deferred clear failure during blur -> serializeValue); the plain key
       is never queued and failed clear rolls back saved display
    C4 a field with nothing typed defaults to "" and shows user config.json's key when set (shortened); leaving or
       clearing the field updates user config.json (POST {"key": "", "clear": true} when clearing a saved key), and
       every live row without its own typed key syncs while a removed node's row is dropped and a sibling with its own
       typed key keeps it; the browser keeps no copy
    C5 (masked preview) the row shows a typed key shortened, qf_ + its first and last 4 characters, never
       more (short text shows only the prefix); on the canvas, a click opens ComfyUI's value dialog EMPTY and masked,
       and the script never puts the whole key on the widget; a cancelled dialog changes nothing
    C6 the Vue node view's inline input (the frontend writes each keystroke to the widget and calls its callback) is
       masked while typed and committed when it loses focus, then shows the key shortened, unmasked; editing or
       backspacing a shortened/masked value containing "…" never mutates typed, masks to password, or POSTs; clearing
       and queueing before blur (Ctrl+Enter), blurring then immediately queueing (inflightClear), undoing back to "…",
       and retyping during or before blur are properly serialized without race or stale clear

MUTATION (each goes RED): accept any non-empty field key -> A1; read "" as a key -> A2/B3; return the plain key for a
non-reference -> A3; read an unknown reference as empty -> A4; make the reference the key or a slice of it -> A5; echo
the value in a 400, accept clear:true with non-empty key, or clear without clear:true -> A6; never reset the published
key, or pass api_key on to the loader -> A7; skip the attach for the loaders -> B1; let QUANTFUNC_API_KEY beat the
field key, read config.json with one, or drop default fallback for cleared config.json -> B2; drop the ContextVar
hand-off in family_build -> B3; put the key into create_cfg -> B4; drop the switch in ensure(), send set_api_key(""),
or record a switch before the engine accepted it -> B5; read config.json in ensure() for a default consumer -> B6;
print the key in the switch line -> B7; drop WEB_DIRECTORY -> B8; draw the field on every node or on another pack's
node, save it (serialize true) or queue the plain key, or queue a stale key while the field is edited -> C1/C2; fall
back to the plain key on a refused POST or drop clear rollback -> C3; skip the GET or the POST on leaving, refresh no
other row or keep a removed one, or keep a copy in localStorage -> C4; show the whole key, open the dialog with the
widget's value or unmasked, or read a cancel as an empty key -> C5; commit the Vue input on every keystroke or never,
leave it unmasked while typed or masked after, treat "…" edits as typed keys, drop pendingClear/inflightClear, or
forget to reset pendingClear on undo to "…" -> C6; save a malformed key, drop config.json's other fields, or write it in
place -> A6.

Run:  python tests/api_key_test.py      (B needs COMFY_ROOT; C needs node)
"""
import asyncio
import contextlib
import ctypes
import importlib.util
import io
import json
import logging
import os
from pathlib import Path
import shutil
import struct
try:
    import torch as _preload_torch  # noqa: F401  # keep C extension pinned across mock.patch.dict(sys.modules)
except ImportError:
    pass
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
if str(PLUGIN) not in sys.path:
    sys.path.insert(0, str(PLUGIN))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402

_spec = importlib.util.spec_from_file_location("qf_api_key_under_test", PLUGIN / "qf_api_key.py")
ak = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ak)

HEX = "0123456789abcdef"
KEY = "qf_" + HEX * 4                  # well formed; built at run time, never a real key
KEY2 = "qf_" + HEX[::-1] * 4
DEFAULT_KEY = "qf_" + "7" * 64         # stands in for the key of config.json
SHORT = "qf_0123…cdef"                 # KEY shortened: qf_ + its first and last 4 characters
SHORT2 = "qf_fedc…3210"                # KEY2 shortened
DEFAULT_SHORT = "qf_7777…7777"         # DEFAULT_KEY shortened
DEFAULT_URL = "https://service.quantfunc.com"
MALFORMED = ("qf_" + "a" * 63, "qf_" + "a" * 65, "QF_" + "a" * 64, "qf_" + "A" * 64, "qf-" + "a" * 64,
             "qf_" + "a" * 62 + "zz", "a" * 67, "qf_" + "a" * 32 + " " + "a" * 31)
LOADERS = ("QuantFuncLTXLoader", "QuantFuncH3Loader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader")


def skip(case, why):
    print(f"[SKIP] {case.id()}: {why}")     # tests/run_plugin_tests.py counts these
    case.skipTest(why)


# ── A: qf_api_key ─────────────────────────────────────────────────────────────────────────────────────────────────────
class FieldKey(unittest.TestCase):
    def test_a_well_formed_key_behind_its_reference_is_the_field_key(self):
        self.assertEqual(ak.field_key(ak.remember(KEY)), KEY)

    def test_a_malformed_key_is_refused_loud_and_never_echoed(self):
        for bad in MALFORMED:
            with self.subTest(bad=bad), self.assertRaises(RuntimeError) as cm:
                ak.field_key(ak.remember(bad))
            self.assertNotIn(bad, str(cm.exception))
            self.assertIn("qf_", str(cm.exception))     # it names the shape a key has

    def test_an_empty_field_is_no_field_key(self):
        for empty in ("", "   \t\n", None):
            self.assertIsNone(ak.field_key(empty))

    def test_a_key_written_into_the_prompt_is_refused_and_never_echoed(self):
        for plain in (KEY, "  " + KEY, "hello"):
            with self.subTest(plain=plain), self.assertRaises(RuntimeError) as cm:
                ak.field_key(plain)
            self.assertNotIn(KEY, str(cm.exception))

    def test_a_non_string_field_is_refused(self):       # ComfyUI does not validate hidden inputs
        for value in (5, ["qfk:" + "0" * 32], {"ref": 1}):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                ak.field_key(value)

    def test_a_reference_this_process_never_issued_is_refused(self):
        with self.assertRaises(RuntimeError):
            ak.field_key("qfk:" + "0" * 32)

    def test_plan_tiers_and_format_license_auth_error(self):
        tiers = ak.plan_tiers()
        self.assertEqual(set(tiers.keys()), {"free", "vip", "studio", "team"})
        self.assertEqual(tiers["free"]["price_usd_mo"], 0)
        self.assertEqual(tiers["free"]["int4_trial_days"], 7)
        self.assertTrue(tiers["free"]["non_int4_offline"])
        self.assertIn("ideogram46", tiers["free"]["excluded_families"])
        self.assertIn("fibo2", tiers["free"]["excluded_families"])
        self.assertEqual((tiers["vip"]["price_usd_mo"], tiers["vip"]["price_usd_yr"], tiers["vip"]["seats"], tiers["vip"]["max_gpus_per_machine"], tiers["vip"]["allow_pro_cards"]), (12, 120, 1, 2, False))
        self.assertEqual((tiers["studio"]["price_usd_mo"], tiers["studio"]["price_usd_yr"], tiers["studio"]["seats"], tiers["studio"]["max_gpus_per_machine"], tiers["studio"]["allow_pro_cards"]), (69, 690, 6, 4, True))
        self.assertEqual((tiers["team"]["price_usd_mo"], tiers["team"]["price_usd_yr"], tiers["team"]["seats"], tiers["team"]["max_gpus_per_machine"], tiers["team"]["allow_pro_cards"]), (219, 2190, 20, 8, True))
        self.assertTrue(all("devices" not in tiers[k] for k in tiers))
        self.assertTrue(tiers["vip"]["uid_only"])

        err_409_fallback = ak.format_license_auth_error("409 MACHINE_LIMIT_REACHED")
        self.assertIn("Personal 1 seat", err_409_fallback)
        self.assertIn("Studio 6 seats", err_409_fallback)
        self.assertIn("Team 20 seats", err_409_fallback)
        self.assertNotIn("Studio 15", err_409_fallback)
        self.assertNotIn("Team 30", err_409_fallback)

        err_409 = ak.format_license_auth_error('409 MACHINE_LIMIT_REACHED slots_used=2 slots_limit=2')
        self.assertIn("2/2 seats used", err_409)
        self.assertNotIn("devices bound", err_409)
        self.assertIn("QuantFunc account", err_409)
        self.assertNotIn("account UID", err_409)
        self.assertNotIn("6-digit", err_409)

        parsed_seats = ak.parse_auth_guidance(
            "[QF_GUIDANCE:MACHINE_LIMIT_REACHED] Seat quota full 3/6 seats used "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        self.assertEqual((parsed_seats.get("slots_used"), parsed_seats.get("slots_limit")), (3, 6))
        parsed_legacy = ak.parse_auth_guidance(
            "[QF_GUIDANCE:MACHINE_LIMIT_REACHED] Quota 2/2 devices "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        self.assertEqual((parsed_legacy.get("slots_used"), parsed_legacy.get("slots_limit")), (2, 2))

        err_426 = ak.format_license_auth_error("426 UPGRADE_REQUIRED")
        self.assertIn("426 UPGRADE_REQUIRED", err_426)
        self.assertIn("python update.py", err_426)

        err_lic = ak.format_license_auth_error("QF_ERR_AUTH: subscription inactive")
        self.assertIn("https://www.quantfunc.com/account", err_lic)
        self.assertIn("QUANTFUNC_API_KEY", err_lic)
        self.assertNotIn(".qf_license", err_lic)
        self.assertNotIn("QF_LICENSE_PATH", err_lic)

        err_default = ak.format_license_auth_error("invalid token")
        self.assertIn("QUANTFUNC_API_KEY", err_default)
        self.assertNotIn(KEY, err_default)


def _load_plugin_mod(mod_name, rel_path):
    p = str(PLUGIN)
    if p not in sys.path:
        sys.path.insert(0, p)
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    if rel_path == f"{mod_name}.py":
        return __import__(mod_name)
    spec = importlib.util.spec_from_file_location(mod_name, PLUGIN / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_modelpatcher_mod(mod_name, qfe_mod, *, mutator=None):
    pkg_name = f"_qf_mp_pkg_{mod_name}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PLUGIN)]
    sol_spec = importlib.util.spec_from_file_location(f"{pkg_name}.qf_sol", PLUGIN / "qf_sol.py")
    sol_mod = importlib.util.module_from_spec(sol_spec)
    sol_spec.loader.exec_module(sol_mod)

    stub_mods = {
        pkg_name: pkg,
        f"{pkg_name}.qf_engine": qfe_mod,
        f"{pkg_name}.qf_sol": sol_mod,
    }
    if "torch" not in sys.modules:
        try:
            __import__("torch")
        except ImportError:
            stub_mods["torch"] = types.SimpleNamespace(
                float32="fp32",
                float16="fp16",
                bfloat16="bf16",
                nn=types.SimpleNamespace(
                    Module=type("Module", (), {"__init__": lambda self: None}),
                    Parameter=lambda x, **_kw: x,
                ),
                empty=lambda *_a, **_kw: None,
                cuda=types.SimpleNamespace(is_available=lambda: False),
            )
    if "comfy.model_patcher" not in sys.modules:
        comfy_pkg = types.ModuleType("comfy")
        comfy_pkg.__path__ = []
        comfy_mp = types.ModuleType("comfy.model_patcher")
        comfy_mp.ModelPatcher = type("ModelPatcher", (), {})
        comfy_conds = types.ModuleType("comfy.conds")
        comfy_mb = types.ModuleType("comfy.model_base")
        comfy_mm = types.ModuleType("comfy.model_management")
        comfy_nt = types.ModuleType("comfy.nested_tensor")
        comfy_pe = types.ModuleType("comfy.patcher_extension")
        comfy_pkg.conds = comfy_conds
        comfy_pkg.model_base = comfy_mb
        comfy_pkg.model_management = comfy_mm
        comfy_pkg.model_patcher = comfy_mp
        comfy_pkg.nested_tensor = comfy_nt
        comfy_pkg.patcher_extension = comfy_pe
        stub_mods.update({
            "comfy": comfy_pkg,
            "comfy.conds": comfy_conds,
            "comfy.model_base": comfy_mb,
            "comfy.model_management": comfy_mm,
            "comfy.model_patcher": comfy_mp,
            "comfy.nested_tensor": comfy_nt,
            "comfy.patcher_extension": comfy_pe,
        })

    sm_path = PLUGIN / "qf_internal" / "model_patchers" / "session_mixin.py"
    src = sm_path.read_text(encoding="utf-8")
    if mutator is not None:
        src = mutator(src)
    full_name = f"qf_internal.model_patchers.{mod_name}"
    mod = types.ModuleType(full_name)
    mod.__file__ = str(sm_path)
    mod.__package__ = "qf_internal.model_patchers"
    with mock.patch.dict(sys.modules, stub_mods):
        sys.modules[full_name] = mod
        try:
            exec(compile(src, str(sm_path), "exec"), mod.__dict__)
        finally:
            sys.modules.pop(full_name, None)
    mod._CtxKeyAssigner = mod._cp._CtxKeyAssigner
    return mod


class AuthGuidancePython(unittest.TestCase):
    """C01-C04: guidance parsing, strict URL allowlist, S2 empty defaults, CDLL/mock auth sync & zero swallow."""

    def test_shipped_defaults_empty_api_key(self):
        for plat in ("linux", "windows"):
            p = PLUGIN / "bin" / plat / "config.default.json"
            doc = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(doc.get("api_key"), "", f"{p} must ship empty api_key")
            self.assertEqual(doc.get("server_url"), "https://service.quantfunc.com")

    def test_parse_all_7_codes_unknown_fallback_and_head_anchor(self):
        cases = [
            ("TRIAL_EXPIRED_SUBSCRIBE_REQUIRED", True, "subscribe_and_set_api_key", 403),
            ("API_KEY_REQUIRED", True, "set_api_key", 401),
            ("INVALID_API_KEY", True, "check_api_key", 401),
            ("SUBSCRIPTION_REQUIRED", False, "subscribe", 403),
            ("SUBSCRIPTION_PAST_DUE", False, "update_payment_method", 403),
            ("MACHINE_LIMIT_REACHED", False, "unbind_or_upgrade", 409),
            ("UPGRADE_REQUIRED", False, "upgrade_client", 426),
            ("PRO_CARD_NOT_ALLOWED", False, "upgrade", 403),
            ("GPU_COUNT_LIMIT_EXCEEDED", False, "upgrade", 403),
            ("BINDING_OFFLINE_LOCKED", False, "manage_devices", 409),
            ("K_SM120_USE_NVFP4", False, "use_nvfp4", 400),
            ("TRIAL_ACCOUNT_LOGIN_REQUIRED", True, "sign_in_and_set_api_key", 403),
            ("EMAIL_VERIFICATION_REQUIRED", False, "verify_email", 403),
            ("DISPOSABLE_EMAIL_NOT_ALLOWED", False, "use_standard_email", 403),
            ("LICENSE_USER_MISMATCH", True, "check_api_key", 403),
            ("LIC_FILE_SECURITY", False, "fix_license_file_permissions", 403),
        ]
        self.assertEqual({c for c, *_ in cases}, set(ak._GUIDANCE_CODE_DEFAULTS.keys()))
        for code, req_key, action, status in cases:
            raw = (
                f"[QF_GUIDANCE:{code}] Action required for {code} slots_used=2 slots_limit=2 "
                "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
            )
            parsed = ak.parse_auth_guidance(raw)
            self.assertIsNotNone(parsed, code)
            self.assertEqual(parsed["error_code"], code)
            self.assertTrue(parsed["known_code"])
            self.assertEqual(parsed["requires_api_key"], req_key)
            self.assertEqual(parsed["action"], action)
            self.assertEqual(parsed["http_status"], status)
            self.assertEqual(parsed["upgrade_url"], "https://www.quantfunc.com/#pricing")
            self.assertEqual(parsed["account_url"], "https://www.quantfunc.com/account")

        unk = ak.parse_auth_guidance(
            "[QF_GUIDANCE:FUTURE_UNKNOWN_V9] New policy details "
            "(pricing: https://quantfunc.com/#pricing | account: https://quantfunc.com/account)"
        )
        self.assertIsNotNone(unk)
        self.assertEqual(unk["error_code"], "FUTURE_UNKNOWN_V9")
        self.assertFalse(unk["known_code"])
        self.assertFalse(unk["requires_api_key"])
        self.assertEqual(unk["action"], "")

        for spoof in (
            "prefix [QF_GUIDANCE:SUBSCRIPTION_REQUIRED] x (pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
            "\n[QF_GUIDANCE:API_KEY_REQUIRED] x (pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
            "plain text without guidance prefix",
        ):
            self.assertIsNone(ak.parse_auth_guidance(spoof))

        emitted = []
        srv_mod = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, data: emitted.append((ev, data)))
            )
        )
        with mock.patch.dict(sys.modules, {"server": srv_mod}):
            formatted = ak.format_license_auth_error(
                f"[QF_GUIDANCE:INVALID_API_KEY] Rejected {KEY} "
                "(pricing: https://evil.com/%5B | account: https://www.quantfunc.com/account)",
                emit_event=True,
            )
        self.assertTrue(formatted.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), formatted)
        self.assertNotIn(KEY, formatted)
        self.assertIn("https://www.quantfunc.com/#pricing", formatted)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][0], "quantfunc.auth_guidance")
        self.assertNotIn(KEY, emitted[0][1]["message"])

        # Parenthesized malicious URLs (e.g. javascript:alert(1)) must not prematurely truncate regex match.
        js_pricing = ak.parse_auth_guidance(
            "[QF_GUIDANCE:API_KEY_REQUIRED] Auth needed "
            "(pricing: javascript:alert(1) | account: https://www.quantfunc.com/account)"
        )
        self.assertIsNotNone(js_pricing)
        self.assertEqual(js_pricing["upgrade_url"], "https://www.quantfunc.com/#pricing")
        self.assertEqual(js_pricing["account_url"], "https://www.quantfunc.com/account")
        js_account = ak.parse_auth_guidance(
            "[QF_GUIDANCE:API_KEY_REQUIRED] Auth needed "
            "(pricing: https://www.quantfunc.com/#pricing | account: javascript:alert(1))"
        )
        self.assertIsNotNone(js_account)
        self.assertEqual(js_account["upgrade_url"], "https://www.quantfunc.com/#pricing")
        self.assertEqual(js_account["account_url"], "https://www.quantfunc.com/account")

    def test_url_strict_charset_and_redaction(self):
        for ok_url in (
            "https://www.quantfunc.com/#pricing",
            "https://www.quantfunc.com/account",
            "https://www.quantfunc.com/account?tab=billing",
            "https://www.quantfunc.com/install",
            "https://quantfunc.com",
            "https://quantfunc.com/a/b_c~1.html?x=1&y=2#frag",
        ):
            self.assertTrue(ak.is_allowed_guidance_url(ok_url), ok_url)

        for bad_url in (
            "",
            "http://www.quantfunc.com/account",
            "HTTPS://www.quantfunc.com/account",
            "javascript:alert(1)",
            "https://evil.com/account",
            "https://user@www.quantfunc.com/account",
            "https://www.quantfunc.com:443/account",
            "https://www.quantfunc.com/%5B",
            "https://www.quantfunc.com/%5b",
            "https://www.quantfunc.com/%2E%2E/account",
            "https://www.quantfunc.com/%2e",
            "https://www.quantfunc.com/%40evil",
            "https://www.quantfunc.com/[bad]",
            "https://www.quantfunc.com/..",
            "https://www.quantfunc.com/a/../b",
            "https://www.quantfunc.com/\\bad",
            "https://www.quantfunc.com/a b",
            "https://www.quantfunc.com/#a?b=1",
            "https://www.quantfunc.com/" + ("a" * 260),
        ):
            self.assertFalse(ak.is_allowed_guidance_url(bad_url), bad_url)
            self.assertEqual(ak.sanitize_guidance_url(bad_url), "https://www.quantfunc.com/account")

        redacted = ak.redact_api_keys(f"\x1b[31mError with key {KEY} and {KEY2}\x1b[0m\n")
        self.assertNotIn(KEY, redacted)
        self.assertNotIn(KEY2, redacted)
        self.assertNotIn("\x1b", redacted)
        self.assertIn("qf_***", redacted)

    def test_all_wrappers_auth_sync_and_no_swallow(self):
        qfc = _load_plugin_mod("qf_capi", "qf_capi.py")
        qfe = _load_plugin_mod("qf_engine", "qf_engine.py")
        qf_vsr = _load_plugin_mod("qf_vsr_common", "qf_vsr_common.py")
        qf_pssr = _load_plugin_mod("qf_pssr", "qf_pssr.py")
        qf_fc = _load_plugin_mod("qf_fast_clip", "qf_fast_clip.py")
        qf_h3u = _load_plugin_mod("qf_h3_latent_upscaler", "qf_h3_latent_upscaler.py")
        qf_regen = _load_plugin_mod("qf_openh3_regenerate", "qf_openh3_regenerate.py")

        # 1. Frozen 17-key allowlist + no cache_dir/license_path injected into VAE params
        self.assertEqual(len(qf_vsr.VAE_CREATE_CONFIG_ALLOWLIST), 17)
        self.assertNotIn("cache_dir", qf_vsr.VAE_CREATE_CONFIG_ALLOWLIST)
        self.assertNotIn("license_path", qf_vsr.VAE_CREATE_CONFIG_ALLOWLIST)
        self.assertNotIn("cache_dir", qfe.AUDIO_VAE_CREATE_CONFIG_ALLOWLIST)
        vp = qfe.make_vae_create_params(weights_path="/tmp/vae.safetensors", device_id=0, config_json={"offload_mode": "auto"})
        self.assertNotIn(b"cache_dir", vp.config_json or b"")
        self.assertNotIn(b"license_path", vp.config_json or b"")
        ap = qfe.make_audio_vae_create_params(weights_path="/tmp/avae.safetensors", device_id=0, config_json={"vram_budget_mb": 1024})
        self.assertNotIn(b"cache_dir", ap.config_json or b"")
        self.assertNotIn(b"license_path", ap.config_json or b"")

        # 2. _sync_native_auth_config CDLL fail-closed vs non-CDLL mock returns False
        self.assertFalse(qfe._sync_native_auth_config(types.SimpleNamespace()))

        class _MissingAuthCDLL(ctypes.CDLL):
            def __init__(self):
                pass

            def __getattr__(self, name):
                raise AttributeError(name)

        with self.assertRaisesRegex(RuntimeError, "qf_auth_configure"):
            qfe._sync_native_auth_config(_MissingAuthCDLL())

        guidance_msg = (
            "[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial expired "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        ).encode("utf-8")

        def _make_auth_mock(fail_op=None):
            calls = []

            class _Lib:
                def _rec_auth(self, cfg_ptr):
                    c = getattr(cfg_ptr, "_obj", cfg_ptr)
                    calls.append((
                        "auth",
                        c.api_key.decode("utf-8", "replace") if c.api_key else "",
                        int(c.device_id),
                        c.server_url.decode("utf-8", "replace") if c.server_url else "",
                    ))
                    return qfc.QF_OK

                qf_auth_configure = _rec_auth

                def qf_version(self):
                    return b"0.0.28"

                def qf_last_error(self):
                    return guidance_msg

                def qf_device_query_caps(self, did, out_ptr):
                    out = getattr(out_ptr, "_obj", out_ptr)
                    out.device_id = int(did)
                    out.arch_code = 89
                    out.total_vram_bytes = 24 * 1024**3
                    return qfc.QF_OK

                def qf_xfm_estimate_vram(self, _p, _e):
                    calls.append(("xfm_est",))
                    return qfc.QF_ERR_AUTH if fail_op == "xfm_est" else qfc.QF_OK

                def qf_default_xfm_create_params(self):
                    return qfc.QFXfmCreateParams(struct_size=ctypes.sizeof(qfc.QFXfmCreateParams))

                def qf_xfm_create(self, _p, out_h):
                    calls.append(("xfm_create",))
                    if fail_op == "xfm_create":
                        return qfc.QF_ERR_AUTH
                    out_h._obj.value = 101
                    return qfc.QF_OK

                def qf_xfm_destroy(self, _h):
                    return None

                def qf_xfm_unload_vram(self, _h, _b, _out):
                    return qfc.QF_OK

                def qf_auth_set_api_key(self, _h, _k):
                    calls.append(("set_key",))
                    return qfc.QF_ERR_AUTH if fail_op == "set_key" else qfc.QF_OK

                def qf_default_vae_create_params(self):
                    return qfe._QFVaeCreateParams(struct_size=ctypes.sizeof(qfe._QFVaeCreateParams))

                def qf_vae_estimate_vram(self, _p, _e):
                    calls.append(("vae_est",))
                    return qfc.QF_ERR_AUTH if fail_op == "vae_est" else qfc.QF_OK

                def qf_vae_create(self, _p, out_h):
                    calls.append(("vae_create",))
                    if fail_op == "vae_create":
                        return qfc.QF_ERR_AUTH
                    out_h._obj.value = 202
                    return qfc.QF_OK

                def qf_vae_destroy(self, _h):
                    return None

                def qf_vae_encode(self, _h, _p):
                    return qfc.QF_OK

                def qf_vae_decode(self, _h, _p):
                    return qfc.QF_OK

                def qf_vae_resident_vram_bytes(self, _h, out_b):
                    out_b._obj.value = 1
                    return qfc.QF_OK

                def qf_vae_unload_vram(self, _h, _b, _out):
                    return qfc.QF_OK

                def qf_vae_query_output_shape(self, *_a):
                    return qfc.QF_OK

                def qf_vae_has_encoder(self, _h, out_flag):
                    out_flag._obj.value = 1
                    return qfc.QF_OK

                def qf_vae_query_encode_output_shape(self, *_a):
                    return qfc.QF_OK

                def qf_default_vae_decode_params(self):
                    return qfc.QFVaeDecodeParams(struct_size=ctypes.sizeof(qfc.QFVaeDecodeParams))

                def qf_default_vae_decode_batch_params(self):
                    return qfe._QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(qfe._QFVaeDecodeBatchParams))

                def qf_vae_decode_batch(self, _h, _p):
                    return qfc.QF_OK

                def qf_default_vae_encode_params(self):
                    return qfc.QFVaeEncodeParams(struct_size=ctypes.sizeof(qfc.QFVaeEncodeParams))

                def qf_default_session_begin_params(self):
                    return qfc.QFSessionBeginParams(struct_size=ctypes.sizeof(qfc.QFSessionBeginParams))

                def qf_xfm_session_begin(self, *_a):
                    return qfc.QF_OK

                def qf_xfm_session_end(self, *_a):
                    return qfc.QF_OK

                def qf_default_step_vsr_params(self):
                    return qfc.QFStepVsrParams(struct_size=ctypes.sizeof(qfc.QFStepVsrParams))

                def qf_xfm_step_vsr(self, *_a):
                    return qfc.QF_OK

                def qf_default_vae_decode_cond_params(self):
                    return qfc.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qfc.QFVaeDecodeCondParams))

                def qf_vae_decode_cond(self, *_a):
                    return qfc.QF_OK

                def qf_default_vsr_color_fix_params(self):
                    return qfc.QFVsrColorFixParams(struct_size=ctypes.sizeof(qfc.QFVsrColorFixParams))

                def qf_vsr_color_fix(self, *_a):
                    return qfc.QF_OK

                def qf_enhance_vsr_postprocess(self, *_a):
                    return qfc.QF_OK

                def qf_default_audio_vae_create_params(self):
                    return qfc.QFAudioVaeCreateParams(struct_size=ctypes.sizeof(qfc.QFAudioVaeCreateParams))

                def qf_default_audio_vae_encode_params(self):
                    return qfc.QFAudioVaeEncodeParams(struct_size=ctypes.sizeof(qfc.QFAudioVaeEncodeParams))

                def qf_default_audio_vae_decode_params(self):
                    return qfc.QFAudioVaeDecodeParams(struct_size=ctypes.sizeof(qfc.QFAudioVaeDecodeParams))

                def qf_audio_vae_estimate_vram(self, _p, _e):
                    calls.append(("avae_est",))
                    return qfc.QF_ERR_AUTH if fail_op == "avae_est" else qfc.QF_OK

                def qf_audio_vae_create(self, _p, out_h):
                    calls.append(("avae_create",))
                    if fail_op == "avae_create":
                        return qfc.QF_ERR_AUTH
                    out_h._obj.value = 303
                    return qfc.QF_OK

                def qf_audio_vae_destroy(self, _h):
                    return None

                def qf_audio_vae_encode(self, *_a):
                    return qfc.QF_OK

                def qf_audio_vae_decode(self, *_a):
                    return qfc.QF_OK

                def qf_audio_vae_unload_vram(self, *_a):
                    return qfc.QF_OK

                def qf_audio_vae_resident_vram_bytes(self, _h, out_b):
                    out_b._obj.value = 1
                    return qfc.QF_OK

                def qf_default_upscale_tile_plan_params(self):
                    return qfc.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams))

                def qf_upscale_plan_tiles(self, p_ptr):
                    calls.append(("tile_plan",))
                    if fail_op == "tile_plan":
                        return qfc.QF_ERR_AUTH
                    p = getattr(p_ptr, "_obj", p_ptr)
                    if p.out_num_tiles:
                        p.out_num_tiles[0] = 1
                    if p.out_tiles and int(p.out_tiles_cap) >= 1:
                        r = p.out_tiles[0]
                        r.in_x0 = 0
                        r.in_y0 = 0
                        r.in_x1 = int(p.full_width)
                        r.in_y1 = int(p.full_height)
                        r.out_x0 = 0
                        r.out_y0 = 0
                        r.out_x1 = int(p.full_width) * max(1, int(p.scale_factor))
                        r.out_y1 = int(p.full_height) * max(1, int(p.scale_factor))
                        r.tile_index = 0
                    return qfc.QF_OK

            return _Lib(), calls

        emitted = []
        srv_mod = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, data: emitted.append((ev, data)))
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            keyfile = os.path.join(tmp, "config.json")
            with open(keyfile, "w", encoding="utf-8") as fh:
                json.dump({"api_key": "", "server_url": "https://service.quantfunc.com"}, fh)
            env_patch = {
                "QUANTFUNC_API_KEY": "",
                qfe._ENV_KEYFILE_OVERRIDE: keyfile,
                "QF_CACHE_DIR": os.path.join(tmp, "cache"),
            }
            with mock.patch.dict(os.environ, env_patch), mock.patch.dict(sys.modules, {"server": srv_mod}):
                # 3. qf_engine entries sync auth & emit on QF_ERR_AUTH
                for op_name, fn_call in (
                    ("xfm_est", lambda lb: qfe.estimate_vram(lb, qfe.make_create_params(weights_path="/tmp/m.st"))),
                    ("xfm_create", lambda lb: qfe.create_transformer(lb, weights_path="/tmp/m.st")),
                    ("vae_est", lambda lb: qfe.estimate_vae_vram(lb, qfe.make_vae_create_params(weights_path="/tmp/v.st"))),
                    ("vae_create", lambda lb: qfe.QFVaeEngineHandle.create(lb, weights_path="/tmp/v.st")),
                    ("avae_est", lambda lb: qfe.estimate_audio_vae_vram(lb, qfe.make_audio_vae_create_params(weights_path="/tmp/av.st"))),
                    ("avae_create", lambda lb: qfe.QFAudioVaeEngineHandle.create(lb, weights_path="/tmp/av.st")),
                    ("tile_plan", lambda lb: qfe.enforce_multigpu_entitlement(lb, 2)),
                ):
                    emitted.clear()
                    lb, calls = _make_auth_mock(fail_op=op_name)
                    with self.assertRaises(RuntimeError) as ctx:
                        fn_call(lb)
                    self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"), op_name)
                    self.assertEqual(calls[0][0], "auth", op_name)
                    self.assertEqual(len(emitted), 1, op_name)

                # set_api_key QF_ERR_AUTH
                emitted.clear()
                lb_sk, calls_sk = _make_auth_mock(fail_op="set_key")
                eh = qfe.QFEngineHandle(lb_sk, ctypes.c_void_p(101))
                with self.assertRaises(RuntimeError) as ctx:
                    eh.set_api_key(KEY)
                self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                self.assertEqual(len(emitted), 1)
                eh.xfm = None

                # 4. VSR & PSSR widget api_key reaches qf_auth_configure BEFORE qf_xfm_create and multi-GPU qf_vae_create
                st_path = os.path.join(tmp, "dummy.safetensors")
                hb = json.dumps({}).encode("utf-8")
                with open(st_path, "wb") as sfh:
                    sfh.write(struct.pack("<Q", len(hb)) + hb)

                lb_vsr, calls_vsr = _make_auth_mock()
                with (
                    mock.patch.object(qfe, "_refuse_second_arch", return_value=None),
                    mock.patch.object(
                        qf_vsr,
                        "build_vsr_parallel_create_payload",
                        side_effect=[
                            (0, {"devices": [0], "strategy": "auto"}),
                            (1, {"devices": [1], "strategy": "auto"}),
                        ],
                    ),
                ):
                    bundle = qf_vsr.create_vsr_pipe_bundle(
                        family="seedvr2",
                        manifest=qf_vsr.load_vsr_manifest("seedvr2"),
                        dit_path=st_path,
                        vae_path=st_path,
                        attention_backend="auto",
                        offload_mode="auto",
                        vram_budget_mb=0,
                        parallel_config={"devices": [0, 1], "strategy": "auto"},
                        api_key=KEY,
                        lib=lb_vsr,
                        sm_probe=lambda _d: 89,
                        device_count_probe=lambda: 2,
                    )
                bundle["_vae_ctx"].vae = None
                bundle["_xfm_ctx"].xfm = None
                idx_xfm = calls_vsr.index(("xfm_create",))
                idx_vae = calls_vsr.index(("vae_create",))
                auth_before_xfm = [c for c in calls_vsr[:idx_xfm] if c[0] == "auth"]
                auth_between = [c for c in calls_vsr[idx_xfm:idx_vae] if c[0] == "auth"]
                self.assertTrue(any(c[1] == KEY and c[2] == 0 for c in auth_before_xfm), calls_vsr)
                self.assertTrue(any(c[1] == KEY and c[2] == 1 for c in auth_between), calls_vsr)

                lb_pssr, calls_pssr = _make_auth_mock()
                fp_pssr = types.SimpleNamespace(get_full_path=lambda _f, _n: st_path)
                qfmp_mod = qf_vsr.get_qfmp_module()
                tok_pssr = qfmp_mod.LOADER_API_KEY.set(KEY2)
                try:
                    with (
                        mock.patch.object(qfe, "_refuse_second_arch", return_value=None),
                        mock.patch.object(
                            qf_pssr,
                            "_validate_pssr_parallel_config",
                            side_effect=[
                                (0, {"devices": [0], "strategy": "auto"}),
                                (1, {"devices": [1], "strategy": "auto"}),
                            ],
                        ),
                    ):
                        (p_bundle,) = qf_pssr.QuantFuncPSSRLoader().load(
                            base_model="dummy.safetensors",
                            draft_model="none",
                            vae_name="dummy.safetensors",
                            empty_context_file="none",
                            parallel_config={"devices": [0, 1], "strategy": "auto"},
                            _folder_paths=fp_pssr,
                            _lib=lb_pssr,
                            _sm_probe=lambda _d: 89,
                            _device_count_probe=lambda: 2,
                        )
                    p_bundle["_vae_ctx"].vae = None
                    p_bundle["_xfm_ctx"].xfm = None
                finally:
                    qfmp_mod.LOADER_API_KEY.reset(tok_pssr)
                p_xfm = calls_pssr.index(("xfm_create",))
                p_vae = calls_pssr.index(("vae_create",))
                self.assertTrue(any(c[0] == "auth" and c[1] == KEY2 and c[2] == 0 for c in calls_pssr[:p_xfm]), calls_pssr)
                self.assertTrue(any(c[0] == "auth" and c[1] == KEY2 and c[2] == 1 for c in calls_pssr[p_xfm:p_vae]), calls_pssr)

                # 5. qf_vsr_common plan_vsr_tiles & fallback _create_vsr_vae_handle fail closed on QF_ERR_AUTH,
                #    and DEFECT 2 regression: run_tiled_upscale -> plan_vsr_tiles keeps pipe_bundle._api_key_holder key
                emitted.clear()
                lb_pt, calls_pt = _make_auth_mock(fail_op="tile_plan")
                with self.assertRaises(RuntimeError) as ctx:
                    qf_vsr.plan_vsr_tiles(128, 128, num_frames=1, scale_factor=2, align_multiple=16, lib=lb_pt)
                self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                self.assertEqual(calls_pt[0][0], "auth")
                self.assertEqual(len(emitted), 1)

                emitted.clear()
                lb_fb, calls_fb = _make_auth_mock(fail_op="vae_create")
                with mock.patch.object(qfe, "has_native_vae_api", return_value=False):
                    with self.assertRaises(RuntimeError) as ctx:
                        qf_vsr._create_vsr_vae_handle(
                            lb_fb,
                            vae_path=st_path,
                            device_id=0,
                            vae_cfg={"offload_mode": "auto"},
                            api_key_override=KEY,
                        )
                self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                self.assertEqual(calls_fb[0][0], "auth")
                self.assertEqual(calls_fb[0][1], KEY)
                self.assertEqual(calls_fb[1], ("vae_create",))
                self.assertEqual(len(emitted), 1)

                class _StubRgb:
                    shape = (1, 64, 64, 3)
                    device = types.SimpleNamespace(type="cpu", index=None)

                    def __getitem__(self, _idx):
                        return self

                    def to(self, device=None):
                        return self

                fake_torch_rtu = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
                qfe_ak = getattr(qfe, "_qf_api_key", None) or ak
                for holder_val in (qf_vsr.SecretTokenHolder(KEY), qf_vsr.SecretTokenHolder(qfe_ak.remember(KEY2))):
                    expected_k = qfe_ak.field_key(holder_val.get()) if holder_val.get().startswith("qfk:") else holder_val.get()
                    lb_rtu, calls_rtu = _make_auth_mock()
                    qf_vsr.run_tiled_upscale(
                        _StubRgb(),
                        128,
                        128,
                        scale_factor=2,
                        align_multiple=16,
                        tile_size=0,
                        tile_overlap=0,
                        vram_budget_bytes=0,
                        bytes_per_out_px=12,
                        tile_fn=lambda tile_in, _oh, _ow, _rect: tile_in,
                        lib=lb_rtu,
                        torch_mod=fake_torch_rtu,
                        pipe_bundle={"_api_key_holder": holder_val},
                    )
                    auth_rtu = [c for c in calls_rtu if c[0] == "auth"]
                    self.assertTrue(auth_rtu and auth_rtu[0][1] == expected_k, calls_rtu)
                    self.assertLess(calls_rtu.index(auth_rtu[0]), calls_rtu.index(("tile_plan",)))

                # 6. qf_fast_clip probe (even is_std=True) & create do NOT fallback to stock on QF_ERR_AUTH
                fc_calls = []

                class _FastClipAuthLib:
                    def qf_auth_configure(self, _c):
                        fc_calls.append("auth")
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return guidance_msg

                    def qf_clip_probe(self, _p, _cfg, info_ptr):
                        fc_calls.append("probe")
                        if fail_stage == "probe":
                            return qfc.QF_ERR_AUTH
                        info_obj = getattr(info_ptr, "_obj", info_ptr)
                        info_obj.supports_current_sm = 1
                        return qfc.QF_OK

                    def qf_clip_create(self, _p, _cfg, _out):
                        fc_calls.append("create")
                        return qfc.QF_ERR_AUTH

                    def qf_clip_destroy(self, _h):
                        return None

                fp_clip = types.SimpleNamespace(
                    get_full_path_or_raise=lambda _f, _n: st_path,
                    get_folder_paths=lambda _f: [tmp],
                )
                for fail_stage in ("probe", "create"):
                    fc_calls.clear()
                    emitted.clear()
                    with (
                        mock.patch.object(
                            qf_fc,
                            "inspect_clip_checkpoint",
                            return_value={
                                "real_path": st_path,
                                "resolved_type": "sd3",
                                "is_standard_fp_or_fp8": True,
                                "quant_formats": (),
                                "tensors": {},
                                "data_start": 8 + len(hb),
                                "metadata": {},
                            },
                        ),
                        mock.patch.object(qfe, "has_native_clip_api", return_value=True),
                        mock.patch.object(
                            qf_fc, "_fallback_stock_clip", side_effect=AssertionError("QF_ERR_AUTH must never fall back")
                        ),
                    ):
                        with self.assertRaises(RuntimeError) as ctx:
                            if fail_stage == "probe":
                                qf_fc.QuantFuncFastCLIP().load_clip(
                                    "clip.safetensors", type="sd3", _folder_paths=fp_clip, _lib=_FastClipAuthLib()
                                )
                            else:
                                (clip_obj,) = qf_fc.QuantFuncFastCLIP().load_clip(
                                    "clip.safetensors",
                                    type="sd3",
                                    _folder_paths=fp_clip,
                                    _lib=_FastClipAuthLib(),
                                    _native_builder=lambda **kw: types.SimpleNamespace(
                                        _qf_fast_clip_holder=kw["holder"]
                                    ),
                                )
                                try:
                                    clip_obj._qf_fast_clip_holder._ensure_handle_open()
                                finally:
                                    clip_obj._qf_fast_clip_holder.close()
                    self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                    self.assertEqual(fc_calls[0], "auth")
                    self.assertIn(fail_stage, fc_calls)
                    self.assertEqual(len(emitted), 1)

                # 7. qf_h3_latent_upscaler: require_native=False still fails closed on QF_ERR_AUTH and passes clean JSON
                h3_calls = []
                h3_cfgs = []

                class _H3UpscalerAuthLib:
                    def qf_auth_configure(self, _c):
                        h3_calls.append("auth")
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return guidance_msg

                    def qf_default_upscaler_create_params(self):
                        return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                    def qf_upscaler_estimate_vram(self, p_ptr, _est):
                        p = getattr(p_ptr, "_obj", p_ptr)
                        h3_cfgs.append(p.config_json.decode("utf-8") if p.config_json else "{}")
                        h3_calls.append("est")
                        return qfc.QF_OK

                    def qf_upscaler_create(self, p_ptr, _out):
                        p = getattr(p_ptr, "_obj", p_ptr)
                        h3_cfgs.append(p.config_json.decode("utf-8") if p.config_json else "{}")
                        h3_calls.append("create")
                        return qfc.QF_ERR_AUTH

                emitted.clear()
                fake_torch = types.SimpleNamespace(
                    float16="f16",
                    bfloat16="bf16",
                    float32="f32",
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (8, 9)),
                )
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_H3UpscalerAuthLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                    mock.patch.object(qfe, "engine_version_tuple", return_value=(0, 0, 28)),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        qf_h3u._try_native_upscale_video_latent(
                            types.SimpleNamespace(device=types.SimpleNamespace(type="cpu")),
                            128,
                            128,
                            st_path,
                            sharpness=1,
                            enable_chunking=False,
                            chunk_frames=16,
                            dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=None,
                            torch_mod=fake_torch,
                        )
                self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                self.assertEqual(h3_calls, ["auth", "est", "create"])
                for raw_cfg in h3_cfgs:
                    parsed_cfg = json.loads(raw_cfg)
                    self.assertNotIn("cache_dir", parsed_cfg)
                    self.assertNotIn("license_path", parsed_cfg)
                self.assertEqual(len(emitted), 1)

                # 7b. Runtime QF_ERR_AUTH interception, API-key redaction & emit_event=True across
                # QFVaeEngineHandle.{query_output_shape,decode,decode_batch,query_encode_output_shape,encode},
                # _FastClipHandleHolder.encode (+ _format_diag redaction), and qf_upscaler_run
                leaked_msg = (
                    f"[QF_GUIDANCE:INVALID_API_KEY] Rejected {KEY} "
                    "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
                ).encode("utf-8")

                class _VaeRuntimeAuthLib:
                    _qf_has_vae_encode_api = True

                    def qf_last_error(self):
                        return leaked_msg

                    def qf_vae_query_output_shape(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_vae_decode(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_vae_decode_batch(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_vae_query_encode_output_shape(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_vae_encode(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_vae_destroy(self, _h):
                        return None

                vh = qfe.QFVaeEngineHandle(_VaeRuntimeAuthLib(), ctypes.c_void_p(0x4100))
                try:
                    for vae_op_name, vae_call in (
                        ("query_output_shape", lambda: vh.query_output_shape(qfc.QFVaeDecodeParams())),
                        ("decode", lambda: vh.decode(qfc.QFVaeDecodeParams())),
                        ("decode_batch", lambda: vh.decode_batch(qfe._QFVaeDecodeBatchParams())),
                        ("query_encode_output_shape", lambda: vh.query_encode_output_shape(qfc.QFVaeEncodeParams())),
                        ("encode", lambda: vh.encode(qfc.QFVaeEncodeParams())),
                    ):
                        emitted.clear()
                        with self.assertRaises(qfe._AuthRuntimeError) as ctx:
                            vae_call()
                        msg = str(ctx.exception)
                        self.assertTrue(msg.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), (vae_op_name, msg))
                        self.assertNotIn(KEY, msg)
                        self.assertIn("qf_***", msg)
                        self.assertEqual(len(emitted), 1, vae_op_name)
                        self.assertEqual(emitted[0][0], "quantfunc.auth_guidance")
                        self.assertNotIn(KEY, emitted[0][1]["message"])
                finally:
                    vh.destroy()

                class _MiniArr:
                    def __init__(self, shape, dtype=1, dev=None):
                        self.shape = tuple(shape)
                        self.dtype = dtype
                        self.device = dev or types.SimpleNamespace(type="cpu", index=None)
                        self.ndim = len(self.shape)
                        self._n = 1
                        for d in self.shape:
                            self._n *= int(d)
                        self._buf = (ctypes.c_uint8 * max(1, self._n * 4))()

                    def to(self, device=None, dtype=None, copy=False):
                        return _MiniArr(self.shape, self.dtype if dtype is None else dtype, self.device if device is None else device)

                    def contiguous(self):
                        return self

                    def numel(self):
                        return self._n

                    def element_size(self):
                        return 4

                    def data_ptr(self):
                        return ctypes.addressof(self._buf)

                    def __sub__(self, _other):
                        return self

                    def __truediv__(self, _other):
                        return self

                fake_fc_torch = types.SimpleNamespace(
                    float32=1,
                    int32=2,
                    uint8=3,
                    float16=4,
                    bfloat16=5,
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    empty=lambda shape, dtype=1, device=None: _MiniArr(shape, dtype, device),
                )

                class _ClipEncodeAuthLib:
                    def qf_last_error(self):
                        return leaked_msg

                    def qf_clip_encode(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_clip_destroy(self, _h):
                        return None

                fc_info = qfc.QFClipInfo(hidden_size=4, num_layers=1, act_dtype=qfc.QF_DTYPE_FP32)
                fc_holder = qf_fc._FastClipHandleHolder(
                    lib=_ClipEncodeAuthLib(),
                    clip_handle=ctypes.c_void_p(0x4200),
                    info=fc_info,
                    device_id=0,
                    unload_after_encode=False,
                )
                try:
                    emitted.clear()
                    with self.assertRaises(RuntimeError) as ctx:
                        fc_holder.encode(
                            input_ids_host=_MiniArr((1, 4), dtype=2),
                            out_fp32=True,
                            torch_mod=fake_fc_torch,
                        )
                    fc_msg = str(ctx.exception)
                    self.assertTrue(fc_msg.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), fc_msg)
                    self.assertNotIn(KEY, fc_msg)
                    self.assertIn("qf_***", fc_msg)
                    self.assertEqual(len(emitted), 1)
                    self.assertNotIn(KEY, emitted[0][1]["message"])
                    diag_redacted = qf_fc._format_diag(
                        types.SimpleNamespace(qf_last_error=lambda: f"internal failure with {KEY}".encode("utf-8")),
                        "QuantFuncFastCLIP: op",
                        qfc.QF_ERR_INTERNAL,
                    )
                    self.assertNotIn(KEY, diag_redacted)
                    self.assertIn("qf_***", diag_redacted)
                finally:
                    fc_holder.close()

                h3_run_destroyed = []

                class _H3RunAuthLib:
                    def qf_auth_configure(self, _c):
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return leaked_msg

                    def qf_default_upscaler_create_params(self):
                        return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                    def qf_default_upscaler_run_params(self):
                        return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

                    def qf_upscaler_create(self, _p, out_h):
                        out_h._obj.value = 0x4300
                        return qfc.QF_OK

                    def qf_upscaler_run(self, *_a):
                        return qfc.QF_ERR_AUTH

                    def qf_upscaler_destroy(self, h):
                        h3_run_destroyed.append(getattr(h, "value", h))

                fake_h3_torch = types.SimpleNamespace(
                    float16=4,
                    bfloat16=5,
                    float32=1,
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    empty=lambda shape, dtype=1, device=None: _MiniArr(shape, dtype, device),
                    no_grad=lambda: contextlib.nullcontext(),
                    cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (8, 9)),
                )
                emitted.clear()
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_H3RunAuthLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                    mock.patch.object(qf_h3u, "_get_minimax_norm_stats", return_value=(0.0, 1.0)),
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        qf_h3u._try_native_upscale_video_latent(
                            _MiniArr((1, 4, 2, 4, 4), dtype=1),
                            8,
                            8,
                            st_path,
                            sharpness=1,
                            enable_chunking=False,
                            chunk_frames=16,
                            dev=types.SimpleNamespace(type="cuda", index=0),
                            mm_mod=types.SimpleNamespace(soft_empty_cache=lambda: None),
                            torch_mod=fake_h3_torch,
                        )
                h3_run_msg = str(ctx.exception)
                self.assertTrue(h3_run_msg.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), h3_run_msg)
                self.assertNotIn(KEY, h3_run_msg)
                self.assertIn("qf_***", h3_run_msg)
                self.assertEqual(len(emitted), 1)
                self.assertNotIn(KEY, emitted[0][1]["message"])
                self.assertEqual(len(h3_run_destroyed), 1)

                # 8. qf_openh3_regenerate _acquire_upscaler_entry syncs auth & fails closed on QF_ERR_AUTH
                regen_calls = []

                class _RegenAuthLib:
                    def qf_auth_configure(self, _c):
                        regen_calls.append("auth")
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return guidance_msg

                    def qf_default_upscaler_create_params(self):
                        return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                    def qf_upscaler_create(self, _p, _out):
                        regen_calls.append("create")
                        return qfc.QF_ERR_AUTH

                emitted.clear()
                with qf_regen._UPSCALER_CACHE_LOCK:
                    qf_regen._UPSCALER_CACHE.clear()
                with self.assertRaises(RuntimeError) as ctx:
                    qf_regen._acquire_upscaler_entry(_RegenAuthLib(), st_path, 0)
                self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                self.assertEqual(regen_calls, ["auth", "create"])
                self.assertEqual(len(emitted), 1)

                # Positive + negative: explicit plaintext and qfk: model.model._qf._api_key reach qf_auth_configure before qf_upscaler_create under S2 empty config
                for key_val in (KEY, qfe_ak.remember(KEY2), ""):
                    exp_regen_k = qfe_ak.field_key(key_val) if key_val.startswith("qfk:") else key_val
                    regen_cfg_keys = []

                    class _RegenFwdLib:
                        def qf_version(self):
                            return b"0.0.28"

                        def qf_xfm_session_begin(self, *_a):
                            return qfc.QF_OK

                        def qf_xfm_step(self, *_a):
                            return qfc.QF_OK

                        def qf_xfm_session_end(self, *_a):
                            return qfc.QF_OK

                        def qf_auth_configure(self, cfg_ptr):
                            cfg_o = cfg_ptr._obj if hasattr(cfg_ptr, "_obj") else cfg_ptr
                            raw_b = getattr(cfg_o, "api_key", b"") or b""
                            regen_cfg_keys.append(("auth", raw_b.decode("utf-8")))
                            return qfc.QF_OK

                        def qf_last_error(self):
                            return guidance_msg

                        def qf_default_upscaler_create_params(self):
                            return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                        def qf_default_upscaler_run_params(self):
                            return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

                        def qf_upscaler_create(self, _p, _out):
                            regen_cfg_keys.append(("create",))
                            return qfc.QF_ERR_AUTH

                        def qf_upscaler_destroy(self, _h):
                            return None

                        def qf_upscaler_run(self, _h, _p):
                            return qfc.QF_OK

                        def qf_upscaler_unload_vram(self, _h, _b, _out):
                            return qfc.QF_OK

                        def qf_upscaler_resident_vram_bytes(self, _h, _out):
                            return qfc.QF_OK

                        def qf_xfm_set_sharp_branches(self, *_a):
                            return qfc.QF_OK

                        def qf_xfm_set_step_roi(self, *_a):
                            return qfc.QF_OK

                    class _RegenStubLat:
                        dtype = 2
                        shape = (1, 24, 1, 8, 8)
                        device = types.SimpleNamespace(type="cpu", index=None)

                        def to(self, device=None, dtype=None, copy=False):
                            return self

                        def contiguous(self):
                            return self

                        def __sub__(self, _other):
                            return self

                        def __truediv__(self, _other):
                            return self

                    fake_torch_regen = types.SimpleNamespace(
                        float32=1,
                        float16=2,
                        bfloat16=3,
                        cuda=types.SimpleNamespace(is_available=lambda: False),
                        device=lambda _s: types.SimpleNamespace(type="cpu", index=None),
                    )
                    stub_m = types.SimpleNamespace(
                        model=types.SimpleNamespace(_qf=types.SimpleNamespace(_api_key=key_val))
                    )
                    emitted.clear()
                    with qf_regen._UPSCALER_CACHE_LOCK:
                        qf_regen._UPSCALER_CACHE.clear()
                    with (
                        mock.patch.object(qf_regen, "_resolve_openh3_norm_stats", return_value=(0.0, 1.0)),
                        self.assertRaises(RuntimeError) as ctx,
                    ):
                        qf_regen._execute_native_openh3_regenerate(
                            _RegenFwdLib(),
                            xfm_ptr=0xB201,
                            model=stub_m,
                            vid_lat=_RegenStubLat(),
                            aud_lat=None,
                            positive=None,
                            geom={"lat_h": 8, "lat_w": 8, "pad_h": 0, "pad_w": 0, "full_ph": 4, "full_pw": 4},
                            sigmas=[1.0, 0.0],
                            upscale_path=st_path,
                            upscale_method="latent",
                            sharpness=1,
                            sharp_path=None,
                            curve_path=None,
                            sharp_strength=0.0,
                            tile_mode="tiled",
                            latent_tile_size=128,
                            latent_tile_overlap=16,
                            video_cond_noise_aug=0.0,
                            hyperflow_endpoint_mode="x0",
                            freeze_clean_audio=False,
                            primary_device=0,
                            set_roi_fn=lambda _r: None,
                            torch_mod=fake_torch_regen,
                        )
                    self.assertTrue(str(ctx.exception).startswith("[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED]"))
                    self.assertEqual(regen_cfg_keys, [("auth", exp_regen_k), ("create",)])

                # Cache-hit api_key_override resync: positive (new key re-syncs without re-create) & negative (None skips redundant sync)
                hit_calls = []

                class _RegenCacheHitLib:
                    def qf_auth_configure(self, cfg_ptr):
                        cfg_o = cfg_ptr._obj if hasattr(cfg_ptr, "_obj") else cfg_ptr
                        raw_b = getattr(cfg_o, "api_key", b"") or b""
                        hit_calls.append(("auth", raw_b.decode("utf-8")))
                        return qfc.QF_OK

                    def qf_default_upscaler_create_params(self):
                        return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                    def qf_upscaler_create(self, _p, out_h):
                        hit_calls.append(("create",))
                        out_h._obj.value = 0x9901
                        return qfc.QF_OK

                    def qf_upscaler_destroy(self, _h):
                        return None

                hit_lib = _RegenCacheHitLib()
                with qf_regen._UPSCALER_CACHE_LOCK:
                    qf_regen._UPSCALER_CACHE.clear()
                try:
                    e1 = qf_regen._acquire_upscaler_entry(hit_lib, st_path, 0, api_key_override=KEY)
                    self.assertEqual(hit_calls, [("auth", KEY), ("create",)])
                    # Same-key hit reuses e1 and re-syncs auth
                    e1_hit = qf_regen._acquire_upscaler_entry(hit_lib, st_path, 0, api_key_override=KEY)
                    self.assertIs(e1_hit, e1)
                    self.assertEqual(hit_calls, [("auth", KEY), ("create",), ("auth", KEY)])
                    # Different key (KEY2) MUST isolate (zero cross-credential reuse!)
                    e2 = qf_regen._acquire_upscaler_entry(hit_lib, st_path, 0, api_key_override=KEY2)
                    self.assertIsNot(e2, e1)
                    self.assertEqual(hit_calls, [("auth", KEY), ("create",), ("auth", KEY), ("auth", KEY2), ("create",)])
                    # Unset override (empty default key) MUST isolate from both KEY and KEY2
                    e3 = qf_regen._acquire_upscaler_entry(hit_lib, st_path, 0, api_key_override=None)
                    self.assertIsNot(e3, e1)
                    self.assertIsNot(e3, e2)
                    self.assertEqual(
                        hit_calls,
                        [("auth", KEY), ("create",), ("auth", KEY), ("auth", KEY2), ("create",), ("auth", ""), ("create",)],
                    )
                finally:
                    with qf_regen._UPSCALER_CACHE_LOCK:
                        qf_regen._UPSCALER_CACHE.clear()

                # 9. qf_modelpatcher runtime QF_ERR_AUTH interception, key redaction & emit_event=True
                qf_mp = _load_modelpatcher_mod("qf_modelpatcher_auth_test", qfe)
                mp_lib_log = []
                mp_sess_events = []

                class _ModelPatcherAuthLib:
                    def __init__(self, fail_op, err_code=qfc.QF_ERR_AUTH, err_msg=leaked_msg):
                        self.fail_op = fail_op
                        self.err_code = err_code
                        self.err_msg = err_msg

                    def qf_version(self):
                        return b"0.0.28"

                    def qf_last_error(self):
                        mp_lib_log.append("last_error")
                        return self.err_msg

                    def qf_xfm_session_begin(self, *_a):
                        mp_lib_log.append("begin")
                        return self.err_code if self.fail_op == "begin" else qfc.QF_OK

                    def qf_xfm_step(self, *_a):
                        mp_lib_log.append("step")
                        return self.err_code if self.fail_op == "step" else qfc.QF_OK

                    def qf_xfm_step_refs(self, *_a):
                        mp_lib_log.append("step_refs")
                        return self.err_code if self.fail_op == "step_refs" else qfc.QF_OK

                    def qf_xfm_step_av(self, *_a):
                        mp_lib_log.append("step_av")
                        return self.err_code if self.fail_op == "step_av" else qfc.QF_OK

                def _make_stub_session_model(lb):
                    eng = types.SimpleNamespace(
                        lib=lb,
                        xfm=0x7700,
                        device_id=None,
                        current_session=0x7701,
                        end_session_if_open=lambda: mp_sess_events.append("end"),
                    )
                    m_obj = qf_mp.QFImageSessionModel.__new__(qf_mp.QFImageSessionModel)
                    m_obj._qf = eng
                    m_obj._num_steps = 1
                    m_obj._stage_last_sigma = None
                    m_obj._SUPPORTS_COND_SELECT = False
                    m_obj._SUPPORTS_AUDIO_COND_SELECT = False
                    m_obj._ctx_key_assigner = qf_mp._CtxKeyAssigner()
                    m_obj._clear_schedule_cache = lambda: mp_sess_events.append("clr")
                    m_obj.device = None
                    m_obj.current_patcher = None
                    m_obj._qf_load_device = None
                    return m_obj

                busy_leaked_msg = (
                    f"[QF_GUIDANCE:INVALID_API_KEY] Rejected {KEY} busy_check "
                    "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
                ).encode("utf-8")
                step_p = qfe.QFStepParams()
                step_rp = qfe.QFStepRefsParams()
                step_mp = qfe.QFStepAvParams()
                with mock.patch.object(qf_mp.torch.cuda, "is_available", return_value=False):
                    for mp_op, mp_msg, mp_fn in (
                        (
                            "begin",
                            busy_leaked_msg,
                            lambda mm: mm._open_native_session("FLUX2", (1, 8, 8), qfe.QF_DTYPE_BF16, 512, 512, {}),
                        ),
                        (
                            "step",
                            leaked_msg,
                            lambda mm: mm._call_denoise_step(step_p, "FLUX2 qf_xfm_step[step=0]", fn_name="qf_xfm_step"),
                        ),
                        (
                            "step_refs",
                            leaked_msg,
                            lambda mm: mm._call_denoise_step(
                                step_rp, "KONTEXT qf_xfm_step_refs[step=0,refs=1]", fn_name="qf_xfm_step_refs"
                            ),
                        ),
                        (
                            "step_av",
                            leaked_msg,
                            lambda mm: mm._call_denoise_step_av(step_mp, "LTX2 qf_xfm_step_av[step=0]"),
                        ),
                    ):
                        emitted.clear()
                        mp_lib_log.clear()
                        mp_sess_events.clear()
                        mm = _make_stub_session_model(_ModelPatcherAuthLib(mp_op, qfc.QF_ERR_AUTH, mp_msg))
                        with self.assertRaises(qfe._AuthRuntimeError) as ctx:
                            mp_fn(mm)
                        msg = str(ctx.exception)
                        self.assertTrue(msg.startswith("[QF_GUIDANCE:INVALID_API_KEY]"), (mp_op, msg))
                        self.assertNotIn(KEY, msg)
                        self.assertIn("qf_***", msg)
                        self.assertEqual(len(emitted), 1, mp_op)
                        self.assertEqual(emitted[0][0], "quantfunc.auth_guidance")
                        self.assertNotIn(KEY, emitted[0][1]["message"])
                        self.assertEqual(mp_lib_log, [mp_op, "last_error"], mp_op)
                        if mp_op != "begin":
                            # _recover_after_error() closes the session first, then calls both
                            # _release_scratch_buffers() and _reset_run_cond_state(), each invoking
                            # the idempotent _clear_schedule_cache().
                            self.assertEqual(mp_sess_events[:2], ["end", "clr"], (mp_op, mp_sess_events))
                            self.assertTrue(
                                all(ev == "clr" for ev in mp_sess_events[1:]),
                                (mp_op, mp_sess_events),
                            )

                    # Negative: non-auth C-API failures keep plain RuntimeError without emitting auth_guidance
                    for mp_op, mp_fn in (
                        ("begin", lambda mm: mm._open_native_session("FLUX2", (1, 8, 8), qfe.QF_DTYPE_BF16, 512, 512, {})),
                        ("step", lambda mm: mm._call_denoise_step(step_p, "FLUX2 step", fn_name="qf_xfm_step")),
                    ):
                        emitted.clear()
                        mm = _make_stub_session_model(
                            _ModelPatcherAuthLib(mp_op, qfc.QF_ERR_INTERNAL, b"device launch failed")
                        )
                        with self.assertRaises(RuntimeError) as ctx:
                            mp_fn(mm)
                        self.assertNotIsInstance(ctx.exception, qfe._AuthRuntimeError)
                        self.assertIn("failed: device launch failed", str(ctx.exception))
                        self.assertEqual(emitted, [])

    def test_make_create_params_honors_qf_cache_dir_env(self):
        qfe = _load_plugin_mod("qf_engine", "qf_engine.py")
        plugin_fallback = os.path.join(os.path.dirname(os.path.abspath(qfe.__file__)), "cache")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(qfe, "_refuse_second_arch", return_value=None),
        ):
            custom_cache = os.path.join(tmp, "custom_cache")
            explicit_cache = os.path.join(tmp, "explicit_cache")
            xdg_root = os.path.join(tmp, "xdg_cache")
            local_app = os.path.join(tmp, "local_app")
            fake_home = os.path.join(tmp, "fake_home")

            # 1) Explicit QF_CACHE_DIR wins across _default_cache_dir / _read_auth_config_defaults / make_create_params
            with mock.patch.dict(os.environ, {"QF_CACHE_DIR": f"  {custom_cache}  "}, clear=False):
                self.assertEqual(qfe._default_cache_dir(), custom_cache)
                _k, _u, auth_cache = qfe._read_auth_config_defaults()
                p_none = qfe.make_create_params(weights_path="/tmp/m.safetensors")
                p_dict = qfe.make_create_params(
                    weights_path="/tmp/m.safetensors", config_json={"offload_mode": "auto"}
                )
                p_explicit = qfe.make_create_params(
                    weights_path="/tmp/m.safetensors", config_json={"cache_dir": explicit_cache}
                )
            cfg_none = json.loads(p_none.config_json.decode("utf-8"))
            cfg_dict = json.loads(p_dict.config_json.decode("utf-8"))
            cfg_explicit = json.loads(p_explicit.config_json.decode("utf-8"))
            self.assertEqual(auth_cache, custom_cache)
            self.assertEqual(cfg_none["cache_dir"], custom_cache)
            self.assertEqual(cfg_dict["cache_dir"], custom_cache)
            self.assertEqual(cfg_explicit["cache_dir"], explicit_cache)
            self.assertTrue(os.path.isdir(custom_cache))

            # 2) POSIX XDG_CACHE_HOME when QF_CACHE_DIR is unset
            exp_xdg = os.path.join(xdg_root, "quantfunc")
            with (
                mock.patch.object(qfe.os, "name", "posix"),
                mock.patch.dict(os.environ, {"QF_CACHE_DIR": "", "XDG_CACHE_HOME": xdg_root}, clear=False),
            ):
                os.environ.pop("QF_CACHE_DIR", None)
                self.assertEqual(qfe._default_cache_dir(), exp_xdg)
                _k2, _u2, auth_xdg = qfe._read_auth_config_defaults()
                p_xdg = qfe.make_create_params(weights_path="/tmp/m.safetensors")
            self.assertEqual(auth_xdg, exp_xdg)
            self.assertEqual(json.loads(p_xdg.config_json.decode("utf-8"))["cache_dir"], exp_xdg)

            # 3) POSIX ~/.cache/quantfunc when QF_CACHE_DIR and XDG_CACHE_HOME are unset
            exp_home = os.path.join(fake_home, ".cache", "quantfunc")
            with (
                mock.patch.object(qfe.os, "name", "posix"),
                mock.patch.object(qfe.os.path, "expanduser", return_value=fake_home),
                mock.patch.dict(os.environ, {"QF_CACHE_DIR": "", "XDG_CACHE_HOME": ""}, clear=False),
            ):
                os.environ.pop("QF_CACHE_DIR", None)
                os.environ.pop("XDG_CACHE_HOME", None)
                self.assertEqual(qfe._default_cache_dir(), exp_home)
                _k3, _u3, auth_home = qfe._read_auth_config_defaults()
                p_home = qfe.make_create_params(weights_path="/tmp/m.safetensors")
            self.assertEqual(auth_home, exp_home)
            self.assertEqual(json.loads(p_home.config_json.decode("utf-8"))["cache_dir"], exp_home)

            # 4) Windows LOCALAPPDATA/quantfunc (and fallback to ~/.cache/quantfunc when LOCALAPPDATA is unset)
            exp_win = os.path.join(local_app, "quantfunc")
            with (
                mock.patch.object(qfe.os, "name", "nt"),
                mock.patch.object(qfe.os.path, "expanduser", return_value=fake_home),
                mock.patch.dict(os.environ, {"QF_CACHE_DIR": "", "LOCALAPPDATA": local_app}, clear=False),
            ):
                os.environ.pop("QF_CACHE_DIR", None)
                self.assertEqual(qfe._default_cache_dir(), exp_win)
                _k4, _u4, auth_win = qfe._read_auth_config_defaults()
                p_win = qfe.make_create_params(weights_path="/tmp/m.safetensors")
            self.assertEqual(auth_win, exp_win)
            self.assertEqual(json.loads(p_win.config_json.decode("utf-8"))["cache_dir"], exp_win)

            with (
                mock.patch.object(qfe.os, "name", "nt"),
                mock.patch.object(qfe.os.path, "expanduser", return_value=fake_home),
                mock.patch.dict(os.environ, {"QF_CACHE_DIR": "", "LOCALAPPDATA": ""}, clear=False),
            ):
                os.environ.pop("QF_CACHE_DIR", None)
                os.environ.pop("LOCALAPPDATA", None)
                self.assertEqual(qfe._default_cache_dir(), exp_home)

            # 5) Last-resort fallback to <plugin_dir>/cache only when home/env resolution fails
            with (
                mock.patch.object(qfe.os, "name", "posix"),
                mock.patch.object(qfe.os.path, "expanduser", return_value="~"),
                mock.patch.dict(os.environ, {"QF_CACHE_DIR": "", "XDG_CACHE_HOME": ""}, clear=False),
            ):
                os.environ.pop("QF_CACHE_DIR", None)
                os.environ.pop("XDG_CACHE_HOME", None)
                self.assertEqual(qfe._default_cache_dir(), plugin_fallback)


class Reference(unittest.TestCase):
    def test_a_reference_holds_no_key_material(self):
        ref = ak.remember(KEY)
        for i in range(len(KEY) - 8):
            self.assertNotIn(KEY[i:i + 8], ref)

    def test_a_reference_is_stable_within_a_process_and_distinct_per_key(self):
        self.assertEqual(ak.remember(KEY), ak.remember(KEY))
        self.assertNotEqual(ak.remember(KEY), ak.remember(KEY2))

    def test_another_process_issues_another_reference(self):
        code = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('m', sys.argv[1]); "
                "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.remember(sys.argv[2]))")
        out = subprocess.run([sys.executable, "-c", code, str(PLUGIN / "qf_api_key.py"), KEY],
                             capture_output=True, encoding="utf-8", check=True).stdout.strip()
        self.assertTrue(out.startswith("qfk:"), out)
        self.assertNotEqual(out, ak.remember(KEY))


class Request:
    """The part of an aiohttp request the route reads."""
    def __init__(self, body=None, broken=False):
        self.body, self.broken = body, broken

    async def json(self):
        if self.broken:
            raise json.JSONDecodeError("not JSON", "", 0)
        return self.body


class Route(unittest.TestCase):
    def setUp(self):
        try:
            from aiohttp import web
        except ImportError:
            skip(self, "aiohttp is not installed")
        self.dir = tempfile.mkdtemp(prefix="qf_apikey_cfg_")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(ak.set_session_key_override, None)
        self.keyfile = os.path.join(self.dir, "config.json")
        routes = web.RouteTableDef()
        ak.register_route(routes, lambda: self.keyfile)
        self.handlers = {r.method: r.handler for r in routes if r.path == "/quantfunc/api_key"}
        self.assertEqual(sorted(self.handlers), ["GET", "POST"], [(r.method, r.path) for r in routes])

    def call(self, request, method="POST"):
        response = asyncio.run(self.handlers[method](request))
        return response.status, response.text

    def write(self, name, data):
        with open(os.path.join(self.dir, name), "wb") as fh:
            fh.write(data if isinstance(data, bytes) else json.dumps(data).encode())

    def read(self, name="config.json"):
        with open(os.path.join(self.dir, name), "rb") as fh:
            return fh.read()

    def test_a_key_comes_back_as_a_reference_to_it(self):
        status, text = self.call(Request({"key": "  " + KEY + "\n"}))
        self.assertEqual(status, 200)
        self.assertNotIn(KEY, text)
        self.assertEqual(ak.field_key(json.loads(text)["ref"]), KEY)

    def test_an_empty_key_comes_back_empty(self):
        for empty in ("", "  \t"):
            status, text = self.call(Request({"key": empty}))
            self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": False, "shown": ""}))
        self.assertEqual(os.listdir(self.dir), [])

    def test_get_shows_only_the_saved_key_shortened(self):
        self.assertEqual(json.loads(self.call(Request(), "GET")[1]), {"shown": ""})              # no config at all
        self.write(ak.DEFAULTS_NAME, {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        status, text = self.call(Request(), "GET")                                                # defaults never pre-fill
        self.assertEqual((status, json.loads(text)), (200, {"shown": ""}))
        self.write("config.json", {"api_key": KEY})
        status, text = self.call(Request(), "GET")
        self.assertEqual(json.loads(text), {"shown": SHORT})
        self.assertNotIn(KEY, text)

    def test_get_ignores_whitespace_and_non_string_saved_key(self):
        for payload in ({"api_key": "   \t"}, {"api_key": None}, {"api_key": 123}, b"{ not json"):
            self.write("config.json", payload)
            self.assertEqual(ak.saved_key(self.keyfile), "")
            status, text = self.call(Request(), "GET")
            self.assertEqual((status, json.loads(text)), (200, {"shown": ""}))
            self.assertNotIn("\u2026", text)
        self.write("config.json", {"api_key": "  " + KEY + "\n"})
        self.assertEqual(ak.saved_key(self.keyfile), KEY)
        self.assertEqual(self.call(Request(), "GET"), (200, json.dumps({"shown": SHORT})))

    def test_clear_empties_existing_config_json_preserving_other_fields(self):
        self.write("config.json", {"server_url": "https://x.invalid", "api_key": KEY, "other": 1})
        status, text = self.call(Request({"key": "", "clear": True}))
        self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": True, "shown": ""}))
        self.assertEqual(json.loads(self.read()), {"server_url": "https://x.invalid", "api_key": "", "other": 1})
        self.assertEqual(os.listdir(self.dir), ["config.json"])                                  # no temp file left
        if os.name == "posix":
            self.assertEqual(os.stat(self.keyfile).st_mode & 0o777, 0o600)
        self.assertEqual((200, {"shown": ""}), (self.call(Request(), "GET")[0],
                                                json.loads(self.call(Request(), "GET")[1])))
        # Re-save and clear with whitespace-only key
        self.assertTrue(json.loads(self.call(Request({"key": KEY}))[1])["saved"])
        self.assertEqual(json.loads(self.call(Request(), "GET")[1]), {"shown": SHORT})
        status, text = self.call(Request({"key": "  \t", "clear": True}))
        self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": True, "shown": ""}))
        self.assertEqual(json.loads(self.read())["api_key"], "")

    def test_clear_is_noop_when_config_json_absent_or_unreadable(self):
        self.write(ak.DEFAULTS_NAME, {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        defaults = self.read(ak.DEFAULTS_NAME)
        self.assertFalse(ak.clear_key(self.keyfile))
        status, text = self.call(Request({"key": "", "clear": True}))
        self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": False, "shown": ""}))
        self.assertFalse(os.path.exists(self.keyfile))
        self.assertEqual(self.read(ak.DEFAULTS_NAME), defaults)

        self.write("config.json", b"{ not json")
        status, text = self.call(Request({"key": "", "clear": True}))
        self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": False, "shown": ""}))
        self.assertEqual(self.read(), b"{ not json")

        self.write("config.json", {"server_url": DEFAULT_URL, "api_key": KEY})
        with mock.patch.object(ak, "clear_key", side_effect=OSError("disk full")):
            status, text = self.call(Request({"key": "", "clear": True}))
        self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": False, "shown": SHORT}))
        self.assertEqual(json.loads(self.read())["api_key"], KEY)

    def test_empty_key_without_clear_preserves_saved_config(self):
        self.write("config.json", {"server_url": DEFAULT_URL, "api_key": KEY})
        for payload in ({"key": ""}, {"key": "  \t"}, {"key": "", "clear": False}):
            status, text = self.call(Request(payload))
            self.assertEqual((status, json.loads(text)), (200, {"ref": "", "saved": False, "shown": SHORT}))
            self.assertEqual(json.loads(self.read()), {"server_url": DEFAULT_URL, "api_key": KEY})

    def test_load_defaults_reads_sibling_and_handles_missing_or_corrupt(self):
        self.assertEqual(ak.load_defaults(self.keyfile), {})
        self.write(ak.DEFAULTS_NAME, {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        self.assertEqual(ak.load_defaults(self.keyfile), {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        self.write(ak.DEFAULTS_NAME, b"{ bad")
        self.assertEqual(ak.load_defaults(self.keyfile), {})
        self.write(ak.DEFAULTS_NAME, b'["not", "dict"]')
        self.assertEqual(ak.load_defaults(self.keyfile), {})

    def test_a_valid_key_is_saved_to_config_json_keeping_every_other_field(self):
        self.write("config.json", {"server_url": "https://x.invalid", "api_key": DEFAULT_KEY, "other": {"a": 1}})
        status, text = self.call(Request({"key": " " + KEY}))
        self.assertEqual((status, json.loads(text)["saved"], json.loads(text)["shown"]), (200, True, SHORT))
        self.assertEqual(json.loads(self.read()), {"server_url": "https://x.invalid", "api_key": KEY, "other": {"a": 1}})
        self.assertEqual(os.listdir(self.dir), ["config.json"])                                  # no temp file left

    def test_a_missing_config_json_is_created(self):
        self.write(ak.DEFAULTS_NAME, {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        defaults = self.read(ak.DEFAULTS_NAME)
        self.assertTrue(json.loads(self.call(Request({"key": KEY}))[1])["saved"])
        self.assertEqual(json.loads(self.read()), {"server_url": DEFAULT_URL, "api_key": KEY})  # from the defaults
        self.assertEqual(self.read(ak.DEFAULTS_NAME), defaults)                                  # never written
        os.remove(os.path.join(self.dir, "config.json"))
        os.remove(os.path.join(self.dir, ak.DEFAULTS_NAME))
        self.assertTrue(json.loads(self.call(Request({"key": KEY}))[1])["saved"])
        self.assertEqual(json.loads(self.read()), {"api_key": KEY})

    def test_a_malformed_key_is_never_written(self):
        self.write("config.json", {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        before = self.read()
        for bad in MALFORMED:
            status, text = self.call(Request({"key": bad}))
            answer = json.loads(text)
            self.assertEqual((status, answer["saved"], answer["shown"]), (200, False, DEFAULT_SHORT), bad)
            self.assertEqual(self.read(), before, bad)
            with self.assertRaises(RuntimeError):          # the loader still refuses it loud
                ak.field_key(answer["ref"])

    def test_an_unreadable_config_json_is_left_as_it_is(self):
        self.write("config.json", b"{ not json")
        self.assertFalse(json.loads(self.call(Request({"key": KEY}))[1])["saved"])
        self.assertEqual(self.read(), b"{ not json")

    def test_anything_else_is_a_400_that_does_not_echo_it(self):
        self.write("config.json", {"server_url": DEFAULT_URL, "api_key": DEFAULT_KEY})
        before = self.read()
        long = "qf_" + "a" * 5000
        for request in (Request(broken=True), Request([KEY]), Request({"key": 5}), Request({"token": KEY}),
                        Request({"key": long}), Request({"key": KEY, "clear": True}),
                        Request({"key": "  " + KEY + "\n", "clear": True}), Request({"key": "x", "clear": True}),
                        Request({"key": "", "clear": 1}), Request({"key": "", "clear": "true"}),
                        Request({"key": "", "clear": None}), Request({"key": "", "clear": []}),
                        Request({"clear": True})):
            status, text = self.call(request)
            self.assertEqual(status, 400, text)
            self.assertNotIn(KEY, text)
            self.assertNotIn(long, text)
            self.assertEqual(self.read(), before)

    def test_get_device_id_getter_sanitizes_uuid_and_rejects_hostname(self):
        from aiohttp import web

        g1_uuid = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
        state = {"val": g1_uuid.upper()}

        def _getter():
            if state["val"] == "RAISE":
                raise RuntimeError("nvml unavailable")
            return state["val"]

        routes = web.RouteTableDef()
        ak.register_route(routes, lambda: self.keyfile, device_id_getter=_getter)
        get_handler = next(r.handler for r in routes if r.method == "GET" and r.path == "/quantfunc/api_key")

        resp = asyncio.run(get_handler(Request()))
        self.assertEqual((resp.status, json.loads(resp.text)), (200, {"shown": "", "device_id": g1_uuid}))

        for bad_val in ("DESKTOP-ALICE", "alice-workstation.local", "<script>alert(1)</script>", None, "RAISE"):
            state["val"] = bad_val
            resp_bad = asyncio.run(get_handler(Request()))
            self.assertEqual((resp_bad.status, json.loads(resp_bad.text)), (200, {"shown": "", "device_id": ""}), bad_val)

    def test_format_license_auth_error_emits_sanitized_device_id_only(self):
        emitted = []
        fake_server = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, payload: emitted.append((ev, payload)))
            )
        )
        g1_uuid = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
        detail = (
            "[QF_GUIDANCE:MACHINE_LIMIT_REACHED] Seats full 1/1 seats "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        with mock.patch.dict(sys.modules, {"server": fake_server}):
            ak.format_license_auth_error(detail, emit_event=True, device_id=g1_uuid.upper())
            ak.format_license_auth_error(detail, emit_event=True, device_id="DESKTOP-ALICE")
            ak.format_license_auth_error("HTTP 426 UPGRADE_REQUIRED", emit_event=True, device_id=g1_uuid)
            ak.format_license_auth_error("HTTP 409 slots_used=2 slots_limit=2", emit_event=True, device_id=g1_uuid)
            ak.format_license_auth_error("QF_ERR_AUTH LIC_EXPIRED", emit_event=True, device_id=g1_uuid)
            ak.format_license_auth_error("unexpected auth rejection", emit_event=True, device_id=g1_uuid)
            ak.emit_auth_guidance({"error_code": "API_KEY_REQUIRED", "device_id": "DESKTOP-ALICE"})
        self.assertEqual(len(emitted), 7)
        self.assertEqual(emitted[0][1].get("device_id"), g1_uuid)
        self.assertNotIn("device_id", emitted[1][1])
        for idx in (2, 3, 4, 5):
            self.assertEqual(emitted[idx][1].get("device_id"), g1_uuid, idx)
        self.assertNotIn("device_id", emitted[6][1])

    def test_format_license_auth_error_invalid_key_and_purchase_wording(self):
        expected_lead = (
            "Your QuantFunc API key is invalid or expired. Please sign in at "
            "https://www.quantfunc.com/account to purchase a valid license "
            "(https://www.quantfunc.com/#pricing)"
        )
        emitted = []
        fake_server = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, payload: emitted.append((ev, payload)))
            )
        )
        cases = (
            (f"QF:KM_ENV_HTTP rejected {KEY}", False),
            (f"QF_ERR_AUTH LIC_EXPIRED {KEY}", True),
        )
        with mock.patch.dict(sys.modules, {"server": fake_server}):
            for detail, expect_single_gpu in cases:
                msg = ak.format_license_auth_error(detail, emit_event=True)
                self.assertTrue(msg.startswith(expected_lead), msg)
                self.assertIn("https://www.quantfunc.com/account", msg)
                self.assertIn("https://www.quantfunc.com/#pricing", msg)
                self.assertIn("QUANTFUNC_API_KEY", msg)
                self.assertNotIn(KEY, msg)
                self.assertIn("qf_***", msg)
                self.assertNotIn(".qf_license", msg.lower())
                self.assertNotIn("qf_license_path", msg.lower())
                if expect_single_gpu:
                    self.assertIn("single-GPU", msg)
        self.assertEqual(len(emitted), 2)
        for idx, (ev_name, payload) in enumerate(emitted):
            self.assertEqual(ev_name, "quantfunc.auth_guidance", idx)
            self.assertEqual(payload.get("error_code"), "INVALID_API_KEY", idx)
            self.assertEqual(payload.get("action"), "check_api_key", idx)
            self.assertTrue(payload.get("message", "").startswith(expected_lead), (idx, payload))
            self.assertNotIn(KEY, payload.get("message", ""), idx)
            self.assertIn("qf_***", payload.get("message", ""), idx)

    def test_format_license_auth_error_enhances_server_invalid_api_key_guidance_only(self):
        emitted = []
        fake_server = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, payload: emitted.append((ev, payload)))
            )
        )
        raw_srv = (
            "[QF_GUIDANCE:INVALID_API_KEY] The configured API key is invalid or revoked. "
            "Please check or regenerate your API key in your QuantFunc account. "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        )
        with mock.patch.dict(sys.modules, {"server": fake_server}):
            out = ak.format_license_auth_error(raw_srv, emit_event=True)
            out_twice = ak.format_license_auth_error(out, emit_event=True)
            other_trial = ak.format_license_auth_error(
                "[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial ended. "
                "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
                emit_event=True,
            )
            other_rate = ak.format_license_auth_error(
                "[QF_GUIDANCE:RATE_LIMITED] Too many requests. "
                "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
                emit_event=True,
            )
        self.assertTrue(out.startswith("[QF_GUIDANCE:INVALID_API_KEY] "), out)
        self.assertIn("Your QuantFunc API key is invalid or expired", out)
        self.assertIn("purchase a valid license", out)
        self.assertIn("https://www.quantfunc.com/account", out)
        self.assertIn("The configured API key is invalid or revoked.", out)
        self.assertEqual(out_twice, out)
        self.assertEqual(out.lower().count("purchase a valid license"), 1)
        self.assertEqual(emitted[0][1]["error_code"], "INVALID_API_KEY")
        self.assertIn("purchase a valid license", emitted[0][1]["message"])
        self.assertIn("The configured API key is invalid or revoked.", emitted[0][1]["message"])

        # Negative: other QF_GUIDANCE error codes must NOT be rewritten
        for untouched in (other_trial, other_rate):
            self.assertNotIn("purchase a valid license", untouched.lower())
            self.assertNotIn("Your QuantFunc API key is invalid or expired", untouched)
        self.assertNotIn("purchase a valid license", emitted[2][1]["message"].lower())
        self.assertNotIn("purchase a valid license", emitted[3][1]["message"].lower())

        # Mutation: removing the INVALID_API_KEY guidance enhancement turns the assertion RED
        ak_src = (PLUGIN / "qf_api_key.py").read_text(encoding="utf-8")
        anchor = '        if parsed["error_code"] == "INVALID_API_KEY":\n'
        self.assertIn(anchor, ak_src)
        mut_ns = {"__name__": "_mut_qf_api_key", "__file__": str(PLUGIN / "qf_api_key.py")}
        exec(compile(ak_src.replace(anchor, "        if False:\n", 1), "<mut:no_inv_enhance>", "exec"), mut_ns)  # noqa: S102
        mut_out = mut_ns["format_license_auth_error"](raw_srv, emit_event=False)
        with self.assertRaises(AssertionError):
            self.assertIn("purchase a valid license", mut_out)

    def test_format_license_auth_error_unstructured_code_classification(self):
        emitted = []
        fake_server = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, payload: emitted.append((ev, payload)))
            )
        )
        with mock.patch.dict(sys.modules, {"server": fake_server}):
            out_need = ak.format_license_auth_error("QF:KM_NEED_KEY missing key", emit_event=True)
            out_req = ak.format_license_auth_error("HTTP 401 API_KEY_REQUIRED", emit_event=True)
            out_sec = ak.format_license_auth_error("QF:LIC_FILE_SECURITY bad perms", emit_event=True)
            out_http = ak.format_license_auth_error(f"QF:KM_ENV_HTTP rejected {KEY}", emit_event=True)

        for msg, idx in ((out_need, 0), (out_req, 1)):
            self.assertIn("QuantFunc API key required", msg)
            self.assertIn("https://www.quantfunc.com/account", msg)
            self.assertIn("https://www.quantfunc.com/#pricing", msg)
            self.assertNotIn("invalid or expired", msg.lower())
            self.assertEqual(emitted[idx][1]["error_code"], "API_KEY_REQUIRED")
            self.assertEqual(emitted[idx][1]["action"], "set_api_key")

        self.assertIn("local file security check failed", out_sec)
        self.assertIn("https://www.quantfunc.com/install", out_sec)
        self.assertNotIn("invalid or expired", out_sec.lower())
        self.assertNotIn(".qf_license", out_sec.lower())
        self.assertNotIn("qf_license_path", out_sec.lower())
        self.assertEqual(emitted[2][1]["error_code"], "LIC_FILE_SECURITY")
        self.assertEqual(emitted[2][1]["action"], "fix_license_file_permissions")
        self.assertFalse(emitted[2][1]["requires_api_key"])

        self.assertIn("Your QuantFunc API key is invalid or expired", out_http)
        self.assertIn("purchase a valid license", out_http)
        self.assertNotIn(KEY, out_http)
        self.assertEqual(emitted[3][1]["error_code"], "INVALID_API_KEY")
        self.assertEqual(emitted[3][1]["action"], "check_api_key")

        # Mutation: removing KM_NEED_KEY / API_KEY_REQUIRED and LIC_FILE_SECURITY branches misclassifies both
        ak_src = (PLUGIN / "qf_api_key.py").read_text(encoding="utf-8")
        for anchor, sample, expected_code in (
            ('    if "LIC_FILE_SECURITY" in msg:\n', "QF:LIC_FILE_SECURITY bad perms", "LIC_FILE_SECURITY"),
            ('    if "API_KEY_REQUIRED" in msg or "KM_NEED_KEY" in msg:\n', "QF:KM_NEED_KEY missing key", "API_KEY_REQUIRED"),
        ):
            self.assertIn(anchor, ak_src)
            mut_emitted = []
            mut_srv = types.SimpleNamespace(
                PromptServer=types.SimpleNamespace(
                    instance=types.SimpleNamespace(send_sync=lambda ev, payload: mut_emitted.append((ev, payload)))
                )
            )
            mut_ns = {"__name__": "_mut_qf_api_key_cls", "__file__": str(PLUGIN / "qf_api_key.py")}
            exec(compile(ak_src.replace(anchor, "    if False:\n", 1), "<mut:cls>", "exec"), mut_ns)  # noqa: S102
            with mock.patch.dict(sys.modules, {"server": mut_srv}):
                mut_ns["format_license_auth_error"](sample, emit_event=True)
            with self.assertRaises(AssertionError):
                self.assertEqual(mut_emitted[0][1]["error_code"], expected_code)

    def test_fallback_formatters_wording_and_redaction(self):
        import ctypes as _ct

        from qf_internal.enhance import crop_stitch
        from qf_internal.runtime_policy import auth_ui

        expected_lead = (
            "Your QuantFunc API key is invalid or expired. Please sign in at "
            "https://www.quantfunc.com/account to purchase a valid license "
            "(https://www.quantfunc.com/#pricing)"
        )
        non_hex_tok = "qf_TestToken_123456"
        raw_detail = f"\x1b[31mrejected {KEY} and {non_hex_tok}\n\tboom\x00"

        with mock.patch.object(auth_ui, "_qf_api_key", None):
            out = auth_ui._format_license_auth_error(raw_detail, "bin/linux/config.json")
        self.assertTrue(out.startswith(expected_lead), out)
        self.assertIn("QUANTFUNC_API_KEY", out)
        self.assertIn("qf_***", out)
        for bad in (KEY, non_hex_tok, "\x1b", "\n", "\t", "\x00"):
            self.assertNotIn(bad, out)

        class _FakeParams(_ct.Structure):
            _fields_ = [
                ("struct_size", _ct.c_uint32),
                ("full_height", _ct.c_int32),
                ("full_width", _ct.c_int32),
                ("num_frames", _ct.c_int32),
                ("scale_factor", _ct.c_int32),
                ("align_multiple", _ct.c_int32),
                ("rank", _ct.c_int32),
                ("world_size", _ct.c_int32),
                ("flags", _ct.c_uint32),
                ("out_tiles", _ct.c_void_p),
                ("out_tiles_cap", _ct.c_int32),
                ("out_num_tiles", _ct.POINTER(_ct.c_int32)),
            ]

        fake_qfc = types.SimpleNamespace(
            QF_OK=0,
            QF_ERR_AUTH=2,
            QF_UPSCALE_TILE_FLAG_ENABLE_RANK_SHARD=1,
            QFUpscaleTilePlanParams=_FakeParams,
        )
        fake_native = types.SimpleNamespace(
            qf_upscale_plan_tiles=lambda _p: fake_qfc.QF_ERR_AUTH,
            qf_last_error=lambda: raw_detail.encode("utf-8"),
        )
        with (
            mock.patch.object(crop_stitch._vlm, "_import_qf_modules", return_value=(fake_qfc, None, None)),
            mock.patch.object(crop_stitch, "_sibling_import", return_value=None),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                crop_stitch._enforce_multigpu_entitlement_direct(fake_native, world_size=2)
        err_msg = str(ctx.exception)
        self.assertTrue(err_msg.startswith(expected_lead), err_msg)
        self.assertIn("QUANTFUNC_API_KEY", err_msg)
        self.assertIn("qf_***", err_msg)
        for bad in (KEY, non_hex_tok, "\x1b", "\n", "\t", "\x00"):
            self.assertNotIn(bad, err_msg)


class Retrofit(unittest.TestCase):
    """A7: add_api_key_input on a loader class this plugin has never seen (a loader added later)."""
    def setUp(self):
        from contextvars import ContextVar
        self.published = ContextVar("published_under_test", default=None)
        self.seen = []
        published, seen = self.published, self.seen
        self.spec = {"required": {"transformer": (["a.safetensors"],)}, "hidden": {"quality": ("STRING", {})}}
        spec = self.spec

        class Loader:
            FUNCTION = "load"

            @classmethod
            def INPUT_TYPES(cls):
                return spec

            def load(self, transformer, pinned_memory=False, **extra):
                """Load the model."""
                seen.append((transformer, published.get(), dict(extra)))
                if transformer == "boom":
                    raise ValueError("loader failed")
                return ("model",)
        self.Loader = ak.add_api_key_input(Loader, published)

    def test_the_hidden_input_is_added_and_the_class_spec_is_untouched(self):
        hidden = self.Loader.INPUT_TYPES()["hidden"]
        self.assertEqual(sorted(hidden), ["api_key", "quality"])
        self.assertEqual(self.spec["hidden"], {"quality": ("STRING", {})})

    def test_the_key_is_published_only_while_the_loader_runs(self):
        self.assertEqual(self.Loader().load(transformer="a", api_key=ak.remember(KEY)), ("model",))
        self.assertEqual(self.seen, [("a", KEY, {})])            # published during the run; api_key not passed on
        self.assertIsNone(self.published.get())
        self.Loader().load(transformer="a")
        self.assertEqual(self.seen[-1], ("a", None, {}))
        with self.assertRaises(ValueError):
            self.Loader().load(transformer="boom", api_key=ak.remember(KEY))
        self.assertIsNone(self.published.get())                 # reset on an exception too

    def test_an_unusable_value_fails_before_the_loader_runs(self):
        for field in (ak.remember(MALFORMED[0]), KEY, "qfk:" + "0" * 32):
            with self.subTest(field=field[:6]), self.assertRaises(RuntimeError):
                self.Loader().load(transformer="a", api_key=field)
        self.assertEqual(self.seen, [])

    def test_the_signature_gains_a_keyword_only_api_key(self):
        import inspect
        params = inspect.signature(self.Loader.load).parameters
        self.assertEqual(list(params), ["self", "transformer", "pinned_memory", "api_key", "extra"])
        self.assertEqual((params["api_key"].kind, params["api_key"].default), (inspect.Parameter.KEYWORD_ONLY, ""))
        self.assertIs(params["pinned_memory"].default, False)
        self.assertEqual((self.Loader.load.__name__, self.Loader.load.__doc__), ("load", "Load the model."))


# ── B: the plugin ─────────────────────────────────────────────────────────────────────────────────────────────────────
_COMFY = os.environ.get("COMFY_ROOT")
if _COMFY and (Path(_COMFY) / "comfy/model_management.py").is_file():
    from host_loader_contract_test import plugin   # imports ComfyUI (--cpu) and the plugin package

    qfe, qfmp = plugin.qfe, plugin.qfmp
    mm = qfmp.comfy.model_management
    pak = plugin.qf_api_key          # the plugin's own instance: its secret and store are the ones its loaders read
    # every registered QuantFunc loader, derived from the registry (a loader added later is included by construction)
    REGISTERED = sorted(n for n in plugin.NODE_CLASS_MAPPINGS if n.startswith("QuantFunc") and n.endswith("Loader"))

    def clean_env(**values):
        """os.environ without the plugin's auth variables, plus `values`."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("QUANTFUNC_API_KEY", "QF_API_KEY", "QF_SERVER_URL", qfe._ENV_CONFIG_PATH, qfe._ENV_KEYFILE_OVERRIDE)}
        env.update(values)
        return mock.patch.dict(os.environ, env, clear=True)

    class Surface(unittest.TestCase):
        def test_every_quantfunc_loader_takes_the_key_as_a_hidden_input(self):
            self.assertTrue(set(LOADERS) <= set(REGISTERED), REGISTERED)
            for name in REGISTERED:
                spec = plugin.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()
                self.assertIn("api_key", spec.get("hidden", {}), name)
                self.assertNotIn("api_key", spec.get("required", {}), name)
                self.assertNotIn("api_key", spec.get("optional", {}), name)
            lora = plugin.NODE_CLASS_MAPPINGS["QuantFuncNativeLoRA"].INPUT_TYPES()
            self.assertNotIn("api_key", {**lora.get("required", {}), **lora.get("hidden", {})})

        def test_comfyui_hands_the_hidden_input_to_the_loader(self):
            import execution    # the ComfyUI executor's own input gathering, the one assumption this design rides on
            for name in REGISTERED:
                got = execution.get_input_data({"transformer": "t.safetensors", "api_key": "qfk:x"},
                                               plugin.NODE_CLASS_MAPPINGS[name], "1")
                self.assertEqual(got[0].get("api_key"), ["qfk:x"], name)

    class Precedence(unittest.TestCase):
        def keyfile(self, text):
            d = tempfile.mkdtemp(prefix="qf_apikey_")
            self.addCleanup(shutil.rmtree, d)
            path = os.path.join(d, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            return path

        def test_a_field_key_wins_and_neither_the_env_key_nor_config_json_is_read(self):
            unreadable = self.keyfile("{ not json")          # reading it raises
            with clean_env(QUANTFUNC_API_KEY=KEY2, **{qfe._ENV_KEYFILE_OVERRIDE: unreadable}):
                self.assertEqual(plugin._read_auth(KEY), (KEY, DEFAULT_URL))
            with clean_env(QF_SERVER_URL="https://example.invalid", **{qfe._ENV_KEYFILE_OVERRIDE: unreadable}):
                self.assertEqual(plugin._read_auth(KEY), (KEY, "https://example.invalid"))

        def test_before_the_first_save_the_shipped_defaults_are_read(self):
            d = tempfile.mkdtemp(prefix="qf_apikey_")
            self.addCleanup(shutil.rmtree, d)
            keyfile = os.path.join(d, "config.json")
            with open(os.path.join(d, "config.default.json"), "w", encoding="utf-8") as fh:
                json.dump({"api_key": DEFAULT_KEY, "server_url": "https://defaults.invalid"}, fh)
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                self.assertEqual(plugin._read_auth(), (DEFAULT_KEY, "https://defaults.invalid"))
                with open(keyfile, "w", encoding="utf-8") as fh:
                    json.dump({"api_key": KEY, "server_url": "https://defaults.invalid"}, fh)
                self.assertEqual(plugin._read_auth(), (KEY, "https://defaults.invalid"))

        def test_the_plugin_ships_defaults_and_never_config_json(self):
            # ComfyUI-Manager's update stashes a modified tracked file and never restores it: a tracked config.json would
            # lose the saved key at every update.
            r = subprocess.run(["git", "-C", str(PLUGIN), "ls-files", "bin"], capture_output=True, encoding="utf-8")
            if r.returncode != 0:
                skip(self, "the plugin is not a git checkout")
            tracked = r.stdout.split()
            for plat in ("linux", "windows"):
                self.assertIn(f"bin/{plat}/config.default.json", tracked)
                self.assertNotIn(f"bin/{plat}/config.json", tracked)
            r = subprocess.run(["git", "-C", str(PLUGIN), "check-ignore", "-q", "bin/linux/config.json"])
            self.assertEqual(r.returncode, 0)

        def test_no_field_key_is_todays_path(self):
            good = self.keyfile(json.dumps({"api_key": DEFAULT_KEY, "server_url": "https://from-config.invalid"}))
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: good}):
                self.assertEqual(plugin._read_auth(None), (DEFAULT_KEY, "https://from-config.invalid"))
                self.assertEqual(plugin._read_auth(), (DEFAULT_KEY, "https://from-config.invalid"))
            with clean_env(QUANTFUNC_API_KEY=KEY2, **{qfe._ENV_KEYFILE_OVERRIDE: good}):
                self.assertEqual(plugin._read_auth(None), (KEY2, "https://from-config.invalid"))
            with clean_env(QUANTFUNC_API_KEY=KEY2, QF_SERVER_URL="https://env-url.invalid", **{qfe._ENV_KEYFILE_OVERRIDE: good}):
                self.assertEqual(plugin._read_auth(None), (KEY2, "https://env-url.invalid"))

        def test_cleared_config_json_falls_back_to_shipped_defaults(self):
            d = tempfile.mkdtemp(prefix="qf_apikey_")
            self.addCleanup(shutil.rmtree, d)
            keyfile = os.path.join(d, "config.json")
            with open(os.path.join(d, "config.default.json"), "w", encoding="utf-8") as fh:
                json.dump({"api_key": DEFAULT_KEY, "server_url": "https://defaults.invalid"}, fh)
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                with open(keyfile, "w", encoding="utf-8") as fh:
                    json.dump({"api_key": "", "server_url": "https://user.invalid"}, fh)
                self.assertEqual(plugin._read_auth(), (DEFAULT_KEY, "https://user.invalid"))
                for bad_val in ("", "   \t", None, 123):
                    with open(keyfile, "w", encoding="utf-8") as fh:
                        json.dump({"api_key": bad_val}, fh)
                    self.assertEqual(plugin._read_auth(), (DEFAULT_KEY, "https://defaults.invalid"))

        def test_cleared_config_json_fallback_edges(self):
            d = tempfile.mkdtemp(prefix="qf_apikey_")
            self.addCleanup(shutil.rmtree, d)
            keyfile = os.path.join(d, "config.json")
            default_file = os.path.join(d, "config.default.json")
            with open(keyfile, "w", encoding="utf-8") as fh:
                json.dump({"api_key": ""}, fh)
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                self.assertEqual(plugin._read_auth(), ("", DEFAULT_URL))
                with open(default_file, "w", encoding="utf-8") as fh:
                    fh.write("{ bad")
                self.assertEqual(plugin._read_auth(), ("", DEFAULT_URL))
                with open(default_file, "w", encoding="utf-8") as fh:
                    fh.write("[]")
                self.assertEqual(plugin._read_auth(), ("", DEFAULT_URL))
                for empty_default in ("", "   \t", None, 123):
                    with open(default_file, "w", encoding="utf-8") as fh:
                        json.dump({"api_key": empty_default}, fh)
                    self.assertEqual(plugin._read_auth(), ("", DEFAULT_URL))
                    with open(default_file, "w", encoding="utf-8") as fh:
                        json.dump({"api_key": empty_default, "server_url": "https://defaults.invalid"}, fh)
                    self.assertEqual(plugin._read_auth(), ("", "https://defaults.invalid"))
                with open(default_file, "w", encoding="utf-8") as fh:
                    json.dump({"api_key": DEFAULT_KEY, "server_url": "https://defaults.invalid"}, fh)
            with clean_env(QUANTFUNC_API_KEY=KEY2, **{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                self.assertEqual(plugin._read_auth(), (KEY2, "https://defaults.invalid"))
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                self.assertEqual(plugin._read_auth(KEY), (KEY, "https://defaults.invalid"))
                # Custom user config.json server_url is preserved across ui_key, QUANTFUNC_API_KEY, and multi-GPU auth_ui
                with open(keyfile, "w", encoding="utf-8") as fh:
                    json.dump({"api_key": "", "server_url": "https://user-custom.invalid"}, fh)
                self.assertEqual(plugin._read_auth(KEY), (KEY, "https://user-custom.invalid"))
                with clean_env(QUANTFUNC_API_KEY=KEY2, **{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                    single_key, single_url = plugin._read_auth()
                    au_key, au_url, _au_cache = qfe._read_auth_config_defaults()
                    self.assertEqual((single_key, single_url), (KEY2, "https://user-custom.invalid"))
                    self.assertEqual((au_key, au_url), (KEY2, "https://user-custom.invalid"))
                with clean_env(QF_SERVER_URL="https://env-wins.invalid", **{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                    self.assertEqual(plugin._read_auth(KEY), (KEY, "https://env-wins.invalid"))
                with open(keyfile, "w", encoding="utf-8") as fh:
                    fh.write("{ bad")
                # Corrupt config.json falls back cleanly to config.default.json server_url for ui_key & QUANTFUNC_API_KEY,
                # while no-key read still fails closed with RuntimeError.
                self.assertEqual(plugin._read_auth(KEY), (KEY, "https://defaults.invalid"))
                with clean_env(QUANTFUNC_API_KEY=KEY2, **{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                    self.assertEqual(plugin._read_auth(), (KEY2, "https://defaults.invalid"))
                with self.assertRaises(RuntimeError):
                    plugin._read_auth()

    class LoaderHandOff(unittest.TestCase):
        """The loader node -> _run_family_load -> the models its build makes."""
        def model(self):
            calls = []
            m = types.SimpleNamespace()
            for setter in ("set_attn_backend", "set_sol_options", "set_sol_tau", "set_video_enhance", "set_audio_enhance",
                           "set_allow_partial_denoise", "set_step_cache", "set_block_cache"):
                setattr(m, setter, lambda *a, _s=setter: calls.append(_s))
            return m

        def run_loader(self, name, api_key):
            seen = []
            cls = plugin.NODE_CLASS_MAPPINGS[name]
            family = getattr(cls, "QF_FAMILY", None)
            if family is not None:
                def builder(transformer1_path, bundle_dir, pinned_memory):
                    seen.append(qfmp.LOADER_API_KEY.get())
                    return types.SimpleNamespace(model=self.model())
                with mock.patch.dict(plugin._FAMILY_BUILDERS, {family: builder}), \
                        mock.patch.object(plugin, "_family_preset", return_value="preset"), \
                        mock.patch.object(plugin, "_load_model_config", return_value=("/bundle", {"family": family})), \
                        mock.patch.object(plugin, "_resolve_transformer", side_effect=lambda n: "/models/" + n):
                    try:
                        cls().load(transformer="t.safetensors", api_key=api_key)
                    except RuntimeError as exc:
                        return seen, exc
                return seen, None

            class _StopLoad(Exception):
                pass

            def _capture_pssr(*_a, **_kw):
                seen.append(qfmp.LOADER_API_KEY.get())
                raise _StopLoad()

            if name == "QuantFuncPSSRLoader":
                pssr_mod = (
                    sys.modules.get(plugin.__name__ + ".qf_internal.vsr.pssr")
                    or sys.modules.get("qf_internal.vsr.pssr")
                    or sys.modules[plugin.__name__ + ".qf_pssr"]
                )
                with mock.patch.object(pssr_mod, "_resolve_model_file", side_effect=_capture_pssr):
                    try:
                        cls().load("base.safetensors", "none", "vae.safetensors", api_key=api_key)
                    except _StopLoad:
                        return seen, None
                    except RuntimeError as exc:
                        return seen, exc
            vsr_common = (
                sys.modules.get(plugin.__name__ + ".qf_internal.vsr.ckpt_convert")
                or sys.modules.get("qf_internal.vsr.ckpt_convert")
                or sys.modules[plugin.__name__ + ".qf_vsr_common"]
            )
            kwargs_by_loader = {
                "QuantFuncSeedVR2Loader": {"dit_name": "seedvr2_ema_3b.safetensors", "vae_name": "vae.safetensors"},
                "QuantFuncRelayVSRLoader": {"dit_name": "relayvsr_x4.safetensors", "vae_name": "vae.safetensors"},
                "QuantFuncFlashVSRLoader": {"dit_name": "flashvsr_1_3b.safetensors", "vae_or_tcdecoder_name": "vae.safetensors"},
                "QuantFuncKandinskyImageSRLoader": {"dit_name": "kandinsky_imagesr_2_base_4b.safetensors", "vae_name": "flux1_vae.safetensors"},
                "QuantFuncKandinskyVideoSRLoader": {"dit_name": "kandinsky_6_vsr_2_distilled.safetensors", "vae_name": "kvae_3d_2_0.safetensors"},
            }[name]
            with mock.patch.object(vsr_common, "resolve_model_file", side_effect=_capture_pssr):
                try:
                    cls().load(**kwargs_by_loader, api_key=api_key)
                except _StopLoad:
                    return seen, None
                except RuntimeError as exc:
                    return seen, exc
            return seen, None

        def test_every_loader_hands_its_field_key_to_its_build(self):
            for name in REGISTERED:
                with self.subTest(loader=name):
                    self.assertEqual(self.run_loader(name, pak.remember(KEY)), ([KEY], None))
                    self.assertIsNone(qfmp.LOADER_API_KEY.get())      # published only while the build runs
                    self.assertEqual(self.run_loader(name, ""), ([None], None))

        def test_an_unusable_field_fails_the_loader_before_its_build(self):
            for name in REGISTERED:
                for field in (pak.remember(MALFORMED[0]), KEY, "qfk:" + "0" * 32):
                    with self.subTest(loader=name, field=field[:6]):
                        seen, exc = self.run_loader(name, field)
                        self.assertIsInstance(exc, RuntimeError)
                        self.assertEqual(seen, [])                # the build never ran

        def test_the_field_key_rides_every_model_of_the_build_and_its_lora_rebuild(self):
            import comfy.supported_models as supported
            krea2 = sys.modules[plugin.__name__ + ".qf_krea2_modelpatcher"]
            asked, lib = [], PipelineLib()
            handle = qfe.QFEngineHandle(lib, ctypes.c_void_p(9), capacity_bytes=4096)

            def get_engine(weights_path, create_cfg=None, device_id=0, api_key=None):
                asked.append((api_key, create_cfg))
                return handle, "ck"
            deps = {"get_engine": get_engine, "bind_pipeline_model": lambda *a: None, "read_auth": None}

            def builder(transformer1_path, bundle_dir, pinned_memory):
                return qfmp.family_build(deps, transformer1_path, {"model_arch": "krea2", "config_path": "/c"},
                                         supported.Krea2,
                                         {"image_model": "krea2", "disable_unet_model_creation": True},
                                         krea2.QFKrea2Model, "[test] krea2", pinned_memory)([])
            with mock.patch.dict(plugin._FAMILY_BUILDERS, {"krea2": builder}), \
                    mock.patch.object(plugin, "_family_preset", return_value="preset"), \
                    mock.patch.object(plugin, "_load_model_config", return_value=("/bundle", {"family": "krea2"})), \
                    mock.patch.object(plugin, "_resolve_transformer", side_effect=lambda n: "/models/" + n):
                patcher, = plugin.NODE_CLASS_MAPPINGS["QuantFuncKrea2Loader"]().load(transformer="k2.safetensors",
                                                                                     api_key=pak.remember(KEY))
            rebuilt = qfmp.rebuild_of(patcher)([{"path": "a.safetensors", "scale": 1.0}])   # outside the loader
            patcher.model._qf.ensure()
            rebuilt.model._qf.ensure()
            self.assertEqual(asked, [(KEY, {"model_arch": "krea2", "config_path": "/c"})] * 2)
            self.assertEqual(lib.keys, [KEY])        # the first run signed the transformer in; the second found it so

    class PipelineLib:
        """Minimal PC Engine C-API double for auth & LoRA hot-swap."""
        def __init__(self):
            self.keys, self.updates, self.key_status = [], [], []
            self.qf_last_error = lambda: b"auth refused"

        def qf_auth_set_api_key(self, xfm, key):
            self.keys.append(key.decode())
            return self.key_status.pop(0) if self.key_status else 0

        def qf_xfm_set_loras(self, xfm, payload):
            self.updates.append(json.loads(payload.decode()))
            return 0

        def qf_xfm_estimate_vram(self, params_ptr, out_ptr):
            out_ptr._obj.resident_weight_bytes = 4096
            return 0

        def qf_xfm_resident_vram_bytes(self, xfm, out_ptr):
            out_ptr._obj.value = 0
            return 0

        def qf_xfm_unload_vram(self, xfm, req, out_ptr):
            out_ptr._obj.value = 0
            return 0

        def qf_xfm_destroy(self, xfm):
            return None

    class Engines(unittest.TestCase):
        """The real _get_engine / QFLazyEngine over the PC Engine C-API double."""
        def setUp(self):
            self.lib = PipelineLib()
            d = tempfile.mkdtemp(prefix="qf_apikey_")
            self.addCleanup(shutil.rmtree, d)
            keyfile = os.path.join(d, "config.json")
            self.keyfile = keyfile
            with open(keyfile, "w", encoding="utf-8") as fh:
                json.dump({"api_key": DEFAULT_KEY, "server_url": DEFAULT_URL}, fh)
            self.read_auth = mock.Mock(wraps=plugin._read_auth)
            for patch in (
                    clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}),
                    mock.patch.dict(plugin._PIPELINE_CACHE, {}, clear=True),
                    mock.patch.dict(plugin._PIPELINE_MODELS, {}, clear=True),
                    mock.patch.dict(plugin._CREATE_LOCKS, {}, clear=True),
                    mock.patch.object(qfe, "load_lib", return_value=self.lib),
                    mock.patch.object(qfe, "loaded_so_path", return_value="contract.so"),
                    mock.patch.object(plugin, "_read_auth", self.read_auth),
                    mock.patch.object(mm, "get_free_memory", return_value=0),
                    mock.patch.object(mm, "current_loaded_models", [])):
                patch.start()
                self.addCleanup(patch.stop)
            self.creates = []

            def create(lib, *, create_params, capacity_bytes=0):
                self.creates.append(json.loads(create_params.config_json))
                return qfe.QFEngineHandle(lib, ctypes.c_void_p(70 + len(self.creates)),
                                          capacity_bytes=capacity_bytes)
            patch = mock.patch.object(qfe.QFEngineHandle, "create", side_effect=create)
            patch.start()
            self.addCleanup(patch.stop)

        def config_reads(self):
            return sum(1 for c in self.read_auth.call_args_list if not (c.args and c.args[0]))

        def consumer(self, key, read_auth=None):
            return qfmp.QFLazyEngine(lambda: plugin._get_engine("m.safetensors", {"model_arch": "krea2"}, api_key=key),
                                     api_key=key, read_auth=read_auth or (lambda: plugin._read_auth()))

        def test_the_key_reaches_the_create_and_never_the_pipeline_cache_key(self):
            a, b = self.consumer(KEY), self.consumer(KEY2)
            real_a = a.ensure()
            real_b = b.ensure()
            self.assertIs(real_a, real_b)
            self.assertEqual(len(plugin._PIPELINE_CACHE), 1)
            ckey = next(iter(plugin._PIPELINE_CACHE))
            self.assertNotIn(KEY, json.dumps(ckey))
            self.assertNotIn(KEY2, json.dumps(ckey))
            self.assertEqual((self.creates[0]["api_key"], self.creates[0]["server_url"]), (KEY, DEFAULT_URL))
            self.assertEqual(self.config_reads(), 0)             # a field key never reads config.json

        def test_another_key_switches_the_live_pipeline_in_place(self):
            first = self.consumer(KEY)
            first.ensure()                                       # created, signed in with KEY
            self.assertEqual((len(self.creates), self.lib.keys), (1, []))
            second = self.consumer(KEY2)
            second.ensure()
            second.ensure()
            self.assertEqual((len(self.creates), self.lib.keys), (1, [KEY2]))    # once, no create
            emptied = self.consumer(None)
            emptied.ensure()
            emptied.ensure()
            self.assertEqual(self.lib.keys, [KEY2, DEFAULT_KEY])  # back to the key of config.json
            first.ensure()
            self.assertEqual(self.lib.keys, [KEY2, DEFAULT_KEY, KEY])
            self.assertEqual(len(self.creates), 1)

        def test_an_emptied_field_with_no_key_to_fall_back_to_is_refused(self):
            self.consumer(KEY).ensure()
            lonely = self.consumer(None, read_auth=lambda: ("", DEFAULT_URL))
            with self.assertRaises(RuntimeError) as cm:
                lonely.ensure()
            self.assertEqual(self.lib.keys, [])                  # never set_api_key(""): that turns the key checks off
            self.assertIn("config.json", str(cm.exception))

        def test_emptied_field_after_clearing_config_falls_back_to_defaults(self):
            default_file = os.path.join(os.path.dirname(self.keyfile), pak.DEFAULTS_NAME)
            with open(default_file, "w", encoding="utf-8") as fh:
                json.dump({"api_key": DEFAULT_KEY, "server_url": DEFAULT_URL}, fh)
            with open(self.keyfile, "w", encoding="utf-8") as fh:
                json.dump({"api_key": KEY, "server_url": DEFAULT_URL}, fh)
            self.consumer(KEY).ensure()
            self.assertEqual((len(self.creates), self.lib.keys), (1, []))
            self.assertTrue(pak.clear_key(self.keyfile))
            self.consumer(None).ensure()
            self.assertEqual(self.lib.keys, [DEFAULT_KEY])
            self.assertEqual(len(self.creates), 1)

        def test_a_refused_switch_fails_the_run_and_the_next_run_retries(self):
            self.consumer(KEY).ensure()
            other = self.consumer(KEY2)
            self.lib.key_status = [5]                            # the engine refuses the switch once
            with self.assertRaises(RuntimeError) as cm:
                other.ensure()
            self.assertNotIn(KEY2, str(cm.exception))
            other.ensure()                                       # not recorded as switched: the next run tries again
            other.ensure()
            self.assertEqual(self.lib.keys, [KEY2, KEY2])

        def test_a_create_refused_once_takes_the_field_key_at_the_next_run(self):
            keys = []

            def create(lib, *, create_params, capacity_bytes=0):
                keys.append(json.loads(create_params.config_json)["api_key"])
                if len(keys) == 1:
                    raise RuntimeError("QuantFunc create failed (status 7): auth")
                return qfe.QFEngineHandle(lib, ctypes.c_void_p(90), capacity_bytes=capacity_bytes)
            with mock.patch.object(qfe.QFEngineHandle, "create", side_effect=create):
                first = self.consumer(None)                      # the field is empty: config.json's key
                with self.assertRaises(RuntimeError):
                    first.ensure()
                second = self.consumer(KEY)                      # the loader runs again with the field key
                second.ensure()                                  # (`first` is still alive: no gc in between)
            self.assertEqual(keys, [DEFAULT_KEY, KEY])
            self.assertEqual(self.lib.keys, [])                  # created with it, not switched to it

        def test_no_field_key_anywhere_reads_config_json_once_and_switches_nothing(self):
            for _ in range(3):
                self.consumer(None).ensure()
            self.assertEqual(self.config_reads(), 1)             # at the create, as before this field existed
            self.assertEqual((self.creates[0]["api_key"], self.lib.keys), (DEFAULT_KEY, []))

        def test_no_key_reaches_a_log_line_or_an_error(self):
            out, err = io.StringIO(), io.StringIO()
            records = []
            handler = logging.Handler(logging.DEBUG)
            handler.emit = lambda record: records.append(record.getMessage())
            root = logging.getLogger()
            root.addHandler(handler)
            level = root.level
            root.setLevel(logging.DEBUG)
            qfe.set_log_level(2)                                 # the plugin's info lines print too
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.consumer(KEY).ensure()
                    self.consumer(KEY2).ensure()
                    self.consumer(None).ensure()
                    try:
                        self.consumer(None, read_auth=lambda: ("", DEFAULT_URL)).ensure()
                    except RuntimeError as exc:
                        print(exc)
                    for field in (pak.remember(MALFORMED[0]), KEY, "qfk:" + "0" * 32):
                        try:
                            pak.field_key(field)
                        except RuntimeError as exc:
                            print(exc)
            finally:
                qfe.set_log_level(3)
                root.removeHandler(handler)
                root.setLevel(level)
            text = out.getvalue() + err.getvalue() + "\n".join(records)
            self.assertIn("API key", text)                       # the lines ran
            for key in (KEY, KEY2, DEFAULT_KEY, MALFORMED[0]):
                self.assertNotIn(key, text)

    class Serving(unittest.TestCase):
        def test_comfyui_can_serve_the_field_script(self):
            self.assertTrue((PLUGIN / plugin.WEB_DIRECTORY / "quantfunc_api_key.js").is_file())

        def test_a_serving_comfyui_gets_the_route(self):
            from aiohttp import web
            routes = web.RouteTableDef()
            server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(routes=routes)))
            g1_uuid = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
            with mock.patch.dict(sys.modules, {"server": server}), mock.patch.object(
                plugin.qfe, "probe_machine_gpu_uuid", return_value=g1_uuid
            ):
                plugin._serve_api_key_route()
                self.assertEqual([(r.method, r.path) for r in routes],
                                 [("GET", "/quantfunc/api_key"), ("POST", "/quantfunc/api_key")])
                get_h = next(r.handler for r in routes if r.method == "GET" and r.path == "/quantfunc/api_key")
                resp = asyncio.run(get_h(Request()))
                self.assertEqual(resp.status, 200)
                self.assertEqual(json.loads(resp.text).get("device_id"), g1_uuid)

        def test_startup_init_wires_announce_device_id(self):
            init_src = read_logical_source(PLUGIN, "__init__.py")
            self.assertIn("qfe.announce_device_id()", init_src)
            self.assertTrue(
                'device_id_getter=getattr(qfe, "probe_machine_gpu_uuid", None)' in init_src
                or 'device_id_getter=getattr(_util.qfe, "probe_machine_gpu_uuid", None)' in init_src,
                "Expected startup init to wire device_id_getter=getattr([_util.]qfe, 'probe_machine_gpu_uuid', None)",
            )
else:
    print("[SKIP] api_key_test part B (plugin wiring): set COMFY_ROOT to a ComfyUI checkout")


# ── C: the field script under Node ────────────────────────────────────────────────────────────────────────────────────
_APP_STUB = "export const app = { extensions: [], registerExtension(e) { this.extensions.push(e); } };\n"
_API_STUB = """export const api = {
  calls: [], shown: "", shownFor: {}, post: { ok: true, status: 200 }, failOnce: 0, nextDelay: null,
  async fetchApi(route, options = {}) {       // what /quantfunc/api_key answers (qf_api_key.register_route)
    const method = options.method ?? "GET", body = options.body ? JSON.parse(options.body) : null;
    this.calls.push({ route, method, body });
    if (method === "GET") return { ok: true, status: 200, json: async () => ({ shown: this.shown }) };
    if (this.nextDelay) {
      const d = this.nextDelay;
      this.nextDelay = null;
      await d;
    }
    if (this.failOnce) {
      const st = this.failOnce;
      this.failOnce = 0;
      return { ok: false, status: st, json: async () => ({}) };
    }
    if (!this.post.ok) return { ok: false, status: this.post.status, json: async () => ({}) };
    const key = String(body.key ?? "").trim();
    if (body.clear === true && key) return { ok: false, status: 400, json: async () => ({ error: "bad" }) };
    if (body.clear === true) {
      const had = Boolean(this.shown);
      this.shown = "";
      return { ok: true, status: 200, json: async () => ({ ref: "", saved: had, shown: "" }) };
    }
    const saved = key in this.shownFor;         // a well-formed key goes to config.json
    if (saved) this.shown = this.shownFor[key];
    return { ok: true, status: 200, json: async () => ({ ref: key ? "qfk:" + "1".repeat(32) : "", saved, shown: this.shown }) };
  },
};
"""
_DRIVER = """const CFG = __CONFIG_JSON__;
const { DEFAULT_SHORT, SHOWN_FOR, LOADERS, KEY, KEY2, SHORT, SHORT2 } = CFG;
const out = { loaders: {}, others: {}, placed: {} };
globalThis.localStorage = new Proxy({}, { get() { out.storage = true; return () => null; } });   // must stay untouched
// the Vue node view's inline input (what document.activeElement is while a row is edited there)
globalThis.HTMLInputElement = class {
  constructor(nodeId) { this.nodeId = nodeId; this.type = "text"; this.value = ""; this.dataset = {}; this.listeners = {}; }
  closest(sel) { return sel === `[data-node-id="${this.nodeId}"]` ? {} : null; }
  addEventListener(ev, fn, opts) { (this.listeners[ev] ??= []).push({ fn, once: !!opts?.once }); }
  fire(ev) { const l = this.listeners[ev] ?? []; this.listeners[ev] = l.filter(x => !x.once); for (const x of l) x.fn({ target: this }); }
};
globalThis.document = { activeElement: null };
const tick = () => new Promise(r => setTimeout(r, 0));
const { app } = await import("./scripts/app.js");
const { api } = await import("./scripts/api.js");
api.shown = "";                                   // default on fresh install: empty (config.default.json never pre-fills)
api.shownFor = SHOWN_FOR;
await import("./extensions/ComfyUI-QuantFunc/quantfunc_api_key.js");
// the frontend's node: its own widgets first (combo / number rows, then the switches), then addWidget(type, name, value,
// callback, options). Every value the SCRIPT puts on a widget is recorded; the Vue input writes through frontendSet.
let nextId = 1;
function node(comfyClass, own) {
  const n = { id: nextId++, comfyClass, widgets: own.map(([name, type]) => ({ name, type })), assigned: [],
              setDirtyCanvas() {}, onRemoved() { this.removedByNode = true; },
              addWidget(type, name, value, callback, options) {
                let v = value;
                const w = { type, name, callback, options, frontendSet(x) { v = x; } };
                Object.defineProperty(w, "value", { get() { return v; }, set(x) { n.assigned.push(x); v = x; } });
                this.widgets.push(w);
                return w;
              } };
  return n;
}
const OWN = [["transformer", "combo"], ["attention_backend", "combo"], ["sparse_attn", "combo"], ["quality_enhance", "toggle"],
             ["pinned_memory", "toggle"]];
async function created(comfyClass, own = OWN) {
  const n = node(comfyClass, own);
  for (const e of app.extensions) await e.nodeCreated?.(n);
  await tick();                                   // its GET of the saved key lands
  return n;
}
const row = n => n.widgets.find(w => w.name === "api_key");
// what /object_info declares: the loaders' hidden inputs, a QuantFunc loader added later, and nodes that must not get one
const withKey = { api_key: ["STRING", {}] };
const defs = [...LOADERS, "QuantFuncFutureLoader"].map(name => ({ name, input: { required: {}, hidden: { ...withKey, log_level: ["STRING", {}] } } }))
  .concat([{ name: "QuantFuncNativeLoRA", input: { required: {} } }, { name: "KSampler", input: { required: {} } },
           { name: "OtherPackApiNode", input: { required: {}, hidden: withKey } }]);
for (const d of defs) for (const e of app.extensions) await e.beforeRegisterNodeDef?.(function () {}, d, app);
for (const c of [...LOADERS, "QuantFuncFutureLoader"]) {
  const n = await created(c);
  out.loaders[c] = n.widgets.filter(w => w.name === "api_key").map(w => ({ type: w.type, serialize: w.serialize }));
  out.placed[c] = n.widgets.map(w => w.name);
}
out.placedNoSwitch = (await created(LOADERS[0], [["transformer", "combo"], ["sparse_attn", "combo"]])).widgets.map(w => w.name);
out.firstCall = api.calls[0];
const posts = () => api.calls.filter(c => c.method === "POST");
for (const c of ["KSampler", "QuantFuncNativeLoRA", "OtherPackApiNode"]) {
  const n = await created(c);
  out.others[c] = n.widgets.length - OWN.length;
}
const dialogs = [];
// canvas.prompt returns its dialog element; the value input is its "input.value"
const canvas = { prompt(title, value, callback, e) {
  const input = { type: "text", setAttribute(k, v) { this[k] = v; } };
  dialogs.push({ title, value, input });
  this.answer = callback;
  return { querySelector: sel => (sel === "input.value" ? input : null) };
} };
// #13: fresh default state (api.shown === "")
const fe = await created(LOADERS[0]);
const few = row(fe);
const feP0 = posts().length;
out.freshEmpty = {
  value: few.value,
  placeholder: few.options?.placeholder ?? null,
  tooltip: few.tooltip ?? null,
  queued: await few.serializeValue(),
  posts: posts().length - feP0,
};
few.onClick({ e: {}, node: fe, canvas }); canvas.answer("  \\t"); await tick();
out.empty = { shows: few.value, queued: await few.serializeValue(), posts: posts().length };

// saved config.json scenarios: bystander, removed node, canvas dialog, Vue typing
api.shown = DEFAULT_SHORT;
const bystander = await created(LOADERS[1]);
const removed = await created(LOADERS[2]);
removed.onRemoved();
const removedBefore = row(removed).value;
const n = await created(LOADERS[0]);
const w = row(n);
const enter = text => { w.onClick({ e: {}, node: n, canvas }); canvas.answer(text); };
out.fresh = w.value;                             // user config.json's key, shortened
enter(null); await tick();                       // cancelled
out.cancelled = { shows: w.value, posts: posts().length };
enter("  " + KEY + "\\n"); await tick(); await tick();
out.entered = { shows: w.value, saved: posts().at(-1)?.body ?? null };
out.bystander = row(bystander).value;             // config.json's key is now the saved one
out.removed = { shows: row(removed).value, unchanged: row(removed).value === removedBefore, chained: !!removed.removedByNode };
out.key = { queued: await w.serializeValue(), sent: posts().at(-1)?.body ?? null };
const beforeCancel = posts().length;
enter(null); await tick();                       // cancelled with a key typed: it stays
out.cancelledWithKey = { shows: w.value, queued: await w.serializeValue(), sent: posts().at(-1)?.body ?? null,
                         posts: posts().length - beforeCancel - 1 };
out.dialogs = dialogs.slice(0, 2).map(d => ({ title: d.title, value: d.value, type: d.input.type }));
const before = posts().length;
enter(w.value); await tick();                    // the shortened form submitted as it was: no new key
out.shortSubmitted = { shows: w.value, posts: posts().length - before, queued: await w.serializeValue() };
out.short = {};
for (const text of ["abc", "qf_1234", "qf_" + "9".repeat(8), "qf_" + "9".repeat(9)]) { enter(text); await tick(); out.short[text] = w.value; }
out.canvasAssigned = n.assigned.slice();
// the Vue node view: the frontend writes every keystroke to the widget and calls its callback; leaving the input commits
const v = await created(LOADERS[2]);
const vw = row(v);
const input = new HTMLInputElement(v.id);
document.activeElement = input;
const keystroke = text => { input.value = text; vw.frontendSet(text); vw.callback(text); };
const vueBefore = posts().length;
for (let i = 1; i <= 8; i++) keystroke((" " + KEY2).slice(0, i));
keystroke(" " + KEY2 + " ");
await tick();
out.vueTyping = { posts: posts().length - vueBefore, listeners: (input.listeners.blur ?? []).length, type: input.type };
out.vueQueuedWhileEditing = { queued: await vw.serializeValue(), sent: posts().at(-1)?.body?.key ?? null };
const afterQueue = posts().length;
input.fire("blur"); document.activeElement = null; await tick(); await tick();
out.vueLeft = { shows: vw.value, posts: posts().length - afterQueue, saved: posts().at(-1)?.body ?? null,
                listeners: (input.listeners.blur ?? []).length, type: input.type };
document.activeElement = input;                  // edited again, back to the shortened form, then left
input.value = vw.value;
keystroke(vw.value + "x"); keystroke(vw.value.slice(0, -1));
const vueAgain = posts().length;
input.fire("blur"); document.activeElement = null; await tick();
out.vueShortLeft = { shows: vw.value, posts: posts().length - vueAgain };
out.vueAssigned = v.assigned.slice();
// no inline input focused (any other caller of the callback): the value is committed at once
const o = await created(LOADERS[3]);
const ow = row(o);
ow.callback(KEY); await tick(); await tick();
out.direct = { shows: ow.value, saved: posts().at(-1)?.body ?? null };
api.post = { ok: false, status: 404 };
enter(KEY); await tick();
try { out.refused = { queued: await w.serializeValue() }; } catch (e) { out.refused = { threw: true }; }
out.newField = row(await created(LOADERS[1])).value;

// Reset stub state before #14-#18
api.post = { ok: true, status: 200 };
api.nextDelay = null;
const vueType = (nodeObj, inpObj, text) => {
  const widgetObj = row(nodeObj);
  document.activeElement = inpObj;
  inpObj.value = text;
  widgetObj.frontendSet(text);
  widgetObj.callback(text);
};
const vueBlur = (inpObj) => { inpObj.fire("blur"); document.activeElement = null; };
const maskedEdit = SHORT.slice(0, -1);

// #14: Vue editing masked ellipsis never corrupts typed or POSTs
{
  api.shown = SHORT;
  const ve1 = await created(LOADERS[0]);
  const ve1w = row(ve1);
  const inp1 = new HTMLInputElement(ve1.id);
  const p0 = posts().length;
  vueType(ve1, inp1, maskedEdit);
  const typeBeforeBlur = inp1.type;
  const queuedBeforeBlur = await ve1w.serializeValue();
  const postsBeforeBlur = posts().length - p0;
  vueBlur(inp1); await tick();
  out.vueEllipsisA = {
    inputType: typeBeforeBlur,
    queuedBeforeBlur,
    postsBeforeBlur,
    showsAfterBlur: ve1w.value,
    postsAfterBlur: posts().length - p0,
  };

  api.shown = SHORT;
  const ve2 = await created(LOADERS[2]);
  const ve2w = row(ve2);
  const inp2 = new HTMLInputElement(ve2.id);
  vueType(ve2, inp2, KEY);
  vueBlur(inp2); await tick(); await tick();
  vueType(ve2, inp2, maskedEdit);
  const type2 = inp2.type;
  const p1 = posts().length;
  const q2 = await ve2w.serializeValue();
  const sent2 = posts().slice(p1).at(-1)?.body ?? null;
  const p2 = posts().length;
  vueBlur(inp2); await tick();
  out.vueEllipsisB = {
    inputType: type2,
    queuedBeforeBlur: q2,
    sentBeforeBlur: sent2,
    showsAfterBlur: ve2w.value,
    postsAfterBlur: posts().length - p2,
  };
}

// #15: Clearing saved key resets config and syncs rows
{
  api.shown = SHORT;
  const vc = await created(LOADERS[0]);
  const vcw = row(vc);
  const vcBy = await created(LOADERS[1]);
  const vcRem = await created(LOADERS[2]);
  vcRem.onRemoved();
  const vcRemBefore = row(vcRem).value;
  const vcSib = await created(LOADERS[3]);
  const sibInp = new HTMLInputElement(vcSib.id);
  vueType(vcSib, sibInp, KEY2);
  vueBlur(sibInp); await tick(); await tick();
  const vcInp = new HTMLInputElement(vc.id);
  vueType(vc, vcInp, KEY);
  vueBlur(vcInp); await tick(); await tick();

  const p15a = posts().length;
  vueType(vc, vcInp, "");
  vueBlur(vcInp); await tick(); await tick();
  const vueClearRes = {
    posts: posts().slice(p15a).map(c => c.body),
    cur: vcw.value,
    bystander: row(vcBy).value,
    removed: row(vcRem).value,
    removedUnchanged: row(vcRem).value === vcRemBefore,
    sibling: row(vcSib).value,
    apiShown: api.shown,
  };

  api.shown = SHORT;
  const cc = await created(LOADERS[0]);
  const ccw = row(cc);
  const p15b = posts().length;
  ccw.onClick({ e: {}, node: cc, canvas }); canvas.answer("  \\t"); await tick(); await tick();
  const canvasClearRes = {
    posts: posts().slice(p15b).map(c => c.body),
    cur: ccw.value,
    apiShown: api.shown,
  };

  const p15c = posts().length;
  ccw.onClick({ e: {}, node: cc, canvas }); canvas.answer(""); await tick();
  const ccInp = new HTMLInputElement(cc.id);
  vueType(cc, ccInp, "");
  vueBlur(ccInp); await tick();
  const noopWhenEmptyPosts = posts().length - p15c;
  out.clearSaved = { vueClearRes, canvasClearRes, noopWhenEmptyPosts };
}

// #16: Vue clear timing races, undo back to ellipsis, and retype KEY2
{
  // (a) Ctrl+Enter before blur
  api.shown = SHORT;
  const n16a = await created(LOADERS[0]);
  const w16a = row(n16a);
  const i16a = new HTMLInputElement(n16a.id);
  vueType(n16a, i16a, "");
  const p16a = posts().length;
  const q16a = await w16a.serializeValue();
  const postsOnQueue = posts().slice(p16a).map(c => c.body);
  const p16aBlur = posts().length;
  vueBlur(i16a); await tick(); await tick();
  const a16 = {
    queued: q16a,
    postsOnQueue,
    blurPosts: posts().length - p16aBlur,
    shows: w16a.value,
    apiShown: api.shown,
  };

  // (b) blur -> immediate serializeValue() race with deferred api.post
  api.shown = SHORT;
  const n16b = await created(LOADERS[0]);
  const w16b = row(n16b);
  const i16b = new HTMLInputElement(n16b.id);
  vueType(n16b, i16b, "");
  let rel16b;
  api.nextDelay = new Promise(r => { rel16b = r; });
  const p16b = posts().length;
  vueBlur(i16b);
  let settled16b = false;
  const qp16b = w16b.serializeValue().then(v => { settled16b = true; return v; });
  await tick();
  const settledBeforeRelease = settled16b;
  const inflightPosts = posts().length - p16b;
  rel16b();
  const q16b = await qp16b;
  await tick();
  const b16 = {
    settledBeforeRelease,
    inflightPosts,
    settledAfterRelease: settled16b,
    queued: q16b,
    totalPosts: posts().slice(p16b).map(c => c.body),
    shows: w16b.value,
  };

  // (c) Clear then undo back to masked ellipsis before blur
  api.shown = SHORT;
  const n16c = await created(LOADERS[0]);
  const w16c = row(n16c);
  const i16c = new HTMLInputElement(n16c.id);
  vueType(n16c, i16c, "");
  vueType(n16c, i16c, SHORT);
  const p16c1 = posts().length;
  const q16c1 = await w16c.serializeValue();
  vueBlur(i16c); await tick();
  const c16Full = { queued: q16c1, posts: posts().length - p16c1, shows: w16c.value, apiShown: api.shown };

  vueType(n16c, i16c, "");
  vueType(n16c, i16c, maskedEdit);
  const p16c2 = posts().length;
  const q16c2 = await w16c.serializeValue();
  vueBlur(i16c); await tick();
  const c16Partial = { queued: q16c2, posts: posts().length - p16c2, shows: w16c.value, apiShown: api.shown };

  // (d) Clear then retype KEY2 (before blur, during inflightClear commit, during inflightClear serializeValue)
  api.shown = SHORT;
  const n16d1 = await created(LOADERS[0]);
  const w16d1 = row(n16d1);
  const i16d1 = new HTMLInputElement(n16d1.id);
  vueType(n16d1, i16d1, "");
  vueType(n16d1, i16d1, KEY2);
  const p16d1 = posts().length;
  const q16d1 = await w16d1.serializeValue();
  const postsOnQueue16d1 = posts().slice(p16d1).map(c => c.body);
  vueBlur(i16d1); await tick(); await tick();
  const d16BeforeBlur = {
    queued: q16d1,
    postsOnQueue: postsOnQueue16d1,
    postsTotal: posts().slice(p16d1).map(c => c.body),
    shows: w16d1.value,
    apiShown: api.shown,
  };

  api.shown = SHORT;
  const n16d2 = await created(LOADERS[0]);
  const w16d2 = row(n16d2);
  const i16d2 = new HTMLInputElement(n16d2.id);
  vueType(n16d2, i16d2, "");
  let rel16d2;
  api.nextDelay = new Promise(r => { rel16d2 = r; });
  const p16d2 = posts().length;
  vueBlur(i16d2);
  vueType(n16d2, i16d2, KEY2);
  vueBlur(i16d2);
  await tick();
  const postsWhileInflight = posts().slice(p16d2).map(c => c.body);
  const showsWhileInflight = w16d2.value;
  rel16d2();
  await tick(); await tick();
  const d16InflightCommit = {
    postsWhileInflight,
    showsWhileInflight,
    postsAfterRelease: posts().slice(p16d2).map(c => c.body),
    showsAfterRelease: w16d2.value,
    apiShown: api.shown,
  };

  api.shown = SHORT;
  const n16d3 = await created(LOADERS[0]);
  const w16d3 = row(n16d3);
  const i16d3 = new HTMLInputElement(n16d3.id);
  vueType(n16d3, i16d3, "");
  let rel16d3;
  api.nextDelay = new Promise(r => { rel16d3 = r; });
  const p16d3 = posts().length;
  vueBlur(i16d3);
  vueType(n16d3, i16d3, KEY2);
  let settled16d3 = false;
  const qp16d3 = w16d3.serializeValue().then(v => { settled16d3 = true; return v; });
  await tick();
  const qSettledWhileInflight = settled16d3;
  const qPostsWhileInflight = posts().slice(p16d3).map(c => c.body);
  rel16d3();
  const q16d3 = await qp16d3;
  await tick();
  const postsAfterRelease = posts().slice(p16d3).map(c => c.body);
  vueBlur(i16d3); await tick();
  const d16InflightSerialize = {
    qSettledWhileInflight,
    qPostsWhileInflight,
    queued: q16d3,
    postsAfterRelease,
    apiShown: api.shown,
  };

  // (e) clear rejects (HTTP 500) while KEY2 commit or serializeValue waits on inflightClear
  api.shown = SHORT;
  const n16e1 = await created(LOADERS[0]);
  const w16e1 = row(n16e1);
  const i16e1 = new HTMLInputElement(n16e1.id);
  vueType(n16e1, i16e1, "");
  let rel16e1;
  api.nextDelay = new Promise(r => { rel16e1 = r; });
  const p16e1 = posts().length;
  vueBlur(i16e1);
  vueType(n16e1, i16e1, KEY2);
  vueBlur(i16e1);
  api.failOnce = 500;
  rel16e1();
  await tick(); await tick();
  const e16RejectThenCommit = {
    posts: posts().slice(p16e1).map(c => c.body),
    shows: w16e1.value,
    apiShown: api.shown,
  };

  api.shown = SHORT;
  const n16e2 = await created(LOADERS[0]);
  const w16e2 = row(n16e2);
  const i16e2 = new HTMLInputElement(n16e2.id);
  vueType(n16e2, i16e2, "");
  let rel16e2;
  api.nextDelay = new Promise(r => { rel16e2 = r; });
  const p16e2 = posts().length;
  vueBlur(i16e2);
  vueType(n16e2, i16e2, KEY2);
  const qp16e2 = w16e2.serializeValue();
  api.failOnce = 500;
  rel16e2();
  const q16e2 = await qp16e2;
  await tick();
  const postsAfter16e2 = posts().slice(p16e2).map(c => c.body);
  vueBlur(i16e2); await tick();
  const e16RejectThenSerialize = {
    queued: q16e2,
    posts: postsAfter16e2,
    apiShown: api.shown,
  };

  out.clearTiming = {
    a16, b16, c16Full, c16Partial, d16BeforeBlur, d16InflightCommit, d16InflightSerialize,
    e16RejectThenCommit, e16RejectThenSerialize,
  };
}

// #17: Failed clear POST restores saved display and fails queue on all 3 paths (plus rollback while typing)
{
  api.shown = SHORT;
  const n17a = await created(LOADERS[0]);
  const w17a = row(n17a);
  const i17a = new HTMLInputElement(n17a.id);
  vueType(n17a, i17a, "");
  api.post = { ok: false, status: 500 };
  vueBlur(i17a); await tick(); await tick();
  const a17 = { shows: w17a.value, apiShown: api.shown, queuedAfter: await w17a.serializeValue() };
  api.post = { ok: true, status: 200 };

  api.shown = SHORT;
  const n17b = await created(LOADERS[0]);
  const w17b = row(n17b);
  const i17b = new HTMLInputElement(n17b.id);
  vueType(n17b, i17b, "");
  api.post = { ok: false, status: 500 };
  let threw17b = false;
  try { await w17b.serializeValue(); } catch { threw17b = true; }
  const b17 = { threw: threw17b, shows: w17b.value };
  api.post = { ok: true, status: 200 };
  vueBlur(i17b); await tick();

  api.shown = SHORT;
  const n17c = await created(LOADERS[0]);
  const w17c = row(n17c);
  const i17c = new HTMLInputElement(n17c.id);
  vueType(n17c, i17c, "");
  let rel17c;
  api.nextDelay = new Promise(r => { rel17c = r; });
  vueBlur(i17c);
  const qp17c = w17c.serializeValue().then(() => ({ threw: false }), () => ({ threw: true }));
  api.post = { ok: false, status: 500 };
  rel17c();
  const res17c = await qp17c;
  await tick();
  const c17 = { threw: res17c.threw, shows: w17c.value, apiShown: api.shown };
  api.post = { ok: true, status: 200 };

  // (d) clear fails 500 while user is temporarily typing: active input not clobbered, yet saved rolls back so retry works
  api.shown = SHORT;
  const n17d = await created(LOADERS[0]);
  const w17d = row(n17d);
  const i17d = new HTMLInputElement(n17d.id);
  vueType(n17d, i17d, "");
  let rel17d;
  api.nextDelay = new Promise(r => { rel17d = r; });
  vueBlur(i17d);
  vueType(n17d, i17d, "a");
  const assignedBefore17d = n17d.assigned.length;
  api.failOnce = 500;
  rel17d();
  await tick(); await tick();
  const whileTyping17d = {
    inputValue: i17d.value,
    widgetValue: w17d.value,
    clobbered: n17d.assigned.length !== assignedBefore17d,
  };
  const p17dRetry = posts().length;
  vueType(n17d, i17d, "");
  vueBlur(i17d); await tick(); await tick();
  const afterRetry17d = {
    posts: posts().slice(p17dRetry).map(c => c.body),
    shows: w17d.value,
    apiShown: api.shown,
  };

  // Same race, except retry also fails 500 -> saved had been restored so UI rolls back to SHORT
  api.shown = SHORT;
  const n17e = await created(LOADERS[0]);
  const w17e = row(n17e);
  const i17e = new HTMLInputElement(n17e.id);
  vueType(n17e, i17e, "");
  let rel17e;
  api.nextDelay = new Promise(r => { rel17e = r; });
  vueBlur(i17e);
  vueType(n17e, i17e, "a");
  api.post = { ok: false, status: 500 };
  rel17e();
  await tick(); await tick();
  const p17eEmpty = posts().length;
  vueType(n17e, i17e, "");
  vueBlur(i17e); await tick(); await tick();
  const afterFailEmpty17e = {
    posts: posts().slice(p17eEmpty).map(c => c.body),
    shows: w17e.value,
    apiShown: api.shown,
  };
  api.post = { ok: true, status: 200 };

  out.clearFailed = { a17, b17, c17, whileTyping17d, afterRetry17d, afterFailEmpty17e };
}

// #18: Clearing a malformed typed key unblocks queue without clear POST
{
  api.shown = "";
  const n18 = await created(LOADERS[0]);
  const w18 = row(n18);
  const i18 = new HTMLInputElement(n18.id);
  vueType(n18, i18, "hello");
  vueBlur(i18); await tick(); await tick();
  const shownBad = w18.value;
  const p18 = posts().length;
  vueType(n18, i18, "");
  vueBlur(i18); await tick();
  out.clearMalformed = {
    shownBad,
    showsAfterClear: w18.value,
    queued: await w18.serializeValue(),
    posts: posts().length - p18,
  };
}

console.log(JSON.stringify(out));
"""


class FieldScript(unittest.TestCase):
    """C1-C6: the real web/quantfunc_api_key.js against the frontend surface it uses (stubbed)."""
    @classmethod
    def setUpClass(cls):
        cls.out = None
        node = shutil.which("node")
        if node is None:
            return
        d = tempfile.mkdtemp(prefix="qf_apikey_js_")
        try:
            (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            (Path(d) / "scripts" / "api.js").write_text(_API_STUB, encoding="utf-8")
            ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            shutil.copy(PLUGIN / "web" / "quantfunc_api_key.js", ext)
            cfg = {
                "DEFAULT_SHORT": DEFAULT_SHORT,
                "SHOWN_FOR": {KEY: SHORT, KEY2: SHORT2},
                "LOADERS": list(LOADERS),
                "KEY": KEY,
                "KEY2": KEY2,
                "SHORT": SHORT,
                "SHORT2": SHORT2,
            }
            (Path(d) / "driver.mjs").write_text(_DRIVER.replace("__CONFIG_JSON__", json.dumps(cfg)), encoding="utf-8")
            r = subprocess.run([node, "driver.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=60)
            if r.returncode != 0:
                raise AssertionError(f"node driver failed: {r.stderr[-2000:]}")
            cls.out = json.loads(r.stdout.strip().splitlines()[-1])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def setUp(self):
        if self.out is None:
            skip(self, "node is not installed")

    def test_exactly_the_declaring_quantfunc_nodes_get_one_native_row_that_is_never_saved(self):
        for c in (*LOADERS, "QuantFuncFutureLoader"):
            self.assertEqual(self.out["loaders"][c], [{"type": "text", "serialize": False}], c)
        self.assertEqual(self.out["others"], {"KSampler": 0, "QuantFuncNativeLoRA": 0, "OtherPackApiNode": 0})

    def test_the_row_sits_with_the_value_inputs_above_the_switches(self):
        for c in (*LOADERS, "QuantFuncFutureLoader"):
            self.assertEqual(self.out["placed"][c], ["transformer", "attention_backend", "sparse_attn", "api_key",
                                                     "quality_enhance", "pinned_memory"], c)
        self.assertEqual(self.out["placedNoSwitch"], ["transformer", "sparse_attn", "api_key"])

    def test_only_a_reference_is_queued(self):
        self.assertEqual(self.out["empty"], {"shows": "", "queued": "", "posts": 0})
        self.assertEqual(self.out["key"], {"queued": "qfk:" + "1" * 32, "sent": {"key": KEY}})
        self.assertEqual(self.out["vueQueuedWhileEditing"], {"queued": "qfk:" + "1" * 32, "sent": KEY2})

    def test_a_refused_post_fails_the_queue(self):
        self.assertEqual(self.out["refused"], {"threw": True})

    def test_the_row_shows_config_json_key_and_saves_a_typed_one_there(self):
        self.assertEqual(self.out["firstCall"], {"route": "/quantfunc/api_key", "method": "GET", "body": None})
        self.assertEqual(self.out["fresh"], DEFAULT_SHORT)                                      # nothing typed
        self.assertEqual(self.out["entered"], {"shows": SHORT, "saved": {"key": KEY}})          # the dialog's key saved
        self.assertEqual(self.out["direct"], {"shows": SHORT, "saved": {"key": KEY}})
        self.assertEqual(self.out["newField"], SHORT)                                          # config.json's now
        self.assertEqual(self.out["bystander"], SHORT)                                         # every live row too
        self.assertEqual(self.out["removed"], {"shows": DEFAULT_SHORT, "unchanged": True, "chained": True})
        self.assertNotIn("storage", self.out)                                                  # no browser copy

    def test_the_canvas_row_never_holds_the_whole_key(self):
        self.assertEqual(self.out["dialogs"], [{"title": "API key", "value": "", "type": "password"}] * 2)   # EMPTY
        self.assertEqual(self.out["cancelled"], {"shows": DEFAULT_SHORT, "posts": 0})
        self.assertEqual(self.out["cancelledWithKey"], {"shows": SHORT, "queued": "qfk:" + "1" * 32,
                                                        "sent": {"key": KEY}, "posts": 0})
        self.assertEqual(self.out["short"], {"abc": "…", "qf_1234": "qf_…", "qf_" + "9" * 8: "qf_…",
                                             "qf_" + "9" * 9: "qf_9999…9999"})
        self.assertTrue(self.out["canvasAssigned"])
        for value in self.out["canvasAssigned"]:
            self.assertNotIn(KEY[3:], value)
            self.assertNotIn(KEY2[3:], value)
            self.assertLessEqual(len(value), len(SHORT))

    def test_the_vue_input_is_committed_when_it_loses_focus(self):
        self.assertEqual(self.out["vueTyping"], {"posts": 0, "listeners": 1, "type": "password"})   # nothing sent yet
        self.assertEqual(self.out["vueLeft"], {"shows": SHORT2, "posts": 1, "saved": {"key": KEY2}, "listeners": 0,
                                               "type": "text"})
        for value in self.out["vueAssigned"]:                                                   # the script shortens it
            self.assertNotIn(KEY2[3:], value)

    def test_the_shortened_form_is_no_new_key(self):
        self.assertEqual(self.out["shortSubmitted"], {"shows": SHORT, "posts": 0, "queued": "qfk:" + "1" * 32})
        self.assertEqual(self.out["vueShortLeft"], {"shows": SHORT2, "posts": 0})

    def test_fresh_field_defaults_empty_with_placeholder_and_clean_tooltip(self):
        import _banned_terms
        fe = self.out["freshEmpty"]
        self.assertEqual({k: fe[k] for k in ("value", "placeholder", "queued", "posts")},
                         {"value": "", "placeholder": "Optional (leave empty)", "queued": "", "posts": 0})
        self.assertIsInstance(fe["tooltip"], str)
        self.assertTrue(fe["tooltip"])
        for text in (fe["tooltip"], fe["placeholder"]):
            self.assertEqual(_banned_terms.desc_hits(text), [], text)
            self.assertEqual(_banned_terms.term_hits(text), [], text)
            self.assertEqual(_banned_terms.mode_id_hits(text), [], text)

    def test_vue_editing_masked_ellipsis_never_corrupts_typed_or_posts(self):
        self.assertEqual(self.out["vueEllipsisA"], {
            "inputType": "text",
            "queuedBeforeBlur": "",
            "postsBeforeBlur": 0,
            "showsAfterBlur": SHORT,
            "postsAfterBlur": 0,
        })
        self.assertEqual(self.out["vueEllipsisB"], {
            "inputType": "text",
            "queuedBeforeBlur": "qfk:" + "1" * 32,
            "sentBeforeBlur": {"key": KEY},
            "showsAfterBlur": SHORT,
            "postsAfterBlur": 0,
        })

    def test_clearing_saved_key_resets_config_and_syncs_rows(self):
        cs = self.out["clearSaved"]
        self.assertEqual(cs["vueClearRes"], {
            "posts": [{"key": "", "clear": True}],
            "cur": "",
            "bystander": "",
            "removed": SHORT,
            "removedUnchanged": True,
            "sibling": SHORT2,
            "apiShown": "",
        })
        self.assertEqual(cs["canvasClearRes"], {
            "posts": [{"key": "", "clear": True}],
            "cur": "",
            "apiShown": "",
        })
        self.assertEqual(cs["noopWhenEmptyPosts"], 0)

    def test_vue_clear_timing_races_undo_and_retype(self):
        ct = self.out["clearTiming"]
        self.assertEqual(ct["a16"], {
            "queued": "",
            "postsOnQueue": [{"key": "", "clear": True}],
            "blurPosts": 0,
            "shows": "",
            "apiShown": "",
        })
        self.assertEqual(ct["b16"], {
            "settledBeforeRelease": False,
            "inflightPosts": 1,
            "settledAfterRelease": True,
            "queued": "",
            "totalPosts": [{"key": "", "clear": True}],
            "shows": "",
        })
        self.assertEqual(ct["c16Full"], {"queued": "", "posts": 0, "shows": SHORT, "apiShown": SHORT})
        self.assertEqual(ct["c16Partial"], {"queued": "", "posts": 0, "shows": SHORT, "apiShown": SHORT})
        self.assertEqual(ct["d16BeforeBlur"], {
            "queued": "qfk:" + "1" * 32,
            "postsOnQueue": [{"key": KEY2}],
            "postsTotal": [{"key": KEY2}, {"key": KEY2}],
            "shows": SHORT2,
            "apiShown": SHORT2,
        })
        self.assertEqual(ct["d16InflightCommit"], {
            "postsWhileInflight": [{"key": "", "clear": True}],
            "showsWhileInflight": SHORT2,
            "postsAfterRelease": [{"key": "", "clear": True}, {"key": KEY2}],
            "showsAfterRelease": SHORT2,
            "apiShown": SHORT2,
        })
        self.assertEqual(ct["d16InflightSerialize"], {
            "qSettledWhileInflight": False,
            "qPostsWhileInflight": [{"key": "", "clear": True}],
            "queued": "qfk:" + "1" * 32,
            "postsAfterRelease": [{"key": "", "clear": True}, {"key": KEY2}],
            "apiShown": SHORT2,
        })
        self.assertEqual(ct["e16RejectThenCommit"], {
            "posts": [{"key": "", "clear": True}, {"key": KEY2}],
            "shows": SHORT2,
            "apiShown": SHORT2,
        })
        self.assertEqual(ct["e16RejectThenSerialize"], {
            "queued": "qfk:" + "1" * 32,
            "posts": [{"key": "", "clear": True}, {"key": KEY2}],
            "apiShown": SHORT2,
        })

    def test_failed_clear_post_restores_saved_display_and_fails_queue(self):
        cf = self.out["clearFailed"]
        self.assertEqual(cf["a17"], {"shows": SHORT, "apiShown": SHORT, "queuedAfter": ""})
        self.assertEqual(cf["b17"], {"threw": True, "shows": SHORT})
        self.assertEqual(cf["c17"], {"threw": True, "shows": SHORT, "apiShown": SHORT})
        self.assertEqual(cf["whileTyping17d"], {"inputValue": "a", "widgetValue": "a", "clobbered": False})
        self.assertEqual(cf["afterRetry17d"], {"posts": [{"key": "", "clear": True}], "shows": "", "apiShown": ""})
        self.assertEqual(cf["afterFailEmpty17e"], {
            "posts": [{"key": "", "clear": True}],
            "shows": SHORT,
            "apiShown": SHORT,
        })

    def test_clearing_malformed_typed_key_unblocks_queue(self):
        self.assertEqual(self.out["clearMalformed"], {
            "shownBad": "…",
            "showsAfterClear": "",
            "queued": "",
            "posts": 0,
        })


_GUIDANCE_DRIVER = r"""
import { app } from "./scripts/app.js";
import { api } from "./scripts/api.js";

const CFG = __CONFIG_JSON__;

class MiniEl {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.id = "";
    this.attributes = {};
    this.children = [];
    this.parentNode = null;
    this.type = "";
    this.value = "";
    this.href = "";
    this.target = "";
    this.rel = "";
    this.disabled = false;
    this.autocomplete = "";
    this.placeholder = "";
    this.listeners = {};
    this._textContent = "";
  }
  get textContent() { return this._textContent; }
  set textContent(v) { this._textContent = String(v ?? ""); }
  setAttribute(k, v) {
    const val = String(v);
    this.attributes[k] = val;
    if (k === "id") this.id = val;
  }
  getAttribute(k) {
    if (k === "id") return this.id || this.attributes[k] || null;
    return this.attributes[k] ?? null;
  }
  appendChild(ch) {
    ch.parentNode = this;
    this.children.push(ch);
    return ch;
  }
  remove() {
    if (this.parentNode) {
      this.parentNode.children = this.parentNode.children.filter((c) => c !== this);
      this.parentNode = null;
    }
  }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  dispatchEvent(ev) {
    ev.target ??= this;
    for (const fn of this.listeners[ev.type] ?? []) fn(ev);
  }
  querySelectorAll(sel) {
    const m = /^\[([a-z0-9-]+)="([^"]+)"\]$/.exec(sel);
    const out = [];
    const walk = (n) => {
      for (const ch of n.children) {
        if (m && ch.getAttribute(m[1]) === m[2]) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
  collectText() {
    let s = this._textContent;
    for (const ch of this.children) s += "\n" + ch.collectText();
    return s;
  }
}

const body = new MiniEl("body");
const docListeners = {};
globalThis.document = {
  body,
  activeElement: null,
  createElement(tag) { return new MiniEl(tag); },
  getElementById(id) {
    const walk = (n) => {
      for (const ch of n.children) {
        if (ch.id === id) return ch;
        const found = walk(ch);
        if (found) return found;
      }
      return null;
    };
    return walk(body);
  },
  querySelectorAll(sel) { return body.querySelectorAll(sel); },
  querySelector(sel) { return body.querySelector(sel); },
  addEventListener(t, fn) { (docListeners[t] ??= []).push(fn); },
  removeEventListener(t, fn) { docListeners[t] = (docListeners[t] ?? []).filter((f) => f !== fn); },
};

const winListeners = {};
const updatedEvents = [];
globalThis.window = {
  addEventListener(t, fn) { (winListeners[t] ??= []).push(fn); },
  dispatchEvent(ev) {
    if (ev.type === "quantfunc:api_key_updated") updatedEvents.push(ev.detail ?? {});
    for (const fn of winListeners[ev.type] ?? []) fn(ev);
  },
};
globalThis.CustomEvent = class CustomEvent {
  constructor(type, init = {}) { this.type = type; this.detail = init.detail; }
};
globalThis.navigator = { language: "en-US", languages: ["en-US"] };

const fireKeydown = (key) => {
  for (const fn of [...(docListeners.keydown ?? [])]) fn({ key });
};
const tick = () => new Promise((r) => setTimeout(r, 0));

await import("./extensions/ComfyUI-QuantFunc/quantfunc_api_key.js");
const guidanceMod = await import("./extensions/ComfyUI-QuantFunc/quantfunc_auth_guidance.js");
for (const ext of app.extensions) {
  await ext.beforeRegisterNodeDef?.({}, { name: "QuantFuncLTXLoader", input: { hidden: { api_key: ["STRING", {}] } } });
}
for (const ext of app.extensions) {
  await ext.setup?.();
}

const liveNode = {
  id: 1,
  comfyClass: "QuantFuncLTXLoader",
  widgets: [],
  addWidget(type, name, value, callback, options) {
    const w = { type, name, value, callback, options };
    this.widgets.push(w);
    return w;
  },
};
for (const ext of app.extensions) {
  ext.nodeCreated?.(liveNode);
}
await tick();

const out = { all7: [], zhTitles: {}, zhQuotas: {}, urlTests: {}, xssAndDedup: {}, domChecks: {}, deviceIdTests: {} };
const warns = [];
const origWarn = console.warn;
console.warn = (...args) => { warns.push(args.map((a) => String(a)).join(" ")); };
const clearWarns = () => { warns.length = 0; };

const codes7 = [
  "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED",
  "API_KEY_REQUIRED",
  "INVALID_API_KEY",
  "SUBSCRIPTION_REQUIRED",
  "SUBSCRIPTION_PAST_DUE",
  "MACHINE_LIMIT_REACHED",
  "UPGRADE_REQUIRED",
  "PRO_CARD_NOT_ALLOWED",
  "GPU_COUNT_LIMIT_EXCEEDED",
  "BINDING_OFFLINE_LOCKED",
  "K_SM120_USE_NVFP4",
  "TRIAL_ACCOUNT_LOGIN_REQUIRED",
  "EMAIL_VERIFICATION_REQUIRED",
  "DISPOSABLE_EMAIL_NOT_ALLOWED",
  "LICENSE_USER_MISMATCH",
  "LIC_FILE_SECURITY",
  "FUTURE_UNKNOWN_V9",
];

for (const code of codes7) {
  guidanceMod.closeActiveModal(true);
  clearWarns();
  navigator.language = "en-US";
  navigator.languages = ["en-US"];
  const payload = {
    error_code: code,
    user_message: "Detail for " + code,
    slots_used: code === "MACHINE_LIMIT_REACHED" ? 2 : undefined,
    slots_limit: code === "MACHINE_LIMIT_REACHED" ? 2 : undefined,
  };
  api.emit("quantfunc.auth_guidance", payload);
  const parsedDef = guidanceMod.parseAuthGuidance(
    `[QF_GUIDANCE:${code}] Detail for ${code} (pricing: https://invalid.example/ | account: https://invalid.example/)`
  );
  const enNotice = guidanceMod.buildGuidanceNotice({ ...payload, lang: "en" });
  const zhNotice = guidanceMod.buildGuidanceNotice({ ...payload, lang: "zh" });
  out.all7.push({
    code,
    modals: document.querySelectorAll('[data-qf-role="auth-guidance-modal"]').length,
    bodyChildren: document.body.children.length,
    warnCount: warns.length,
    warnText: warns[0] ?? "",
    requiresApiKey: Boolean(enNotice?.requires_api_key),
    parsedRequiresApiKey: Boolean(parsedDef?.requires_api_key),
    parsedAction: parsedDef?.action ?? "",
    parsedUpgradeUrl: parsedDef?.upgrade_url ?? "",
    parsedAccountUrl: parsedDef?.account_url ?? "",
    parsedKnown: Boolean(parsedDef?.known_code),
    quotaText: enNotice?.quotaText ?? "",
    titleEn: enNotice?.title ?? "",
    summaryEn: enNotice?.summary ?? "",
    summaryZh: zhNotice?.summary ?? "",
  });
  guidanceMod.closeActiveModal(true);
  clearWarns();
  navigator.language = "zh-CN";
  navigator.languages = ["zh-CN"];
  api.emit("quantfunc.auth_guidance", payload);
  out.zhTitles[code] = zhNotice?.title ?? "";
  out.zhQuotas[code] = zhNotice?.quotaText ?? "";
  out.zhWarns ??= {};
  out.zhWarns[code] = warns[0] ?? "";
  guidanceMod.closeActiveModal(true);
}

// C07: URL charset filter, XSS plain-text console redaction, 1500ms dedup, zero DOM popup
guidanceMod.closeActiveModal(true);
clearWarns();
navigator.language = "en-US";
navigator.languages = ["en-US"];
const badUrls = [
  "https://www.quantfunc.com/%5Bbad",
  "https://www.quantfunc.com/%2E%2E/bad",
  "https://user@www.quantfunc.com/account",
  "https://www.quantfunc.com/[evil]",
  "javascript:alert(1)",
  "http://www.quantfunc.com/account",
];
out.urlTests.rejected = badUrls.map((u) => guidanceMod.isAllowedGuidanceUrl(u));
out.urlTests.allowed = [
  "https://www.quantfunc.com/#pricing",
  "https://www.quantfunc.com/account?tab=billing",
].map((u) => guidanceMod.isAllowedGuidanceUrl(u));

api.emit("execution_error", {
  exception_message: "Wrapped failure\n[QF_GUIDANCE:SUBSCRIPTION_REQUIRED] spoof (pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
});
out.xssAndDedup.afterSpoofWarns = warns.length;
out.xssAndDedup.afterSpoofModals = document.querySelectorAll('[data-qf-role="auth-guidance-modal"]').length;

const errMsg = `[QF_GUIDANCE:INVALID_API_KEY] <script>alert(1)</script> bad key ${CFG.KEY} (pricing: https://www.quantfunc.com/%5B | account: javascript:alert(1))`;
api.emit("execution_error", { exception_message: errMsg });
api.emit("execution_error", { exception_message: errMsg });
api.emit("execution_error", { exception_message: errMsg });
out.xssAndDedup.after3BurstWarns = warns.length;
out.xssAndDedup.after3BurstModals = document.querySelectorAll('[data-qf-role="auth-guidance-modal"]').length;
out.xssAndDedup.fullText = warns[0] ?? "";
const parsedErr = guidanceMod.parseAuthGuidance(errMsg);
out.xssAndDedup.upgradeHref = parsedErr?.upgrade_url ?? "";
out.xssAndDedup.accountHref = parsedErr?.account_url ?? "";

api.emit("quantfunc.auth_guidance", { error_code: "SUBSCRIPTION_PAST_DUE" });
out.xssAndDedup.afterSwitchCodeWarns = warns.length;
out.xssAndDedup.afterSwitchCodeModals = document.querySelectorAll('[data-qf-role="auth-guidance-modal"]').length;

// C09: Anonymous Device ID console display, async GET fallback, and hostname rejection
const devG1 = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1";
const devG2 = "9a6c01e9-a43f-5a24-b81c-f83e09777484";
guidanceMod.closeActiveModal(true);
clearWarns();
navigator.language = "en-US";
navigator.languages = ["en-US"];
api.deviceId = "";
api.emit("quantfunc.auth_guidance", { error_code: "MACHINE_LIMIT_REACHED", device_id: devG1.toUpperCase() });
const devWarnEn = warns[0] ?? "";

guidanceMod.closeActiveModal(true);
clearWarns();
navigator.language = "zh-CN";
navigator.languages = ["zh-CN"];
api.emit("quantfunc.auth_guidance", { error_code: "MACHINE_LIMIT_REACHED", device_id: devG1.toUpperCase() });
const devWarnZh = warns[0] ?? "";

// Async fallback from GET /quantfunc/api_key when event omits device_id
guidanceMod.closeActiveModal(true);
clearWarns();
navigator.language = "en-US";
navigator.languages = ["en-US"];
api.deviceId = devG2;
api.emit("quantfunc.auth_guidance", { error_code: "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED" });
await tick(); await tick();
const devWarnsFetched = warns.slice();

// Reject OS hostname / XSS in device_id
guidanceMod.closeActiveModal(true);
clearWarns();
api.deviceId = "DESKTOP-ALICE";
api.emit("quantfunc.auth_guidance", { error_code: "SUBSCRIPTION_REQUIRED", device_id: "DESKTOP-ALICE" });
await tick(); await tick();
const devWarnsBad = warns.slice();

out.domChecks = {
  bodyChildrenTotal: document.body.children.length,
  keydownListeners: (docListeners.keydown ?? []).length,
};
out.deviceIdTests = {
  devWarnEn,
  devWarnZh,
  devWarnsFetched,
  devWarnsBad,
  sanitizedBad: guidanceMod.sanitizeDeviceId("DESKTOP-ALICE"),
  sanitizedGood: guidanceMod.sanitizeDeviceId(devG1.toUpperCase()),
};
guidanceMod.closeActiveModal(true);
console.warn = origWarn;

console.log(JSON.stringify(out));
"""


class AuthGuidanceJs(unittest.TestCase):
    """C05-C08: Node execution of web/quantfunc_auth_guidance.js & integration with web/quantfunc_api_key.js."""

    @classmethod
    def setUpClass(cls):
        cls.out = None
        cls.js_src = (PLUGIN / "web" / "quantfunc_auth_guidance.js").read_text(encoding="utf-8")
        node = shutil.which("node")
        if node is None:
            return
        d = tempfile.mkdtemp(prefix="qf_guidance_js_")
        try:
            (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            api_stub = (
                "export const api = {\n"
                "  shown: '', deviceId: '', postMode: 'saved', listeners: {},\n"
                "  addEventListener(t, fn) { (this.listeners[t] ??= []).push(fn); },\n"
                "  emit(t, detail) { for (const fn of this.listeners[t] ?? []) fn({ detail }); },\n"
                "  async fetchApi(route, opts = {}) {\n"
                "    if ((opts.method ?? 'GET') === 'GET') return { ok: true, status: 200, json: async () => ({ shown: this.shown, device_id: this.deviceId }) };\n"
                "    if (this.postMode === 'http500') return { ok: false, status: 500, json: async () => ({}) };\n"
                "    if (this.postMode === 'unsaved') return { ok: true, status: 200, json: async () => ({ ref: 'qfk:' + '1'.repeat(32), saved: false, shown: '' }) };\n"
                "    return { ok: true, status: 200, json: async () => ({ ref: 'qfk:' + '1'.repeat(32), saved: true, shown: this.shown }) };\n"
                "  }\n"
                "};\n"
            )
            (Path(d) / "scripts" / "api.js").write_text(api_stub, encoding="utf-8")
            ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            shutil.copy(PLUGIN / "web" / "quantfunc_auth_guidance.js", ext)
            shutil.copy(PLUGIN / "web" / "quantfunc_api_key.js", ext)
            cfg = {"KEY": KEY, "SHORT": SHORT}
            (Path(d) / "driver.mjs").write_text(
                _GUIDANCE_DRIVER.replace("__CONFIG_JSON__", json.dumps(cfg)), encoding="utf-8"
            )
            r = subprocess.run([node, "driver.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=60)
            if r.returncode != 0:
                raise AssertionError(f"node guidance driver failed: {r.stderr[-2000:]}")
            cls.out = json.loads(r.stdout.strip().splitlines()[-1])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def setUp(self):
        if self.out is None:
            skip(self, "node is not installed")

    def test_zero_inner_html_sink_and_zero_modal_popup_in_source(self):
        self.assertNotIn("innerHTML", self.js_src)
        self.assertNotIn("outerHTML", self.js_src)
        self.assertNotIn("insertAdjacentHTML", self.js_src)
        self.assertNotIn("auth-guidance-modal", self.js_src)
        self.assertNotIn("createElement", self.js_src)
        self.assertNotIn("appendChild", self.js_src)

    def test_c05_all_7_codes_unknown_and_bilingual_console_only(self):
        by_code = {row["code"]: row for row in self.out["all7"]}
        expected_known = {
            "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED",
            "API_KEY_REQUIRED",
            "INVALID_API_KEY",
            "SUBSCRIPTION_REQUIRED",
            "SUBSCRIPTION_PAST_DUE",
            "MACHINE_LIMIT_REACHED",
            "UPGRADE_REQUIRED",
            "PRO_CARD_NOT_ALLOWED",
            "GPU_COUNT_LIMIT_EXCEEDED",
            "BINDING_OFFLINE_LOCKED",
            "K_SM120_USE_NVFP4",
            "TRIAL_ACCOUNT_LOGIN_REQUIRED",
            "EMAIL_VERIFICATION_REQUIRED",
            "DISPOSABLE_EMAIL_NOT_ALLOWED",
            "LICENSE_USER_MISMATCH",
            "LIC_FILE_SECURITY",
        }
        self.assertEqual(expected_known, set(ak._GUIDANCE_CODE_DEFAULTS.keys()))
        self.assertEqual(set(by_code.keys()), expected_known | {"FUTURE_UNKNOWN_V9"})
        for kcode in expected_known:
            self.assertIn(kcode, self.js_src)
            self.assertNotEqual(by_code[kcode]["titleEn"], "QuantFunc Authorization Notice", kcode)
            py_meta = ak._GUIDANCE_CODE_DEFAULTS[kcode]
            self.assertTrue(by_code[kcode]["parsedKnown"], kcode)
            self.assertEqual(by_code[kcode]["parsedRequiresApiKey"], py_meta["requires_api_key"], kcode)
            self.assertEqual(by_code[kcode]["parsedAction"], py_meta["action"], kcode)
            self.assertEqual(by_code[kcode]["parsedUpgradeUrl"], py_meta["upgrade_url"], kcode)
            self.assertEqual(by_code[kcode]["parsedAccountUrl"], py_meta["account_url"], kcode)
        self.assertNotIn("device slots", self.js_src.lower())
        self.assertNotIn("设备名额", self.js_src)
        self.assertNotIn("已绑定设备", self.js_src)
        for code in (
            "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED",
            "API_KEY_REQUIRED",
            "INVALID_API_KEY",
            "TRIAL_ACCOUNT_LOGIN_REQUIRED",
            "LICENSE_USER_MISMATCH",
        ):
            self.assertEqual(by_code[code]["modals"], 0, code)
            self.assertEqual(by_code[code]["bodyChildren"], 0, code)
            self.assertEqual(by_code[code]["warnCount"], 1, code)
            self.assertTrue(by_code[code]["requiresApiKey"], code)
            self.assertIn(f"[QuantFunc] {by_code[code]['titleEn']} ({code})", by_code[code]["warnText"])
        for code in (
            "SUBSCRIPTION_REQUIRED",
            "SUBSCRIPTION_PAST_DUE",
            "MACHINE_LIMIT_REACHED",
            "UPGRADE_REQUIRED",
            "PRO_CARD_NOT_ALLOWED",
            "GPU_COUNT_LIMIT_EXCEEDED",
            "BINDING_OFFLINE_LOCKED",
            "K_SM120_USE_NVFP4",
            "EMAIL_VERIFICATION_REQUIRED",
            "DISPOSABLE_EMAIL_NOT_ALLOWED",
            "LIC_FILE_SECURITY",
            "FUTURE_UNKNOWN_V9",
        ):
            self.assertEqual(by_code[code]["modals"], 0, code)
            self.assertEqual(by_code[code]["bodyChildren"], 0, code)
            self.assertEqual(by_code[code]["warnCount"], 1, code)
            self.assertFalse(by_code[code]["requiresApiKey"], code)
            self.assertTrue(self.out["zhTitles"].get(code), code)
            self.assertIn(self.out["zhTitles"][code], self.out["zhWarns"][code])
        self.assertEqual(by_code["MACHINE_LIMIT_REACHED"]["quotaText"], "Seats used: 2/2")
        self.assertEqual(self.out["zhQuotas"]["MACHINE_LIMIT_REACHED"], "当前已用授权席位：2/2 席")
        self.assertIn("Seats used: 2/2", by_code["MACHINE_LIMIT_REACHED"]["warnText"])
        self.assertIn("当前已用授权席位：2/2 席", self.out["zhWarns"]["MACHINE_LIMIT_REACHED"])
        self.assertIn("NVFP4", by_code["K_SM120_USE_NVFP4"]["titleEn"])
        self.assertIn("nvfp4.safetensors", by_code["K_SM120_USE_NVFP4"]["summaryEn"].lower())
        self.assertIn("NVFP4", self.out["zhTitles"]["K_SM120_USE_NVFP4"])
        expected_invalid_en = (
            "Your QuantFunc API key is invalid or expired. Please sign in at "
            "https://www.quantfunc.com/account to purchase a valid license "
            "(https://www.quantfunc.com/#pricing)"
        )
        expected_invalid_zh = (
            "您的 QuantFunc API Key 无效或已失效。请登录官网"
            "（https://www.quantfunc.com/account）购买有效授权"
        )
        inv_en = by_code["INVALID_API_KEY"]["summaryEn"]
        inv_zh = by_code["INVALID_API_KEY"]["summaryZh"]
        self.assertTrue(inv_en.startswith(expected_invalid_en), inv_en)
        self.assertIn("QUANTFUNC_API_KEY", inv_en)
        self.assertTrue(inv_zh.startswith(expected_invalid_zh), inv_zh)
        self.assertIn("https://www.quantfunc.com/#pricing", inv_zh)
        self.assertIn("QUANTFUNC_API_KEY", inv_zh)
        self.assertIn("View Plans & Purchase:", by_code["INVALID_API_KEY"]["warnText"])
        self.assertIn("Sign In & Manage Account:", by_code["INVALID_API_KEY"]["warnText"])
        self.assertIn("查看套餐并购买:", self.out["zhWarns"]["INVALID_API_KEY"])
        self.assertIn("登录官网账户:", self.out["zhWarns"]["INVALID_API_KEY"])
        for inv_txt in (inv_en, inv_zh):
            self.assertNotIn(".qf_license", inv_txt.lower())
            self.assertNotIn("qf_license_path", inv_txt.lower())
        self.assertNotIn("View Plans:", by_code["LIC_FILE_SECURITY"]["warnText"])
        self.assertIn("Install & Permission Guide:", by_code["LIC_FILE_SECURITY"]["warnText"])
        self.assertIn("安装与权限修复指引:", self.out["zhWarns"]["LIC_FILE_SECURITY"])
        self.assertFalse(by_code["FUTURE_UNKNOWN_V9"]["parsedKnown"])
        self.assertEqual(by_code["FUTURE_UNKNOWN_V9"]["titleEn"], "QuantFunc Authorization Notice")
        self.assertEqual(self.out["zhTitles"]["FUTURE_UNKNOWN_V9"], "QuantFunc \u6388\u6743\u63d0\u793a")
        self.assertEqual(self.out["zhTitles"]["TRIAL_EXPIRED_SUBSCRIBE_REQUIRED"], "QuantFunc 7 \u5929\u514d\u8d39\u8bd5\u7528\u5df2\u7ed3\u675f")

    def test_c06_server_console_warning_is_emitted_and_redacted(self):
        ak_mod = globals().get("pak", ak)
        records = []
        handler = logging.Handler(logging.WARNING)
        handler.emit = lambda rec: records.append(rec.getMessage())
        logger = ak_mod._get_logger()
        self.assertTrue(
            any(type(f).__name__ == "_ConsoleSafe" for f in logger.filters),
            "qf_api_key logger must carry _ConsoleSafe filter",
        )
        logger.addHandler(handler)
        prev_level = logger.level
        prev_propagate = logger.propagate
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        try:
            dev_id = "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1"
            msg = ak_mod.format_license_auth_error(
                f"[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] trial ended for {KEY} "
                "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)",
                emit_event=False,
                device_id=dev_id,
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(prev_level)
            logger.propagate = prev_propagate
        self.assertIn("https://www.quantfunc.com/#pricing", msg)
        self.assertNotIn(KEY, msg)
        self.assertTrue(records, "format_license_auth_error must emit a server console warning")
        joined = "\n".join(records)
        self.assertIn("[QuantFunc]", joined)
        self.assertIn("https://www.quantfunc.com/#pricing", joined)
        self.assertIn(dev_id, joined)
        self.assertIn("qf_***", joined)
        self.assertNotIn(KEY, joined)

    def test_c07_url_charset_xss_redaction_dedup_and_zero_dom_popup(self):
        self.assertEqual(self.out["urlTests"]["rejected"], [False] * 6)
        self.assertEqual(self.out["urlTests"]["allowed"], [True, True])
        xd = self.out["xssAndDedup"]
        self.assertEqual(xd["afterSpoofWarns"], 0)
        self.assertEqual(xd["afterSpoofModals"], 0)
        self.assertEqual(xd["after3BurstWarns"], 1)
        self.assertEqual(xd["after3BurstModals"], 0)
        self.assertEqual(xd["afterSwitchCodeWarns"], 2)
        self.assertEqual(xd["afterSwitchCodeModals"], 0)
        self.assertEqual(self.out["domChecks"]["bodyChildrenTotal"], 0)
        self.assertEqual(self.out["domChecks"]["keydownListeners"], 0)
        self.assertEqual(xd["upgradeHref"], "https://www.quantfunc.com/#pricing")
        self.assertEqual(xd["accountHref"], "https://www.quantfunc.com/account")
        self.assertNotIn(KEY, xd["fullText"])
        self.assertIn("qf_***", xd["fullText"])
        self.assertIn("<script>alert(1)</script>", xd["fullText"])

    def test_c09_device_id_display_fallback_and_hostname_rejection(self):
        dt = self.out["deviceIdTests"]
        self.assertIn("Device ID: 3a0e1295-7e34-5cb3-b44a-2f1e391e5be1", dt["devWarnEn"])
        self.assertIn("本机设备 ID： 3a0e1295-7e34-5cb3-b44a-2f1e391e5be1", dt["devWarnZh"])
        self.assertTrue(
            any("9a6c01e9-a43f-5a24-b81c-f83e09777484" in line for line in dt["devWarnsFetched"]),
            dt["devWarnsFetched"],
        )
        self.assertFalse(
            any("DESKTOP-ALICE" in line or "desktop-alice" in line for line in dt["devWarnsBad"]),
            dt["devWarnsBad"],
        )
        self.assertEqual(dt["sanitizedBad"], "")
        self.assertEqual(dt["sanitizedGood"], "3a0e1295-7e34-5cb3-b44a-2f1e391e5be1")

        # Mutation: disabling DEVICE_ID_RE lets OS hostname leak through sanitizeDeviceId
        node = shutil.which("node")
        if node is None:
            return
        self.assertIn("return DEVICE_ID_RE.test(s) ? s : \"\";", self.js_src)
        mut_src = self.js_src.replace(
            'return DEVICE_ID_RE.test(s) ? s : "";',
            "return s;",
            1,
        )
        with tempfile.TemporaryDirectory(prefix="qf_devid_mut_") as td:
            (Path(td) / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            (Path(td) / "scripts").mkdir()
            (Path(td) / "scripts" / "app.js").write_text("export const app = { registerExtension() {} };\n", encoding="utf-8")
            (Path(td) / "scripts" / "api.js").write_text("export const api = { addEventListener() {} };\n", encoding="utf-8")
            ext = Path(td) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_auth_guidance.js").write_text(mut_src, encoding="utf-8")
            drv = (
                "import { sanitizeDeviceId } from './extensions/ComfyUI-QuantFunc/quantfunc_auth_guidance.js';\n"
                "console.log(JSON.stringify({ leaked: sanitizeDeviceId('DESKTOP-ALICE') }));\n"
            )
            (Path(td) / "mut.mjs").write_text(drv, encoding="utf-8")
            r = subprocess.run([node, "mut.mjs"], cwd=td, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout.strip())["leaked"], "desktop-alice")


class ClientAuthMutations(unittest.TestCase):
    """M-C1..M-C3: executable mutations proving auth fail-closed, key sync, and UI security gates catch regressions."""

    @staticmethod
    def _exec_mutated(rel_path, mutator, mod_name):
        candidates = [rel_path] + list(LEGACY_TO_SUBMODULES.get(rel_path, ()))
        chosen_rel = None
        mut_src = None
        last_exc = None
        for cand in candidates:
            p = PLUGIN / cand
            if not p.is_file():
                continue
            src = p.read_text(encoding="utf-8")
            try:
                out = mutator(src)
            except AssertionError as exc:
                last_exc = exc
                continue
            if out != src:
                chosen_rel = cand
                mut_src = out
                break
        if chosen_rel is None or mut_src is None:
            if last_exc is not None:
                raise last_exc
            raise AssertionError(f"mutator made no change across {candidates}")
        parts = Path(chosen_rel).with_suffix("").parts
        pkg_name = ".".join(parts[:-1]) if len(parts) > 1 else ""
        mod = types.ModuleType(mod_name)
        mod.__file__ = str(PLUGIN / chosen_rel)
        mod.__package__ = pkg_name
        if str(PLUGIN) not in sys.path:
            sys.path.insert(0, str(PLUGIN))
        sys.modules[mod_name] = mod
        try:
            with mock.patch("atexit.register", lambda *_a, **_kw: None):
                exec(compile(mut_src, str(PLUGIN / chosen_rel), "exec"), mod.__dict__)
            return mod
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise

    def test_m_c1_fast_clip_and_h3_upscaler_auth_intercept_caught(self):
        qfc = _load_plugin_mod("qf_capi", "qf_capi.py")
        qfe = _load_plugin_mod("qf_engine", "qf_engine.py")
        guidance_msg = (
            "[QF_GUIDANCE:TRIAL_EXPIRED_SUBSCRIBE_REQUIRED] Trial expired "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        ).encode("utf-8")

        def mut_fc(src):
            target = "        if st_probe == _qf_capi.QF_ERR_AUTH:"
            self.assertIn(target, src)
            return src.replace(target, "        if False:", 1)

        def mut_h3u(src):
            target = "    if st == _qfc.QF_ERR_AUTH:"
            self.assertIn(target, src)
            return src.replace(target, "    if False:", 1)

        with tempfile.TemporaryDirectory() as tmp:
            st_path = os.path.join(tmp, "m_c1.safetensors")
            hb = json.dumps({}).encode("utf-8")
            with open(st_path, "wb") as sfh:
                sfh.write(struct.pack("<Q", len(hb)) + hb)

            mut_fc_mod = self._exec_mutated("qf_fast_clip.py", mut_fc, "qf_fast_clip_mut_mc1")
            try:
                class _ClipAuthLib:
                    def qf_auth_configure(self, _c):
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return guidance_msg

                    def qf_clip_probe(self, _p, _cfg, _info):
                        return qfc.QF_ERR_AUTH

                fp_clip = types.SimpleNamespace(
                    get_full_path_or_raise=lambda _f, _n: st_path,
                    get_folder_paths=lambda _f: [tmp],
                )
                emitted_mc1 = []
                fake_ps_mc1 = types.SimpleNamespace(
                    instance=types.SimpleNamespace(send_sync=lambda ev, data: emitted_mc1.append((ev, data)))
                )
                with (
                    mock.patch.dict(sys.modules, {"server": types.SimpleNamespace(PromptServer=fake_ps_mc1)}),
                    mock.patch.object(
                        mut_fc_mod._pc,
                        "inspect_clip_checkpoint",
                        return_value={
                            "real_path": st_path,
                            "resolved_type": "sd3",
                            "is_standard_fp_or_fp8": True,
                            "quant_formats": (),
                            "tensors": {},
                        },
                    ),
                    mock.patch.object(mut_fc_mod._qfe, "has_native_clip_api", return_value=True),
                    mock.patch.object(
                        mut_fc_mod._ca,
                        "_fallback_stock_clip",
                        side_effect=AssertionError("M-C1 caught: fallback stock CLIP reached"),
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, r"qf_clip_probe rejected checkpoint \(status=7\)"):
                        mut_fc_mod.QuantFuncFastCLIP().load_clip(
                            "clip.safetensors", type="sd3", _folder_paths=fp_clip, _lib=_ClipAuthLib()
                        )
                self.assertEqual(emitted_mc1, [])
            finally:
                sys.modules.pop("qf_fast_clip_mut_mc1", None)

            mut_h3u_mod = self._exec_mutated("qf_h3_latent_upscaler.py", mut_h3u, "qf_h3_latent_upscaler_mut_mc1")
            try:
                class _H3uAuthLib:
                    def qf_auth_configure(self, _c):
                        return qfc.QF_OK

                    def qf_last_error(self):
                        return guidance_msg

                    def qf_default_upscaler_create_params(self):
                        return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                    def qf_upscaler_create(self, _p, _out):
                        return qfc.QF_ERR_AUTH

                fake_torch = types.SimpleNamespace(
                    float16="f16",
                    bfloat16="bf16",
                    float32="f32",
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (8, 9)),
                )
                with (
                    mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto"}),
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=_H3uAuthLib()),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                    mock.patch.object(qfe, "engine_version_tuple", return_value=(0, 0, 28)),
                ):
                    silently_fell_back = mut_h3u_mod._try_native_upscale_video_latent(
                        types.SimpleNamespace(device=types.SimpleNamespace(type="cpu")),
                        128,
                        128,
                        st_path,
                        sharpness=1,
                        enable_chunking=False,
                        chunk_frames=16,
                        dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=None,
                        torch_mod=fake_torch,
                    )
                self.assertIsNone(silently_fell_back, "M-C1 caught: QF_ERR_AUTH degraded silently to None")
            finally:
                sys.modules.pop("qf_h3_latent_upscaler_mut_mc1", None)

    def test_m_c2_vae_vsr_pssr_auth_sync_override_and_allowlist_caught(self):
        qfc = _load_plugin_mod("qf_capi", "qf_capi.py")
        qfe = _load_plugin_mod("qf_engine", "qf_engine.py")
        qf_vsr = _load_plugin_mod("qf_vsr_common", "qf_vsr_common.py")

        def mut_eng_vae_sync(src):
            anchor = "    @classmethod\n    def create(\n"
            self.assertIn(anchor, src)
            target = (
                "        _au._sync_native_auth_config(\n"
                "            lib,\n"
                "            api_key_override=eff_key,\n"
                "            server_url=ov_url,\n"
                "            cache_dir=ov_cache,\n"
                "            device_id=max(0, int(device_id)),\n"
                "        )"
            )
            self.assertIn(target, src)
            return src.replace(target, "        pass", 1)

        def mut_vsr_plan_drop_key(src):
            target = "        _qfe._sync_native_auth_config(lib, api_key_override=_vabi._resolve_explicit_api_key(api_key_override))  # noqa: SLF001"
            self.assertIn(target, src)
            return src.replace(target, "        _qfe._sync_native_auth_config(lib)  # noqa: SLF001", 1)

        def mut_vsr_allowlist(src):
            target = '    "upscale_factor",\n})'
            self.assertIn(target, src)
            return src.replace(target, '    "upscale_factor",\n    "cache_dir",\n})', 1)

        def mut_pssr_drop_override(src):
            target = "                    api_key_override=explicit_key,\n                    device_id=int(primary_dev),"
            self.assertIn(target, src)
            return src.replace(target, "                    api_key_override=None,\n                    device_id=int(primary_dev),", 1)

        def mut_regen_drop_cache_resync(src):
            target = "    return (path_key, int(dev_id), max(0, int(vram_budget_mb)), str(auth_digest), int(auth_epoch))\n"
            self.assertIn(target, src)
            return src.replace(
                target,
                "    return (path_key, int(dev_id), max(0, int(vram_budget_mb)), '', 0)\n",
                1,
            )

        def mut_regen_drop_forward(src):
            snap_target = "        auth_snap = _up_pool.resolve_auth_snapshot(explicit_api_key)"
            self.assertIn(snap_target, src)
            target = "            api_key_override=explicit_api_key,"
            self.assertIn(target, src)
            out = src.replace(snap_target, "        auth_snap = _up_pool.resolve_auth_snapshot(None)", 1)
            return out.replace(target, "            api_key_override=None,", 1)

        with tempfile.TemporaryDirectory() as tmp:
            keyfile = os.path.join(tmp, "config.json")
            with open(keyfile, "w", encoding="utf-8") as fh:
                json.dump({"api_key": "", "server_url": "https://service.quantfunc.com"}, fh)
            st_path = os.path.join(tmp, "m_c2.safetensors")
            hb = json.dumps({}).encode("utf-8")
            with open(st_path, "wb") as sfh:
                sfh.write(struct.pack("<Q", len(hb)) + hb)

            class _RecLib:
                def __init__(self):
                    self.calls = []

                def qf_auth_configure(self, cfg_ptr):
                    c = getattr(cfg_ptr, "_obj", cfg_ptr)
                    self.calls.append(("auth", c.api_key.decode("utf-8", "replace") if c.api_key else ""))
                    return qfc.QF_OK

                def qf_version(self):
                    return b"0.0.28"

                def qf_last_error(self):
                    return b""

                def qf_device_query_caps(self, did, out_ptr):
                    out = getattr(out_ptr, "_obj", out_ptr)
                    out.device_id = int(did)
                    out.arch_code = 89
                    out.total_vram_bytes = 24 * 1024**3
                    return qfc.QF_OK

                def qf_default_vae_create_params(self):
                    return qfe._QFVaeCreateParams(struct_size=ctypes.sizeof(qfe._QFVaeCreateParams))

                def qf_vae_estimate_vram(self, _p, _e):
                    return qfc.QF_OK

                def qf_vae_create(self, _p, out_h):
                    self.calls.append(("vae_create",))
                    out_h._obj.value = 505
                    return qfc.QF_OK

                def qf_vae_destroy(self, _h):
                    return None

                def qf_vae_query_output_shape(self, *_a):
                    return qfc.QF_OK

                def qf_vae_resident_vram_bytes(self, _h, out_b):
                    out_b._obj.value = 1
                    return qfc.QF_OK

                def qf_vae_unload_vram(self, *_a):
                    return qfc.QF_OK

                def qf_vae_decode(self, *_a):
                    return qfc.QF_OK

                def qf_vae_decode_batch(self, *_a):
                    return qfc.QF_OK

                def qf_default_vae_decode_params(self):
                    return qfc.QFVaeDecodeParams(struct_size=ctypes.sizeof(qfc.QFVaeDecodeParams))

                def qf_default_vae_decode_batch_params(self):
                    return qfe._QFVaeDecodeBatchParams(struct_size=ctypes.sizeof(qfe._QFVaeDecodeBatchParams))

                def qf_default_upscale_tile_plan_params(self):
                    return qfc.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfc.QFUpscaleTilePlanParams))

                def qf_upscale_plan_tiles(self, p_ptr):
                    self.calls.append(("tile_plan",))
                    p = getattr(p_ptr, "_obj", p_ptr)
                    if p.out_num_tiles:
                        p.out_num_tiles[0] = 1
                    if p.out_tiles and int(p.out_tiles_cap) >= 1:
                        r = p.out_tiles[0]
                        r.in_x1, r.in_y1 = int(p.full_width), int(p.full_height)
                        r.out_x1, r.out_y1 = int(p.full_width) * 2, int(p.full_height) * 2
                    return qfc.QF_OK

                def qf_default_xfm_create_params(self):
                    return qfc.QFXfmCreateParams(struct_size=ctypes.sizeof(qfc.QFXfmCreateParams))

                def qf_xfm_estimate_vram(self, *_a):
                    return qfc.QF_OK

                def qf_xfm_create(self, _p, out_h):
                    self.calls.append(("xfm_create",))
                    out_h._obj.value = 606
                    return qfc.QF_OK

                def qf_xfm_destroy(self, _h):
                    return None

                def qf_xfm_unload_vram(self, *_a):
                    return qfc.QF_OK

                def qf_default_session_begin_params(self):
                    return qfc.QFSessionBeginParams(struct_size=ctypes.sizeof(qfc.QFSessionBeginParams))

                def qf_xfm_session_begin(self, *_a):
                    return qfc.QF_OK

                def qf_xfm_session_end(self, *_a):
                    return qfc.QF_OK

                def qf_default_step_vsr_params(self):
                    return qfc.QFStepVsrParams(struct_size=ctypes.sizeof(qfc.QFStepVsrParams))

                def qf_xfm_step_vsr(self, *_a):
                    return qfc.QF_OK

                def qf_default_vae_decode_cond_params(self):
                    return qfc.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qfc.QFVaeDecodeCondParams))

                def qf_vae_decode_cond(self, *_a):
                    return qfc.QF_OK

                def qf_default_vsr_color_fix_params(self):
                    return qfc.QFVsrColorFixParams(struct_size=ctypes.sizeof(qfc.QFVsrColorFixParams))

                def qf_vsr_color_fix(self, *_a):
                    return qfc.QF_OK

                def qf_enhance_vsr_postprocess(self, *_a):
                    return qfc.QF_OK

            env_patch = {
                "QUANTFUNC_API_KEY": "",
                qfe._ENV_KEYFILE_OVERRIDE: keyfile,
                "QF_CACHE_DIR": os.path.join(tmp, "cache"),
            }
            with mock.patch.dict(os.environ, env_patch):
                # 1. QFVaeEngineHandle.create without _sync_native_auth_config skips auth before vae_create
                mut_eng = self._exec_mutated("qf_engine.py", mut_eng_vae_sync, "qf_engine_mut_mc2")
                try:
                    lb1 = _RecLib()
                    with mock.patch.object(mut_eng, "_refuse_second_arch", return_value=None):
                        vh = mut_eng.QFVaeEngineHandle.create(lb1, weights_path=st_path, api_key_override=KEY)
                        vh.vae = None
                    self.assertFalse(any(c[0] == "auth" for c in lb1.calls), lb1.calls)
                finally:
                    sys.modules.pop("qf_engine_mut_mc2", None)

                # 2. plan_vsr_tiles dropping api_key_override drops SecretTokenHolder(KEY) under S2 empty config.json
                mut_vsr = self._exec_mutated("qf_vsr_common.py", mut_vsr_plan_drop_key, "qf_vsr_common_mut_mc2")
                try:
                    import qf_internal.vsr.execute_step as _vsr_exec_step  # noqa: PLC0415

                    class _StubRgb2:
                        shape = (1, 64, 64, 3)
                        device = types.SimpleNamespace(type="cpu", index=None)

                        def __getitem__(self, _i):
                            return self

                        def to(self, device=None):
                            return self

                    lb2 = _RecLib()
                    with mock.patch.object(_vsr_exec_step._vtp, "plan_vsr_tiles", mut_vsr.plan_vsr_tiles):
                        qf_vsr.run_tiled_upscale(
                            _StubRgb2(),
                            128,
                            128,
                            scale_factor=2,
                            align_multiple=16,
                            tile_size=0,
                            tile_overlap=0,
                            vram_budget_bytes=0,
                            bytes_per_out_px=12,
                            tile_fn=lambda tile_in, _oh, _ow, _r: tile_in,
                            lib=lb2,
                            torch_mod=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False)),
                            pipe_bundle={"_api_key_holder": qf_vsr.SecretTokenHolder(KEY)},
                        )
                    self.assertEqual(lb2.calls[0], ("auth", ""), "M-C2 caught: explicit pipe key dropped")
                finally:
                    sys.modules.pop("qf_vsr_common_mut_mc2", None)

                # 3. Mutated VAE_CREATE_CONFIG_ALLOWLIST breaks 17-key freeze invariant & allows cache_dir
                mut_allow = self._exec_mutated("qf_vsr_common.py", mut_vsr_allowlist, "qf_vsr_common_mut_allow")
                try:
                    import qf_internal.vsr.execute_step as _vsr_exec_step3  # noqa: PLC0415

                    self.assertNotEqual(len(mut_allow.VAE_CREATE_CONFIG_ALLOWLIST), 17)
                    self.assertIn("cache_dir", mut_allow.VAE_CREATE_CONFIG_ALLOWLIST)
                    with mock.patch.object(
                        _vsr_exec_step3._vabi, "VAE_CREATE_CONFIG_ALLOWLIST", mut_allow.VAE_CREATE_CONFIG_ALLOWLIST
                    ):
                        allowed_bad = qf_vsr.validate_vae_create_config({"cache_dir": "/tmp/x", "offload_mode": "auto"})
                    self.assertEqual(allowed_bad["cache_dir"], "/tmp/x")
                finally:
                    sys.modules.pop("qf_vsr_common_mut_allow", None)

                # 4. qf_pssr dropping api_key_override=explicit_key before xfm_create sends empty key
                mut_pssr = self._exec_mutated("qf_pssr.py", mut_pssr_drop_override, "qf_pssr_mut_mc2")
                try:
                    lb4 = _RecLib()
                    fp4 = types.SimpleNamespace(get_full_path=lambda _f, _n: st_path)
                    qfmp_mod = qf_vsr.get_qfmp_module()
                    tok4 = qfmp_mod.LOADER_API_KEY.set(KEY2)
                    try:
                        with (
                            mock.patch.object(qfe, "_refuse_second_arch", return_value=None),
                            mock.patch.object(
                                mut_pssr,
                                "_validate_pssr_parallel_config",
                                side_effect=[(0, None), (0, None)],
                            ),
                        ):
                            (pb,) = mut_pssr.QuantFuncPSSRLoader().load(
                                base_model="d.safetensors",
                                draft_model="none",
                                vae_name="d.safetensors",
                                empty_context_file="none",
                                _folder_paths=fp4,
                                _lib=lb4,
                            )
                        pb["_vae_ctx"].vae = None
                        pb["_xfm_ctx"].xfm = None
                    finally:
                        qfmp_mod.LOADER_API_KEY.reset(tok4)
                    self.assertEqual(lb4.calls[0], ("auth", ""), "M-C2 caught: PSSR dropped explicit api_key_override")
                finally:
                    sys.modules.pop("qf_pssr_mut_mc2", None)

                # 5. qf_openh3_regenerate dropping cache-hit resync or explicit_api_key forwarding drops session key
                mut_regen_hit = self._exec_mutated("qf_openh3_regenerate.py", mut_regen_drop_cache_resync, "qf_regen_mut_hit_mc2")
                try:
                    class _RegenMc2Lib(_RecLib):
                        def qf_xfm_step(self, *_a):
                            return qfc.QF_OK

                        def qf_default_upscaler_create_params(self):
                            return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                        def qf_default_upscaler_run_params(self):
                            return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

                        def qf_upscaler_create(self, _p, out_h):
                            self.calls.append(("upscaler_create",))
                            out_h._obj.value = 707
                            return qfc.QF_OK

                        def qf_upscaler_destroy(self, _h):
                            return None

                        def qf_upscaler_run(self, *_a):
                            return qfc.QF_OK

                        def qf_upscaler_unload_vram(self, *_a):
                            return qfc.QF_OK

                        def qf_upscaler_resident_vram_bytes(self, *_a):
                            return qfc.QF_OK

                        def qf_xfm_set_sharp_branches(self, *_a):
                            return qfc.QF_OK

                        def qf_xfm_set_step_roi(self, *_a):
                            return qfc.QF_OK

                    lb5a = _RegenMc2Lib()
                    with mut_regen_hit._UPSCALER_CACHE_LOCK:
                        mut_regen_hit._UPSCALER_CACHE.clear()
                    try:
                        e_a = mut_regen_hit._acquire_upscaler_entry(lb5a, st_path, 0, api_key_override=KEY)
                        e_b = mut_regen_hit._acquire_upscaler_entry(lb5a, st_path, 0, api_key_override=KEY2)
                        self.assertIs(e_b, e_a, "M-C2 caught: dropping auth isolation allowed cross-key reuse")
                    finally:
                        with mut_regen_hit._UPSCALER_CACHE_LOCK:
                            mut_regen_hit._UPSCALER_CACHE.clear()
                    self.assertEqual(
                        lb5a.calls,
                        [("auth", KEY), ("upscaler_create",), ("auth", KEY2)],
                        "M-C2 caught: dropping auth isolation skipped isolated create for KEY2",
                    )
                finally:
                    sys.modules.pop("qf_regen_mut_hit_mc2", None)

                mut_regen_fwd = self._exec_mutated("qf_openh3_regenerate.py", mut_regen_drop_forward, "qf_regen_mut_fwd_mc2")
                try:
                    class _RegenMc2FailLib(_RegenMc2Lib):
                        def qf_upscaler_create(self, _p, _out_h):
                            self.calls.append(("upscaler_create",))
                            return qfc.QF_ERR_AUTH

                    class _RegenMc2Lat:
                        dtype = 2
                        shape = (1, 24, 1, 8, 8)
                        device = types.SimpleNamespace(type="cpu", index=None)

                        def to(self, device=None, dtype=None, copy=False):
                            return self

                        def contiguous(self):
                            return self

                        def __sub__(self, _other):
                            return self

                        def __truediv__(self, _other):
                            return self

                    fake_t5 = types.SimpleNamespace(
                        float32=1,
                        float16=2,
                        bfloat16=3,
                        cuda=types.SimpleNamespace(is_available=lambda: False),
                        device=lambda _s: types.SimpleNamespace(type="cpu", index=None),
                    )
                    lb5b = _RegenMc2FailLib()
                    with mut_regen_fwd._UPSCALER_CACHE_LOCK:
                        mut_regen_fwd._UPSCALER_CACHE.clear()
                    with (
                        mock.patch.object(mut_regen_fwd, "_resolve_openh3_norm_stats", return_value=(0.0, 1.0)),
                        self.assertRaises(RuntimeError),
                    ):
                        mut_regen_fwd._execute_native_openh3_regenerate(
                            lb5b,
                            xfm_ptr=0xB201,
                            model=types.SimpleNamespace(model=types.SimpleNamespace(_qf=types.SimpleNamespace(_api_key=KEY))),
                            vid_lat=_RegenMc2Lat(),
                            aud_lat=None,
                            positive=None,
                            geom={"lat_h": 8, "lat_w": 8, "pad_h": 0, "pad_w": 0, "full_ph": 4, "full_pw": 4},
                            sigmas=[1.0, 0.0],
                            upscale_path=st_path,
                            upscale_method="latent",
                            sharpness=1,
                            sharp_path=None,
                            curve_path=None,
                            sharp_strength=0.0,
                            tile_mode="tiled",
                            latent_tile_size=128,
                            latent_tile_overlap=16,
                            video_cond_noise_aug=0.0,
                            hyperflow_endpoint_mode="x0",
                            freeze_clean_audio=False,
                            primary_device=0,
                            set_roi_fn=lambda _r: None,
                            torch_mod=fake_t5,
                        )
                    self.assertEqual(lb5b.calls[0], ("auth", ""), "M-C2 caught: explicit_api_key forwarding dropped")
                finally:
                    sys.modules.pop("qf_regen_mut_fwd_mc2", None)

    def test_m_c3_guidance_js_window_guard_and_opsec_caught(self):
        # 1. Pure-Python OpSec hygiene mutation caught by check_auth_opsec (runs unconditionally, no Node needed)
        opsec_mod = _load_plugin_mod("public_opsec_under_mc3", "tests/public_opsec_ip_hygiene_test.py")
        try:
            canary = bytes.fromhex("2e71665f6c6963656e7365").decode("ascii")
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "web").mkdir()
                (root / "qf_api_key.py").write_text(
                    (PLUGIN / "qf_api_key.py").read_text(encoding="utf-8") + f'\n_LEAK = "{canary}"\n',
                    encoding="utf-8",
                )
                (root / "web" / "quantfunc_auth_guidance.js").write_text(
                    (PLUGIN / "web" / "quantfunc_auth_guidance.js").read_text(encoding="utf-8") + f"\n// {canary}\n",
                    encoding="utf-8",
                )
                (root / "web" / "quantfunc_api_key.js").write_text(
                    (PLUGIN / "web" / "quantfunc_api_key.js").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                eng_src = (PLUGIN / "qf_internal" / "runtime_policy" / "auth_ui.py").read_text(encoding="utf-8")
                eng_anchor = 'f"in the loader\'s api_key field, set QUANTFUNC_API_KEY, or update {keyfile_hint} ({safe_detail})."'
                self.assertIn(eng_anchor, eng_src)
                (root / "qf_engine.py").write_text(
                    eng_src.replace(
                        eng_anchor,
                        f'f"in the loader\'s api_key field, set QUANTFUNC_API_KEY, or update {{keyfile_hint}} {canary} ({{safe_detail}})."',
                        1,
                    ),
                    encoding="utf-8",
                )
                errs = opsec_mod.check_auth_opsec(root)
                self.assertIn("AuthOpSec:qf_api_key.py", errs)
                self.assertIn("AuthOpSec:web/quantfunc_auth_guidance.js", errs)
                self.assertIn("AuthOpSec:qf_engine.py:_format_license_auth_error", errs)
        finally:
            sys.modules.pop("public_opsec_under_mc3", None)

        # 2. Executable JS URL scheme guard, redaction, and window guard mutations under Node
        node = shutil.which("node")
        if node is None:
            return
        guidance_src = (PLUGIN / "web" / "quantfunc_auth_guidance.js").read_text(encoding="utf-8")
        self.assertIn('if (!url.startsWith("https://")) {', guidance_src)
        self.assertIn('const rest = url.slice("https://".length);', guidance_src)
        self.assertIn('.replace(API_KEY_ANY_RE, "qf_***")', guidance_src)
        mut_guid_src = guidance_src.replace(
            'if (!url.startsWith("https://")) {\n    return false;\n  }',
            "// mutated: scheme guard disabled",
            1,
        ).replace(
            'const rest = url.slice("https://".length);',
            'const rest = url.replace(/^https?:\\/\\//, "");',
            1,
        ).replace(
            '.replace(API_KEY_ANY_RE, "qf_***")',
            "// mutated: api key redaction disabled",
            1,
        )
        self.assertNotIn("innerHTML", guidance_src)
        self.assertIn("innerHTML", mut_guid_src + "\n// innerHTML sink canary\n")

        key_src = (PLUGIN / "web" / "quantfunc_api_key.js").read_text(encoding="utf-8")
        guard = 'typeof window !== "undefined" && '
        self.assertIn(guard, key_src)
        mut_key_src = key_src.replace(guard, "", 1)

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts" / "app.js").write_text("export const app = { registerExtension() {} };\n", encoding="utf-8")
            (Path(d) / "scripts" / "api.js").write_text(
                "export const api = {\n"
                "  listeners: {},\n"
                "  addEventListener(t, fn) { (this.listeners[t] ??= []).push(fn); },\n"
                "  async fetchApi() { return { ok: true, status: 200, json: async () => ({ saved: false, shown: '' }) }; }\n"
                "};\n",
                encoding="utf-8",
            )
            ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_auth_guidance.js").write_text(mut_guid_src, encoding="utf-8")
            (ext / "quantfunc_api_key.js").write_text(mut_key_src, encoding="utf-8")

            prelude = _GUIDANCE_DRIVER.split(
                'await import("./extensions/ComfyUI-QuantFunc/quantfunc_api_key.js");'
            )[0].replace("__CONFIG_JSON__", json.dumps({"KEY": KEY, "SHORT": SHORT}))
            dom_driver = prelude + (
                "const g = await import('./extensions/ComfyUI-QuantFunc/quantfunc_auth_guidance.js');\n"
                "const httpAllowed = g.isAllowedGuidanceUrl('http://www.quantfunc.com/account');\n"
                "const leakedText = g.formatConsoleGuidance({ error_code: 'API_KEY_REQUIRED', user_message: 'bad ' + CFG.KEY });\n"
                "const keyLeaked = leakedText.includes(CFG.KEY);\n"
                "const modalsCreated = document.body.children.length;\n"
                "console.log(JSON.stringify({ httpAllowed, keyLeaked, modalsCreated }));\n"
            )
            (Path(d) / "mut_dom_driver.mjs").write_text(dom_driver, encoding="utf-8")
            r_dom = subprocess.run([node, "mut_dom_driver.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(r_dom.returncode, 0, r_dom.stderr)
            res_dom = json.loads(r_dom.stdout.strip().splitlines()[-1])
            self.assertTrue(res_dom["httpAllowed"], "M-C3 caught: scheme downgrade allowed")
            self.assertTrue(res_dom["keyLeaked"], "M-C3 caught: api key redaction disabled")
            self.assertEqual(res_dom["modalsCreated"], 0)

            win_driver = (
                "let winErr = '';\n"
                "try { await import('./extensions/ComfyUI-QuantFunc/quantfunc_api_key.js'); }\n"
                "catch (e) { winErr = String(e && e.name) + ':' + String(e && e.message); }\n"
                "console.log(JSON.stringify({ winErr }));\n"
            )
            (Path(d) / "mut_win_driver.mjs").write_text(win_driver, encoding="utf-8")
            r_win = subprocess.run([node, "mut_win_driver.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=30)
            self.assertEqual(r_win.returncode, 0, r_win.stderr)
            res_win = json.loads(r_win.stdout.strip().splitlines()[-1])
            self.assertIn("ReferenceError", res_win["winErr"])

    def test_m_c4_runtime_vae_clip_and_redaction_mutations_caught(self):
        qfc = _load_plugin_mod("qf_capi", "qf_capi.py")
        qfe = _load_plugin_mod("qf_engine", "qf_engine.py")
        guidance_msg = (
            f"[QF_GUIDANCE:INVALID_API_KEY] Bad {KEY} "
            "(pricing: https://www.quantfunc.com/#pricing | account: https://www.quantfunc.com/account)"
        ).encode("utf-8")

        # 1. Dropping QF_ERR_AUTH branch in qf_engine._raise_vae_error prevents _AuthRuntimeError
        vae_auth_anchor = (
            'def _raise_vae_error(lib, fn_name, st, *, oom_prefix="QuantFunc native VAE", oom_include_fn=False):\n'
            "    detail = _cb.last_err(lib)\n"
            "    if st == _cs.QF_ERR_AUTH:"
        )
        vae_auth_mut = (
            'def _raise_vae_error(lib, fn_name, st, *, oom_prefix="QuantFunc native VAE", oom_include_fn=False):\n'
            "    detail = _cb.last_err(lib)\n"
            "    if False:"
        )
        mut_vae_mod = self._exec_mutated(
            "qf_engine.py",
            lambda s: (self.assertIn(vae_auth_anchor, s), s.replace(vae_auth_anchor, vae_auth_mut, 1))[1],
            "qf_engine_mut_mc4",
        )
        try:
            class _VaeMutLib:
                def qf_last_error(self):
                    return guidance_msg

                def qf_vae_decode(self, *_a):
                    return qfc.QF_ERR_AUTH

                def qf_vae_destroy(self, _h):
                    return None

            vh = mut_vae_mod.QFVaeEngineHandle(_VaeMutLib(), ctypes.c_void_p(0x5100))
            try:
                try:
                    vh.decode(qfc.QFVaeDecodeParams())
                except mut_vae_mod._au._AuthRuntimeError:
                    self.fail("M-C4 escaped: mutated _raise_vae_error still raised _AuthRuntimeError")
                except RuntimeError:
                    pass
            finally:
                vh.destroy()
        finally:
            sys.modules.pop("qf_engine_mut_mc4", None)

        # 2. Dropping QF_ERR_AUTH or redact_api_keys in qf_fast_clip.encode / _format_diag leaks secret or misses guidance
        mut_fc_diag_mod = self._exec_mutated(
            "qf_internal/clip/probe_config.py",
            lambda s: s.replace("if callable(redact_fn) and detail:", "if False:", 1),
            "qf_fast_clip_diag_mut_mc4",
        )
        mut_fc_mod = self._exec_mutated(
            "qf_internal/clip/holder.py",
            lambda s: s.replace("                if st == _qf_capi.QF_ERR_AUTH:", "                if False:", 1),
            "qf_fast_clip_mut_mc4",
        )
        try:
            diag = mut_fc_diag_mod._format_diag(
                types.SimpleNamespace(qf_last_error=lambda: guidance_msg),
                "QuantFuncFastCLIP: op",
                qfc.QF_ERR_INTERNAL,
            )
            self.assertIn(KEY, diag, "M-C4 caught: dropping _format_diag redaction leaks key")
            class _FakeArr:
                shape = (1, 2)
                dtype = 1
                device = types.SimpleNamespace(type="cpu", index=None)
                ndim = 2
                _buf = (ctypes.c_uint8 * 64)()

                def to(self, **_kw):
                    return self

                def contiguous(self):
                    return self

                def numel(self):
                    return 2

                def element_size(self):
                    return 4

                def data_ptr(self):
                    return ctypes.addressof(self._buf)

            mut_holder = mut_fc_mod._FastClipHandleHolder(
                lib=types.SimpleNamespace(
                    qf_last_error=lambda: guidance_msg,
                    qf_clip_encode=lambda *_a: qfc.QF_ERR_AUTH,
                    qf_clip_destroy=lambda _h: None,
                ),
                clip_handle=ctypes.c_void_p(0x5200),
                info=qfc.QFClipInfo(hidden_size=2, num_layers=1, act_dtype=qfc.QF_DTYPE_FP32),
                device_id=0,
                unload_after_encode=False,
            )
            try:
                fake_t = types.SimpleNamespace(
                    float32=1,
                    int32=2,
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    empty=lambda *_a, **_kw: _FakeArr(),
                )
                with self.assertRaises(RuntimeError) as ctx:
                    mut_holder.encode(input_ids_host=_FakeArr(), out_fp32=True, torch_mod=fake_t)
                self.assertIn("qf_clip_encode failed", str(ctx.exception))
            finally:
                mut_holder.close()
        finally:
            sys.modules.pop("qf_fast_clip_mut_mc4", None)
            sys.modules.pop("qf_fast_clip_diag_mut_mc4", None)

        # 3. Dropping st_run == _qfc.QF_ERR_AUTH in qf_h3_latent_upscaler degrades error to generic RuntimeError
        mut_h3_mod = self._exec_mutated(
            "qf_h3_latent_upscaler.py",
            lambda s: s.replace("            if st_run == _qfc.QF_ERR_AUTH:", "            if False:", 1),
            "qf_h3_upscaler_mut_mc4",
        )
        try:
            class _Arr3:
                shape = (1, 4, 2, 4, 4)
                dtype = 1
                device = types.SimpleNamespace(type="cpu", index=None)
                _buf = (ctypes.c_uint8 * 512)()

                def to(self, **_kw):
                    return self

                def contiguous(self):
                    return self

                def numel(self):
                    return 128

                def element_size(self):
                    return 4

                def data_ptr(self):
                    return ctypes.addressof(self._buf)

                def __sub__(self, _o):
                    return self

                def __truediv__(self, _o):
                    return self

            class _MutH3Lib:
                def qf_auth_configure(self, _c):
                    return qfc.QF_OK

                def qf_last_error(self):
                    return guidance_msg

                def qf_default_upscaler_create_params(self):
                    return qfc.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfc.QFUpscalerCreateParams))

                def qf_default_upscaler_run_params(self):
                    return qfc.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfc.QFUpscalerRunParams))

                def qf_upscaler_create(self, _p, out_h):
                    out_h._obj.value = 0x5300
                    return qfc.QF_OK

                def qf_upscaler_run(self, *_a):
                    return qfc.QF_ERR_AUTH

                def qf_upscaler_destroy(self, _h):
                    return None

            with (
                mock.patch.dict(os.environ, {"QF_UPSCALER_BACKEND": "auto", "QF_UPSCALER_DTYPE": "fp32"}),
                mock.patch.object(qfe, "has_ready_so", return_value=True),
                mock.patch.object(qfe, "load_lib", return_value=_MutH3Lib()),
                mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=None),
                mock.patch.object(mut_h3_mod, "_get_minimax_norm_stats", return_value=(0.0, 1.0)),
            ):
                fake_th = types.SimpleNamespace(
                    float16=4,
                    bfloat16=5,
                    float32=1,
                    device=lambda t, i=0: types.SimpleNamespace(type=t, index=i),
                    empty=lambda *_a, **_kw: _Arr3(),
                    no_grad=lambda: contextlib.nullcontext(),
                    cuda=types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda _d: (8, 9)),
                )
                with self.assertRaisesRegex(RuntimeError, "qf_upscaler_run failed"):
                    mut_h3_mod._try_native_upscale_video_latent(
                        _Arr3(),
                        8,
                        8,
                        "/tmp/u.st",
                        sharpness=1,
                        enable_chunking=False,
                        chunk_frames=16,
                        dev=types.SimpleNamespace(type="cuda", index=0),
                        mm_mod=types.SimpleNamespace(soft_empty_cache=lambda: None),
                        torch_mod=fake_th,
                    )
        finally:
            sys.modules.pop("qf_h3_upscaler_mut_mc4", None)

        # 4. Dropping QF_ERR_AUTH branch in qf_modelpatcher degrades begin/step/step_refs/step_av to generic RuntimeError
        mp_auth_target = "if auth_code is not None and st == auth_code:"
        mut_mp_mod = _load_modelpatcher_mod(
            "qf_modelpatcher_mut_mc4",
            qfe,
            mutator=lambda s: (self.assertEqual(s.count(mp_auth_target), 3), s.replace(mp_auth_target, "if False:"))[1],
        )

        class _MutMpLib:
            def qf_version(self):
                return b"0.0.28"

            def qf_last_error(self):
                return guidance_msg

            def qf_xfm_session_begin(self, *_a):
                return qfc.QF_ERR_AUTH

            def qf_xfm_step(self, *_a):
                return qfc.QF_ERR_AUTH

            def qf_xfm_step_refs(self, *_a):
                return qfc.QF_ERR_AUTH

            def qf_xfm_step_av(self, *_a):
                return qfc.QF_ERR_AUTH

        mut_mm = mut_mp_mod.QFImageSessionModel.__new__(mut_mp_mod.QFImageSessionModel)
        mut_mm._qf = types.SimpleNamespace(
            lib=_MutMpLib(),
            xfm=0x7700,
            device_id=None,
            current_session=0x7701,
            end_session_if_open=lambda: None,
        )
        mut_mm._num_steps = 1
        mut_mm._stage_last_sigma = None
        mut_mm._SUPPORTS_COND_SELECT = False
        mut_mm._SUPPORTS_AUDIO_COND_SELECT = False
        mut_mm._ctx_key_assigner = mut_mp_mod._CtxKeyAssigner()
        mut_mm._clear_schedule_cache = lambda: None
        mut_mm.device = None
        mut_mm.current_patcher = None
        mut_mm._qf_load_device = None
        with mock.patch.object(mut_mp_mod.torch.cuda, "is_available", return_value=False):
            for mut_call, exp_prefix in (
                (lambda: mut_mm._open_native_session("FLUX2", (1, 8, 8), qfe.QF_DTYPE_BF16, 512, 512, {}), r"qf_xfm_session_begin \(FLUX2\) failed"),
                (lambda: mut_mm._call_denoise_step(qfe.QFStepParams(), "FLUX2 qf_xfm_step", fn_name="qf_xfm_step"), "FLUX2 qf_xfm_step failed"),
                (lambda: mut_mm._call_denoise_step(qfe.QFStepRefsParams(), "KONTEXT qf_xfm_step_refs", fn_name="qf_xfm_step_refs"), "KONTEXT qf_xfm_step_refs failed"),
                (lambda: mut_mm._call_denoise_step_av(qfe.QFStepAvParams(), "LTX2 qf_xfm_step_av"), "LTX2 qf_xfm_step_av failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, exp_prefix) as mut_ctx:
                    mut_call()
                self.assertNotIsInstance(mut_ctx.exception, qfe._AuthRuntimeError)

    def test_final_cr_unstructured_subscription_fallback_and_nonhex_redaction(self):
        ak = _load_plugin_mod("qf_api_key", "qf_api_key.py")
        sent = "qf_TestSentinel_XYZ99"
        emitted = []
        orig_srv = sys.modules.get("server")
        sys.modules["server"] = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(
                instance=types.SimpleNamespace(send_sync=lambda ev, payload: emitted.append((ev, payload)))
            )
        )
        try:
            with self.assertLogs(ak._get_logger().name, level="WARNING") as cm:
                out_pd = ak.format_license_auth_error(f"SUBSCRIPTION_PAST_DUE key={sent}", emit_event=True)
                out_inact = ak.format_license_auth_error(f"QF_ERR_AUTH: subscription inactive key={sent}", emit_event=True)
                out_mgpu = ak.format_license_auth_error(f"multi-gpu license required key={sent}", emit_event=True)
                out_lic_req = ak.format_license_auth_error(f"license required key={sent}", emit_event=True)
                out_4090 = ak.format_license_auth_error(f"HTTP 403 multi-GPU license required for RTX 4090 key={sent}", emit_event=True)
                out_409 = ak.format_license_auth_error("HTTP 409 MACHINE_LIMIT_REACHED", emit_event=True)
                out_mgpu_bad = ak.format_license_auth_error(f"multi-gpu license invalid key={sent}", emit_event=True)
                out_401_mgpu = ak.format_license_auth_error(f"HTTP 401 multi-gpu key={sent}", emit_event=True)
                out_mgpu_exp = ak.format_license_auth_error(f"multi-gpu license expired key={sent}", emit_event=True)
                out_401_sub = ak.format_license_auth_error(f"HTTP 401 INVALID_API_KEY: multi-gpu subscription check failed key={sent}", emit_event=True)
        finally:
            if orig_srv is None:
                sys.modules.pop("server", None)
            else:
                sys.modules["server"] = orig_srv
        all_out = out_pd + out_inact + out_mgpu + out_lic_req + out_4090 + out_mgpu_bad + out_401_mgpu + out_mgpu_exp + out_401_sub
        self.assertNotIn(sent, all_out)
        for txt in (out_pd, out_inact, out_mgpu, out_lic_req, out_4090):
            self.assertIn("qf_***", txt)
        self.assertTrue(all(sent not in rec for rec in cm.output))
        self.assertEqual(len(emitted), 10)
        evs = [e[1] for e in emitted]
        self.assertEqual((evs[0]["error_code"], evs[0]["http_status"], evs[0]["action"]), ("SUBSCRIPTION_PAST_DUE", 403, "update_payment_method"))
        self.assertEqual((evs[1]["error_code"], evs[1]["http_status"], evs[1]["action"]), ("SUBSCRIPTION_REQUIRED", 403, "subscribe"))
        self.assertEqual((evs[2]["error_code"], evs[2]["http_status"], evs[2]["action"]), ("SUBSCRIPTION_REQUIRED", 403, "subscribe"))
        self.assertEqual((evs[3]["error_code"], evs[3]["http_status"], evs[3]["action"]), ("SUBSCRIPTION_REQUIRED", 403, "subscribe"))
        self.assertEqual((evs[4]["error_code"], evs[4]["http_status"], evs[4]["action"]), ("SUBSCRIPTION_REQUIRED", 403, "subscribe"))
        self.assertEqual((evs[5]["error_code"], evs[5]["http_status"]), ("MACHINE_LIMIT_REACHED", 409))
        for bad_ev in evs[6:]:
            self.assertEqual((bad_ev["error_code"], bad_ev["http_status"]), ("INVALID_API_KEY", 401))
        for ev in evs:
            self.assertNotIn(sent, json.dumps(ev))
        self.assertIn("update your payment method", out_pd.lower())
        for sub_txt in (out_inact, out_mgpu, out_lic_req, out_4090):
            self.assertIn("manage your subscription", sub_txt.lower())
        self.assertIn("seat quota reached", out_409.lower())

        # Fallback paths when qf_api_key is unavailable must match main classifier precedence & word-boundary rules
        import qf_internal.runtime_policy.auth_ui as au
        import qf_internal.enhance.crop_stitch as cs
        import ast
        import re as _re
        cs_src = (PLUGIN / "qf_internal" / "enhance" / "crop_stitch.py").read_text(encoding="utf-8")
        cs_tree = ast.parse(cs_src)
        fn_node = next(n for n in ast.walk(cs_tree) if isinstance(n, ast.FunctionDef) and n.name == "_emit_or_fmt_auth")
        cs_ns = {"ak": None, "plat": "linux", "re": _re}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn_node], type_ignores=[])), "crop_stitch.py", "exec"), cs_ns)
        with mock.patch.object(au, "_qf_api_key", None):
            for label, fn_fb in (
                ("auth_ui", lambda d: au._format_license_auth_error(d, "bin/linux/config.json")),
                ("crop_stitch", cs_ns["_emit_or_fmt_auth"]),
            ):
                fb_need = fn_fb(f"KM_NEED_KEY {sent}")
                fb_sec = fn_fb(f"LIC_FILE_SECURITY {sent}")
                fb_pd = fn_fb(f"SUBSCRIPTION_PAST_DUE {sent}")
                fb_sub = fn_fb(f"subscription inactive {sent}")
                fb_mgpu = fn_fb(f"multi-gpu license required {sent}")
                fb_lic_req = fn_fb(f"license required {sent}")
                fb_4090 = fn_fb(f"HTTP 403 multi-GPU license required for RTX 4090 {sent}")
                fb_bad = fn_fb(f"multi-gpu license invalid {sent}")
                fb_401_mgpu = fn_fb(f"HTTP 401 multi-gpu {sent}")
                fb_exp = fn_fb(f"multi-gpu license expired {sent}")
                fb_401_sub = fn_fb(f"HTTP 401 INVALID_API_KEY: multi-gpu subscription check failed {sent}")
                self.assertIn("API key required", fb_need, label)
                self.assertNotIn("invalid or expired", fb_need, label)
                self.assertIn("file security check failed", fb_sec, label)
                self.assertNotIn("invalid or expired", fb_sec, label)
                self.assertIn("update your payment method", fb_pd.lower(), label)
                self.assertIn("account?tab=billing", fb_pd, label)
                for txt in (fb_sub, fb_mgpu, fb_lic_req, fb_4090):
                    self.assertIn("manage your subscription", txt.lower(), label)
                    self.assertNotIn("invalid or expired", txt.lower(), label)
                for txt in (fb_bad, fb_401_mgpu, fb_exp, fb_401_sub):
                    self.assertIn("invalid or expired", txt.lower(), label)
                    self.assertNotIn("manage your subscription", txt.lower(), label)
                self.assertNotIn(sent, fb_need + fb_sec + fb_pd + fb_sub + fb_mgpu + fb_lic_req + fb_4090 + fb_bad + fb_401_mgpu + fb_exp + fb_401_sub, label)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result   # sys.argv may carry comfy's --cpu
    print(f"API_KEY: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
