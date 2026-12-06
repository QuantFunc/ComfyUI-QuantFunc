#!/usr/bin/env python3
"""The API key field of the four QuantFunc loaders (user 2026-09-27: a valid key typed there wins and is saved to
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
    C5 (user 2026-09-27: 部分明文) the row shows a typed key shortened, qf_ + its first and last 4 characters, never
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
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

PLUGIN = Path(__file__).resolve().parents[1]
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
    from host_loader_contract_test import plugin, torch   # imports ComfyUI (--cpu) and the plugin package

    qfe, qfmp = plugin.qfe, plugin.qfmp
    mm = qfmp.comfy.model_management
    pak = plugin.qf_api_key          # the plugin's own instance: its secret and store are the ones its loaders read
    # every registered QuantFunc loader, derived from the registry (a loader added later is included by construction)
    REGISTERED = sorted(n for n in plugin.NODE_CLASS_MAPPINGS if n.startswith("QuantFunc") and n.endswith("Loader"))

    def clean_env(**values):
        """os.environ without the plugin's auth variables, plus `values`."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("QUANTFUNC_API_KEY", "QF_API_KEY", "QF_SERVER_URL", qfe._ENV_KEYFILE_OVERRIDE)}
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
                self.assertEqual(plugin._read_auth(None), (KEY2, DEFAULT_URL))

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
                self.assertEqual(plugin._read_auth(), (KEY2, DEFAULT_URL))
            with clean_env(**{qfe._ENV_KEYFILE_OVERRIDE: keyfile}):
                self.assertEqual(plugin._read_auth(KEY), (KEY, DEFAULT_URL))
                with open(keyfile, "w", encoding="utf-8") as fh:
                    fh.write("{ bad")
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

            def builder(transformer1_path, bundle_dir, pinned_memory):
                seen.append(qfmp.LOADER_API_KEY.get())
                return types.SimpleNamespace(model=self.model())
            family = plugin.NODE_CLASS_MAPPINGS[name].QF_FAMILY
            with mock.patch.dict(plugin._FAMILY_BUILDERS, {family: builder}), \
                    mock.patch.object(plugin, "_family_preset", return_value="preset"), \
                    mock.patch.object(plugin, "_load_model_config", return_value=("/bundle", {"family": family})), \
                    mock.patch.object(plugin, "_resolve_transformer", side_effect=lambda n: "/models/" + n):
                try:
                    plugin.NODE_CLASS_MAPPINGS[name]().load(transformer="t.safetensors", api_key=api_key)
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
            with mock.patch.dict(sys.modules, {"server": server}):
                plugin._serve_api_key_route()
            self.assertEqual([(r.method, r.path) for r in routes],
                             [("GET", "/quantfunc/api_key"), ("POST", "/quantfunc/api_key")])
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


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result   # sys.argv may carry comfy's --cpu
    print(f"API_KEY: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
