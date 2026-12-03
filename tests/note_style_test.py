#!/usr/bin/env python3
"""Contract and mutation tests for web/quantfunc_note_style.js.

Drives the real web/quantfunc_note_style.js under Node.js with a stubbed ComfyUI `app` and DOM
(matching tests/loader_layout_test.py and tests/api_key_test.py). Verifies:
  N1 style injection is idempotent, scopes both Vue Nodes 2.0 (.comfy-markdown-content) and
     Legacy Canvas (.comfy-markdown) via [data-qf-note="1"], declares bold black inline code
     (#000000, font-weight: 700, background-color: transparent, padding: 0), and explicitly
     resets multiline `pre code` blocks for both containers
  N2 scoping: QuantFunc notes (by QuantFunc graph node OR text mentioning QuantFunc) receive
     data-qf-note="1" in both Nodes 2.0 and Legacy Canvas
  N3 isolation & tab switching: unrelated non-QuantFunc workflows do NOT receive data-qf-note,
     and switching away from a QuantFunc graph removes stale data-qf-note marks cleanly
  N4 MutationObserver & nodeCreated/afterConfigureGraph hooks react to dynamically mounted notes
     without duplicating <style> tags, ignore empty mutations, and degrade safely when DOM,
     document.head/body, MutationObserver, or queueMicrotask are absent
  N5 pure ASCII hygiene and zero banned terms / deprecated ComfyUI imports

Run:  python3 tests/note_style_test.py
"""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

PLUGIN = Path(__file__).resolve().parents[1]
JS_PATH = PLUGIN / "web" / "quantfunc_note_style.js"

_HARNESS_TEMPLATE = r"""
import assert from "node:assert/strict";

class FakeElement {
  constructor(tag, classes = [], textContent = "") {
    this.tagName = tag.toUpperCase();
    this.classes = new Set(classes);
    this.textContent = textContent;
    this.attrs = new Map();
    this.id = "";
    this.children = [];
  }
  getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  removeAttribute(k) { this.attrs.delete(k); }
  appendChild(child) { this.children.push(child); return child; }
  matchesSelector(sel) {
    return sel.split(",").some((part) => {
      const cls = part.trim().replace(/^\./, "");
      return this.classes.has(cls);
    });
  }
}

const head = new FakeElement("head");
const body = new FakeElement("body");
const allNotes = [];
let observerCb = null;
let observeCalls = 0;

globalThis.document = {
  head,
  body,
  documentElement: body,
  createElement(tag) { return new FakeElement(tag); },
  getElementById(id) { return head.children.find((c) => c.id === id) || null; },
  querySelectorAll(sel) { return allNotes.filter((el) => el.matchesSelector(sel)); },
};

globalThis.MutationObserver = class FakeMutationObserver {
  constructor(cb) { observerCb = cb; }
  observe(_target, _opts) { observeCalls += 1; }
};

let registeredExt = null;
export const app = {
  graph: { _nodes: [] },
  canvas: { graph: null },
  registerExtension(ext) { registeredExt = ext; },
};

await import("./quantfunc_note_style.js");
assert.ok(registeredExt, "extension must register");
assert.equal(registeredExt.name, "QuantFunc.NoteStyle");

const flush = () => new Promise((r) => setTimeout(r, 0));

// 1. Setup injects exactly one style tag and installs one MutationObserver
registeredExt.setup();
registeredExt.setup();
assert.equal(head.children.length, 1, "style injection must be idempotent");
assert.equal(observeCalls, 1, "MutationObserver installation must be idempotent");
const styleEl = head.children[0];
assert.equal(styleEl.id, "quantfunc-note-code-style");
const css = styleEl.textContent;
assert.match(
  css,
  /\.comfy-markdown-content\[data-qf-note="1"\]\s+code,\s*\.comfy-markdown\[data-qf-note="1"\]\s+code\s*\{[\s\S]*color:\s*#000000\s*!important;[\s\S]*background-color:\s*transparent\s*!important;[\s\S]*font-weight:\s*700\s*!important;[\s\S]*padding:\s*0\s*!important;/,
  "inline code CSS must scope both Vue Nodes 2.0 and Legacy Canvas with bold black transparent style"
);
assert.match(
  css,
  /\.comfy-markdown-content\[data-qf-note="1"\]\s+pre\s+code,\s*\.comfy-markdown\[data-qf-note="1"\]\s+pre\s+code\s*\{[\s\S]*color:\s*var\(--p-text-color\)\s*!important;[\s\S]*background-color:\s*transparent\s*!important;[\s\S]*font-weight:\s*400\s*!important;/,
  "pre code reset CSS must scope both Vue Nodes 2.0 and Legacy Canvas"
);

// 2. Non-QuantFunc workflow note is NOT marked
const otherNote = new FakeElement("div", ["comfy-markdown-content"], "Some unrelated workflow guide");
allNotes.push(otherNote);
app.graph = { _nodes: [{ type: "KSampler" }, { type: "MarkdownNote" }] };
registeredExt.afterConfigureGraph();
await flush();
assert.equal(otherNote.getAttribute("data-qf-note"), null, "unrelated workflow note must not be styled");

// 3. Note mentioning QuantFunc IS marked (both Vue Nodes 2.0 and Legacy Canvas)
const qfVueNote = new FakeElement("div", ["comfy-markdown-content"], "QuantFunc MiniMax-H3 usage");
const qfLegacyNote = new FakeElement("div", ["comfy-markdown"], "QuantFunc Krea-2 usage");
allNotes.push(qfVueNote, qfLegacyNote);
// Empty mutation is a safe no-op
observerCb([{ addedNodes: [], removedNodes: [] }]);
await flush();
assert.equal(qfVueNote.getAttribute("data-qf-note"), null);
// Real addedNodes triggers sync
observerCb([{ addedNodes: [qfVueNote, qfLegacyNote], removedNodes: [] }]);
await flush();
assert.equal(qfVueNote.getAttribute("data-qf-note"), "1");
assert.equal(qfLegacyNote.getAttribute("data-qf-note"), "1");
assert.equal(otherNote.getAttribute("data-qf-note"), null);

// 4. Custom user note inside a QuantFunc workflow (via graph._nodes) IS marked
app.graph = { _nodes: [{ comfyClass: "QuantFuncH3Loader" }, { type: "MarkdownNote" }] };
registeredExt.nodeCreated({ type: "MarkdownNote" });
await flush();
assert.equal(otherNote.getAttribute("data-qf-note"), "1", "notes inside a QuantFunc graph should be styled");

// 5. Switching to a non-QuantFunc tab removes data-qf-note from non-QuantFunc notes
app.graph = { _nodes: [{ type: "CheckpointLoaderSimple" }] };
app.canvas = { graph: { _nodes: [{ type: "KSampler" }] } };
registeredExt.afterConfigureGraph();
await flush();
assert.equal(otherNote.getAttribute("data-qf-note"), null, "switching to non-QuantFunc tab must unmark");
assert.equal(qfVueNote.getAttribute("data-qf-note"), "1", "explicit QuantFunc note stays marked");

// 6. Canvas graph detection works even when app.graph is null and queueMicrotask is absent (sync fallback)
const savedQueueMicrotask = globalThis.queueMicrotask;
globalThis.queueMicrotask = undefined;
try {
  app.graph = null;
  app.canvas = { graph: { _nodes: [{ type: "QuantFuncKrea2Loader" }] } };
  registeredExt.nodeCreated({ comfyClass: "QuantFuncKrea2Loader" });
  assert.equal(otherNote.getAttribute("data-qf-note"), "1", "sync fallback must mark immediately");
} finally {
  globalThis.queueMicrotask = savedQueueMicrotask;
}

// 7. Unrelated nodeCreated ignores non-MarkdownNote / non-QuantFunc nodes without error
registeredExt.nodeCreated({ type: "VAEDecode" });
await flush();

console.log(JSON.stringify({ ok: true, styleCount: head.children.length, observeCalls }));
"""

_DEFENSIVE_HARNESS = r"""
import assert from "node:assert/strict";

let registeredExt = null;
globalThis.__QF_TEST_APP__ = {
  graph: null,
  canvas: null,
  registerExtension(ext) { registeredExt = ext; },
};

// Case A: completely headless (no document, no MutationObserver)
delete globalThis.document;
delete globalThis.MutationObserver;
await import("./web/sub/quantfunc_note_style.js");
assert.ok(registeredExt);
registeredExt.setup();
registeredExt.afterConfigureGraph();
registeredExt.nodeCreated({ type: "MarkdownNote" });

// Case B: partial document without head/body/MutationObserver
globalThis.document = { head: null, body: null, documentElement: null, querySelectorAll: () => [] };
registeredExt.setup();
registeredExt.afterConfigureGraph();
registeredExt.nodeCreated({ comfyClass: "QuantFuncH3Loader" });

await new Promise((r) => setTimeout(r, 0));
console.log(JSON.stringify({ ok: true, headlessSafe: true }));
"""


def _run_node_harness(js_source, template=_HARNESS_TEMPLATE):
    node_bin = shutil.which("node")
    if not node_bin:
        raise RuntimeError("node binary is required for web/quantfunc_note_style.js tests")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
        scripts_dir = root / "scripts"
        scripts_dir.mkdir()
        ext_dir = root / "web" / "sub"
        ext_dir.mkdir(parents=True)
        (scripts_dir / "app.js").write_text(
            "export const app = globalThis.__QF_TEST_APP__;\n",
            encoding="utf-8",
        )
        (ext_dir / "quantfunc_note_style.js").write_text(js_source, encoding="utf-8")
        runner = template.replace(
            'export const app = {',
            'export const app = globalThis.__QF_TEST_APP__ = {',
        ).replace(
            'await import("./quantfunc_note_style.js");',
            'await import("./web/sub/quantfunc_note_style.js");',
        )
        (root / "run.mjs").write_text(runner, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(root / "run.mjs")],
            cwd=str(root),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        return proc


class NoteStyleTest(unittest.TestCase):
    def test_web_note_style_js_ascii_and_imports(self):
        src = JS_PATH.read_text(encoding="utf-8")
        self.assertTrue(all(ord(c) < 128 for c in src), "web/quantfunc_note_style.js must be pure ASCII")
        self.assertIn('import { app } from "../../scripts/app.js";', src)
        self.assertNotIn("/scripts/ui", src)
        self.assertNotIn("/extensions/core/", src)

    def test_note_style_behavior_under_node(self):
        proc = _run_node_harness(JS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["styleCount"], 1)
        self.assertEqual(payload["observeCalls"], 1)

    def test_defensive_headless_dom_and_observer_absence(self):
        proc = _run_node_harness(JS_PATH.read_text(encoding="utf-8"), template=_DEFENSIVE_HARNESS)
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"] and payload["headlessSafe"])

    def test_mutations_fail_harness(self):
        src = JS_PATH.read_text(encoding="utf-8")
        mutations = [
            ("drop_bold", "font-weight: 700 !important;", "font-weight: 400 !important;"),
            ("drop_black_color", "color: #000000 !important;", "color: #007aff !important;"),
            (
                "add_gray_pill_bg",
                '"  background-color: transparent !important;",\n  "  font-weight: 700 !important;",',
                '"  background-color: rgba(255, 255, 255, 0.80) !important;",\n  "  font-weight: 700 !important;",',
            ),
            ("drop_pre_reset", "font-weight: 400 !important;", "font-weight: 700 !important;"),
            ("drop_scoping_unmark", "el.removeAttribute?.(NOTE_ATTR);", "// removed"),
            ("unscoped_css", '[${NOTE_ATTR}="1"]', ""),
            ("drop_legacy_selector", '`.comfy-markdown[${NOTE_ATTR}="1"] code {`,', '`.comfy-markdown-other[${NOTE_ATTR}="1"] code {`,'),
            ("drop_vue_pre_code_selector", '`.comfy-markdown-content[${NOTE_ATTR}="1"] pre code,`,', '`.comfy-other[${NOTE_ATTR}="1"] pre code,`,'),
        ]
        for label, old, new in mutations:
            with self.subTest(mutation=label):
                self.assertIn(old, src)
                mutated = src.replace(old, new) if label == "unscoped_css" else src.replace(old, new, 1)
                proc = _run_node_harness(mutated)
                self.assertNotEqual(proc.returncode, 0, f"mutation {label} unexpectedly passed")


if __name__ == "__main__":
    res = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"NOTE_STYLE: {'PASS' if res.wasSuccessful() else 'FAIL'} ({res.testsRun} arms)")
    raise SystemExit(0 if res.wasSuccessful() else 1)
