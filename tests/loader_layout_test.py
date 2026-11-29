#!/usr/bin/env python3
"""A workflow saved with an earlier loader layout loads with every value in the right widget (user 2026-09-28:
「要输入的都在上方 开关的统一在下方 所有控件都这样」: value inputs first, switches last, on every QuantFunc loader).

ComfyUI restores a saved node's widget values by POSITION, so web/quantfunc_loader_layout.js remaps an earlier saved
order on load. This drives the real script under Node with a stub `app`; each loader's CURRENT order is read from
__init__.py's INPUT_TYPES (required, then optional), so the test follows the node as it is.

  L1 each earlier saved order is remapped by name into the current one, for all four loaders: LTX-2 and MiniMax-H3 as
     published (quality_enhance before the caches; H3's removed allow_partial_denoise is dropped) and as the release
     candidate saved them (a `quality` dropdown: best_quality is ON, anything else OFF; a widget with no saved value
     keeps its default); Krea-2 and Qwen-Image-2.1 as the release candidate saved them
  L2 a node saved by name (widgets_values_named) is placed by name
  L3 nothing is remapped when the node was saved with the current layout (the qf_layout property), when the values
     already have the current order's shape, or when they match no earlier order; the API key row (never saved) takes
     no saved value
  L4 every loader node is stamped with the current layout when created and when loaded, so it is never remapped twice;
     other nodes are left alone

MUTATION (each goes RED): drop an earlier order or its type check -> L1/L3; map `quality` by truthiness -> L1; ignore
the saved names -> L2; ignore the layout property -> L3; count the API key row -> L3; skip the stamp -> L4.

Run:  python tests/loader_layout_test.py      (needs node)
"""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN))
from qf_sol import from_loader, legacy_tau
LOADERS = ("QuantFuncLTXLoader", "QuantFuncH3Loader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader")


def current_orders():
    """Each loader's widget order as its INPUT_TYPES declares it: required keys, then optional keys."""
    orders = {}
    for node in ast.walk(ast.parse((PLUGIN / "__init__.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef) and node.name in LOADERS:
            fn = next(m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "INPUT_TYPES")
            ret = next(n for n in ast.walk(fn) if isinstance(n, ast.Return)).value
            orders[node.name] = [k.value for part, spec in zip(ret.keys, ret.values)
                                 if isinstance(part, ast.Constant) and part.value in ("required", "optional")
                                 for k in spec.keys]
    return orders


ORDERS = current_orders()
BOOLEANS = {"quality_enhance", "audio_enhance", "pinned_memory", "sol_enabled", "sol_window_enabled"}
NUMBERS = {"sol_tau", "step_cache", "block_cache", "sol_start_percent", "sol_end_percent", "sol_min_tokens", "sol_version"}

# Saved exactly as the earlier plugins saved them (the orders of 863c2ac, published, and 61f7076, the release
# candidate), with values that differ per widget so a misplaced value shows.
SAVED = {
    "ltx_published": ("QuantFuncLTXLoader",
                      ["ltx.safetensors", "ltx2", "sage", 0.7, True, 0.11, 0.22, False]),
    "ltx_rc": ("QuantFuncLTXLoader", ["ltx.safetensors", "ltx2", "sage", 0.7, "best_quality", 0.11, 0.22]),
    "h3_published": ("QuantFuncH3Loader",
                     ["h3.safetensors", "minimax-h3", "flash", 0.6, True, True, 0.33, 0.44, True, False]),
    "h3_rc": ("QuantFuncH3Loader", ["h3.safetensors", "minimax-h3", "flash", 0.6, "fast", True, 0.33, 0.44, False]),
    "krea2_rc": ("QuantFuncKrea2Loader", ["k.safetensors", "krea2", "auto", "best_quality"]),
    "qi21_rc": ("QuantFuncQwenImage21Loader", ["q.safetensors", "qwenimage21", "auto", "balanced"]),
}
# ...and what each widget must hold after loading (a widget the earlier node did not have keeps its default).
DEFAULTS = {"pinned_memory": "DEFAULT_PINNED"}
WANT = {
    "ltx_published": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "sage",
                      "sol_tau": 0.7, "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": True,
                      "pinned_memory": False},
    "ltx_rc": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "sage", "sol_tau": 0.7,
               "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": True, "pinned_memory": "DEFAULT_PINNED"},
    "h3_published": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "flash",
                     "sol_tau": 0.6, "step_cache": 0.33, "block_cache": 0.44, "quality_enhance": True,
                     "audio_enhance": True, "pinned_memory": False},
    "h3_rc": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "flash",
              "sol_tau": 0.6, "step_cache": 0.33, "block_cache": 0.44, "quality_enhance": False, "audio_enhance": True,
              "pinned_memory": "DEFAULT_PINNED"},
    "krea2_rc": {"transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "auto",
                 "quality_enhance": True, "pinned_memory": "DEFAULT_PINNED"},
    "qi21_rc": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "auto",
                "quality_enhance": False, "pinned_memory": "DEFAULT_PINNED"},
}

for label, (cls, saved) in list(SAVED.items()):
    if label.endswith("_published"):
        order = (["transformer", "model_config", "attention_backend", "sol_tau", "step_cache", "block_cache",
                  "quality_enhance"] + (["audio_enhance"] if "H3" in cls else []) + ["pinned_memory"])
        SAVED[label + "_layout2"] = (cls, [WANT[label][key] for key in order])
        WANT[label + "_layout2"] = WANT[label].copy()
for cls, label in [("QuantFuncKrea2Loader", "krea2"), ("QuantFuncQwenImage21Loader", "qi21")]:
    SAVED[label + "_layout2"] = (cls, ["m.safetensors", "model", "sage", True, False])
    WANT[label + "_layout2"] = dict(zip(["transformer", "model_config", "attention_backend", "quality_enhance", "pinned_memory"], SAVED[label + "_layout2"][1]))
for want in WANT.values():
    opt = from_loader(sol_tau=want.get("sol_tau"))
    want.update(sol_version=2, sol_enabled=opt.enabled, sol_tau=opt.tau if opt.enabled else 1.3,
                sol_window_enabled=opt.window_enabled, sol_start_percent=opt.start_percent,
                sol_end_percent=opt.end_percent, sol_min_tokens=opt.min_tokens, sol_sink_conditioning=opt.sink_conditioning)

_APP_STUB = "export const app = { extensions: [], registerExtension(e) { this.extensions.push(e); } };\n"
_DRIVER = """const { app } = await import("./scripts/app.js");
const { remappedValues, legacyTau } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");
const ORDERS = %s, SAVED = %s, DEFAULTS = %s;
const out = { remapped: {}, loaded: {}, stamped: {}, untouched: {} };
// the loader node as the frontend builds it: one widget per input, the API key row (never saved) above the switches
function widgets(cls) {
  const ws = ORDERS[cls].map(name => ({ name, value: DEFAULTS[name] ?? "DEFAULT_" + name }));
  const first = ws.findIndex(w => typeof w.value === "string" && %s.includes(w.name));
  ws.splice(first < 0 ? ws.length : first, 0, { name: "api_key", value: "qf_0123\\u2026cdef", serialize: false });
  return ws;
}
const types = {};
for (const cls of [...Object.keys(ORDERS), "KSampler"]) {
  const got = [];
  types[cls] = { prototype: { configure(info) { got.push(info); } } };
  types[cls].got = got;
  for (const e of app.extensions) e.beforeRegisterNodeDef?.(types[cls], { name: cls });
}
const values = (cls, ws, v) => Object.fromEntries(ws.filter(w => w.serialize !== false).map((w, i) => [w.name, v[i]]));
for (const [label, [cls, saved]] of Object.entries(SAVED)) {
  const ws = widgets(cls);
  const node = { comfyClass: cls, widgets: ws, properties: {} };
  const original = { widgets_values: saved, properties: label.endsWith("layout2") ? { qf_layout: 2 } : {} };
  const before = JSON.stringify(original);
  types[cls].prototype.configure.call(node, original);
  const info = types[cls].got.at(-1), got = info.widgets_values;
  out.loaded[label] = { values: values(cls, ws, got), length: got.length, stamp: node.properties.qf_layout,
    named: info.widgets_values_named, version: info.properties.qf_sol_version, inputUnchanged: before === JSON.stringify(original) };
  types[cls].prototype.configure.call(node, info);
  if (JSON.stringify(types[cls].got.at(-1)) !== JSON.stringify(info)) throw Error("Migration is not idempotent");
}
// L2: saved by name, in any order
const byName = { widgets_values: [], widgets_values_named: { block_cache: 0.5, transformer: "n.safetensors",
                  quality_enhance: true, sol_tau: 0.9 } };
out.named = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), byName);
// L3
const current = ORDERS.QuantFuncLTXLoader.map(n => (%s.includes(n) ? false : %s.includes(n) ? 0.5 : "x"));
current[ORDERS.QuantFuncLTXLoader.indexOf("sol_version")] = 2;
current[ORDERS.QuantFuncLTXLoader.indexOf("sol_tau")] = 0.25;
out.untouched.marked = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
                                      { widgets_values: current, properties: { qf_layout: 3, qf_sol_version: 2 } });
out.untouched.currentShape = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
                                            { widgets_values: current, properties: {} });
try { remappedValues("QuantFuncH3Loader", widgets("QuantFuncH3Loader"),
  { widgets_values: ["h3.safetensors", "minimax-h3"], properties: {} }); out.untouched.unknownShape = false; }
catch { out.untouched.unknownShape = true; }
out.untouched.otherNode = remappedValues("KSampler", [{ name: "seed", value: 1 }], { widgets_values: [5] });
const k = { comfyClass: "KSampler", widgets: [], properties: {} };
types.KSampler.prototype.configure.call(k, { widgets_values: [5], properties: {} });
out.untouched.otherNodeStamp = k.properties.qf_layout ?? null;
out.untouched.otherNodeGot = types.KSampler.got.at(-1).widgets_values;
out.current = current;
out.golden = Array.from({ length: 1001 }, (_, i) => legacyTau((i + 0.01) / 1001));
out.markers = [];
for (const [prop, widget] of [[2, undefined], [undefined, 2], [2, 2], [1, 2], [2, 1], [3, 2], [2, 3]]) {
  try {
    const got = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), {
      properties: { qf_sol_version: prop }, widgets_values_named: { sol_version: widget, sol_tau: 0.25 } });
    out.markers.push(values("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), got).sol_tau);
  } catch { out.markers.push("error"); }
}
out.missingMarker = false;
try { remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
  { widgets_values_named: { sol_tau: 0.25, sol_enabled: true } }); }
catch { out.missingMarker = true; }
// L4
for (const cls of [...Object.keys(ORDERS), "KSampler"]) {
  const n = { comfyClass: cls, properties: {} };
  for (const e of app.extensions) e.nodeCreated?.(n);
  out.stamped[cls] = n.properties.qf_layout ?? null;
}
// L5: anomalous qf_layout: 2 shifted tails + block_cache=0.9 reset vs normal unshifted layout 2 preservation
function realWidgets(cls) {
  const ws = ORDERS[cls].map(name => ({
    name,
    value: name === "pinned_memory" ? (cls === "QuantFuncLTXLoader")
      : (%s.includes(name) ? false : name === "block_cache" ? 0.03 : "DEFAULT_" + name),
  }));
  ws.push({ name: "api_key", value: "qf_0123\\u2026cdef", serialize: false });
  return ws;
}
out.anomalous = {};
const anomalousCases = {
  ltx_shifted: ["QuantFuncLTXLoader",
    ["ltx.safetensors", "ltx2-2.5-22b", "auto", 1.3, 0.0, 0.9, 12288, "exact_kv_and_rows", 2, 0.0, 0.9, true, true, 12288, "exact_kv_and_rows"]],
  h3_shifted: ["QuantFuncH3Loader",
    ["h3.safetensors", "minimax-h3-fl2va", "int8", 1.3, 0.0, 0.9, 12288, "exact_kv_and_rows", 2, 0.0, 0.9, true, true, 12288, "exact_kv_and_rows", 2]],
  h3_unshifted_high_bc: ["QuantFuncH3Loader",
    ["h3.safetensors", "minimax-h3-fl2va", "int8", 1.3, 0.0, 0.9, 12288, "exact_kv_and_rows", 2, 0.0, 0.8, true, true, false, false, true]],
};
for (const [label, [cls, vals]] of Object.entries(anomalousCases)) {
  const ws = realWidgets(cls);
  const node = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(node, { widgets_values: vals, properties: { qf_layout: 2 } });
  const info = types[cls].got.at(-1);
  out.anomalous[label] = { values: values(cls, ws, info.widgets_values), stamp: node.properties.qf_layout };
}
// L6: all 16 real shipped example_workflows/*.json migrated end-to-end
out.workflows = {};
for (const [wfName, nodes] of Object.entries(%s)) {
  out.workflows[wfName] = nodes.map(({ id, type, properties, widgets_values }) => {
    const ws = realWidgets(type);
    const node = { comfyClass: type, widgets: ws, properties: {} };
    types[type].prototype.configure.call(node, { widgets_values, properties: properties ?? {} });
    const info1 = types[type].got.at(-1);
    types[type].prototype.configure.call(node, info1);
    const info2 = types[type].got.at(-1);
    return {
      id, type,
      values: values(type, ws, info1.widgets_values),
      stamp: node.properties.qf_layout,
      solVersion: info1.properties.qf_sol_version,
      idempotent: JSON.stringify(info1) === JSON.stringify(info2),
    };
  });
}
console.log(JSON.stringify(out));
"""


class LoaderLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = None
        node = shutil.which("node")
        if node is None:
            return
        d = tempfile.mkdtemp(prefix="qf_layout_js_")
        try:
            (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            shutil.copy(PLUGIN / "web" / "quantfunc_loader_layout.js", ext)
            switches = json.dumps(sorted(BOOLEANS))
            wf_data = {}
            for wf in sorted((PLUGIN / "example_workflows").glob("*.json")):
                doc = json.loads(wf.read_text(encoding="utf-8"))
                wf_data[wf.name] = [
                    {"id": n.get("id"), "type": n.get("type"), "properties": n.get("properties", {}),
                     "widgets_values": n.get("widgets_values")}
                    for n in doc.get("nodes", [])
                    if n.get("type") in LOADERS
                ]
            (Path(d) / "driver.mjs").write_text(
                _DRIVER % (json.dumps(ORDERS), json.dumps(SAVED), json.dumps(DEFAULTS), switches, switches,
                           json.dumps(sorted(NUMBERS)), switches, json.dumps(wf_data)), encoding="utf-8")
            r = subprocess.run([node, "driver.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=60)
            if r.returncode != 0:
                raise AssertionError(f"node driver failed: {r.stderr[-2000:]}")
            cls.out = json.loads(r.stdout.strip().splitlines()[-1])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def setUp(self):
        if self.out is None:
            self.skipTest("[SKIP] node is not installed")

    def test_the_current_orders_put_the_switches_last(self):
        self.assertEqual(sorted(ORDERS), sorted(LOADERS))
        for cls, order in ORDERS.items():
            kinds = ["switch" if n in BOOLEANS else "value" for n in order]
            self.assertEqual(kinds, sorted(kinds, key=lambda k: k == "switch"), cls)
            self.assertNotIn("allow_partial_denoise", order, cls)

    def test_l1_every_earlier_saved_order_loads_by_name(self):
        for label, want in WANT.items():
            with self.subTest(label):
                cls = SAVED[label][0]
                got = self.out["loaded"][label]
                self.assertEqual(got["values"], want)
                self.assertEqual(got["length"], len(ORDERS[cls]))
                self.assertEqual(got.get("stamp"), 3)
                self.assertEqual(got["named"], want)
                self.assertEqual(got["version"], 2)
                self.assertTrue(got["inputUnchanged"])
                self.assertNotIn("api_key", got["named"])

    def test_l2_a_node_saved_by_name_is_placed_by_name(self):
        self.assertIsNotNone(self.out["named"])
        by_name = dict(zip(ORDERS["QuantFuncLTXLoader"], self.out["named"]))
        self.assertEqual(by_name["transformer"], "n.safetensors")
        self.assertEqual(by_name["sol_tau"], legacy_tau(0.9))
        self.assertEqual(by_name["block_cache"], 0.5)
        self.assertIs(by_name["quality_enhance"], True)
        self.assertEqual(by_name["step_cache"], "DEFAULT_step_cache")

    def test_l3_nothing_else_is_remapped(self):
        self.assertEqual(self.out["untouched"], {"marked": self.out["current"], "currentShape": self.out["current"], "unknownShape": True,
                                                 "otherNode": None, "otherNodeStamp": None, "otherNodeGot": [5]})

    def test_l4_loader_nodes_are_stamped_when_created(self):
        self.assertEqual(self.out["stamped"], {**{cls: 3 for cls in LOADERS}, "KSampler": None})

    def test_sol_markers_and_exact_numeric_migration(self):
        self.assertEqual(self.out["markers"], [0.25, 0.25, 0.25, "error", "error", "error", "error"])
        self.assertTrue(self.out["missingMarker"])
        self.assertEqual(self.out["golden"], [legacy_tau((i + 0.01) / 1001) for i in range(1001)])
        legacy = self.out["loaded"]["ltx_published"]["values"]
        self.assertIs(legacy["sol_enabled"], True)
        self.assertIs(legacy["sol_window_enabled"], False)
        self.assertEqual(legacy["sol_min_tokens"], 0)
        self.assertEqual(legacy["sol_sink_conditioning"], "off")

    def test_l5_anomalous_layout2_tail_coercion_and_block_cache_reset(self):
        ltx = self.out["anomalous"]["ltx_shifted"]
        self.assertEqual(ltx["stamp"], 3)
        self.assertIs(ltx["values"]["quality_enhance"], False)
        self.assertIs(ltx["values"]["pinned_memory"], True)
        self.assertAlmostEqual(ltx["values"]["block_cache"], 0.03, places=6)

        h3 = self.out["anomalous"]["h3_shifted"]
        self.assertEqual(h3["stamp"], 3)
        self.assertIs(h3["values"]["quality_enhance"], False)
        self.assertIs(h3["values"]["audio_enhance"], False)
        self.assertIs(h3["values"]["pinned_memory"], False)
        self.assertAlmostEqual(h3["values"]["block_cache"], 0.03, places=6)

        unshifted = self.out["anomalous"]["h3_unshifted_high_bc"]
        self.assertEqual(unshifted["stamp"], 3)
        self.assertAlmostEqual(unshifted["values"]["block_cache"], 0.8, places=6)
        self.assertIs(unshifted["values"]["pinned_memory"], True)

    def test_l6_all_16_shipped_example_workflows_migrate_cleanly(self):
        workflows = self.out["workflows"]
        self.assertEqual(len(workflows), 16)
        shifted_files = {
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-MiniMaxH3-ref2va.json",
            "QuantFunc-MiniMaxH3-ref2va-double-sampling.json",
        }
        flex_sol = {
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": False,
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": True,
            "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": False,
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": True,
        }
        for wf_name, nodes in workflows.items():
            self.assertTrue(nodes, f"{wf_name} has no QuantFunc loader node")
            for entry in nodes:
                with self.subTest(workflow=wf_name, node_id=entry["id"]):
                    vals = entry["values"]
                    self.assertEqual(entry["stamp"], 3)
                    self.assertEqual(entry["solVersion"], 2)
                    self.assertTrue(entry["idempotent"])
                    for sw in ("quality_enhance", "audio_enhance", "pinned_memory",
                               "sol_enabled", "sol_window_enabled"):
                        if sw in vals:
                            self.assertIsInstance(vals[sw], bool, f"{wf_name}.{sw}={vals[sw]!r}")
                    if "block_cache" in vals:
                        self.assertLessEqual(vals["block_cache"], 0.5, f"{wf_name}.block_cache={vals['block_cache']!r}")
                        if wf_name in shifted_files:
                            self.assertAlmostEqual(vals["block_cache"], 0.03, places=6)
                    if wf_name in flex_sol:
                        self.assertIs(vals["sol_enabled"], flex_sol[wf_name],
                                      f"{wf_name}.sol_enabled={vals['sol_enabled']!r}")
                        self.assertAlmostEqual(vals["block_cache"], 0.0, places=6)

    def test_l7_all_16_shipped_example_workflows_use_res_multistep(self):
        wf_files = sorted((PLUGIN / "example_workflows").glob("*.json"))
        self.assertEqual(len(wf_files), 16)
        for wf_path in wf_files:
            data = json.loads(wf_path.read_text(encoding="utf-8"))
            sampler_hits = 0
            for node in data.get("nodes", []):
                ntype = node.get("type", "")
                wv = node.get("widgets_values")
                wvn = node.get("widgets_values_named")
                if ntype == "KSampler":
                    sampler_hits += 1
                    self.assertEqual(node.get("mode", 0), 0, f"{wf_path.name} node {node.get('id')} bypassed")
                    self.assertIsInstance(wv, list, f"{wf_path.name} node {node.get('id')}")
                    self.assertGreaterEqual(len(wv), 5, f"{wf_path.name} node {node.get('id')} truncated widgets_values")
                    self.assertEqual(wv[4], "res_multistep", f"{wf_path.name} node {node.get('id')}")
                    if isinstance(wvn, dict) and "sampler_name" in wvn:
                        self.assertEqual(wvn["sampler_name"], "res_multistep", f"{wf_path.name} node {node.get('id')}")
                elif ntype == "KSamplerSelect":
                    sampler_hits += 1
                    self.assertEqual(node.get("mode", 0), 0, f"{wf_path.name} node {node.get('id')} bypassed")
                    self.assertIsInstance(wv, list, f"{wf_path.name} node {node.get('id')}")
                    self.assertGreaterEqual(len(wv), 1, f"{wf_path.name} node {node.get('id')} truncated widgets_values")
                    self.assertEqual(wv[0], "res_multistep", f"{wf_path.name} node {node.get('id')}")
                    if isinstance(wvn, dict) and "sampler_name" in wvn:
                        self.assertEqual(wvn["sampler_name"], "res_multistep", f"{wf_path.name} node {node.get('id')}")
                elif ntype == "MarkdownNote":
                    note_text = json.dumps(wv) + json.dumps(wvn)
                    self.assertNotIn("euler", note_text.lower(), f"{wf_path.name} MarkdownNote still mentions euler")
            self.assertGreaterEqual(sampler_hits, 1, f"{wf_path.name} missing sampler node")


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"LOADER_LAYOUT: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
