#!/usr/bin/env python3
"""A workflow saved with an earlier loader layout loads with every value in the right widget
(value inputs first, switches last, on every QuantFunc loader).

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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _source_map as _sm  # noqa: E402
import qf_sol  # noqa: E402
from qf_sol import from_loader  # noqa: E402
LOADERS = (
    "QuantFuncLTXLoader", "QuantFuncH3Loader", "QuantFuncH3ImageLoader",
    "QuantFuncMOSSImageLoader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader",
    "QuantFuncFlux2Loader", "QuantFuncFlux3Loader", "QuantFuncQwenImageLoader",
    "QuantFuncWan22Loader", "QuantFuncScail2Loader", "QuantFuncIdeogram46Loader",
    "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
)
_LEGACY_SOL_LOADERS = set(LOADERS)
_REFS_SPEEDUP_LOADERS = {
    "QuantFuncH3Loader", "QuantFuncH3ImageLoader", "QuantFuncLTXLoader",
    "QuantFuncMOSSImageLoader", "QuantFuncQwenImage21Loader",
    "QuantFuncFlux2Loader", "QuantFuncFlux3Loader",
    "QuantFuncQwenImageLoader", "QuantFuncIdeogram46Loader",
    "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
}


_LINK_ONLY_INPUTS = {"parallel_config"}


def current_orders():
    """Each loader's widget order as its INPUT_TYPES declares it: required keys, then optional keys."""
    orders = {}
    for node in ast.walk(_sm.parse_logical_ast(PLUGIN, "__init__.py")):
        if isinstance(node, ast.ClassDef) and node.name in LOADERS:
            fn = next(m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "INPUT_TYPES")
            ret = next(n for n in ast.walk(fn) if isinstance(n, ast.Return)).value
            orders[node.name] = [k.value for part, spec in zip(ret.keys, ret.values)
                                 if isinstance(part, ast.Constant) and part.value in ("required", "optional")
                                 for k in spec.keys
                                 if k.value not in _LINK_ONLY_INPUTS]
    return orders


ORDERS = current_orders()
BOOLEANS = {"quality_enhance", "audio_enhance", "refs_speedup", "pinned_memory"}
NUMBERS = {"step_cache", "block_cache", "refine_steps"}
REFINE_TAIL = ["refine_steps", "refine_step_anchor"]

# Saved exactly as the earlier plugins saved them (Layout 1, 1-RC, 2, 3, 4), with distinct values per widget.
SAVED = {
    "ltx_published": ("QuantFuncLTXLoader",
                      ["ltx.safetensors", "ltx2", "sage", 0.7, True, 0.11, 0.22, False]),
    "ltx_rc": ("QuantFuncLTXLoader", ["ltx.safetensors", "ltx2", "sage", 0.7, "best_quality", 0.11, 0.22]),
    "ltx_v1_off_zero": ("QuantFuncLTXLoader",
                        ["ltx.safetensors", "ltx2", "auto", 0.0, False, 0.11, 0.22, True]),
    "ltx_v1_off_one": ("QuantFuncLTXLoader",
                       ["ltx.safetensors", "ltx2", "auto", 1.0, False, 0.11, 0.22, True]),
    "h3_published": ("QuantFuncH3Loader",
                     ["h3.safetensors", "minimax-h3", "flash", 0.6, True, True, 0.33, 0.44, True, False]),
    "h3_rc": ("QuantFuncH3Loader", ["h3.safetensors", "minimax-h3", "flash", 0.6, "fast", True, 0.33, 0.44, False]),
    "h3_v1_off_zero": ("QuantFuncH3Loader",
                       ["h3.safetensors", "minimax-h3", "auto", 0.0, False, False, 0.33, 0.44, False, True]),
    "krea2_rc": ("QuantFuncKrea2Loader", ["k.safetensors", "krea2", "auto", "best_quality"]),
    "qi21_rc": ("QuantFuncQwenImage21Loader", ["q.safetensors", "qwenimage21", "auto", "balanced"]),
    "ltx_layout3": ("QuantFuncLTXLoader",
                    ["ltx.safetensors", "ltx2", "auto", 1.3, 0.1, 0.8, 0, "exact_kv_and_rows", 2,
                     0.05, 0.02, True, True, False, True]),
    "h3_layout3_win_off": ("QuantFuncH3Loader",
                           ["h3.safetensors", "minimax-h3", "auto", 1.3, 0.2, 0.9, 0, "exact_kv_and_rows", 2,
                            0.05, 0.02, True, False, True, False, True]),
    "krea2_layout3": ("QuantFuncKrea2Loader",
                      ["k.safetensors", "krea2", "auto", 1.3, 0.2, 0.9, 12288, "exact_kv_and_rows", 2,
                       False, True, False, True]),
    "qi21_layout3": ("QuantFuncQwenImage21Loader",
                     ["q.safetensors", "qwenimage21", "auto", 1.3, 0.2, 0.9, 0, "exact_kv_and_rows", 2,
                      False, True, True, True]),
    "ltx_layout4": ("QuantFuncLTXLoader",
                    ["ltx.safetensors", "ltx2", "i4xi8", "quality", 0.1, 0.8, 0.05, 0.02, True, False]),
    "ltx_layout4_unmarked": ("QuantFuncLTXLoader",
                             ["ltx.safetensors", "ltx2", "int8", "balanced", 0.0, 0.9, 0.12, 0.04, False, True]),
    "h3_layout4": ("QuantFuncH3Loader",
                   ["h3.safetensors", "minimax-h3", "int8", "quality", 0.0, 0.9, 0.07, 0.04, False, True, True]),
    "h3_layout4_high_bc": ("QuantFuncH3Loader",
                           ["h3.safetensors", "minimax-h3", "auto", "balanced", 0.0, 0.9, 0.1, 0.8, True, False, True]),
    "krea2_layout4": ("QuantFuncKrea2Loader",
                      ["k.safetensors", "krea2", "fp16", "fast", 0.2, 0.9, True, False]),
    "qi21_layout4": ("QuantFuncQwenImage21Loader",
                     ["q.safetensors", "qwenimage21", "i4xi8", "off", 0.2, 0.9, True, True]),
    "h3_layout5": ("QuantFuncH3Loader",
                   ["h3.safetensors", "minimax-h3", "int8", "fast", 0.05, 0.02, True, False, True]),
    "qi21_layout5": ("QuantFuncQwenImage21Loader",
                     ["q.safetensors", "qwenimage21", "i4xi8", "off", True, True]),
    "h3img_layout5": ("QuantFuncH3ImageLoader",
                      ["h3i.safetensors", "minimax-h3-image", "auto", "off", True, True]),
    "moss_layout5": ("QuantFuncMOSSImageLoader",
                     ["moss.safetensors", "moss-image", "i4xi8", "off", False, True]),
    "krea2_layout6": ("QuantFuncKrea2Loader",
                      ["k.safetensors", "krea2", "fp16", "fast", True, False]),
    "qi21_layout6": ("QuantFuncQwenImage21Loader",
                     ["q.safetensors", "qwenimage21", "i4xi8", "off", True, True, False]),
    "h3img_layout6": ("QuantFuncH3ImageLoader",
                      ["h3i.safetensors", "minimax-h3-image", "auto", "off", True, True, False]),
    "moss_layout6": ("QuantFuncMOSSImageLoader",
                     ["moss.safetensors", "moss-image", "i4xi8", "off", False, True, True]),
    "flux2_layout6": ("QuantFuncFlux2Loader",
                      ["f2.safetensors", "flux2", "auto", "off", True, True, False]),
    "flux3_layout6": ("QuantFuncFlux3Loader",
                      ["f3.safetensors", "flux3", "int8", "balanced", True, False, False]),
    "qwenimg_layout6": ("QuantFuncQwenImageLoader",
                        ["qi.safetensors", "qwen-image", "auto", "off", True, True, False]),
    "ideo46_layout6": ("QuantFuncIdeogram46Loader",
                       ["id46.safetensors", "ideogram46", "auto", "off", True, True, False]),
    "zimg_layout6": ("QuantFuncZImageLoader",
                     ["zi.safetensors", "zimage", "auto", "off", False, True, False]),
    "fibo2_layout6": ("QuantFuncFibo2Loader",
                      ["fb2.safetensors", "fibo2", "auto", "off", True, True, False]),
}
DEFAULTS = {"pinned_memory": "DEFAULT_PINNED", "refs_speedup": False, "gpu_devices": "auto"}
WANT = {
    "ltx_published": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "sage",
                      "sol_tau": 0.7, "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": True,
                      "pinned_memory": False},
    "ltx_rc": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "sage", "sol_tau": 0.7,
               "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": True, "pinned_memory": "DEFAULT_PINNED"},
    "ltx_v1_off_zero": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "auto",
                        "sol_tau": 0.0, "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": False,
                        "pinned_memory": True},
    "ltx_v1_off_one": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "auto",
                       "sol_tau": 1.0, "step_cache": 0.11, "block_cache": 0.22, "quality_enhance": False,
                       "pinned_memory": True},
    "h3_published": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "flash",
                     "sol_tau": 0.6, "step_cache": 0.33, "block_cache": 0.44, "quality_enhance": True,
                     "audio_enhance": True, "pinned_memory": False},
    "h3_rc": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "flash",
              "sol_tau": 0.6, "step_cache": 0.33, "block_cache": 0.44, "quality_enhance": False, "audio_enhance": True,
              "pinned_memory": "DEFAULT_PINNED"},
    "h3_v1_off_zero": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "auto",
                       "sol_tau": 0.0, "step_cache": 0.33, "block_cache": 0.44, "quality_enhance": False,
                       "audio_enhance": False, "pinned_memory": True},
    "krea2_rc": {"transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "auto",
                 "quality_enhance": True, "pinned_memory": "DEFAULT_PINNED"},
    "qi21_rc": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "auto",
                "quality_enhance": False, "pinned_memory": "DEFAULT_PINNED"},
    "ltx_layout3": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "auto",
                    "sparse_attn": "balanced",
                    "step_cache": 0.05, "block_cache": 0.02, "quality_enhance": False, "pinned_memory": True},
    "h3_layout3_win_off": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "auto",
                           "sparse_attn": "balanced",
                           "step_cache": 0.05, "block_cache": 0.02, "quality_enhance": True,
                           "audio_enhance": False, "pinned_memory": True},
    "krea2_layout3": {"transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "auto",
                      "sparse_attn": "off",
                      "quality_enhance": False, "pinned_memory": True},
    "qi21_layout3": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "auto",
                     "sparse_attn": "off",
                     "quality_enhance": True, "pinned_memory": True},
    "ltx_layout4": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "i4xi8",
                    "sparse_attn": "quality", "step_cache": 0.05, "block_cache": 0.02,
                    "quality_enhance": True, "pinned_memory": False},
    "ltx_layout4_unmarked": {"transformer": "ltx.safetensors", "model_config": "ltx2", "attention_backend": "int8",
                             "step_cache": 0.12, "block_cache": 0.04, "sparse_attn": "balanced",
                             "quality_enhance": False, "pinned_memory": True},
    "h3_layout4": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "int8",
                   "step_cache": 0.07, "block_cache": 0.04, "sparse_attn": "quality",
                   "quality_enhance": False, "audio_enhance": True, "pinned_memory": True},
    "h3_layout4_high_bc": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "auto",
                           "sparse_attn": "balanced", "step_cache": 0.1, "block_cache": 0.8,
                           "quality_enhance": True, "audio_enhance": False, "pinned_memory": True},
    "krea2_layout4": {"transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "fp16",
                      "sparse_attn": "fast", "quality_enhance": True, "pinned_memory": False},
    "qi21_layout4": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "i4xi8",
                     "sparse_attn": "off", "quality_enhance": True, "pinned_memory": True},
    "h3_layout5": {"transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "int8",
                   "step_cache": 0.05, "block_cache": 0.02, "sparse_attn": "fast",
                   "quality_enhance": True, "audio_enhance": False, "refs_speedup": False, "pinned_memory": True},
    "qi21_layout5": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "i4xi8",
                     "sparse_attn": "off", "quality_enhance": True, "refs_speedup": False, "pinned_memory": True},
    "h3img_layout5": {"transformer": "h3i.safetensors", "model_config": "minimax-h3-image", "attention_backend": "auto",
                      "sparse_attn": "off", "quality_enhance": True, "refs_speedup": False, "pinned_memory": True},
    "moss_layout5": {"transformer": "moss.safetensors", "model_config": "moss-image", "attention_backend": "i4xi8",
                     "sparse_attn": "off", "quality_enhance": False, "refs_speedup": False, "pinned_memory": True},
    "krea2_layout6": {"transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "fp16",
                      "sparse_attn": "fast", "quality_enhance": True, "pinned_memory": False},
    "qi21_layout6": {"transformer": "q.safetensors", "model_config": "qwenimage21", "attention_backend": "i4xi8",
                     "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
    "h3img_layout6": {"transformer": "h3i.safetensors", "model_config": "minimax-h3-image", "attention_backend": "auto",
                      "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
    "moss_layout6": {"transformer": "moss.safetensors", "model_config": "moss-image", "attention_backend": "i4xi8",
                     "sparse_attn": "off", "quality_enhance": False, "refs_speedup": True, "pinned_memory": True},
    "flux2_layout6": {"transformer": "f2.safetensors", "model_config": "flux2", "attention_backend": "auto",
                      "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
    "flux3_layout6": {"transformer": "f3.safetensors", "model_config": "flux3", "attention_backend": "int8",
                      "sparse_attn": "balanced", "quality_enhance": True, "refs_speedup": False, "pinned_memory": False},
    "qwenimg_layout6": {"transformer": "qi.safetensors", "model_config": "qwen-image", "attention_backend": "auto",
                        "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
    "ideo46_layout6": {"transformer": "id46.safetensors", "model_config": "ideogram46", "attention_backend": "auto",
                       "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
    "zimg_layout6": {"transformer": "zi.safetensors", "model_config": "zimage", "attention_backend": "auto",
                     "sparse_attn": "off", "quality_enhance": False, "refs_speedup": True, "pinned_memory": False},
    "fibo2_layout6": {"transformer": "fb2.safetensors", "model_config": "fibo2", "attention_backend": "auto",
                      "sparse_attn": "off", "quality_enhance": True, "refs_speedup": True, "pinned_memory": False},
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
for label, want in WANT.items():
    want.setdefault("step_cache", "DEFAULT_step_cache")
    want.setdefault("block_cache", "DEFAULT_block_cache")
    if SAVED[label][0] in _REFS_SPEEDUP_LOADERS:
        want.setdefault("refs_speedup", False)
    _cls_name = SAVED[label][0]
    _is_moss = _cls_name == "QuantFuncMOSSImageLoader"
    _is_h3_video = _cls_name == "QuantFuncH3Loader"
    want.setdefault("refine_steps", 1 if _is_moss else (2 if _is_h3_video else 0))
    want.setdefault("refine_step_anchor", "first" if _is_moss else "auto")
    want.setdefault("gpu_devices", "auto")
    if any(tok in label for tok in ("_layout3", "_layout4", "_layout5", "_layout6")):
        continue
    raw_tau = want.pop("sol_tau", None)
    opt = from_loader(sol_tau=raw_tau)
    want.update(sparse_attn="balanced" if opt.enabled else "off")

_APP_STUB = "export const app = { extensions: [], registerExtension(e) { this.extensions.push(e); } };\n"
_DRIVER = """const { app } = await import("./scripts/app.js");
const layoutMod = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");
const { remappedValues } = layoutMod;
const ORDERS = %s, SAVED = %s, DEFAULTS = %s;
const out = { remapped: {}, loaded: {}, stamped: {}, stampedSol: {}, untouched: {}, hasLegacyTau: "legacyTau" in layoutMod };
// the loader node as the frontend builds it: one widget per input, the API key row (never saved) above the switches
function widgets(cls) {
  const isVideo = cls === "QuantFuncLTXLoader" || cls === "QuantFuncH3Loader";
  const isMoss = cls === "QuantFuncMOSSImageLoader";
  const isH3Video = cls === "QuantFuncH3Loader";
  const ws = ORDERS[cls].map(name => ({
    name,
    value: name === "sparse_attn" ? (isVideo ? "balanced" : "off")
      : name === "refine_steps" ? (isMoss ? 1 : (isH3Video ? 2 : 0))
      : name === "refine_step_anchor" ? (isMoss ? "first" : "auto")
      : name === "gpu_devices" ? "auto"
      : (DEFAULTS[name] ?? "DEFAULT_" + name),
  }));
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
  const props = label.endsWith("layout2") ? { qf_layout: 2 }
    : (label.endsWith("_layout3") || label.includes("_layout3_")) ? { qf_layout: 3, qf_sol_version: 2 }
    : (label.endsWith("_layout4") || label.includes("_layout4_high")) ? { qf_layout: 4, qf_sol_version: 3 }
    : label.endsWith("_layout5") ? { qf_layout: 5, qf_sol_version: 3 }
    : label.endsWith("_layout6") ? { qf_layout: 6, qf_sol_version: 3 } : {};
  const original = { widgets_values: saved, properties: props };
  const before = JSON.stringify(original);
  types[cls].prototype.configure.call(node, original);
  const info = types[cls].got.at(-1), got = info.widgets_values;
  out.loaded[label] = { values: values(cls, ws, got), length: got.length, stamp: node.properties.qf_layout,
    propSolVersion: node.properties.qf_sol_version ?? null,
    named: info.widgets_values_named, version: info.properties.qf_sol_version, inputUnchanged: before === JSON.stringify(original) };
  types[cls].prototype.configure.call(node, info);
  if (JSON.stringify(types[cls].got.at(-1)) !== JSON.stringify(info)) throw Error("Migration is not idempotent for " + label);
}
// L2: saved by name, in any order (including Layout 4 named maps carrying sol_start_percent/sol_end_percent)
const byName = { widgets_values: [], widgets_values_named: { block_cache: 0.5, transformer: "n.safetensors",
                  quality_enhance: true, sol_tau: 0.9 } };
out.named = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), byName);
const namedL4 = {
  properties: { qf_layout: 4, qf_sol_version: 3 },
  widgets_values: [],
  widgets_values_named: { transformer: "n.safetensors", model_config: "ltx2", attention_backend: "i4xi8",
    sparse_attn: "fast", sol_start_percent: 0.1, sol_end_percent: 0.8, step_cache: 0.2, block_cache: 0.05,
    quality_enhance: true, pinned_memory: false },
};
out.namedL4 = values("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
  remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), namedL4));
// L3: Layout 12 marked + unmarked currentShape + v3 quality/fast idempotency + Layout 7/8/9/10/11 -> 12 migration
const current = ORDERS.QuantFuncLTXLoader.map(n => (%s.includes(n) ? false : n === "refine_steps" ? 1 : %s.includes(n) ? 0.5 : n === "gpu_devices" ? "auto" : "x"));
current[ORDERS.QuantFuncLTXLoader.indexOf("sparse_attn")] = "quality";
out.untouched.marked = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
                                      { widgets_values: current, properties: { qf_layout: 12, qf_sol_version: 3 } });
out.untouched.currentShape = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
                                            { widgets_values: current, properties: {} });
// Krea2 Layout 7 shares 8-slot [str,str,str,str,num,num,bool,bool] shape with Layout 4; Branch 2 qf_layout===7 must win!
{
  const kreaL7 = ["k.safetensors", "krea2", "fp16", "fast", 0.05, 0.03, true, false];
  out.krea2Layout7 = {};
  for (const [tag, props] of [["withSolVer", { qf_layout: 7, qf_sol_version: 3 }], ["layoutOnly", { qf_layout: 7 }]]) {
    const ws = widgets("QuantFuncKrea2Loader");
    const n = { comfyClass: "QuantFuncKrea2Loader", widgets: ws, properties: {} };
    types.QuantFuncKrea2Loader.prototype.configure.call(n, { widgets_values: kreaL7, properties: props });
    const i1 = types.QuantFuncKrea2Loader.got.at(-1);
    types.QuantFuncKrea2Loader.prototype.configure.call(n, i1);
    const i2 = types.QuantFuncKrea2Loader.got.at(-1);
    out.krea2Layout7[tag] = {
      values: values("QuantFuncKrea2Loader", ws, i1.widgets_values),
      stamp: n.properties.qf_layout,
      solVersion: i1.properties.qf_sol_version,
      idempotent: JSON.stringify(i1) === JSON.stringify(i2),
    };
  }
  // Krea2 unmarked Layout 4 (qf_layout: 0) must still match Layout 4 (NOT Layout 7)
  const kreaL4Unmarked = ["k.safetensors", "krea2", "fp16", "fast", 0.2, 0.9, true, false];
  const ws4 = widgets("QuantFuncKrea2Loader");
  const n4 = { comfyClass: "QuantFuncKrea2Loader", widgets: ws4, properties: {} };
  types.QuantFuncKrea2Loader.prototype.configure.call(n4, { widgets_values: kreaL4Unmarked, properties: {} });
  const i4 = types.QuantFuncKrea2Loader.got.at(-1);
  out.krea2UnmarkedLayout4 = {
    values: values("QuantFuncKrea2Loader", ws4, i4.widgets_values),
    stamp: n4.properties.qf_layout,
  };
}
// All 13 loaders Layout 7 -> Layout 12 migration (appending 2-widget refine defaults + gpu_devices; MOSS gets 5.0/first)
const historicalL7Order = (cls) => ORDERS[cls].filter(n => n !== "gpu_devices" && n !== "refine_steps" && n !== "refine_step_anchor" && !(cls === "QuantFuncLTXLoader" && n === "refs_speedup"));
out.layout7All = {};
for (const cls of Object.keys(ORDERS)) {
  const ws = widgets(cls);
  const l7Order = historicalL7Order(cls);
  const l7Vals = l7Order.map(name => (
    name === "transformer" ? cls + ".safetensors"
      : name === "model_config" ? "cfg"
      : name === "attention_backend" ? "int8"
      : name === "sparse_attn" ? "fast"
      : name === "step_cache" ? 0.05
      : name === "block_cache" ? 0.03
      : name === "quality_enhance" ? true
      : name === "audio_enhance" ? false
      : name === "refs_speedup" ? true
      : false
  ));
  const n = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n, { widgets_values: l7Vals, properties: { qf_layout: 7, qf_sol_version: 3 } });
  const i1 = types[cls].got.at(-1);
  types[cls].prototype.configure.call(n, i1);
  const i2 = types[cls].got.at(-1);
  out.layout7All[cls] = {
    values: values(cls, ws, i1.widgets_values),
    stamp: n.properties.qf_layout,
    idempotent: JSON.stringify(i1) === JSON.stringify(i2),
  };
}
// All 13 loaders Layout 8 -> Layout 10 migration (drops refine_algo & refine_step_pct, converts pct -> integer steps)
out.layout8All = {};
for (const cls of Object.keys(ORDERS)) {
  const ws = widgets(cls);
  const l7Order = historicalL7Order(cls);
  const isMoss = cls === "QuantFuncMOSSImageLoader";
  const l7Vals = l7Order.map(name => (
    name === "transformer" ? cls + ".safetensors"
      : name === "model_config" ? "cfg"
      : name === "attention_backend" ? "int8"
      : name === "sparse_attn" ? "fast"
      : name === "step_cache" ? 0.05
      : name === "block_cache" ? 0.03
      : name === "quality_enhance" ? true
      : name === "audio_enhance" ? false
      : name === "refs_speedup" ? true
      : false
  ));
  const l8Vals = [...l7Vals, isMoss ? 12.5 : 25.0, isMoss ? "int8convrot" : "2xq4", "last"];
  const staleInputs = [
    { name: "parallel_config", type: "QF_PARALLEL_CONFIG", link: null },
    { name: "refine_algo", type: "COMBO", link: null },
    { name: "refine_step_pct", type: "FLOAT", link: null },
  ];
  const n = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n, {
    inputs: staleInputs,
    widgets_values: l8Vals,
    properties: { qf_layout: 8, qf_sol_version: 3 },
  });
  const i1 = types[cls].got.at(-1);
  types[cls].prototype.configure.call(n, i1);
  const i2 = types[cls].got.at(-1);
  // Unmarked Layout 8 (savedLayout === 0) must also migrate cleanly
  const nUnm = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(nUnm, {
    inputs: staleInputs,
    widgets_values: l8Vals,
    properties: {},
  });
  const iUnm = types[cls].got.at(-1);
  out.layout8All[cls] = {
    values: values(cls, ws, i1.widgets_values),
    named: i1.widgets_values_named,
    inputNames: (i1.inputs ?? []).map(s => s.name),
    stamp: n.properties.qf_layout,
    idempotent: JSON.stringify(i1) === JSON.stringify(i2),
    unmarkedValues: values(cls, ws, iUnm.widgets_values),
    unmarkedStamp: nUnm.properties.qf_layout,
  };
}
// All 13 loaders Layout 9 -> Layout 10 migration (converts refine_step_pct -> integer refine_steps, drops stale slot)
out.layout9All = {};
for (const cls of Object.keys(ORDERS)) {
  const ws = widgets(cls);
  const l7Order = historicalL7Order(cls);
  const isMoss = cls === "QuantFuncMOSSImageLoader";
  const l7Vals = l7Order.map(name => (
    name === "transformer" ? cls + ".safetensors"
      : name === "model_config" ? "cfg"
      : name === "attention_backend" ? "int8"
      : name === "sparse_attn" ? "fast"
      : name === "step_cache" ? 0.05
      : name === "block_cache" ? 0.03
      : name === "quality_enhance" ? true
      : name === "audio_enhance" ? false
      : name === "refs_speedup" ? true
      : false
  ));
  const l9Vals = [...l7Vals, isMoss ? 5.0 : 50.0, isMoss ? "first" : "last"];
  const staleInputs = [
    { name: "parallel_config", type: "QF_PARALLEL_CONFIG", link: null },
    { name: "refine_step_pct", type: "FLOAT", link: null },
  ];
  const n = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n, {
    inputs: staleInputs,
    widgets_values: l9Vals,
    properties: { qf_layout: 9, qf_sol_version: 3 },
  });
  const i1 = types[cls].got.at(-1);
  types[cls].prototype.configure.call(n, i1);
  const i2 = types[cls].got.at(-1);
  // Explicit 0.0 in Layout 9 must migrate to refine_steps = 0 (including MOSS, never reset to default 1)
  const nZero = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(nZero, {
    widgets_values: [...l7Vals, 0.0, isMoss ? "first" : "auto"],
    properties: { qf_layout: 9, qf_sol_version: 3 },
  });
  const iZero = types[cls].got.at(-1);
  out.layout9All[cls] = {
    values: values(cls, ws, i1.widgets_values),
    named: i1.widgets_values_named,
    inputNames: (i1.inputs ?? []).map(s => s.name),
    stamp: n.properties.qf_layout,
    idempotent: JSON.stringify(i1) === JSON.stringify(i2),
    zeroValues: values(cls, ws, iZero.widgets_values),
    zeroStamp: nZero.properties.qf_layout,
  };
}
// Named-map Layout 9 -> 10 conversion edge cases (small pct -> 1, MOSS 50pct -> 2, non-MOSS 100pct -> 6)
out.layout9Named = {};
for (const [tag, cls, pct, anchor] of [
  ["h3_zero", "QuantFuncH3Loader", 0.0, "auto"],
  ["h3_small", "QuantFuncH3Loader", 1.0, "last"],
  ["h3_34", "QuantFuncH3Loader", 34.0, "last"],
  ["h3_100", "QuantFuncH3Loader", 100.0, "first"],
  ["moss_5", "QuantFuncMOSSImageLoader", 5.0, "first"],
  ["moss_0", "QuantFuncMOSSImageLoader", 0.0, "first"],
  ["moss_50", "QuantFuncMOSSImageLoader", 50.0, "first"],
  ["moss_100", "QuantFuncMOSSImageLoader", 100.0, "last"],
]) {
  const ws = widgets(cls);
  const n = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n, {
    widgets_values: [],
    widgets_values_named: {
      transformer: cls + ".safetensors", model_config: "cfg", attention_backend: "int8",
      sparse_attn: "off", step_cache: 0.0, block_cache: 0.0, quality_enhance: true, pinned_memory: false,
      refine_step_pct: pct, refine_step_anchor: anchor,
    },
    properties: { qf_layout: 9, qf_sol_version: 3 },
  });
  const i1 = types[cls].got.at(-1);
  out.layout9Named[tag] = { values: values(cls, ws, i1.widgets_values), named: i1.widgets_values_named, stamp: n.properties.qf_layout };
}
const h3Current = ["h3.safetensors", "minimax-h3", "int8", "fast", 0.05, 0.02, true, false, true, false];
{
  const ws = widgets("QuantFuncH3Loader");
  const n = { comfyClass: "QuantFuncH3Loader", widgets: ws, properties: {} };
  types.QuantFuncH3Loader.prototype.configure.call(n, { widgets_values: h3Current, properties: {} });
  const i1 = types.QuantFuncH3Loader.got.at(-1);
  out.h3UnmarkedLayout6 = {
    values: values("QuantFuncH3Loader", ws, i1.widgets_values),
    stamp: n.properties.qf_layout,
    solVersion: i1.properties.qf_sol_version,
  };
}
// All 13 loaders Layout 11 -> Layout 12 & 12 non-LTX Layout 10 -> Layout 12 & savedLayout===0 fallback
out.layout11All = {};
for (const cls of Object.keys(ORDERS)) {
  const ws = widgets(cls);
  const l11Order = ORDERS[cls].filter(n => n !== "gpu_devices");
  const isMoss = cls === "QuantFuncMOSSImageLoader";
  const isH3Video = cls === "QuantFuncH3Loader";
  const l11Vals = l11Order.map(name => (
    name === "transformer" ? cls + ".safetensors"
      : name === "model_config" ? "cfg"
      : name === "attention_backend" ? "int8"
      : name === "sparse_attn" ? "fast"
      : name === "step_cache" ? 0.05
      : name === "block_cache" ? 0.03
      : name === "quality_enhance" ? true
      : name === "audio_enhance" ? false
      : name === "refs_speedup" ? true
      : name === "pinned_memory" ? false
      : name === "refine_steps" ? (isMoss ? 1 : (isH3Video ? 2 : 0))
      : (isMoss ? "first" : "auto")
  ));
  const n11 = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n11, { widgets_values: l11Vals, properties: { qf_layout: 11, qf_sol_version: 3 } });
  const i11 = types[cls].got.at(-1);
  types[cls].prototype.configure.call(n11, i11);
  const i11b = types[cls].got.at(-1);
  const n0 = { comfyClass: cls, widgets: ws, properties: {} };
  types[cls].prototype.configure.call(n0, { widgets_values: l11Vals, properties: {} });
  const i0 = types[cls].got.at(-1);
  let l10Entry = null;
  if (cls !== "QuantFuncLTXLoader") {
    const n10 = { comfyClass: cls, widgets: ws, properties: {} };
    types[cls].prototype.configure.call(n10, { widgets_values: l11Vals, properties: { qf_layout: 10, qf_sol_version: 3 } });
    const i10 = types[cls].got.at(-1);
    l10Entry = { values: values(cls, ws, i10.widgets_values), stamp: n10.properties.qf_layout };
  }
  out.layout11All[cls] = {
    values: values(cls, ws, i11.widgets_values),
    stamp: n11.properties.qf_layout,
    idempotent: JSON.stringify(i11) === JSON.stringify(i11b),
    zeroValues: values(cls, ws, i0.widgets_values),
    zeroStamp: n0.properties.qf_layout,
    layout10: l10Entry,
  };
}
const fastValues = current.slice();
fastValues[ORDERS.QuantFuncLTXLoader.indexOf("sparse_attn")] = "fast";
out.layout6 = {};
for (const [k, vals] of [["quality", current], ["fast", fastValues]]) {
  const ws = widgets("QuantFuncLTXLoader");
  const n = { comfyClass: "QuantFuncLTXLoader", widgets: ws, properties: {} };
  types.QuantFuncLTXLoader.prototype.configure.call(n, { widgets_values: vals, properties: { qf_layout: 12, qf_sol_version: 3 } });
  const i1 = types.QuantFuncLTXLoader.got.at(-1);
  types.QuantFuncLTXLoader.prototype.configure.call(n, i1);
  const i2 = types.QuantFuncLTXLoader.got.at(-1);
  out.layout6[k] = {
    sparse_attn: values("QuantFuncLTXLoader", ws, i1.widgets_values).sparse_attn,
    stamp: n.properties.qf_layout,
    propSolVersion: n.properties.qf_sol_version,
    infoSolVersion: i1.properties.qf_sol_version,
    idempotent: JSON.stringify(i1) === JSON.stringify(i2),
  };
}
try { remappedValues("QuantFuncH3Loader", widgets("QuantFuncH3Loader"),
  { widgets_values: ["h3.safetensors", "minimax-h3"], properties: {} }); out.untouched.unknownShape = false; }
catch { out.untouched.unknownShape = true; }
out.untouched.otherNode = remappedValues("KSampler", [{ name: "seed", value: 1 }], { widgets_values: [5] });
const k = { comfyClass: "KSampler", widgets: [], properties: {} };
types.KSampler.prototype.configure.call(k, { widgets_values: [5], properties: {} });
out.untouched.otherNodeStamp = k.properties.qf_layout ?? null;
out.untouched.otherNodeGot = types.KSampler.got.at(-1).widgets_values;
out.current = current;
out.markers = [];
for (const [prop, widget] of [[2, undefined], [undefined, 2], [2, 2], [3, undefined], [undefined, 3], [3, 3], [1, 2], [2, 1], [3, 2], [2, 3], [4, undefined]]) {
  try {
    const got = remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), {
      properties: { qf_sol_version: prop },
      widgets_values_named: { sol_version: widget, sol_enabled: true, sparse_attn: "quality" },
    });
    out.markers.push(values("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"), got).sparse_attn);
  } catch { out.markers.push("error"); }
}
out.missingMarker = false;
try { remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
  { widgets_values_named: { sol_tau: 0.25, sol_enabled: true } }); }
catch { out.missingMarker = true; }
out.missingMarkerMixedSparse = false;
try { remappedValues("QuantFuncLTXLoader", widgets("QuantFuncLTXLoader"),
  { widgets_values_named: { sparse_attn: "balanced", sol_enabled: true } }); }
catch { out.missingMarkerMixedSparse = true; }
// L4
for (const cls of [...Object.keys(ORDERS), "KSampler"]) {
  const n = { comfyClass: cls, properties: {} };
  for (const e of app.extensions) e.nodeCreated?.(n);
  out.stamped[cls] = n.properties.qf_layout ?? null;
  out.stampedSol[cls] = n.properties.qf_sol_version ?? null;
}
// L5: anomalous qf_layout: 2 shifted tails + block_cache=0.9 reset vs normal unshifted layout 2 preservation
function realWidgets(cls) {
  const isVideo = cls === "QuantFuncLTXLoader" || cls === "QuantFuncH3Loader";
  const isMoss = cls === "QuantFuncMOSSImageLoader";
  const isH3Video = cls === "QuantFuncH3Loader";
  const ws = ORDERS[cls].map(name => ({
    name,
    value: name === "sparse_attn" ? (isVideo ? "balanced" : "off")
      : name === "refine_steps" ? (isMoss ? 1 : (isH3Video ? 2 : 0))
      : name === "refine_step_anchor" ? (isMoss ? "first" : "auto")
      : name === "gpu_devices" ? "auto"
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
  out.anomalous[label] = {
    values: values(cls, ws, info.widgets_values),
    stamp: node.properties.qf_layout,
    solVersion: info.properties.qf_sol_version,
  };
}
{
  const ws = realWidgets("QuantFuncLTXLoader").map(w => w.name === "pinned_memory" ? { name: "pinned_memory" } : w);
  const node = { comfyClass: "QuantFuncLTXLoader", widgets: ws, properties: {} };
  types.QuantFuncLTXLoader.prototype.configure.call(node, {
    widgets_values: anomalousCases.ltx_shifted[1],
    properties: { qf_layout: 2 },
  });
  out.anomalous.ltx_shifted_no_widget_default = {
    values: values("QuantFuncLTXLoader", ws, types.QuantFuncLTXLoader.got.at(-1).widgets_values),
  };
}
// L6: all 20 real shipped example_workflows/*.json migrated end-to-end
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
// L7: info.inputs strips unlinked removed legacy widget slots while preserving current, custom, and linked slots
out.legacyInputs = {};
{
  const ws = realWidgets("QuantFuncLTXLoader");
  const node = { comfyClass: "QuantFuncLTXLoader", widgets: ws, properties: {} };
  const origInputs = [
    { name: "transformer", type: "COMBO", link: null },
    { name: "model_config", type: "COMBO", link: null },
    { name: "attention_backend", type: "COMBO", link: null },
    { name: "sparse_attn", type: "COMBO", link: null },
    { name: "sol_start_percent", type: "FLOAT", widget: { name: "sol_start_percent" }, link: null },
    { name: "sol_end_percent", type: "FLOAT", widget: { name: "sol_end_percent" }, link: null },
    { name: "sol_tau", type: "FLOAT", widget: { name: "sol_tau" }, link: 42 },
    { name: "step_cache", type: "FLOAT", link: 0 },
    { name: "block_cache", type: "FLOAT", link: null },
    { name: "quality_enhance", type: "BOOLEAN", link: null },
    { name: "pinned_memory", type: "BOOLEAN", link: null },
    { name: "custom_extra", type: "STRING", link: null },
  ];
  const orig = {
    properties: { qf_layout: 4, qf_sol_version: 3 },
    inputs: origInputs,
    widgets_values: ["ltx.safetensors", "ltx2", "auto", "quality", 0.1, 0.8, 0.05, 0.02, true, false],
  };
  const before = JSON.stringify(orig);
  types.QuantFuncLTXLoader.prototype.configure.call(node, orig);
  const info1 = types.QuantFuncLTXLoader.got.at(-1);
  types.QuantFuncLTXLoader.prototype.configure.call(node, info1);
  const info2 = types.QuantFuncLTXLoader.got.at(-1);
  out.legacyInputs.ltxLayout4 = {
    names: info1.inputs.map(s => s.name),
    links: Object.fromEntries(info1.inputs.map(s => [s.name, s.link])),
    inputUnchanged: before === JSON.stringify(orig),
    idempotent: JSON.stringify(info1) === JSON.stringify(info2),
    sparse_attn: values("QuantFuncLTXLoader", ws, info1.widgets_values).sparse_attn,
  };
}
{
  const ws = realWidgets("QuantFuncH3Loader");
  const node = { comfyClass: "QuantFuncH3Loader", widgets: ws, properties: {} };
  const orig = {
    properties: { qf_layout: 3, qf_sol_version: 2 },
    inputs: [
      { name: "transformer", type: "COMBO", link: null },
      { name: "sol_tau", type: "FLOAT", link: null },
      { name: "sol_start_percent", type: "FLOAT", link: null },
      { name: "sol_end_percent", type: "FLOAT", link: 7 },
      { name: "sol_min_tokens", type: "INT", link: null },
      { name: "sol_sink_conditioning", type: "STRING", link: null },
      { name: "sol_version", type: "INT", link: null },
      { name: "sol_enabled", type: "BOOLEAN", link: null },
      { name: "sol_window_enabled", type: "BOOLEAN", link: null },
      { name: "quality", type: "STRING", link: null },
      { name: "allow_partial_denoise", type: "BOOLEAN", link: null },
      { name: "audio_enhance", type: "BOOLEAN", link: null },
      { name: "pinned_memory", type: "BOOLEAN", link: null },
    ],
    widgets_values: ["h3.safetensors", "minimax-h3", "auto", 1.3, 0.2, 0.9, 0, "exact_kv_and_rows", 2,
                     0.05, 0.02, true, false, true, false, true],
  };
  types.QuantFuncH3Loader.prototype.configure.call(node, orig);
  const info1 = types.QuantFuncH3Loader.got.at(-1);
  out.legacyInputs.h3Layout3 = {
    names: info1.inputs.map(s => s.name),
    links: Object.fromEntries(info1.inputs.map(s => [s.name, s.link])),
    sparse_attn: values("QuantFuncH3Loader", ws, info1.widgets_values).sparse_attn,
  };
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
            _vsr_non_dit_wfs = {
                "QuantFunc-PSSR-VideoUpscale.json",
                "QuantFunc-Upscale-SeedVR2-4K.json",
                "QuantFunc-Upscale-RelayVSR-4K.json",
                "QuantFunc-Upscale-FlashVSR-4K.json",
                "QuantFunc-Kandinsky-ImageSR-2.0.json",
                "QuantFunc-Kandinsky-ImageSR-2.0-Flash.json",
                "QuantFunc-Kandinsky-6.0-VSR-2.0.json",
            }
            for wf in sorted((PLUGIN / "example_workflows").glob("*.json")):
                doc = json.loads(wf.read_text(encoding="utf-8"))
                loader_entries = [
                    {"id": n.get("id"), "type": n.get("type"), "properties": n.get("properties", {}),
                     "widgets_values": n.get("widgets_values")}
                    for n in doc.get("nodes", [])
                    if n.get("type") in LOADERS
                ]
                if loader_entries or wf.name not in _vsr_non_dit_wfs:
                    wf_data[wf.name] = loader_entries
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
            self.assertEqual(order[-1], "gpu_devices", cls)
            if cls == "QuantFuncLTXLoader":
                # Append-only v0.0.25 schema lock: refs_speedup then gpu_devices at tail after REFINE_TAIL
                self.assertEqual(order[-4:], REFINE_TAIL + ["refs_speedup", "gpu_devices"], cls)
                main_order = order[:-4]
            else:
                self.assertEqual(order[-3:], REFINE_TAIL + ["gpu_devices"], cls)
                main_order = order[:-3]
            self.assertEqual(main_order[-1], "pinned_memory", cls)
            kinds = ["switch" if n in BOOLEANS else "value" for n in main_order]
            self.assertEqual(kinds, sorted(kinds, key=lambda k: k == "switch"), cls)
            self.assertNotIn("allow_partial_denoise", order, cls)
            self.assertNotIn("sol_start_percent", order, cls)
            self.assertNotIn("sol_end_percent", order, cls)
            self.assertNotIn("refine_algo", order, cls)
            self.assertNotIn("refine_step_pct", order, cls)
            self.assertIn("refine_steps", order, cls)
            self.assertIn("sparse_attn", order, cls)

    def test_l1_every_earlier_saved_order_loads_by_name(self):
        for label, want in WANT.items():
            with self.subTest(label):
                cls = SAVED[label][0]
                got = self.out["loaded"][label]
                self.assertEqual(got["values"], want)
                self.assertEqual(got["length"], len(ORDERS[cls]))
                self.assertEqual(got.get("stamp"), 12)
                self.assertEqual(got.get("propSolVersion"), 3)
                self.assertEqual(got["named"], want)
                self.assertEqual(got["version"], 3)
                self.assertTrue(got["inputUnchanged"])
                self.assertNotIn("api_key", got["named"])
                self.assertNotIn("sol_start_percent", got["named"])
                self.assertNotIn("sol_end_percent", got["named"])
                self.assertNotIn("refine_algo", got["named"])
                self.assertNotIn("refine_step_pct", got["named"])

    def test_l2_a_node_saved_by_name_is_placed_by_name(self):
        self.assertIsNotNone(self.out["named"])
        by_name = dict(zip(ORDERS["QuantFuncLTXLoader"], self.out["named"]))
        self.assertEqual(by_name["transformer"], "n.safetensors")
        self.assertEqual(by_name["sparse_attn"], "balanced")
        self.assertNotIn("sol_start_percent", by_name)
        self.assertNotIn("sol_end_percent", by_name)
        self.assertEqual(by_name["block_cache"], 0.5)
        self.assertIs(by_name["quality_enhance"], True)
        self.assertEqual(by_name["step_cache"], "DEFAULT_step_cache")
        self.assertEqual(self.out["namedL4"], {
            "transformer": "n.safetensors", "model_config": "ltx2", "attention_backend": "i4xi8",
            "step_cache": 0.2, "block_cache": 0.05, "sparse_attn": "fast",
            "quality_enhance": True, "refs_speedup": False, "pinned_memory": False,
            "refine_steps": 0, "refine_step_anchor": "auto", "gpu_devices": "auto",
        })

    def test_l3_nothing_else_is_remapped(self):
        self.assertEqual(self.out["untouched"], {"marked": self.out["current"], "currentShape": self.out["current"], "unknownShape": True,
                                                 "otherNode": None, "otherNodeStamp": None, "otherNodeGot": [5]})
        for profile in ("quality", "fast"):
            entry = self.out["layout6"][profile]
            self.assertEqual(entry["sparse_attn"], profile)
            self.assertEqual(entry["stamp"], 12)
            self.assertEqual(entry["propSolVersion"], 3)
            self.assertEqual(entry["infoSolVersion"], 3)
            self.assertTrue(entry["idempotent"])
        for tag in ("withSolVer", "layoutOnly"):
            krea_l7 = self.out["krea2Layout7"][tag]
            self.assertEqual(krea_l7["stamp"], 12)
            self.assertEqual(krea_l7["solVersion"], 3)
            self.assertTrue(krea_l7["idempotent"])
            self.assertEqual(krea_l7["values"], {
                "transformer": "k.safetensors", "model_config": "krea2", "attention_backend": "fp16",
                "step_cache": 0.05, "block_cache": 0.03, "sparse_attn": "fast",
                "quality_enhance": True, "pinned_memory": False,
                "refine_steps": 0, "refine_step_anchor": "auto", "gpu_devices": "auto",
            })
        krea_l4_unm = self.out["krea2UnmarkedLayout4"]
        self.assertEqual(krea_l4_unm["stamp"], 12)
        self.assertEqual(krea_l4_unm["values"]["step_cache"], "DEFAULT_step_cache")
        self.assertEqual(krea_l4_unm["values"]["block_cache"], "DEFAULT_block_cache")
        self.assertEqual(krea_l4_unm["values"]["refine_steps"], 0)
        self.assertEqual(krea_l4_unm["values"]["gpu_devices"], "auto")
        for cls, l7_entry in self.out["layout7All"].items():
            with self.subTest(layout7_to_12=cls):
                is_moss = cls == "QuantFuncMOSSImageLoader"
                is_h3_video = cls == "QuantFuncH3Loader"
                self.assertEqual(l7_entry["stamp"], 12)
                self.assertTrue(l7_entry["idempotent"])
                self.assertEqual(l7_entry["values"]["step_cache"], 0.05)
                self.assertEqual(l7_entry["values"]["block_cache"], 0.03)
                self.assertEqual(l7_entry["values"]["refine_steps"], 1 if is_moss else (2 if is_h3_video else 0))
                self.assertNotIn("refine_algo", l7_entry["values"])
                self.assertNotIn("refine_step_pct", l7_entry["values"])
                self.assertEqual(l7_entry["values"]["refine_step_anchor"], "first" if is_moss else "auto")
                self.assertEqual(l7_entry["values"]["gpu_devices"], "auto")
                if cls == "QuantFuncLTXLoader":
                    self.assertIs(l7_entry["values"]["refs_speedup"], False)
        for cls, l8_entry in self.out["layout8All"].items():
            with self.subTest(layout8_to_12=cls):
                is_moss = cls == "QuantFuncMOSSImageLoader"
                exp_steps = 1 if is_moss else 2
                self.assertEqual(l8_entry["stamp"], 12)
                self.assertTrue(l8_entry["idempotent"])
                self.assertNotIn("refine_algo", l8_entry["values"])
                self.assertNotIn("refine_algo", l8_entry["named"])
                self.assertNotIn("refine_step_pct", l8_entry["values"])
                self.assertNotIn("refine_step_pct", l8_entry["named"])
                self.assertEqual(l8_entry["inputNames"], ["parallel_config"])
                self.assertEqual(l8_entry["values"]["step_cache"], 0.05)
                self.assertEqual(l8_entry["values"]["block_cache"], 0.03)
                self.assertEqual(l8_entry["values"]["refine_steps"], exp_steps)
                self.assertEqual(l8_entry["values"]["refine_step_anchor"], "last")
                self.assertEqual(l8_entry["values"]["gpu_devices"], "auto")
                self.assertEqual(l8_entry["unmarkedStamp"], 12)
                self.assertEqual(l8_entry["unmarkedValues"]["refine_steps"], exp_steps)
                self.assertEqual(l8_entry["unmarkedValues"]["refine_step_anchor"], "last")
                self.assertEqual(l8_entry["unmarkedValues"]["gpu_devices"], "auto")
                if cls == "QuantFuncLTXLoader":
                    self.assertIs(l8_entry["values"]["refs_speedup"], False)
                    self.assertIs(l8_entry["unmarkedValues"]["refs_speedup"], False)
        for cls, l9_entry in self.out["layout9All"].items():
            with self.subTest(layout9_to_12=cls):
                is_moss = cls == "QuantFuncMOSSImageLoader"
                exp_steps = 1 if is_moss else 3
                self.assertEqual(l9_entry["stamp"], 12)
                self.assertTrue(l9_entry["idempotent"])
                self.assertNotIn("refine_step_pct", l9_entry["values"])
                self.assertNotIn("refine_step_pct", l9_entry["named"])
                self.assertEqual(l9_entry["inputNames"], ["parallel_config"])
                self.assertEqual(l9_entry["values"]["refine_steps"], exp_steps)
                self.assertEqual(l9_entry["values"]["refine_step_anchor"], "first" if is_moss else "last")
                self.assertEqual(l9_entry["values"]["gpu_devices"], "auto")
                self.assertEqual(l9_entry["zeroStamp"], 12)
                self.assertEqual(l9_entry["zeroValues"]["refine_steps"], 0)
                if cls == "QuantFuncLTXLoader":
                    self.assertIs(l9_entry["values"]["refs_speedup"], False)
                    self.assertIs(l9_entry["zeroValues"]["refs_speedup"], False)
        for cls, l11_entry in self.out["layout11All"].items():
            with self.subTest(layout11_to_12=cls):
                is_moss = cls == "QuantFuncMOSSImageLoader"
                is_h3_video = cls == "QuantFuncH3Loader"
                self.assertEqual(l11_entry["stamp"], 12)
                self.assertTrue(l11_entry["idempotent"])
                self.assertEqual(l11_entry["values"]["gpu_devices"], "auto")
                self.assertEqual(l11_entry["values"]["refine_steps"], 1 if is_moss else (2 if is_h3_video else 0))
                self.assertEqual(l11_entry["zeroStamp"], 12)
                self.assertEqual(l11_entry["zeroValues"]["gpu_devices"], "auto")
                if cls != "QuantFuncLTXLoader":
                    self.assertEqual(l11_entry["layout10"]["stamp"], 12)
                    self.assertEqual(l11_entry["layout10"]["values"]["gpu_devices"], "auto")
                    self.assertEqual(l11_entry["layout10"]["values"]["step_cache"], 0.05)
                    self.assertEqual(l11_entry["layout10"]["values"]["block_cache"], 0.03)
        for tag, want_steps, want_anchor in (
            ("h3_zero", 0, "auto"),
            ("h3_small", 1, "last"),
            ("h3_34", 2, "last"),
            ("h3_100", 6, "first"),
            ("moss_5", 1, "first"),
            ("moss_0", 0, "first"),
            ("moss_50", 2, "first"),
            ("moss_100", 4, "last"),
        ):
            with self.subTest(layout9_named=tag):
                entry = self.out["layout9Named"][tag]
                self.assertEqual(entry["stamp"], 12)
                self.assertEqual(entry["values"]["refine_steps"], want_steps)
                self.assertEqual(entry["values"]["refine_step_anchor"], want_anchor)
                self.assertEqual(entry["values"]["gpu_devices"], "auto")
                self.assertNotIn("refine_step_pct", entry["named"])
        h3_unmarked = self.out["h3UnmarkedLayout6"]
        self.assertEqual(h3_unmarked["stamp"], 12)
        self.assertEqual(h3_unmarked["solVersion"], 3)
        self.assertEqual(h3_unmarked["values"], {
            "transformer": "h3.safetensors", "model_config": "minimax-h3", "attention_backend": "int8",
            "step_cache": 0.05, "block_cache": 0.02, "sparse_attn": "fast",
            "quality_enhance": True, "audio_enhance": False, "refs_speedup": True, "pinned_memory": False,
            "refine_steps": 2, "refine_step_anchor": "auto", "gpu_devices": "auto",
        })

    def test_l4_loader_nodes_are_stamped_when_created(self):
        self.assertEqual(self.out["stamped"], {**{cls: 12 for cls in LOADERS}, "KSampler": None})
        self.assertEqual(
            self.out["stampedSol"],
            {**{cls: (3 if cls in _LEGACY_SOL_LOADERS else None) for cls in LOADERS}, "KSampler": None},
        )

    def test_sol_markers_and_exact_numeric_migration(self):
        self.assertFalse(self.out["hasLegacyTau"])
        self.assertFalse(hasattr(qf_sol, "legacy_tau"))
        self.assertFalse(hasattr(qf_sol, "f32"))
        self.assertEqual(self.out["markers"], [
            "balanced", "balanced", "balanced",
            "quality", "quality", "quality",
            "error", "error", "error", "error", "error",
        ])
        self.assertTrue(self.out["missingMarker"])
        self.assertTrue(self.out["missingMarkerMixedSparse"])
        legacy_on = self.out["loaded"]["ltx_published"]["values"]
        self.assertEqual(legacy_on["sparse_attn"], "balanced")
        for label in ("ltx_v1_off_zero", "ltx_v1_off_one", "h3_v1_off_zero"):
            legacy_off = self.out["loaded"][label]["values"]
            self.assertEqual(legacy_off["sparse_attn"], "off")
        win_off = self.out["loaded"]["h3_layout3_win_off"]["values"]
        self.assertEqual(win_off["sparse_attn"], "balanced")

    def test_l5_anomalous_layout2_tail_coercion_and_block_cache_reset(self):
        ltx = self.out["anomalous"]["ltx_shifted"]
        self.assertEqual(ltx["stamp"], 12)
        self.assertEqual(ltx["solVersion"], 3)
        self.assertEqual(ltx["values"]["sparse_attn"], "balanced")
        self.assertIs(ltx["values"]["quality_enhance"], False)
        self.assertIs(ltx["values"]["pinned_memory"], False)
        self.assertAlmostEqual(ltx["values"]["block_cache"], 0.03, places=6)

        ltx_no_def = self.out["anomalous"]["ltx_shifted_no_widget_default"]
        self.assertIs(ltx_no_def["values"]["pinned_memory"], False)

        h3 = self.out["anomalous"]["h3_shifted"]
        self.assertEqual(h3["stamp"], 12)
        self.assertEqual(h3["solVersion"], 3)
        self.assertEqual(h3["values"]["sparse_attn"], "balanced")
        self.assertIs(h3["values"]["quality_enhance"], False)
        self.assertIs(h3["values"]["audio_enhance"], False)
        self.assertIs(h3["values"]["refs_speedup"], False)
        self.assertIs(h3["values"]["pinned_memory"], False)
        self.assertAlmostEqual(h3["values"]["block_cache"], 0.03, places=6)

        unshifted = self.out["anomalous"]["h3_unshifted_high_bc"]
        self.assertEqual(unshifted["stamp"], 12)
        self.assertEqual(unshifted["solVersion"], 3)
        self.assertEqual(unshifted["values"]["sparse_attn"], "balanced")
        self.assertAlmostEqual(unshifted["values"]["block_cache"], 0.8, places=6)
        self.assertIs(unshifted["values"]["refs_speedup"], False)
        self.assertIs(unshifted["values"]["pinned_memory"], True)

    def test_l6_all_shipped_example_workflows_migrate_cleanly(self):
        workflows = self.out["workflows"]
        self.assertEqual(len(workflows), 42)
        shifted_files = set()
        expected_video_sol = {
            "QuantFunc-LTX25-t2v.json": "off",
            "QuantFunc-SCAIL2-Animation.json": "balanced",
            "QuantFunc-SCAIL2-CharacterReplacement.json": "balanced",
            "QuantFunc-Wan22-i2v-14B.json": "fast",
            "QuantFunc-Wan22-t2v-14B.json": "fast",
            "QuantFunc-Wan22-ti2v-5B.json": "fast",
            "QuantFunc-MiniMaxH3-fl2va-4step.json": "fast",
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json": "fast",
            "QuantFunc-MiniMaxH3-ref2va-4step.json": "fast",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json": "fast",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json": "fast",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json": "fast",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step.json": "fast",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json": "fast",
            "QuantFunc-OpenH3-Regenerate-2K-IC.json": "fast",
            "QuantFunc-OpenH3-Regenerate-4K.json": "fast",
            "QuantFunc-FaceRefine-Video.json": "fast",
        }
        zero_bc_h3 = {
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-MiniMaxH3-fl2va-4step.json",
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
            "QuantFunc-OpenH3-Regenerate-2K-IC.json",
            "QuantFunc-OpenH3-Regenerate-4K.json",
            "QuantFunc-FaceRefine-Video.json",
        }
        h3_double_sampling_wfs = {
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
        }
        for wf_name, nodes in workflows.items():
            self.assertTrue(nodes, f"{wf_name} has no QuantFunc loader node")
            for entry in nodes:
                with self.subTest(workflow=wf_name, node_id=entry["id"]):
                    vals = entry["values"]
                    self.assertEqual(entry["stamp"], 12)
                    self.assertEqual(entry["solVersion"], 3)
                    self.assertTrue(entry["idempotent"])
                    self.assertEqual(vals["gpu_devices"], "auto")
                    for sw in ("quality_enhance", "audio_enhance", "refs_speedup", "pinned_memory"):
                        if sw in vals:
                            self.assertIsInstance(vals[sw], bool, f"{wf_name}.{sw}={vals[sw]!r}")
                    self.assertIs(vals["pinned_memory"], False, f"{wf_name}.pinned_memory={vals['pinned_memory']!r}")
                    self.assertNotIn("sol_start_percent", vals)
                    self.assertNotIn("sol_end_percent", vals)
                    self.assertNotIn("refine_algo", vals)
                    self.assertNotIn("refine_step_pct", vals)
                    self.assertIn(vals["sparse_attn"], ("off", "balanced", "quality", "fast"))
                    is_moss_wf = wf_name.startswith("QuantFunc-MOSS-Image-")
                    expected_refine = 2 if wf_name in h3_double_sampling_wfs else 0
                    self.assertEqual(vals["refine_steps"], expected_refine)
                    self.assertEqual(vals["refine_step_anchor"], "first" if is_moss_wf else "auto")
                    if "block_cache" in vals:
                        self.assertLessEqual(vals["block_cache"], 0.5, f"{wf_name}.block_cache={vals['block_cache']!r}")
                        if wf_name in shifted_files:
                            self.assertAlmostEqual(vals["block_cache"], 0.03, places=6)
                    if wf_name in expected_video_sol:
                        self.assertEqual(vals["sparse_attn"], expected_video_sol[wf_name],
                                         f"{wf_name}.sparse_attn={vals['sparse_attn']!r}")
                    if wf_name in zero_bc_h3:
                        self.assertAlmostEqual(vals["block_cache"], 0.0, places=6)

    def test_l7_all_shipped_example_workflows_use_expected_samplers(self):
        wf_files = sorted((PLUGIN / "example_workflows").glob("*.json"))
        self.assertEqual(len(wf_files), 49)
        standalone_face_refine_wfs = {
            "QuantFunc-FaceRefine-Video.json",
            "QuantFunc-FaceRefine-Image.json",
        }
        vsr_non_sampler_wfs = {
            "QuantFunc-PSSR-VideoUpscale.json",
            "QuantFunc-Upscale-SeedVR2-4K.json",
            "QuantFunc-Upscale-RelayVSR-4K.json",
            "QuantFunc-Upscale-FlashVSR-4K.json",
            "QuantFunc-Kandinsky-ImageSR-2.0.json",
            "QuantFunc-Kandinsky-ImageSR-2.0-Flash.json",
            "QuantFunc-Kandinsky-6.0-VSR-2.0.json",
        }
        lcm_wfs = {
            "QuantFunc-MiniMaxH3-fl2va-4step.json",
            "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-4step.json",
            "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step.json",
            "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
            "QuantFunc-OpenH3-Regenerate-2K-IC.json",
            "QuantFunc-OpenH3-Regenerate-4K.json",
        }
        euler_wfs = {
            "QuantFunc-LTX25-t2v.json",
            "QuantFunc-MiniMaxH3-Image-t2i.json",
            "QuantFunc-MiniMaxH3-Image-edit.json",
        } | standalone_face_refine_wfs
        for wf_path in wf_files:
            expected_sampler = (
                "lcm" if wf_path.name in lcm_wfs
                else ("euler" if wf_path.name in euler_wfs else "res_multistep")
            )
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
                    self.assertEqual(wv[4], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                    if isinstance(wvn, dict) and "sampler_name" in wvn:
                        self.assertEqual(wvn["sampler_name"], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                elif ntype == "KSamplerAdvanced":
                    sampler_hits += 1
                    self.assertEqual(node.get("mode", 0), 0, f"{wf_path.name} node {node.get('id')} bypassed")
                    self.assertIsInstance(wv, list, f"{wf_path.name} node {node.get('id')}")
                    self.assertGreaterEqual(len(wv), 6, f"{wf_path.name} node {node.get('id')} truncated widgets_values")
                    self.assertEqual(wv[5], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                    if isinstance(wvn, dict) and "sampler_name" in wvn:
                        self.assertEqual(wvn["sampler_name"], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                elif ntype == "KSamplerSelect":
                    sampler_hits += 1
                    self.assertEqual(node.get("mode", 0), 0, f"{wf_path.name} node {node.get('id')} bypassed")
                    self.assertIsInstance(wv, list, f"{wf_path.name} node {node.get('id')}")
                    self.assertGreaterEqual(len(wv), 1, f"{wf_path.name} node {node.get('id')} truncated widgets_values")
                    self.assertEqual(wv[0], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                    if isinstance(wvn, dict) and "sampler_name" in wvn:
                        self.assertEqual(wvn["sampler_name"], expected_sampler, f"{wf_path.name} node {node.get('id')}")
                elif ntype == "QuantFuncH3ProgressiveSampler":
                    sampler_hits += 1
                    self.assertEqual(node.get("mode", 0), 0, f"{wf_path.name} node {node.get('id')} bypassed")
                    self.assertEqual(
                        expected_sampler, "lcm",
                        f"{wf_path.name} unexpected progressive sampler",
                    )
                elif ntype == "MarkdownNote" and wf_path.name not in (euler_wfs | lcm_wfs):
                    note_text = json.dumps(wv) + json.dumps(wvn)
                    self.assertNotIn("euler", note_text.lower(), f"{wf_path.name} MarkdownNote still mentions euler")
            if wf_path.name not in (standalone_face_refine_wfs | vsr_non_sampler_wfs):
                self.assertGreaterEqual(sampler_hits, 1, f"{wf_path.name} missing sampler node")


    def test_l8_legacy_unlinked_input_slots_stripped_and_linked_preserved(self):
        ltx = self.out["legacyInputs"]["ltxLayout4"]
        self.assertEqual(ltx["names"], [
            "transformer", "model_config", "attention_backend", "sparse_attn",
            "sol_tau", "step_cache", "block_cache", "quality_enhance", "pinned_memory", "custom_extra",
        ])
        self.assertNotIn("sol_start_percent", ltx["names"])
        self.assertNotIn("sol_end_percent", ltx["names"])
        self.assertEqual(ltx["links"]["sol_tau"], 42)
        self.assertEqual(ltx["links"]["step_cache"], 0)
        self.assertTrue(ltx["inputUnchanged"])
        self.assertTrue(ltx["idempotent"])
        self.assertEqual(ltx["sparse_attn"], "quality")

        h3 = self.out["legacyInputs"]["h3Layout3"]
        self.assertEqual(h3["names"], [
            "transformer", "sol_end_percent", "audio_enhance", "pinned_memory",
        ])
        self.assertEqual(h3["links"]["sol_end_percent"], 7)
        self.assertEqual(h3["sparse_attn"], "balanced")

    def test_m07_mutation_dropping_layout5_earlier_breaks_migration(self):
        node = shutil.which("node")
        src = (PLUGIN / "web" / "quantfunc_loader_layout.js").read_text(encoding="utf-8")
        mutants = [
            (
                "drop_h3_image_layout5",
                '  QuantFuncH3ImageLoader: [\n'
                '    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),\n'
                '     V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],\n',
                '  QuantFuncH3ImageLoader: [\n',
                "QuantFuncH3ImageLoader",
                SAVED["h3img_layout5"][1],
            ),
            (
                "drop_h3_layout5",
                '    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),\n'
                '     V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"),\n'
                '     V("audio_enhance", "boolean"), V("pinned_memory", "boolean")],\n',
                "",
                "QuantFuncH3Loader",
                SAVED["h3_layout5"][1],
            ),
        ]
        probe_js = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, cls = %s, saved = %s;\n'
            'const ws = ORDERS[cls].map(name => ({ name, value: name === "refs_speedup" ? false : "DEF_" + name }));\n'
            'const res = remappedValues(cls, ws, { widgets_values: saved, properties: { qf_layout: 5, qf_sol_version: 3 } });\n'
            'console.log(JSON.stringify(res));\n'
        )
        for label, old, new, cls_name, saved_vals in mutants:
            with self.subTest(mutant=label):
                self.assertIn(old, src, f"mutation anchor missing for {label}")
                mutated = src.replace(old, new, 1)
                d = tempfile.mkdtemp(prefix="qf_layout_m07_")
                try:
                    (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
                    (Path(d) / "scripts").mkdir()
                    (Path(d) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
                    ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
                    ext.mkdir(parents=True)
                    (ext / "quantfunc_loader_layout.js").write_text(mutated, encoding="utf-8")
                    (Path(d) / "probe.mjs").write_text(
                        probe_js % (json.dumps(ORDERS), json.dumps(cls_name), json.dumps(saved_vals)),
                        encoding="utf-8",
                    )
                    r = subprocess.run([node, "probe.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=30)
                    if r.returncode == 0:
                        got = json.loads(r.stdout.strip().splitlines()[-1])
                        # Without EARLIER Layout 5 entry, remappedValues returns null or misaligned list.
                        self.assertNotEqual(
                            None if got is None else dict(zip(ORDERS[cls_name], got)),
                            WANT["h3img_layout5" if cls_name == "QuantFuncH3ImageLoader" else "h3_layout5"],
                            f"mutant {label} unexpectedly passed migration",
                        )
                finally:
                    shutil.rmtree(d, ignore_errors=True)

    def test_m9b_and_mc3_mutations_layout7_to_8_guards(self):
        node = shutil.which("node")
        src = (PLUGIN / "web" / "quantfunc_loader_layout.js").read_text(encoding="utf-8")

        # M-C3b (replaces M9b for Layout 8): dropping Branch 2 (savedLayout === 7) breaks Krea2 Layout 7 -> 8!
        anchor_b2 = "else if (savedLayout === 7 && LAYOUT_7[comfyClass] && matchesOrder(LAYOUT_7[comfyClass], values)) {"
        self.assertIn(anchor_b2, src, "M-C3b Branch 2 mutation anchor missing in web/quantfunc_loader_layout.js")
        mut_b2 = src.replace(anchor_b2, "else if (false) {", 1)
        krea_l7 = ["k.safetensors", "krea2", "fp16", "fast", 0.05, 0.03, True, False]
        probe_b2 = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncKrea2Loader.map(name => ({ name, value: name === "step_cache" || name === "block_cache" ? 0.0 : name === "refine_steps" ? 0 : "DEF_" + name }));\n'
            'const res = remappedValues("QuantFuncKrea2Loader", ws, { widgets_values: saved, properties: { qf_layout: 7, qf_sol_version: 3 } });\n'
            'console.log(JSON.stringify(Object.fromEntries(ORDERS.QuantFuncKrea2Loader.map((n, i) => [n, res[i]]))));\n'
        )
        d = tempfile.mkdtemp(prefix="qf_layout_mc3b_")
        try:
            (Path(d) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_loader_layout.js").write_text(mut_b2, encoding="utf-8")
            (Path(d) / "probe.mjs").write_text(probe_b2 % (json.dumps(ORDERS), json.dumps(krea_l7)), encoding="utf-8")
            r = subprocess.run([node, "probe.mjs"], cwd=d, capture_output=True, encoding="utf-8", timeout=30)
            if r.returncode == 0:
                got = json.loads(r.stdout.strip().splitlines()[-1])
                self.assertNotEqual((got.get("step_cache"), got.get("block_cache")), (0.05, 0.03))
        finally:
            shutil.rmtree(d, ignore_errors=True)

        # M-C3c: dropping Branch 3 unmarked savedLayout === 0 LAYOUT_7 fallback breaks unmarked H3 10-elem Layout 7!
        anchor_b3 = "else if (savedLayout === 0 && LAYOUT_7[comfyClass] && matchesOrder(LAYOUT_7[comfyClass], values)) {"
        self.assertIn(anchor_b3, src, "M-C3c Branch 3 mutation anchor missing in web/quantfunc_loader_layout.js")
        mut_b3 = src.replace(anchor_b3, "else if (false) {", 1)
        h3_unm = ["h3.safetensors", "minimax-h3", "int8", "fast", 0.05, 0.02, True, False, True, False]
        probe_b3 = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncH3Loader.map(name => ({ name, value: name === "refine_steps" ? 2 : "DEF_" + name }));\n'
            'remappedValues("QuantFuncH3Loader", ws, { widgets_values: saved, properties: {} });\n'
        )
        d2 = tempfile.mkdtemp(prefix="qf_layout_mc3c_")
        try:
            (Path(d2) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d2) / "scripts").mkdir()
            (Path(d2) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d2) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_loader_layout.js").write_text(mut_b3, encoding="utf-8")
            (Path(d2) / "probe.mjs").write_text(probe_b3 % (json.dumps(ORDERS), json.dumps(h3_unm)), encoding="utf-8")
            r2 = subprocess.run([node, "probe.mjs"], cwd=d2, capture_output=True, encoding="utf-8", timeout=30)
            self.assertNotEqual(r2.returncode, 0, "M-C3c mutant unexpectedly migrated unmarked H3 Layout 7")
        finally:
            shutil.rmtree(d2, ignore_errors=True)

        # M-C3d: dropping savedLayout === 8 branch breaks marked Layout 8 -> 9 migration!
        anchor_l8 = "else if (savedLayout === 8 && LAYOUT_8[comfyClass] && matchesOrder(LAYOUT_8[comfyClass], values)) {"
        self.assertIn(anchor_l8, src, "M-C3d Layout 8 mutation anchor missing in web/quantfunc_loader_layout.js")
        mut_l8 = src.replace(anchor_l8, "else if (false) {", 1)
        moss_l8 = ["m.safetensors", "moss", "auto", "off", 0.0, 0.0, True, False, False, 5.0, "int8convrot", "first"]
        probe_l8 = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncMOSSImageLoader.map(name => ({ name, value: name === "refine_steps" ? 1 : "DEF_" + name }));\n'
            'remappedValues("QuantFuncMOSSImageLoader", ws, { widgets_values: saved, properties: { qf_layout: 8, qf_sol_version: 3 } });\n'
        )
        d3 = tempfile.mkdtemp(prefix="qf_layout_mc3d_")
        try:
            (Path(d3) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d3) / "scripts").mkdir()
            (Path(d3) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d3) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_loader_layout.js").write_text(mut_l8, encoding="utf-8")
            (Path(d3) / "probe.mjs").write_text(probe_l8 % (json.dumps(ORDERS), json.dumps(moss_l8)), encoding="utf-8")
            r3 = subprocess.run([node, "probe.mjs"], cwd=d3, capture_output=True, encoding="utf-8", timeout=30)
            self.assertNotEqual(r3.returncode, 0, "M-C3d mutant unexpectedly migrated Layout 8 without LAYOUT_8 branch")
        finally:
            shutil.rmtree(d3, ignore_errors=True)

        # M-C3e: dropping savedLayout === 9 branch misinterprets MOSS Layout 9 pct=5.0 as refine_steps=5.0 instead of 1!
        anchor_l9 = "else if (savedLayout === 9 && LAYOUT_9[comfyClass] && matchesOrder(LAYOUT_9[comfyClass], values)) {"
        self.assertIn(anchor_l9, src, "M-C3e Layout 9 mutation anchor missing in web/quantfunc_loader_layout.js")
        mut_l9 = src.replace(anchor_l9, "else if (false) {", 1)
        moss_l9 = ["m.safetensors", "moss", "auto", "off", 0.0, 0.0, True, False, False, 5.0, "first"]
        probe_l9 = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncMOSSImageLoader.map(name => ({ name, value: name === "refine_steps" ? 1 : "DEF_" + name }));\n'
            'const res = remappedValues("QuantFuncMOSSImageLoader", ws, { widgets_values: saved, properties: { qf_layout: 9, qf_sol_version: 3 } });\n'
            'console.log(JSON.stringify(Object.fromEntries(ORDERS.QuantFuncMOSSImageLoader.map((n, i) => [n, res[i]]))));\n'
        )
        d4 = tempfile.mkdtemp(prefix="qf_layout_mc3e_")
        try:
            (Path(d4) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d4) / "scripts").mkdir()
            (Path(d4) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d4) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_loader_layout.js").write_text(mut_l9, encoding="utf-8")
            (Path(d4) / "probe.mjs").write_text(probe_l9 % (json.dumps(ORDERS), json.dumps(moss_l9)), encoding="utf-8")
            r4 = subprocess.run([node, "probe.mjs"], cwd=d4, capture_output=True, encoding="utf-8", timeout=30)
            if r4.returncode == 0:
                got9 = json.loads(r4.stdout.strip().splitlines()[-1])
                self.assertNotEqual(got9.get("refine_steps"), 1)
        finally:
            shutil.rmtree(d4, ignore_errors=True)

        # M-C3: inserting refine_steps BEFORE pinned_memory violates Layout 12 prefix identity & trailing invariant
        mut_order = list(ORDERS["QuantFuncH3Loader"])
        mut_order.remove("refine_steps")
        mut_order.insert(mut_order.index("pinned_memory"), "refine_steps")
        self.assertNotEqual(mut_order[-3:], REFINE_TAIL + ["gpu_devices"])
        self.assertNotEqual(mut_order[:len(ORDERS["QuantFuncH3Loader"]) - 3], ORDERS["QuantFuncH3Loader"][:-3])

    def test_m10_mutation_dropping_ltx_layout10_pre_refs(self):
        """C1 + M-C1: QuantFuncLTXLoader append-only tail refs_speedup + gpu_devices + Layout 10/11 -> Layout 12 migration & mutation."""
        node = shutil.which("node")
        self.assertIsNotNone(node, "node required for JS layout migration check")
        ltx_order = ORDERS["QuantFuncLTXLoader"]
        self.assertEqual(ltx_order[7], "pinned_memory")
        self.assertEqual(ltx_order[8:10], REFINE_TAIL)
        self.assertEqual(ltx_order[10], "refs_speedup")
        self.assertEqual(ltx_order[11], "gpu_devices")

        pre_refs_ltx_10 = [
            "ltx.safetensors", "ltx2-2.5-22b", "auto", "balanced", 0.05, 0.03,
            True, False, 0, "auto",
        ]
        wip_ltx_11 = [
            "ltx.safetensors", "ltx2-2.5-22b", "auto", "balanced", 0.05, 0.03,
            True, True, False, 0, "auto",
        ]
        probe_js = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'import { app } from "./scripts/app.js";\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncLTXLoader.map(name => ({\n'
            '  name,\n'
            '  value: name === "refs_speedup" ? false : name === "refine_steps" ? 0 : name === "gpu_devices" ? "auto" : "DEF_" + name,\n'
            '}));\n'
            'const info = { widgets_values: saved, properties: { qf_layout: 10, qf_sol_version: 3 } };\n'
            'const res = remappedValues("QuantFuncLTXLoader", ws, info);\n'
            'const T = function () {}; T.prototype.configure = function (x) { T.got = x; };\n'
            'for (const ext of app.extensions) ext.beforeRegisterNodeDef?.(T, { name: "QuantFuncLTXLoader" });\n'
            'const node = { comfyClass: "QuantFuncLTXLoader", widgets: ws, properties: {} };\n'
            'T.prototype.configure.call(node, info);\n'
            'console.log(JSON.stringify({ stamp: node.properties.qf_layout, values: Object.fromEntries(ORDERS.QuantFuncLTXLoader.map((n, i) => [n, res[i]])) }));\n'
        )
        src = (PLUGIN / "web" / "quantfunc_loader_layout.js").read_text(encoding="utf-8")

        # Positive 1: 10-slot v0.0.24 qf_layout=10 migrates cleanly to Layout 11 with refs_speedup=false at tail index 10
        for label, saved_vals, exp_refs in (("pre_refs_10", pre_refs_ltx_10, False), ("wip_11", wip_ltx_11, True)):
            d_ok = tempfile.mkdtemp(prefix=f"qf_layout_ltx11_{label}_")
            try:
                (Path(d_ok) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
                (Path(d_ok) / "scripts").mkdir()
                (Path(d_ok) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
                ext = Path(d_ok) / "extensions" / "ComfyUI-QuantFunc"
                ext.mkdir(parents=True)
                (ext / "quantfunc_loader_layout.js").write_text(src, encoding="utf-8")
                (Path(d_ok) / "probe.mjs").write_text(
                    probe_js % (json.dumps(ORDERS), json.dumps(saved_vals)), encoding="utf-8"
                )
                r_ok = subprocess.run([node, "probe.mjs"], cwd=d_ok, capture_output=True, encoding="utf-8", timeout=30)
                self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
                got = json.loads(r_ok.stdout.strip().splitlines()[-1])
                self.assertEqual(got["stamp"], 12)
                vals = got["values"]
                self.assertEqual(vals["transformer"], "ltx.safetensors")
                self.assertEqual(vals["model_config"], "ltx2-2.5-22b")
                self.assertEqual(vals["attention_backend"], "auto")
                self.assertEqual(vals["sparse_attn"], "balanced")
                self.assertAlmostEqual(vals["step_cache"], 0.05)
                self.assertAlmostEqual(vals["block_cache"], 0.03)
                self.assertIs(vals["quality_enhance"], True)
                self.assertIs(vals["refs_speedup"], exp_refs)
                self.assertIs(vals["pinned_memory"], False)
                self.assertEqual(vals["refine_steps"], 0)
                self.assertEqual(vals["refine_step_anchor"], "auto")
                self.assertEqual(vals["gpu_devices"], "auto")
            finally:
                shutil.rmtree(d_ok, ignore_errors=True)

        # M-C1a mutation: dropping the 10-slot maxLayout: 10 EARLIER.QuantFuncLTXLoader entry rejects pre-refs Layout 10
        anchor_ltx = (
            '    {\n'
            '      maxLayout: 10,\n'
            '      order: [...LAYOUT_7_BASE, V("refine_steps", "number"), V("refine_step_anchor", "string")],\n'
            '    },'
        )
        self.assertIn(anchor_ltx, src, "M-C1a anchor missing in web/quantfunc_loader_layout.js")
        mut_src = src.replace(anchor_ltx, "", 1)
        d_mut = tempfile.mkdtemp(prefix="qf_layout_ltx10_mut_")
        try:
            (Path(d_mut) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
            (Path(d_mut) / "scripts").mkdir()
            (Path(d_mut) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
            ext = Path(d_mut) / "extensions" / "ComfyUI-QuantFunc"
            ext.mkdir(parents=True)
            (ext / "quantfunc_loader_layout.js").write_text(mut_src, encoding="utf-8")
            (Path(d_mut) / "probe.mjs").write_text(
                probe_js % (json.dumps(ORDERS), json.dumps(pre_refs_ltx_10)), encoding="utf-8"
            )
            r_mut = subprocess.run([node, "probe.mjs"], cwd=d_mut, capture_output=True, encoding="utf-8", timeout=30)
            self.assertNotEqual(r_mut.returncode, 0, "M-C1a mutant unexpectedly migrated pre-refs LTX Layout 10")
        finally:
            shutil.rmtree(d_mut, ignore_errors=True)

        # M-C1b mutation: moving refs_speedup BEFORE pinned_memory breaks append-only v0.0.24 prefix compatibility
        mut_ltx = list(ltx_order)
        mut_ltx.remove("refs_speedup")
        mut_ltx.insert(mut_ltx.index("pinned_memory"), "refs_speedup")
        self.assertNotEqual(mut_ltx[-4:], REFINE_TAIL + ["refs_speedup", "gpu_devices"])
        self.assertNotEqual(mut_ltx[:10], ltx_order[:10])

    def test_m06_mutation_dropping_layout11_or_layout10_breaks_v0024_migration(self):
        """M06: dropping LAYOUT_11 branch or savedLayout === 10 match breaks v0.0.24 non-LTX migration."""
        node = shutil.which("node")
        self.assertIsNotNone(node, "node required for JS layout migration check")
        src = (PLUGIN / "web" / "quantfunc_loader_layout.js").read_text(encoding="utf-8")
        anchor = "else if ((savedLayout === 11 || savedLayout === 10) && LAYOUT_11[comfyClass] && matchesOrder(LAYOUT_11[comfyClass], values)) {"
        self.assertIn(anchor, src, "M06 anchor missing in web/quantfunc_loader_layout.js")
        moss_v024 = ["m.safetensors", "moss", "int8", "off", 0.0, 0.0, True, True, False, 1, "first"]
        probe = (
            'const { remappedValues } = await import("./extensions/ComfyUI-QuantFunc/quantfunc_loader_layout.js");\n'
            'const ORDERS = %s, saved = %s;\n'
            'const ws = ORDERS.QuantFuncMOSSImageLoader.map(name => ({ name, value: name === "gpu_devices" ? "auto" : "DEF_" + name }));\n'
            'remappedValues("QuantFuncMOSSImageLoader", ws, { widgets_values: saved, properties: { qf_layout: 10, qf_sol_version: 3 } });\n'
        )
        for tag, replacement in (
            ("drop_branch", "else if (false) {"),
            ("drop_layout10", "else if ((savedLayout === 11) && LAYOUT_11[comfyClass] && matchesOrder(LAYOUT_11[comfyClass], values)) {"),
        ):
            with self.subTest(mutant=tag):
                d_mut = tempfile.mkdtemp(prefix=f"qf_layout_m06_{tag}_")
                try:
                    (Path(d_mut) / "package.json").write_text('{"type": "module"}', encoding="utf-8")
                    (Path(d_mut) / "scripts").mkdir()
                    (Path(d_mut) / "scripts" / "app.js").write_text(_APP_STUB, encoding="utf-8")
                    ext = Path(d_mut) / "extensions" / "ComfyUI-QuantFunc"
                    ext.mkdir(parents=True)
                    (ext / "quantfunc_loader_layout.js").write_text(src.replace(anchor, replacement, 1), encoding="utf-8")
                    (Path(d_mut) / "probe.mjs").write_text(probe % (json.dumps(ORDERS), json.dumps(moss_v024)), encoding="utf-8")
                    r_mut = subprocess.run([node, "probe.mjs"], cwd=d_mut, capture_output=True, encoding="utf-8", timeout=30)
                    self.assertNotEqual(r_mut.returncode, 0, f"M06 mutant {tag} unexpectedly migrated v0.0.24 MOSS Layout 10")
                finally:
                    shutil.rmtree(d_mut, ignore_errors=True)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"LOADER_LAYOUT: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
