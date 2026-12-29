// Loader layout: on every QuantFunc loader the value inputs come first
// and the switches last, and the MiniMax-H3 loader no longer has its partial-denoise switch (double sampling always
// works). ComfyUI restores a saved node's widget values by POSITION, so a workflow saved with the previous order would put
// each value into the wrong widget. This remaps such a workflow once, on load, and stamps every loader node with the
// layout it is saved with, so a remapped or new node is never remapped again.
import { app } from "../../scripts/app.js";

const LAYOUT = 12;                 // node.properties.qf_layout of a loader saved with the current order
const SOL_VERSION = 3;             // node.properties.qf_sol_version of the unified sparse_attn widget schema
// Earlier saved orders the loaders may meet, with the type each number / switch / dropdown value had: a saved workflow
// is remapped only when its values have exactly one of these shapes. Layout 3 trailing switch slots leave type empty
// so corrupted qf_layout: 2 shifted tails still match and coerce cleanly.
const V = (name, type) => [name, type];
const LAYOUT_7_BASE = [
  V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
  V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"), V("pinned_memory", "boolean"),
];
const LAYOUT_7_REFS = [
  V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
  V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"),
  V("refs_speedup", "boolean"), V("pinned_memory", "boolean"),
];
const LAYOUT_7 = {
  QuantFuncLTXLoader: LAYOUT_7_BASE,
  QuantFuncH3Loader: [
    V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
    V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"),
    V("audio_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean"),
  ],
  QuantFuncKrea2Loader: LAYOUT_7_BASE,
  QuantFuncQwenImage21Loader: LAYOUT_7_REFS,
  QuantFuncH3ImageLoader: LAYOUT_7_REFS,
  QuantFuncMOSSImageLoader: LAYOUT_7_REFS,
  QuantFuncFlux2Loader: LAYOUT_7_REFS,
  QuantFuncFlux3Loader: LAYOUT_7_REFS,
  QuantFuncQwenImageLoader: LAYOUT_7_REFS,
  QuantFuncWan22Loader: LAYOUT_7_BASE,
  QuantFuncScail2Loader: LAYOUT_7_BASE,
  QuantFuncIdeogram46Loader: LAYOUT_7_REFS,
  QuantFuncZImageLoader: LAYOUT_7_REFS,
  QuantFuncFibo2Loader: LAYOUT_7_REFS,
};
const LAYOUT_8_TAIL = [
  V("refine_step_pct", "number"), V("refine_algo", "string"), V("refine_step_anchor", "string"),
];
const LAYOUT_8 = Object.fromEntries(
  Object.entries(LAYOUT_7).map(([name, order]) => [name, [...order, ...LAYOUT_8_TAIL]])
);
const LAYOUT_9_TAIL = [
  V("refine_step_pct", "number"), V("refine_step_anchor", "string"),
];
const LAYOUT_9 = Object.fromEntries(
  Object.entries(LAYOUT_7).map(([name, order]) => [name, [...order, ...LAYOUT_9_TAIL]])
);
const LAYOUT_11_TAIL = [
  V("refine_steps", "number"), V("refine_step_anchor", "string"),
];
const LAYOUT_11 = Object.fromEntries(
  Object.entries(LAYOUT_7).map(([name, order]) => [
    name,
    name === "QuantFuncLTXLoader"
      ? [...LAYOUT_7_BASE, ...LAYOUT_11_TAIL, V("refs_speedup", "boolean")]
      : [...order, ...LAYOUT_11_TAIL],
  ])
);
const EARLIER = {
  QuantFuncLTXLoader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"), V("quality", "string"),
     V("step_cache", "number"), V("block_cache", "number")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"), V("quality_enhance", "boolean"),
     V("step_cache", "number"), V("block_cache", "number"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("sol_min_tokens", "number"),
     V("sol_sink_conditioning", "string"), V("sol_version", "number"), V("step_cache", "number"),
     V("block_cache", "number"), V("sol_enabled", "boolean"), V("sol_window_enabled", "boolean"),
     V("quality_enhance"), V("pinned_memory")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("step_cache", "number"),
     V("block_cache", "number"), V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    {
      maxLayout: 10,
      order: [...LAYOUT_7_BASE, V("refine_steps", "number"), V("refine_step_anchor", "string")],
    },
    {
      maxLayout: 10,
      order: [...LAYOUT_7_REFS, V("refine_steps", "number"), V("refine_step_anchor", "string")],
    },
  ],
  QuantFuncH3Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"),
     V("audio_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"), V("quality", "string"),
     V("audio_enhance", "boolean"), V("step_cache", "number"), V("block_cache", "number"),
     V("allow_partial_denoise", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"), V("quality_enhance", "boolean"),
     V("audio_enhance", "boolean"), V("step_cache", "number"), V("block_cache", "number"),
     V("allow_partial_denoise", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("sol_min_tokens", "number"),
     V("sol_sink_conditioning", "string"), V("sol_version", "number"), V("step_cache", "number"),
     V("block_cache", "number"), V("sol_enabled", "boolean"), V("sol_window_enabled", "boolean"),
     V("quality_enhance"), V("audio_enhance"), V("pinned_memory")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("step_cache", "number"),
     V("block_cache", "number"), V("quality_enhance", "boolean"), V("audio_enhance", "boolean"),
     V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("step_cache", "number"), V("block_cache", "number"), V("quality_enhance", "boolean"),
     V("audio_enhance", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncKrea2Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("quality", "string")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("sol_min_tokens", "number"),
     V("sol_sink_conditioning", "string"), V("sol_version", "number"), V("sol_enabled", "boolean"),
     V("sol_window_enabled", "boolean"), V("quality_enhance"), V("pinned_memory")],
    {
      maxLayout: 4,
      order: [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
       V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("quality_enhance", "boolean"),
       V("pinned_memory", "boolean")],
    },
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncQwenImage21Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("quality", "string")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sol_tau", "number"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("sol_min_tokens", "number"),
     V("sol_sink_conditioning", "string"), V("sol_version", "number"), V("sol_enabled", "boolean"),
     V("sol_window_enabled", "boolean"), V("quality_enhance"), V("pinned_memory")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("sol_start_percent", "number"), V("sol_end_percent", "number"), V("quality_enhance", "boolean"),
     V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncH3ImageLoader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncMOSSImageLoader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("pinned_memory", "boolean")],
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncFlux2Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncFlux3Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncQwenImageLoader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncWan22Loader: [],
  QuantFuncScail2Loader: [],
  QuantFuncIdeogram46Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncZImageLoader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
  QuantFuncFibo2Loader: [
    [V("transformer"), V("model_config"), V("attention_backend"), V("sparse_attn", "string"),
     V("quality_enhance", "boolean"), V("refs_speedup", "boolean"), V("pinned_memory", "boolean")],
  ],
};

const isLoader = (name) => typeof name === "string" && name.startsWith("QuantFunc") && name.endsWith("Loader");
const own = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
const V2_ONLY_KEYS = ["sol_enabled", "sol_window_enabled", "sol_min_tokens", "sol_sink_conditioning"];
const TRAILING_SWITCHES = ["quality_enhance", "audio_enhance", "refs_speedup", "pinned_memory"];
const entryOrder = (entry) => (Array.isArray(entry) ? entry : entry.order);
const matchesOrder = (order, vals) => Array.isArray(vals) && vals.length === order.length
  && order.every(([, type], i) => !type || typeof vals[i] === type);
const KNOWN_LEGACY_WIDGETS = new Set([
  ...Object.values(EARLIER).flatMap(entries => entries.flatMap(entry => entryOrder(entry).map(([name]) => name))),
  "refine_algo",
  "refine_step_pct",
]);

function migrateRefine(comfyClass, byName) {
  if (own(byName, "refine_steps") || !own(byName, "refine_step_pct")) return byName;
  const val = byName.refine_step_pct;
  const isMoss = comfyClass === "QuantFuncMOSSImageLoader";
  let steps = 0;
  if (typeof val === "number" && Number.isFinite(val) && val > 0) {
    if (isMoss && val === 5) {
      steps = 1;
    } else {
      steps = Math.min(64, Math.max(1, Math.round((val / 100) * (isMoss ? 4 : 6))));
    }
  }
  return { ...byName, refine_steps: steps };
}

function coerceTrailingSwitches(comfyClass, serialized, byName, savedLayout) {
  if ((savedLayout ?? 0) >= 3) return;
  const widgetByName = Object.fromEntries(serialized.map(w => [w.name, w]));
  let coerced = false;
  for (const name of TRAILING_SWITCHES) {
    if (!own(byName, name) || byName[name] === undefined || typeof byName[name] === "boolean") continue;
    const raw = byName[name];
    if (raw === widgetByName[name]?.value) continue;
    const fallback = typeof widgetByName[name]?.value === "boolean"
      ? widgetByName[name].value
      : false;
    console.warn(`[QuantFunc] migrated non-boolean ${comfyClass}.${name}=${JSON.stringify(raw)} -> ${fallback}`);
    byName[name] = fallback;
    coerced = true;
  }
  if (coerced && typeof byName.block_cache === "number" && byName.block_cache > 0.5) {
    console.warn(`[QuantFunc] reset shifted ${comfyClass}.block_cache=${byName.block_cache} -> 0.03`);
    byName.block_cache = 0.03;
  }
}

function migrateSol(byName, propertyVersion, defaults = {}) {
  const widgetVersion = byName.sol_version;
  for (const version of [propertyVersion, widgetVersion]) {
    if (version !== undefined && version !== 1 && version !== 2 && version !== 3)
      throw new Error("Unsupported Sol parameter version");
  }
  if (propertyVersion !== undefined && widgetVersion !== undefined && propertyVersion !== widgetVersion)
    throw new Error("Conflicting Sol parameter versions");
  const version = propertyVersion ?? widgetVersion;
  if (version === 3) return { ...defaults, ...byName };
  const hasV2Only = V2_ONLY_KEYS.some(k => own(byName, k));
  if (version === undefined && own(byName, "sparse_attn") && !hasV2Only) {
    return { ...defaults, ...byName };
  }
  if (version === 2) {
    const enabled = byName.sol_enabled === true;
    return {
      ...defaults,
      ...byName,
      sparse_attn: enabled ? "balanced" : "off",
    };
  }
  if (hasV2Only) throw new Error("New Sol options require a saved version marker");
  const ratio = byName.sol_tau ?? 1;
  if (typeof ratio !== "number" || !Number.isFinite(ratio)) throw new Error("Invalid legacy Sol fraction");
  const enabled = ratio !== 0 && Math.abs(ratio - 1) > 1e-6;
  if (enabled && !(ratio > 0 && ratio < 1)) throw new Error("Legacy Sol fraction must be between 0 and 1");
  return {
    ...defaults,
    ...byName,
    sparse_attn: enabled ? "balanced" : "off",
  };
}

function migratedInfo(comfyClass, widgets, info) {
  if (!info || !own(EARLIER, comfyClass)) return null;
  const serialized = widgets.filter(w => w.serialize !== false);
  const values = info.widgets_values;
  const savedLayout = info.properties?.qf_layout ?? 0;
  let byName = info.widgets_values_named;
  if (byName && typeof byName === "object" && !Array.isArray(byName)) {
    byName = { ...byName };
  } else {
    if (values === undefined) return null;
    if (savedLayout >= LAYOUT && Array.isArray(values) && values.length === serialized.length) {
      byName = Object.fromEntries(serialized.map((w, i) => [w.name, values[i]]));
    } else if ((savedLayout === 11 || savedLayout === 10) && LAYOUT_11[comfyClass] && matchesOrder(LAYOUT_11[comfyClass], values)) {
      byName = Object.fromEntries(LAYOUT_11[comfyClass].map(([name], i) => [name, values[i]]));
    } else if (savedLayout === 9 && LAYOUT_9[comfyClass] && matchesOrder(LAYOUT_9[comfyClass], values)) {
      byName = Object.fromEntries(LAYOUT_9[comfyClass].map(([name], i) => [name, values[i]]));
    } else if (savedLayout === 8 && LAYOUT_8[comfyClass] && matchesOrder(LAYOUT_8[comfyClass], values)) {
      byName = Object.fromEntries(LAYOUT_8[comfyClass].map(([name], i) => [name, values[i]]));
    } else if (savedLayout === 7 && LAYOUT_7[comfyClass] && matchesOrder(LAYOUT_7[comfyClass], values)) {
      byName = Object.fromEntries(LAYOUT_7[comfyClass].map(([name], i) => [name, values[i]]));
    } else {
      const earlierEntry = EARLIER[comfyClass].find((entry) => {
        const maxLayout = Array.isArray(entry) ? undefined : entry.maxLayout;
        return (maxLayout === undefined || savedLayout <= maxLayout) && matchesOrder(entryOrder(entry), values);
      });
      if (earlierEntry) {
        byName = Object.fromEntries(entryOrder(earlierEntry).map(([name], i) => [name, values[i]]));
      } else if (savedLayout === 0 && LAYOUT_11[comfyClass] && matchesOrder(LAYOUT_11[comfyClass], values)) {
        byName = Object.fromEntries(LAYOUT_11[comfyClass].map(([name], i) => [name, values[i]]));
      } else if (savedLayout === 0 && LAYOUT_8[comfyClass] && matchesOrder(LAYOUT_8[comfyClass], values)) {
        byName = Object.fromEntries(LAYOUT_8[comfyClass].map(([name], i) => [name, values[i]]));
      } else if (savedLayout === 0 && LAYOUT_7[comfyClass] && matchesOrder(LAYOUT_7[comfyClass], values)) {
        byName = Object.fromEntries(LAYOUT_7[comfyClass].map(([name], i) => [name, values[i]]));
      } else if (savedLayout === 0 && Array.isArray(values) && values.length === serialized.length) {
        byName = Object.fromEntries(serialized.map((w, i) => [w.name, values[i]]));
      } else {
        throw new Error("Unknown QuantFunc loader layout; cannot safely migrate Sol settings");
      }
    }
  }
  if (typeof byName.quality === "string" && !own(byName, "quality_enhance")) {
    byName.quality_enhance = byName.quality === "best_quality";
  }
  coerceTrailingSwitches(comfyClass, serialized, byName, info.properties?.qf_layout);
  byName = migrateRefine(comfyClass, byName);
  const defaults = Object.fromEntries(serialized.map(w => [w.name, w.value]));
  byName = migrateSol(byName, info.properties?.qf_sol_version, defaults);
  // Update both formats: another extension must not restore old Sol values from the named map.
  const current = Object.fromEntries(serialized.map(w => [w.name, own(byName, w.name) ? byName[w.name] : w.value]));
  const currentNames = new Set(serialized.map(w => w.name));
  const inputs = Array.isArray(info.inputs)
    ? info.inputs.filter(slot => !(slot?.link == null && KNOWN_LEGACY_WIDGETS.has(slot?.name) && !currentNames.has(slot.name)))
    : undefined;
  return {
    ...info,
    ...(inputs !== undefined ? { inputs } : {}),
    properties: { ...info.properties, qf_layout: LAYOUT, qf_sol_version: SOL_VERSION },
    widgets_values: serialized.map(w => current[w.name]),
    widgets_values_named: current,
  };
}

export function remappedValues(comfyClass, widgets, info) {
  return migratedInfo(comfyClass, widgets, info)?.widgets_values ?? null;
}

app.registerExtension({
  name: "QuantFunc.LoaderLayout",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!isLoader(nodeData?.name)) return;
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info) {
      const migrated = migratedInfo(this.comfyClass, this.widgets ?? [], info);
      const out = configure.call(this, migrated ?? info);
      this.properties.qf_layout = LAYOUT;
      if (migrated) this.properties.qf_sol_version = SOL_VERSION;
      return out;
    };
  },
  nodeCreated(node) {
    if (isLoader(node.comfyClass)) node.properties.qf_layout = LAYOUT;
    if (own(EARLIER, node.comfyClass)) node.properties.qf_sol_version = SOL_VERSION;
  },
});
