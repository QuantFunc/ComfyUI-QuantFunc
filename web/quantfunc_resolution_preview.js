// Live resolution preview widget for QuantFuncVideoResolution (zero server round-trip).
// Mirrors qf_video_resolution.py: 64px universal output grid, 32px Stage 1 grid,
// half-up rounding, and live Stage 1 -> Output preview.
import { app } from "../../scripts/app.js";

export const NODE_NAME = "QuantFuncVideoResolution";

export const OUTPUT_MULTIPLE = 64;
export const MIN_OUTPUT_DIM = 128;
export const STAGE1_MULTIPLE = 32;
export const UPSCALE_RATIO_MIN = 1.0;
export const UPSCALE_RATIO_MAX = 4.0;
export const UPSCALE_RATIO_DEFAULT = 1.5;
export const UPSCALE_METHODS = ["nearest-exact", "bilinear", "area", "bicubic", "bislerp"];
export const UPSCALE_METHOD_DEFAULT = "nearest-exact";
const UPSCALE_METHOD_SET = new Set(UPSCALE_METHODS);

export const RESOLUTIONS = {
  "320p": 576 * 320,
  "480p": 832 * 480,
  "720p": 1280 * 720,
  "768p": 1344 * 768,
  "1080p": 1920 * 1080,
  "2k": 2560 * 1440,
  "4k": 3840 * 2160,
};

export const LAYOUT_STYLE_ID = "qf-resolution-preview-layout";
const LAYOUT_CSS = [
  '[data-testid^="node-body-"]:has([data-testid="node-widgets"] .qf-resolution-preview) > [data-testid="node-widgets"] { order: 1; }',
  '[data-testid^="node-body-"]:has([data-testid="node-widgets"] .qf-resolution-preview) > :has([data-slot-key*="-out-"]):not([data-testid="node-widgets"]) { order: 2; margin-top: 4px; }',
  '[data-testid^="node-body-"]:has([data-testid="node-widgets"] .qf-resolution-preview) > :not([data-testid="node-widgets"]):not(:has([data-slot-key*="-out-"])) { order: 3; }',
].join("\n");

export function ensurePreviewLayoutStyle() {
  if (typeof document === "undefined" || !document.head || typeof document.createElement !== "function") {
    return;
  }
  if (typeof document.getElementById === "function" && document.getElementById(LAYOUT_STYLE_ID)) {
    return;
  }
  const styleEl = document.createElement("style");
  styleEl.id = LAYOUT_STYLE_ID;
  styleEl.textContent = LAYOUT_CSS;
  if (typeof document.head.appendChild === "function") {
    document.head.appendChild(styleEl);
  }
}

export const ASPECT_RATIOS = {
  "16:9 (Widescreen)": [16, 9],
  "9:16 (Portrait Widescreen)": [9, 16],
  "1:1 (Square)": [1, 1],
  "4:3 (Standard)": [4, 3],
  "3:4 (Portrait Standard)": [3, 4],
  "3:2 (Photo)": [3, 2],
  "2:3 (Portrait Photo)": [2, 3],
  "21:9 (Ultrawide)": [21, 9],
  "9:21 (Portrait Ultrawide)": [9, 21],
};

const WATCHED_WIDGETS = new Set(["resolution", "aspect_ratio", "upscale_ratio", "upscale_method"]);
const PREVIEW_STATE = new WeakMap();

function ownEntry(table, key) {
  if (typeof key !== "string") return null;
  const has = typeof Object.hasOwn === "function"
    ? Object.hasOwn(table, key)
    : Object.prototype.hasOwnProperty.call(table, key);
  return has ? table[key] : null;
}

export function roundHalfUp(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return NaN;
  const out = Math.floor(value + 0.5);
  return out === 0 ? 0 : out;
}

function stage1Dim(dim, ratio) {
  if (Math.abs(ratio - 2.0) < 1e-9) return dim / 2;
  if (Math.abs(ratio - 1.5) < 1e-9) {
    return Math.max(STAGE1_MULTIPLE, Math.floor((2 * Math.floor(dim / STAGE1_MULTIPLE) + 1) / 3) * STAGE1_MULTIPLE);
  }
  return Math.max(STAGE1_MULTIPLE, Math.min(dim, roundHalfUp((dim / ratio) / STAGE1_MULTIPLE) * STAGE1_MULTIPLE));
}

export function computeVideoResolution(resolution, aspectRatio, upscaleRatio = UPSCALE_RATIO_DEFAULT) {
  const targetPixels = ownEntry(RESOLUTIONS, resolution);
  const ar = ownEntry(ASPECT_RATIOS, aspectRatio);
  if (!targetPixels || !ar) return null;
  if (typeof upscaleRatio !== "number" || !Number.isFinite(upscaleRatio)
      || upscaleRatio < UPSCALE_RATIO_MIN || upscaleRatio > UPSCALE_RATIO_MAX) {
    return null;
  }

  const [wRatio, hRatio] = ar;
  const scale = Math.sqrt(targetPixels / (wRatio * hRatio));

  const outputWidth = Math.max(MIN_OUTPUT_DIM, roundHalfUp((wRatio * scale) / OUTPUT_MULTIPLE) * OUTPUT_MULTIPLE);
  const outputHeight = Math.max(MIN_OUTPUT_DIM, roundHalfUp((hRatio * scale) / OUTPUT_MULTIPLE) * OUTPUT_MULTIPLE);
  const stage1Width = stage1Dim(outputWidth, upscaleRatio);
  const stage1Height = stage1Dim(outputHeight, upscaleRatio);

  const mpLabel = `${((outputWidth * outputHeight) / 1048576).toFixed(2)} MP`;
  const ratioLabel = `${Number(upscaleRatio.toFixed(2))}x`;

  return {
    outputWidth,
    outputHeight,
    stage1Width,
    stage1Height,
    mpLabel,
    ratioLabel,
  };
}

export function formatResolutionPreview(
  resolution,
  aspectRatio,
  upscaleRatio = UPSCALE_RATIO_DEFAULT,
  upscaleMethod = UPSCALE_METHOD_DEFAULT
) {
  const res = computeVideoResolution(resolution, aspectRatio, upscaleRatio);
  const methodValid = typeof upscaleMethod === "string" && UPSCALE_METHOD_SET.has(upscaleMethod);
  return {
    stage1Label: res ? `Stage 1 (${res.ratioLabel} \u00b7 ${methodValid ? upscaleMethod : "\u2014"}): ` : "Stage 1: ",
    stage1Value: res ? `${res.stage1Width} \u00d7 ${res.stage1Height}` : "\u2014",
    outputLabel: "Output: ",
    outputValue: res ? `${res.outputWidth} \u00d7 ${res.outputHeight} (${res.mpLabel})` : "\u2014",
  };
}

function getWidgetValue(node, name, overrides) {
  if (overrides && Object.prototype.hasOwnProperty.call(overrides, name) && overrides[name] !== undefined) {
    return overrides[name];
  }
  const widgets = Array.isArray(node?.widgets) ? node.widgets : [];
  const found = widgets.find((w) => w?.name === name);
  return found?.value;
}

function refreshNodePreview(node, overrides) {
  const view = PREVIEW_STATE.get(node);
  if (!view) return;
  const resolution = getWidgetValue(node, "resolution", overrides);
  const aspectRatio = getWidgetValue(node, "aspect_ratio", overrides);
  const rawRatio = getWidgetValue(node, "upscale_ratio", overrides);
  const upscaleRatio = rawRatio === undefined ? UPSCALE_RATIO_DEFAULT : rawRatio;
  const rawMethod = getWidgetValue(node, "upscale_method", overrides);
  const upscaleMethod = rawMethod === undefined ? UPSCALE_METHOD_DEFAULT : rawMethod;
  const formatted = formatResolutionPreview(resolution, aspectRatio, upscaleRatio, upscaleMethod);
  view.stage1LabelEl.textContent = formatted.stage1Label;
  view.stage1ValEl.textContent = formatted.stage1Value;
  view.outputLabelEl.textContent = formatted.outputLabel;
  view.outputValEl.textContent = formatted.outputValue;
  node.setDirtyCanvas?.(true, true);
}

function buildPreviewDom() {
  const container = document.createElement("div");
  container.className = "qf-resolution-preview";
  if (container.style) {
    container.style.boxSizing = "border-box";
    container.style.width = "100%";
    container.style.display = "flex";
    container.style.flexDirection = "column";
    container.style.justifyContent = "center";
    container.style.gap = "3px";
    container.style.padding = "6px 8px";
    container.style.borderRadius = "6px";
    container.style.background = "var(--comfy-input-bg, rgba(20, 22, 28, 0.72))";
    container.style.border = "1px solid var(--border-color, rgba(255, 255, 255, 0.12))";
    container.style.fontSize = "11px";
    container.style.lineHeight = "15px";
    container.style.overflow = "hidden";
  }

  const mkRow = () => {
    const row = document.createElement("div");
    if (row.style) {
      row.style.display = "flex";
      row.style.justifyContent = "space-between";
      row.style.alignItems = "center";
      row.style.gap = "6px";
      row.style.whiteSpace = "nowrap";
    }
    const labelEl = document.createElement("span");
    if (labelEl.style) {
      labelEl.style.opacity = "0.75";
      labelEl.style.fontSize = "11px";
    }
    const valEl = document.createElement("span");
    if (valEl.style) {
      valEl.style.fontWeight = "600";
      valEl.style.fontVariantNumeric = "tabular-nums";
      valEl.style.color = "var(--input-text, #e8ecf2)";
    }
    row.appendChild(labelEl);
    row.appendChild(valEl);
    container.appendChild(row);
    return { labelEl, valEl };
  };

  const s1Row = mkRow();
  const outRow = mkRow();
  return {
    container,
    stage1LabelEl: s1Row.labelEl,
    stage1ValEl: s1Row.valEl,
    outputLabelEl: outRow.labelEl,
    outputValEl: outRow.valEl,
  };
}

function isTargetNode(node) {
  return (node?.comfyClass || node?.type) === NODE_NAME;
}

app.registerExtension({
  name: "QuantFunc.ResolutionPreview",
  setup() {
    ensurePreviewLayoutStyle();
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME || !nodeType?.prototype) return;

    const origOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const out = origOnConfigure?.apply(this, arguments);
      refreshNodePreview(this);
      return out;
    };

    const origOnWidgetChanged = nodeType.prototype.onWidgetChanged;
    nodeType.prototype.onWidgetChanged = function (name, value) {
      const out = origOnWidgetChanged?.apply(this, arguments);
      if (WATCHED_WIDGETS.has(name)) {
        refreshNodePreview(this, { [name]: value });
      } else {
        refreshNodePreview(this);
      }
      return out;
    };
  },
  nodeCreated(node) {
    if (!isTargetNode(node)) return;
    if (node._qfResolutionPreviewAttached) {
      refreshNodePreview(node);
      return;
    }

    const widgets = Array.isArray(node.widgets) ? node.widgets : [];
    for (const w of widgets) {
      if (!w || !WATCHED_WIDGETS.has(w.name) || w._qfResWrapped) continue;
      const origCb = w.callback;
      w._qfResWrapped = true;
      w.callback = function (value) {
        const out = origCb?.apply(this, arguments);
        refreshNodePreview(node, { [w.name]: value });
        return out;
      };
    }

    if (typeof document === "undefined" || typeof document.createElement !== "function"
        || typeof node.addDOMWidget !== "function") {
      return;
    }

    ensurePreviewLayoutStyle();
    node._qfResolutionPreviewAttached = true;
    const view = buildPreviewDom();
    PREVIEW_STATE.set(node, view);

    const widget = node.addDOMWidget(
      "resolution_preview",
      "qf_resolution_preview",
      view.container,
      {
        serialize: false,
        hideOnZoom: false,
        canvasOnly: false,
        margin: 4,
        getMinHeight: () => 56,
        getMaxHeight: () => 68,
      }
    );
    if (widget) {
      widget.serialize = false;
      widget.options = { ...(widget.options || {}), serialize: false, margin: 4 };
    }

    refreshNodePreview(node);
    if (typeof queueMicrotask === "function") {
      queueMicrotask(() => refreshNodePreview(node));
    }
  },
  afterConfigureGraph() {
    const nodes = app?.graph?._nodes || app?.canvas?.graph?._nodes;
    if (!Array.isArray(nodes)) return;
    for (const node of nodes) {
      if (isTargetNode(node)) {
        refreshNodePreview(node);
      }
    }
  },
});
