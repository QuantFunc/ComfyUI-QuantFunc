// Dynamic multi-reference input slots (1..16) for QuantFuncConditionSelect.
// Keeps the node compact when idle (1 IMAGE + 1 MASK + 1 AUDIO + 1 audio MASK)
// and auto-grows *_2..16 slots via a single descriptor table SLOT_GROUPS as
// links are attached, collapsing trailing empty slots via native atomic
// removeInput/addInput without reordering linked slots or disturbing widget
// serialization. Compatible with classic LiteGraph and Nodes 2.0 (@comfyorg/litegraph).
import { app } from "../../scripts/app.js";

export const TARGET_NODE = "QuantFuncConditionSelect";
export const MAX_REF_SLOTS = 16;
const INPUT_SLOT_TYPE = 1;
const OPTIONAL_SLOT_SHAPE = 7;

function makeSlotNames(baseName) {
  return Array.from(
    { length: MAX_REF_SLOTS },
    (_, i) => (i === 0 ? baseName : `${baseName}_${i + 1}`)
  );
}

export const PIXEL_SLOTS = makeSlotNames("reference_pixels");
export const MASK_SLOTS = makeSlotNames("custom_keep_mask");
export const AUDIO_SLOTS = makeSlotNames("reference_audio");
export const AUDIO_MASK_SLOTS = makeSlotNames("custom_audio_keep_mask");

export const SLOT_GROUPS = [
  { key: "reference_pixels", type: "IMAGE", slots: PIXEL_SLOTS, index: new Map(PIXEL_SLOTS.map((name, idx) => [name, idx])) },
  { key: "custom_keep_mask", type: "MASK", slots: MASK_SLOTS, index: new Map(MASK_SLOTS.map((name, idx) => [name, idx])) },
  { key: "reference_audio", type: "AUDIO", slots: AUDIO_SLOTS, index: new Map(AUDIO_SLOTS.map((name, idx) => [name, idx])) },
  { key: "custom_audio_keep_mask", type: "MASK", slots: AUDIO_MASK_SLOTS, index: new Map(AUDIO_MASK_SLOTS.map((name, idx) => [name, idx])) },
];

const SYNCING = new WeakSet();
const PENDING = new WeakSet();
const CONFIGURING = new WeakSet();

function isTargetNode(node) {
  if (!node || typeof node !== "object") return false;
  return node.comfyClass === TARGET_NODE || node.type === TARGET_NODE;
}

function isInputSlotConnected(node, index) {
  if (typeof node.isInputConnected === "function") {
    return Boolean(node.isInputConnected(index));
  }
  const linkId = node.inputs?.[index]?.link;
  return typeof linkId === "number" && Number.isInteger(linkId) && linkId >= 0;
}

export function computeVisibleCount(connectedIndices, maxSlots = MAX_REF_SLOTS) {
  let lastConnected = -1;
  for (const idx of connectedIndices) {
    if (typeof idx === "number" && Number.isInteger(idx) && idx >= 0 && idx < maxSlots && idx > lastConnected) {
      lastConnected = idx;
    }
  }
  return Math.min(lastConnected + 2, maxSlots);
}

function addOptionalInput(node, name, type) {
  node.addInput(name, type, { shape: OPTIONAL_SLOT_SHAPE });
  const added = node.inputs[node.inputs.length - 1];
  if (added && added.name === name && added.shape == null) {
    added.shape = OPTIONAL_SLOT_SHAPE;
  }
}

export function syncDynamicSlots(node) {
  if (!isTargetNode(node) || !Array.isArray(node.inputs)) return false;
  if (typeof node.addInput !== "function" || typeof node.removeInput !== "function") return false;
  if (SYNCING.has(node)) return false;
  SYNCING.add(node);
  try {
    const connectedByGroup = SLOT_GROUPS.map(() => []);
    for (let i = 0; i < node.inputs.length; i += 1) {
      const inp = node.inputs[i];
      if (!inp || inp.widget != null || !isInputSlotConnected(node, i)) continue;
      for (let g = 0; g < SLOT_GROUPS.length; g += 1) {
        const idx = SLOT_GROUPS[g].index.get(inp.name);
        if (idx !== undefined) {
          connectedByGroup[g].push(idx);
          break;
        }
      }
    }

    const desiredByGroup = connectedByGroup.map((idxs) => computeVisibleCount(idxs, MAX_REF_SLOTS));
    let changed = false;

    // Step 1: Atomically remove excess unlinked dynamic slots from highest index downward.
    for (let i = node.inputs.length - 1; i >= 0; i -= 1) {
      const inp = node.inputs[i];
      if (!inp || inp.widget != null || isInputSlotConnected(node, i)) continue;
      let shouldDrop = false;
      for (let g = 0; g < SLOT_GROUPS.length; g += 1) {
        const idx = SLOT_GROUPS[g].index.get(inp.name);
        if (idx !== undefined) {
          shouldDrop = idx >= desiredByGroup[g];
          break;
        }
      }
      if (shouldDrop) {
        node.removeInput(i);
        changed = true;
      }
    }

    // Step 2: Append any missing visible dynamic slots in ascending order without shifting linked slots.
    const existingNames = new Set(
      node.inputs.filter((s) => s && s.widget == null).map((s) => s.name)
    );
    for (let g = 0; g < SLOT_GROUPS.length; g += 1) {
      const group = SLOT_GROUPS[g];
      const desired = desiredByGroup[g];
      for (let idx = 0; idx < desired; idx += 1) {
        const name = group.slots[idx];
        if (!existingNames.has(name)) {
          addOptionalInput(node, name, group.type);
          existingNames.add(name);
          changed = true;
        }
      }
    }

    if (!changed) return false;

    if (typeof node.computeSize === "function" && typeof node.setSize === "function") {
      const prevW = Array.isArray(node.size) && Number.isFinite(node.size[0]) ? node.size[0] : 0;
      const minSize = node.computeSize();
      if (Array.isArray(minSize) && minSize.length >= 2) {
        node.setSize([Math.max(prevW, minSize[0]), minSize[1]]);
      }
    }
    if (typeof node.setDirtyCanvas === "function") {
      node.setDirtyCanvas(true, true);
    }
    if (typeof node.graph?.setDirtyCanvas === "function") {
      node.graph.setDirtyCanvas(true, true);
    }
    return true;
  } finally {
    SYNCING.delete(node);
  }
}

function scheduleSync(node) {
  if (!isTargetNode(node) || PENDING.has(node)) return;
  PENDING.add(node);
  const run = () => {
    PENDING.delete(node);
    syncDynamicSlots(node);
  };
  if (typeof queueMicrotask === "function") {
    queueMicrotask(run);
  } else {
    run();
  }
}

function iterCollection(col) {
  if (!col) return [];
  if (typeof col.values === "function") return Array.from(col.values());
  if (Array.isArray(col)) return col;
  if (typeof col === "object") return Object.values(col);
  return [];
}

export function syncGraphNodes(graph, visited = new Set()) {
  if (!graph || typeof graph !== "object" || visited.has(graph)) return;
  visited.add(graph);
  const nodes = Array.isArray(graph._nodes)
    ? graph._nodes
    : (Array.isArray(graph.nodes) ? graph.nodes : []);
  for (const node of nodes) {
    if (isTargetNode(node)) {
      syncDynamicSlots(node);
    }
    if (node?.subgraph && typeof node.subgraph === "object") {
      syncGraphNodes(node.subgraph, visited);
    }
  }
  for (const sub of iterCollection(graph._subgraphs)) {
    syncGraphNodes(sub, visited);
  }
  if (graph.subgraphs && graph.subgraphs !== graph._subgraphs) {
    for (const sub of iterCollection(graph.subgraphs)) {
      syncGraphNodes(sub, visited);
    }
  }
}

app.registerExtension({
  name: "QuantFunc.CondSelectDynamicSlots",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== TARGET_NODE) return;

    const origOnNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const res = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
      syncDynamicSlots(this);
      return res;
    };

    const origConfigure = nodeType.prototype.configure;
    nodeType.prototype.configure = function () {
      CONFIGURING.add(this);
      try {
        return origConfigure ? origConfigure.apply(this, arguments) : undefined;
      } finally {
        CONFIGURING.delete(this);
        scheduleSync(this);
      }
    };

    const origOnConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const res = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
      if (!CONFIGURING.has(this)) {
        scheduleSync(this);
      }
      return res;
    };

    const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (type, index, connected) {
      const res = origOnConnectionsChange ? origOnConnectionsChange.apply(this, arguments) : undefined;
      if (!CONFIGURING.has(this) && (type === undefined || type === INPUT_SLOT_TYPE)) {
        if (connected) {
          syncDynamicSlots(this);
        } else {
          scheduleSync(this);
        }
      }
      return res;
    };
  },
  afterConfigureGraph() {
    syncGraphNodes(app?.graph);
    if (app?.canvas?.graph && app.canvas.graph !== app.graph) {
      syncGraphNodes(app.canvas.graph);
    }
  },
});
