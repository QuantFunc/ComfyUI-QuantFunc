// Improve inline code readability inside QuantFunc MarkdownNote nodes:
// ComfyUI's default MarkdownNote disables raw HTML and renders inline `code`
// in #007aff blue on a translucent chip, which has low contrast on the warm
// yellow-brown (#653) note background. This extension scopes bold black inline
// code with transparent background (no box/pill) to QuantFunc notes without
// changing note colors or affecting unrelated workflows or <pre><code> blocks.
import { app } from "../../scripts/app.js";

const STYLE_ID = "quantfunc-note-code-style";
const NOTE_ATTR = "data-qf-note";
const NOTE_SELECTOR = ".comfy-markdown-content, .comfy-markdown";

const STYLE_CSS = [
  `.comfy-markdown-content[${NOTE_ATTR}="1"] code,`,
  `.comfy-markdown[${NOTE_ATTR}="1"] code {`,
  "  color: #000000 !important;",
  "  background-color: transparent !important;",
  "  font-weight: 700 !important;",
  "  border-radius: 0 !important;",
  "  padding: 0 !important;",
  "}",
  `.comfy-markdown-content[${NOTE_ATTR}="1"] pre code,`,
  `.comfy-markdown[${NOTE_ATTR}="1"] pre code {`,
  "  color: var(--p-text-color) !important;",
  "  background-color: transparent !important;",
  "  font-weight: 400 !important;",
  "  padding: 0 !important;",
  "}",
].join("\n");

function hasQuantFuncNode(graph) {
  const nodes = graph?._nodes;
  if (!Array.isArray(nodes)) return false;
  return nodes.some((n) => {
    const kind = String(n?.comfyClass || n?.type || "");
    return kind.startsWith("QuantFunc");
  });
}

function isQuantFuncNoteElement(el, graphHasQf) {
  if (graphHasQf) return true;
  const text = String(el?.textContent || "");
  return text.includes("QuantFunc");
}

function ensureStyleInjected() {
  if (typeof document === "undefined" || !document.head) return null;
  let style = document.getElementById(STYLE_ID);
  if (!style) {
    style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = STYLE_CSS;
    document.head.appendChild(style);
  }
  return style;
}

function syncNoteElements() {
  if (typeof document === "undefined") return;
  const graphHasQf = hasQuantFuncNode(app?.graph) || hasQuantFuncNode(app?.canvas?.graph);
  const elements = document.querySelectorAll?.(NOTE_SELECTOR) || [];
  for (const el of elements) {
    const want = isQuantFuncNoteElement(el, graphHasQf);
    const has = el.getAttribute?.(NOTE_ATTR) === "1";
    if (want && !has) {
      el.setAttribute?.(NOTE_ATTR, "1");
    } else if (!want && has) {
      el.removeAttribute?.(NOTE_ATTR);
    }
  }
}

let scheduled = false;
function scheduleSync() {
  if (scheduled) return;
  scheduled = true;
  const run = () => {
    scheduled = false;
    syncNoteElements();
  };
  if (typeof queueMicrotask === "function") {
    queueMicrotask(run);
  } else {
    run();
  }
}

let observerInstalled = false;
function installObserver() {
  if (observerInstalled || typeof MutationObserver === "undefined" || typeof document === "undefined") {
    return;
  }
  const target = document.body || document.documentElement;
  if (!target) return;
  observerInstalled = true;
  const observer = new MutationObserver((mutations) => {
    for (const m of mutations) {
      if (m.addedNodes?.length || m.removedNodes?.length) {
        scheduleSync();
        return;
      }
    }
  });
  observer.observe(target, { childList: true, subtree: true });
}

app.registerExtension({
  name: "QuantFunc.NoteStyle",
  setup() {
    ensureStyleInjected();
    installObserver();
    syncNoteElements();
  },
  afterConfigureGraph() {
    ensureStyleInjected();
    scheduleSync();
  },
  nodeCreated(node) {
    const kind = String(node?.comfyClass || node?.type || "");
    if (kind === "MarkdownNote" || kind.startsWith("QuantFunc")) {
      ensureStyleInjected();
      scheduleSync();
    }
  },
});
