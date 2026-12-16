// The API key row of the QuantFunc loaders: optional and empty by default until the user enters a
// personal key; a key typed here wins and is saved to user config.json, while leaving it empty uses any key in
// QUANTFUNC_API_KEY / user config.json / shipped config.default.json (and is never needed for official offline
// checkpoints). Clearing a previously saved row POSTs {key: "", clear: true} to clear user config.json. It is
// ComfyUI's native text widget (label on the left, value on the right, like every other row), placed
// with the value inputs above the switches, on exactly the QuantFunc nodes that declare the hidden `api_key` input
// (qf_api_key.add_api_key_input).
//
// ComfyUI saves every widget value into the workflow and every prompt input into each image and video it saves, and it
// has no secret widget for custom nodes. So the row keeps the key out of both:
//  * it is never saved into a workflow (serialize = false): saved and exported workflows, copy and paste, undo and the
//    workflow inside every image carry no key;
//  * the widget's value is only ever empty or the SHORTENED key (qf_ + its first and last 4 characters): the whole key
//    lives in this script, never on the widget. Clicking the row opens ComfyUI's value dialog EMPTY and masked, and the
//    typed key goes straight here; in the Vue node view the inline input holds it (masked) only while it is being typed
//    (and shortened/masked values containing "…" are never treated as typed keys);
//  * a queued prompt carries only "" or a reference: a typed key is POSTed to /quantfunc/api_key and stays in the
//    ComfyUI process (qf_api_key.py), so the prompt inside every image, history and "Export (API)" carry no key.
// The browser keeps no copy: user config.json is where a personal key persists, and the server only sends it shortened.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const WITH_FIELD = new Set();             // node classes that get the row (beforeRegisterNodeDef fills it)
const ROWS = new Set();                   // each live row's refresh: a key saved from one row is every row's config.json key
const ROUTE = "/quantfunc/api_key";
const SHOWN_END = 4;                      // characters of a typed key shown at each end
const SWITCH_TYPES = new Set(["toggle", "boolean"]);   // the BOOLEAN widgets the row goes above

// A typed key as the row shows it: the prefix and SHOWN_END characters at each end, the rest elided. Text too short to
// elide shows only the prefix, so the row never shows a whole key.
function shortened(key) {
  const head = key.startsWith("qf_") ? "qf_" : "";
  const body = key.slice(head.length);
  if (!key) return "";
  return body.length > 2 * SHOWN_END ? `${head}${body.slice(0, SHOWN_END)}…${body.slice(-SHOWN_END)}` : `${head}…`;
}

const SHOWING_API_KEY_EVENT = "quantfunc:api_key_updated";

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener(SHOWING_API_KEY_EVENT, (ev) => {
    const shown = ev?.detail?.shown;
    if (typeof shown === "string") {
      for (const refresh of ROWS) refresh(shown, true);
      return;
    }
    api.fetchApi(ROUTE).then((res) => (res.ok ? res.json() : {})).then((answer) => {
      if (typeof answer?.shown === "string") {
        for (const refresh of ROWS) refresh(answer.shown, true);
      }
    }, () => {});
  });
}

app.registerExtension({
  name: "QuantFunc.ApiKey",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name?.startsWith("QuantFunc") && nodeData?.input?.hidden?.api_key) WITH_FIELD.add(nodeData.name);
  },
  nodeCreated(node) {
    if (!WITH_FIELD.has(node.comfyClass)) return;
    let typed = "";     // the key typed in ("": optional / uses default or env key); never on the widget
    let saved = "";     // user config.json's key as the server shows it (shortened; "" by default)
    let pendingClear = false;
    let inflightClear = null;
    const widget = node.addWidget("text", "api_key", "", () => {}, { placeholder: "Optional (leave empty)" });
    widget.tooltip = "Optional QuantFunc API key (leave empty by default — not needed for official checkpoints or the " +
                     "default/env key). Saved only to config.json, never into workflows or images.";
    const show = () => {
      widget.value = typed ? shortened(typed) : saved;
      node.setDirtyCanvas?.(true, true);
    };
    // Hand a typed key (or explicit clear) to ComfyUI: keeps key behind a reference and persists valid key to config.json.
    const post = async (key, clear = false) => {
      const payload = clear ? { key: "", clear: true } : { key };
      const res = await api.fetchApi(ROUTE, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`QuantFunc: the API key could not be handed to ComfyUI (HTTP ${res.status}); nothing was queued.`);
      const answer = await res.json();
      if (answer.shown !== undefined) for (const refresh of ROWS) refresh(answer.shown);
      return answer.ref;
    };
    const clearSaved = () => {
      pendingClear = false;
      if (inflightClear) return inflightClear;
      const prevSaved = saved;
      saved = "";
      show();
      const p = post("", true)
        .catch((err) => {
          if (saved === "") {
            saved = prevSaved;
            if (!typed) show();
          }
          throw err;
        })
        .finally(() => {
          if (inflightClear === p) inflightClear = null;
        });
      inflightClear = p;
      return p;
    };
    const refresh = (shown, clearTyped = false) => {
      if (clearTyped) {
        typed = "";
        pendingClear = false;
      }
      saved = shown;
      show();
    };
    ROWS.add(refresh);
    const onRemoved = node.onRemoved;
    node.onRemoved = function () { ROWS.delete(refresh); return onRemoved?.apply(this, arguments); };
    // A finished entry: the text the user typed (the shortened form itself, left as it was, is no new key).
    const commit = (text) => {
      pendingClear = false;
      if (text === null || text === undefined) return;             // the dialog was cancelled
      const whole = String(text).trim();
      if (whole.includes("…")) { show(); return; }
      typed = whole;
      if (typed) {
        show();
        const run = () => post(typed).catch(() => {});             // a refused POST fails the queue loudly instead
        if (inflightClear) inflightClear.then(run, run);
        else run();
      } else if (saved) {
        clearSaved().catch(() => {});                              // clearing a previously saved key resets config.json
      } else {
        show();
      }
    };
    // Canvas: ComfyUI's own value dialog, opened EMPTY and masked, so the whole key never passes through widget.value.
    widget.onClick = ({ e, canvas }) => {
      canvas.prompt("API key", "", commit, e)?.querySelector?.("input.value")?.setAttribute("type", "password");
    };
    // Vue node view: the inline input writes widget.value and calls this on every keystroke, so the entry is committed
    // (and the row shortened) when that input loses focus. Never treat a masked/shortened value ("…") as a typed key.
    widget.callback = (value) => {
      const input = document.activeElement;
      if (input instanceof HTMLInputElement && input.closest?.(`[data-node-id="${node.id}"]`)) {
        const raw = String(value ?? "").trim();
        if (!raw.includes("…")) {
          typed = raw;
          pendingClear = !raw && Boolean(saved);
          input.type = "password";                                 // mask real entry while it is typed
        } else {
          pendingClear = false;
        }
        if (!input.dataset.qfApiKey) {
          input.dataset.qfApiKey = "1";
          input.addEventListener("blur", () => {
            delete input.dataset.qfApiKey;
            input.type = "text";
            commit(input.value);
          }, { once: true });
        }
        return;
      }
      commit(value);
    };
    widget.serialize = false;   // never in a saved workflow
    widget.serializeValue = async () => {
      if (typed && !typed.includes("…")) {
        if (inflightClear) await inflightClear.catch(() => {});
        return post(typed);
      }
      if (inflightClear) {
        await inflightClear;
        return "";
      }
      if (pendingClear) {
        await clearSaved();
        return "";
      }
      return "";
    };
    // With the value inputs: just above the first switch.
    const first = node.widgets.findIndex((w) => w !== widget && SWITCH_TYPES.has(w.type));
    if (first >= 0) node.widgets.splice(first, 0, ...node.widgets.splice(node.widgets.indexOf(widget), 1));
    api.fetchApi(ROUTE).then((res) => (res.ok ? res.json() : {})).then((answer) => { saved = answer.shown ?? ""; show(); },
                                                                      () => {});
    show();
  },
});
