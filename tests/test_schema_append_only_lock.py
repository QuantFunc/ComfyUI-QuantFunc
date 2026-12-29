#!/usr/bin/env python3
"""Gate 1: Append-only ComfyUI node schema lock + web/quantfunc_loader_layout.js LAYOUT=11 verifier.

Enforces Track 3 v2.2 §4.6 / §5.1:
  - Tamper-proof SHA-256 verification of tests/canonical_schema_lock_v0024.json (0eaac2d baseline).
  - Strict prefix append-only INPUT_TYPES (required/optional) and FUNCTION / VALIDATE_INPUTS
    positional parameter compatibility across all 37 baseline nodes + QuantFuncUnloadVRAM (38 total).
  - QuantFuncLTXLoader refs_speedup tail placement + FastVAE/H3VAE positional parallel_config compat.
  - Real Node.js execution of web/quantfunc_loader_layout.js verifying LAYOUT == 11 and
    lossless migration of v0.0.24 (10-slot), v0.0.25-wip (11-slot mid-refs), layout 7/8/9, and
    layout 11 idempotency.
  - Executable mutation arms proving mid-list insertions and lock tampering fail closed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = REPO_ROOT / "tests" / "canonical_schema_lock_v0024.json"
JS_LAYOUT_PATH = REPO_ROOT / "web" / "quantfunc_loader_layout.js"

# Frozen canonical SHA-256 digest of tests/canonical_schema_lock_v0024.json (git ref 0eaac2d).
# Update ONLY alongside an explicitly approved schema baseline bump.
_EXPECTED_LOCK_SHA256 = "4047a68848738abbda625b4183a6bf8dcddb0e1ce6e1e4e7f526c13fe923a319"
_EXPECTED_BASELINE_NODE_COUNT = 37
_LINK_ONLY_INPUTS = frozenset({"parallel_config"})

# Explicitly certified widget default transitions (v0.0.25 Track 3 v2.2 S-2 & §4.1.3;
# v0.0.31 Design Doc #2: SeedVR2 960 = 60x60 patch aligned to eliminate right-edge 4-patch sliver ringing;
# v0.0.31 FlashVSR P0: shipped v1.0 weights use Buffer_LQ4x_Proj ("buffer"), v1.1 uses Causal_LQ4x_Proj ("causal")).
_APPROVED_DEFAULT_TRANSITIONS: dict[tuple[str, str], tuple[Any, Any]] = {
    ("QuantFuncFastCLIP", "attention_backend"): ("auto", "int8"),
    ("QuantFuncH3Loader", "refine_steps"): (0, 2),
    ("QuantFuncSeedVR2Upscale", "tile_size"): (1024, 960),
    ("QuantFuncFlashVSRLoader", "lq_proj_mode"): ("causal", "buffer"),
}

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import gen_schema_lock as _gsl  # noqa: E402


def _canonical_lock_digest(lock_data: dict[str, Any]) -> str:
    clean = {k: v for k, v in lock_data.items() if k != "sha256"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _verify_lock_integrity(lock_data: dict[str, Any], expected_sha: str = _EXPECTED_LOCK_SHA256) -> None:
    assert lock_data.get("schema_lock_version") == 2, "Unexpected schema_lock_version"
    nodes = lock_data.get("nodes")
    assert isinstance(nodes, dict) and len(nodes) == _EXPECTED_BASELINE_NODE_COUNT, (
        f"Expected {_EXPECTED_BASELINE_NODE_COUNT} baseline nodes, got {len(nodes) if isinstance(nodes, dict) else None}"
    )
    assert lock_data.get("node_count") == len(nodes), "node_count mismatch in lock file"
    computed = _canonical_lock_digest(lock_data)
    assert lock_data.get("sha256") == computed, (
        f"Lock file internal sha256 mismatch: embedded={lock_data.get('sha256')} computed={computed}"
    )
    assert computed == expected_sha, (
        f"Lock file canonical digest tampered: computed={computed} expected={expected_sha}"
    )


def _check_append_only(lock_data: dict[str, Any], live_schema: dict[str, Any]) -> None:
    base_nodes: dict[str, Any] = lock_data["nodes"]
    live_nodes: dict[str, Any] = live_schema["nodes"]

    missing = sorted(set(base_nodes) - set(live_nodes))
    assert not missing, f"Removed baseline node(s): {missing}"

    violations: list[str] = []
    for name, base in sorted(base_nodes.items()):
        cur = live_nodes[name]
        if cur.get("function") != base.get("function"):
            violations.append(
                f"{name}.FUNCTION changed: {base.get('function')!r} -> {cur.get('function')!r}"
            )
        for field in ("required_inputs", "optional_inputs"):
            b_list = list(base.get(field) or [])
            c_list = list(cur.get(field) or [])
            if c_list[: len(b_list)] != b_list:
                violations.append(
                    f"{name}.{field} prefix broken: expected prefix {b_list}, got {c_list}"
                )
        for sig_field in ("function_params", "validate_inputs_params"):
            b_sig = base.get(sig_field)
            c_sig = cur.get(sig_field)
            if b_sig is None:
                continue
            if c_sig is None:
                violations.append(f"{name}.{sig_field} was removed")
                continue
            b_pos = list(b_sig.get("positional") or [])
            c_pos = list(c_sig.get("positional") or [])
            if c_pos[: len(b_pos)] != b_pos:
                violations.append(
                    f"{name}.{sig_field}.positional prefix broken: expected prefix {b_pos}, got {c_pos}"
                )
        base_specs = base.get("input_specs") or {}
        cur_specs = cur.get("input_specs") or {}
        for inp_name, b_spec in sorted(base_specs.items()):
            c_spec = cur_specs.get(inp_name)
            if not isinstance(c_spec, dict):
                violations.append(f"{name}.{inp_name} input_specs missing")
                continue
            if c_spec.get("type") != b_spec.get("type"):
                violations.append(
                    f"{name}.{inp_name} type changed: {b_spec.get('type')!r} -> {c_spec.get('type')!r}"
                )
            if "default" in b_spec:
                b_def = b_spec["default"]
                c_def = c_spec.get("default")
                if c_def != b_def:
                    approved = _APPROVED_DEFAULT_TRANSITIONS.get((name, inp_name))
                    if approved != (b_def, c_def):
                        violations.append(
                            f"{name}.{inp_name} default changed unexpectedly: {b_def!r} -> {c_def!r}"
                        )
            if "choices" in b_spec:
                b_choices = list(b_spec["choices"])
                c_choices = list(c_spec.get("choices") or [])
                removed = [ch for ch in b_choices if ch not in c_choices]
                if removed:
                    violations.append(
                        f"{name}.{inp_name} removed COMBO choice(s): {removed}"
                    )
    assert not violations, "Append-only schema violations:\n  " + "\n  ".join(violations)


@pytest.fixture(scope="module")
def lock_data() -> dict[str, Any]:
    assert LOCK_PATH.is_file(), f"Missing canonical schema lock: {LOCK_PATH}"
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_schema() -> dict[str, Any]:
    return _gsl.extract_live_schema_subprocess(REPO_ROOT)


def test_lock_file_integrity_and_sha256(lock_data: dict[str, Any]) -> None:
    _verify_lock_integrity(lock_data)


def test_live_nodes_strict_prefix_append_only(
    lock_data: dict[str, Any], live_schema: dict[str, Any]
) -> None:
    _check_append_only(lock_data, live_schema)
    assert "QuantFuncUnloadVRAM" in live_schema["nodes"], "QuantFuncUnloadVRAM must be registered"
    assert live_schema["node_count"] >= _EXPECTED_BASELINE_NODE_COUNT + 1


def test_ltx_loader_refs_speedup_tail_and_vae_positional_compat(
    live_schema: dict[str, Any],
) -> None:
    nodes = live_schema["nodes"]

    ltx = nodes["QuantFuncLTXLoader"]
    assert ltx["optional_inputs"][-4:] == ["refine_steps", "refine_step_anchor", "refs_speedup", "gpu_devices"], (
        f"QuantFuncLTXLoader optional_inputs must place refs_speedup, gpu_devices at tail: {ltx['optional_inputs']}"
    )
    assert ltx["function_params"]["positional"][-5:] == [
        "refine_steps",
        "refine_step_anchor",
        "refine_step_pct",
        "refs_speedup",
        "gpu_devices",
    ], f"QuantFuncLTXLoader.load positional tail mismatch: {ltx['function_params']['positional']}"
    assert ltx["validate_inputs_params"]["positional"][-1] == "gpu_devices"

    fast_vae = nodes["QuantFuncFastVAE"]
    expected_fvae = ["vae_name", "backend", "precision", "attention_mode", "parallel_config"]
    assert fast_vae["function_params"]["positional"][: len(expected_fvae)] == expected_fvae
    assert fast_vae["validate_inputs_params"]["positional"][: len(expected_fvae)] == expected_fvae

    h3_vae = nodes["QuantFuncH3VAE"]
    expected_h3vae = ["vae_name", "dtype", "attention_mode", "parallel_config"]
    assert h3_vae["function_params"]["positional"][: len(expected_h3vae)] == expected_h3vae
    assert h3_vae["validate_inputs_params"]["positional"][: len(expected_h3vae)] == expected_h3vae


def _run_js_migration_cases(widget_orders: dict[str, list[str]], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    node_bin = shutil.which("node")
    assert node_bin, "Node.js is required to execute web/quantfunc_loader_layout.js migration verification"

    js_src = JS_LAYOUT_PATH.read_text(encoding="utf-8")
    m = re.search(r"\bconst\s+LAYOUT\s*=\s*(\d+)\s*;", js_src)
    assert m is not None and int(m.group(1)) == 12, (
        f"web/quantfunc_loader_layout.js must define const LAYOUT = 12 (got {m.group(1) if m else None})"
    )

    with tempfile.TemporaryDirectory(prefix="qf_layout_js_") as td:
        td_path = Path(td)
        (td_path / "scripts").mkdir(parents=True, exist_ok=True)
        (td_path / "web").mkdir(parents=True, exist_ok=True)
        (td_path / "scripts" / "app.js").write_text(
            "export const extensions = [];\n"
            "export const app = { registerExtension(ext) { extensions.push(ext); } };\n",
            encoding="utf-8",
        )
        # Re-point ../../scripts/app.js -> ../scripts/app.js inside temp package
        patched_js = js_src.replace("../../scripts/app.js", "../scripts/app.js")
        (td_path / "web" / "quantfunc_loader_layout.js").write_text(patched_js, encoding="utf-8")
        (td_path / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")

        driver = r"""
import { extensions } from "./scripts/app.js";
import { remappedValues } from "./web/quantfunc_loader_layout.js";

const payload = JSON.parse(process.argv[2]);
const { orders, cases } = payload;
const ext = extensions[0];
if (!ext || typeof ext.beforeRegisterNodeDef !== "function") {
  throw new Error("quantfunc_loader_layout.js did not register beforeRegisterNodeDef");
}

const DEFAULTS = {
  transformer: "default.safetensors",
  model_config: "auto",
  attention_backend: "auto",
  sparse_attn: "auto",
  step_cache: 0.0,
  block_cache: 0.0,
  quality_enhance: false,
  audio_enhance: false,
  refs_speedup: true,
  pinned_memory: false,
  refine_steps: 0,
  refine_step_anchor: "ends",
  gpu_devices: "auto",
};

const results = [];
for (const c of cases) {
  const order = orders[c.comfyClass];
  if (!order) throw new Error("Unknown comfyClass: " + c.comfyClass);
  function NodeCtor() {
    this.comfyClass = c.comfyClass;
    this.properties = {};
    this.widgets = order.map((name) => ({ name, value: DEFAULTS[name] }));
  }
  NodeCtor.prototype.configure = function (info) {
    this.properties = { ...(info.properties || {}) };
    if (Array.isArray(info.widgets_values)) {
      this.widgets.forEach((w, i) => {
        if (i < info.widgets_values.length) w.value = info.widgets_values[i];
      });
    }
  };
  ext.beforeRegisterNodeDef(NodeCtor, { name: c.comfyClass }, null);
  const inst = new NodeCtor();
  const saved = {
    properties: { ...(c.properties || {}) },
    widgets_values: [...c.widgets_values],
  };
  const directRemapped = remappedValues(
    c.comfyClass,
    order.map((name) => ({ name, value: DEFAULTS[name] })),
    saved,
  );
  inst.configure(saved);
  const byName = Object.fromEntries(inst.widgets.map((w) => [w.name, w.value]));
  results.push({
    name: c.name,
    qf_layout: inst.properties.qf_layout,
    byName,
    widgets_values: inst.widgets.map((w) => w.value),
    directRemapped,
  });
}
process.stdout.write(JSON.stringify(results));
"""
        driver_path = td_path / "driver.mjs"
        driver_path.write_text(driver, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(driver_path), json.dumps({"orders": widget_orders, "cases": cases})],
            cwd=str(td_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, f"Node migration runner failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        return json.loads(proc.stdout)


def test_loader_layout_js_v11_migration_via_node(live_schema: dict[str, Any]) -> None:
    nodes = live_schema["nodes"]
    widget_orders: dict[str, list[str]] = {}
    for name, spec in nodes.items():
        if name.startswith("QuantFunc") and name.endswith("Loader"):
            widget_orders[name] = [
                k
                for k in (spec["required_inputs"] + spec["optional_inputs"])
                if k not in _LINK_ONLY_INPUTS
            ]

    cases = [
        {
            "name": "ltx_v0024_layout10_10slot",
            "comfyClass": "QuantFuncLTXLoader",
            "properties": {"qf_layout": 10},
            "widgets_values": [
                "ltx25.safetensors", "ltx25", "auto", "balanced",
                0.08, 0.03, True, False, 2, "mid",
            ],
        },
        {
            "name": "ltx_v0025_wip_layout10_11slot_mid_refs_false",
            "comfyClass": "QuantFuncLTXLoader",
            "properties": {"qf_layout": 10},
            "widgets_values": [
                "ltx25.safetensors", "ltx25", "flash", "off",
                0.05, 0.02, True, False, True, 3, "ends",
            ],
        },
        {
            "name": "ltx_v0025_layout11_to_12",
            "comfyClass": "QuantFuncLTXLoader",
            "properties": {"qf_layout": 11},
            "widgets_values": [
                "ltx25.safetensors", "ltx25", "auto", "off",
                0.0, 0.0, True, False, 1, "start", False,
            ],
        },
        {
            "name": "ltx_v0025_layout12_idempotent",
            "comfyClass": "QuantFuncLTXLoader",
            "properties": {"qf_layout": 12},
            "widgets_values": [
                "ltx25.safetensors", "ltx25", "auto", "off",
                0.0, 0.0, True, False, 1, "start", False, "2x RTX 5090 (0,1)",
            ],
        },
        {
            "name": "moss_v0024_layout10_to_12",
            "comfyClass": "QuantFuncMOSSImageLoader",
            "properties": {"qf_layout": 10},
            "widgets_values": [
                "moss.safetensors", "moss", "int8", "off",
                0.0, 0.0, True, True, False, 1, "first",
            ],
        },
        {
            "name": "moss_layout9_pct_to_steps",
            "comfyClass": "QuantFuncMOSSImageLoader",
            "properties": {"qf_layout": 9},
            "widgets_values": [
                "moss.safetensors", "moss", "auto", "auto",
                0.0, 0.0, True, True, False, 5, "ends",
            ],
        },
    ]

    results = {r["name"]: r for r in _run_js_migration_cases(widget_orders, cases)}

    # 1) v0.0.24 10-slot LTX -> appends refs_speedup=True, gpu_devices="auto" at tail, preserves refine_steps=2, anchor="mid"
    r1 = results["ltx_v0024_layout10_10slot"]
    assert r1["qf_layout"] == 12
    assert r1["byName"]["quality_enhance"] is True
    assert r1["byName"]["pinned_memory"] is False
    assert r1["byName"]["refine_steps"] == 2
    assert r1["byName"]["refine_step_anchor"] == "mid"
    assert r1["byName"]["refs_speedup"] is True
    assert r1["byName"]["gpu_devices"] == "auto"
    assert r1["widgets_values"][-4:] == [2, "mid", True, "auto"]

    # 2) v0.0.25-wip 11-slot LTX (mid-slot refs_speedup=False, pinned_memory=True) -> moves refs_speedup before gpu_devices!
    r2 = results["ltx_v0025_wip_layout10_11slot_mid_refs_false"]
    assert r2["qf_layout"] == 12
    assert r2["byName"]["quality_enhance"] is True
    assert r2["byName"]["pinned_memory"] is True
    assert r2["byName"]["refine_steps"] == 3
    assert r2["byName"]["refine_step_anchor"] == "ends"
    assert r2["byName"]["refs_speedup"] is False
    assert r2["byName"]["gpu_devices"] == "auto"
    assert r2["widgets_values"][-5:] == [True, 3, "ends", False, "auto"]

    # 3) Layout 11 LTX -> migrates cleanly to layout 12 with gpu_devices="auto"
    r3 = results["ltx_v0025_layout11_to_12"]
    assert r3["qf_layout"] == 12
    assert r3["byName"]["refine_steps"] == 1
    assert r3["byName"]["refine_step_anchor"] == "start"
    assert r3["byName"]["refs_speedup"] is False
    assert r3["byName"]["gpu_devices"] == "auto"

    # 3b) Already layout 12 -> untouched (preserves explicit combo)
    r3b = results["ltx_v0025_layout12_idempotent"]
    assert r3b["qf_layout"] == 12
    assert r3b["byName"]["gpu_devices"] == "2x RTX 5090 (0,1)"

    # 3c) v0.0.24 non-LTX layout 10 -> migrates cleanly to layout 12 with gpu_devices="auto"
    r3c = results["moss_v0024_layout10_to_12"]
    assert r3c["qf_layout"] == 12
    assert r3c["byName"]["refine_steps"] == 1
    assert r3c["byName"]["refine_step_anchor"] == "first"
    assert r3c["byName"]["gpu_devices"] == "auto"

    # 4) MOSS layout 9 refine_step_pct=5 -> refine_steps=1, gpu_devices="auto"
    r4 = results["moss_layout9_pct_to_steps"]
    assert r4["qf_layout"] == 12
    assert r4["byName"]["refine_steps"] == 1
    assert r4["byName"]["refs_speedup"] is True
    assert r4["byName"]["gpu_devices"] == "auto"


def test_mutation_arm_mid_insertion_and_tamper_fail_closed(
    lock_data: dict[str, Any], live_schema: dict[str, Any]
) -> None:
    # Mutation 1: inserting a widget in the middle of optional_inputs MUST fail _check_append_only
    mut_widget = copy.deepcopy(live_schema)
    mut_widget["nodes"]["QuantFuncLTXLoader"]["optional_inputs"].insert(2, "injected_mid_widget")
    with pytest.raises(AssertionError, match="optional_inputs prefix broken"):
        _check_append_only(lock_data, mut_widget)

    # Mutation 2: inserting a positional param before parallel_config on FastVAE MUST fail
    mut_pos = copy.deepcopy(live_schema)
    mut_pos["nodes"]["QuantFuncFastVAE"]["function_params"]["positional"].insert(1, "injected_param")
    with pytest.raises(AssertionError, match="function_params.positional prefix broken"):
        _check_append_only(lock_data, mut_pos)

    # Mutation 3: silent tamper of canonical lock file MUST fail digest check
    mut_lock = copy.deepcopy(lock_data)
    mut_lock["nodes"]["QuantFuncLTXLoader"]["optional_inputs"].append("sneaky_edit")
    with pytest.raises(AssertionError, match="sha256 mismatch|digest tampered"):
        _verify_lock_integrity(mut_lock)

    # Mutation 4: silent widget default flip MUST fail _check_append_only
    mut_def = copy.deepcopy(live_schema)
    mut_def["nodes"]["QuantFuncLTXLoader"]["input_specs"]["step_cache"]["default"] = 0.25
    with pytest.raises(AssertionError, match="default changed unexpectedly"):
        _check_append_only(lock_data, mut_def)

    # Mutation 5: silent widget type change MUST fail _check_append_only
    mut_type = copy.deepcopy(live_schema)
    mut_type["nodes"]["QuantFuncLTXLoader"]["input_specs"]["step_cache"]["type"] = "INT"
    with pytest.raises(AssertionError, match="type changed"):
        _check_append_only(lock_data, mut_type)

    # Mutation 6: removing a COMBO choice MUST fail _check_append_only
    mut_combo = copy.deepcopy(live_schema)
    mut_combo["nodes"]["QuantFuncFastCLIP"]["input_specs"]["attention_backend"]["choices"].remove("auto")
    with pytest.raises(AssertionError, match="removed COMBO choice"):
        _check_append_only(lock_data, mut_combo)

    # Mutation 7 (M05): inserting gpu_devices in the middle of optional_inputs MUST fail _check_append_only
    mut_mid_gpu = copy.deepcopy(live_schema)
    opt_l = mut_mid_gpu["nodes"]["QuantFuncH3Loader"]["optional_inputs"]
    opt_l.remove("gpu_devices")
    opt_l.insert(2, "gpu_devices")
    with pytest.raises(AssertionError, match="optional_inputs prefix broken"):
        _check_append_only(lock_data, mut_mid_gpu)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
