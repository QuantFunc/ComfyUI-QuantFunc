#!/usr/bin/env python3
"""Gate 3: Headless 44-workflow schema/semantic audit, LiteGraph link integrity, OpSec,
Arm C-CACHE-REGISTRY (32/32 exact), and strict 5-layer qf_internal/ DAG enforcement.

Enforces Track 3 v2.2 Sec.5.1 in pure-CPU headless mode (0 skips).
"""
from __future__ import annotations

import ast
import copy
import importlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = REPO_ROOT / "example_workflows"
QF_INTERNAL_DIR = REPO_ROOT / "qf_internal"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import _source_map as _sm  # noqa: E402
import public_opsec_ip_hygiene_test as _opsec  # noqa: E402

_EXPECTED_WORKFLOW_COUNT = 49
_EXPECTED_LOADER_COUNT = 56
_EXPECTED_REFS_SPEEDUP_COUNT = 46
_EXPECTED_FASTCLIP_COUNT = 40
_H3_DOUBLE_SAMPLING_WFS = frozenset({
    "QuantFunc-MiniMaxH3-fl2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-fl2va-flex-6step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-4step-double-sampling.json",
    "QuantFunc-MiniMaxH3-ref2va-flex-6step-double-sampling.json",
})

_SCALAR_WIDGET_TYPES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})
_SEED_WIDGET_NAMES = frozenset({"seed", "noise_seed"})
_DIT_LOADER_TYPES = frozenset({
    "QuantFuncLTXLoader",
    "QuantFuncH3Loader",
    "QuantFuncH3ImageLoader",
    "QuantFuncMOSSImageLoader",
    "QuantFuncKrea2Loader",
    "QuantFuncQwenImage21Loader",
    "QuantFuncFlux2Loader",
    "QuantFuncFlux3Loader",
    "QuantFuncQwenImageLoader",
    "QuantFuncWan22Loader",
    "QuantFuncScail2Loader",
    "QuantFuncIdeogram46Loader",
    "QuantFuncZImageLoader",
    "QuantFuncFibo2Loader",
})

# Arm C-CACHE-REGISTRY AST predicate (Track 3 v2.2 Sec.5.1)
_CACHE_NAME_RE = re.compile(r"(?:_CACHE|_REGISTRY|_POOL)$")
_CACHE_EXCLUDED = frozenset({"_MODEL_CACHE_IN_USE", "_PROVENANCE_COND_LIST_CLASSES"})
_CACHE_CTORS = frozenset({
    "dict",
    "list",
    "set",
    "OrderedDict",
    "defaultdict",
    "deque",
    "BoundedEstimateCache",
    "_LatentProvenanceRegistry",
    "NativeUpscalerPool",
})

# Strict 5-layer qf_internal/ DAG
_LAYER_OF_SUBPKG: dict[str, int] = {
    "_facade": -1,
    "capi": 0,
    "installer": 0,
    "introspection": 1,
    "runtime_policy": 1,
    "cond_select": 1,
    "clip": 2,
    "vae": 2,
    "model_patchers": 2,
    "vsr": 2,
    "enhance": 3,
    "nodes": 4,
}


def _is_widget_spec(spec: Any) -> bool:
    if not isinstance(spec, (tuple, list)) or not spec:
        return False
    first = spec[0]
    if isinstance(first, (list, tuple)):
        return True  # dropdown/combo widget
    if isinstance(first, str) and first in _SCALAR_WIDGET_TYPES:
        return True
    return False


def _widget_slots_for_node_cls(cls: Any) -> tuple[list[tuple[str, Any, bool]], set[str]]:
    """Return ordered serialized widget slots (name, spec, has_control_after_gen) and required input names."""
    if hasattr(cls, "INPUT_TYPES"):
        it = cls.INPUT_TYPES() or {}
        req = it.get("required") or {}
        opt = it.get("optional") or {}
        slots: list[tuple[str, Any, bool]] = []
        for section in (req, opt):
            for name, spec in section.items():
                if not _is_widget_spec(spec):
                    continue
                opts = spec[1] if (isinstance(spec, (tuple, list)) and len(spec) > 1 and isinstance(spec[1], dict)) else {}
                ctrl = False
                if name in _SEED_WIDGET_NAMES or opts.get("control_after_generate"):
                    ctrl = bool(opts.get("control_after_generate", name in _SEED_WIDGET_NAMES))
                slots.append((name, spec, ctrl))
        return slots, set(req.keys())
    if hasattr(cls, "define_schema"):
        sc = cls.define_schema()
        slots = []
        req_names: set[str] = set()
        raw_inputs = list(getattr(sc, "inputs", ()) or ())
        for inp in raw_inputs:
            name = str(getattr(inp, "id", "") or "")
            if not name:
                continue
            if not bool(getattr(inp, "optional", False)):
                req_names.add(name)
            io_type = str(getattr(inp, "io_type", "") or getattr(inp, "type", "") or "").upper()
            cls_name = type(inp).__name__.upper()
            if io_type in _SCALAR_WIDGET_TYPES or cls_name in {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"} or hasattr(inp, "options"):
                ctrl = name in _SEED_WIDGET_NAMES or bool(getattr(inp, "control_after_generate", False))
                slots.append((name, (io_type or cls_name,), ctrl))
        # Upstream V3 nodes (e.g. MiniMaxH3*Stage2) inherit their scalar schema from ComfyUI's
        # comfy_extras; under headless stubs, derive exact scalar widget slots from execute().
        if not slots and hasattr(cls, "execute"):
            import inspect

            _v3_link_params = {
                "positive", "negative", "vae", "audio_vae", "clip", "model",
                "first_frame", "last_frame", "ref_images", "ref_videos",
                "ref_video_audios", "ref_audios", "latent", "image", "mask",
            }
            for pname, p in inspect.signature(cls.execute).parameters.items():
                if pname in ("self", "cls") or pname in _v3_link_params:
                    continue
                slots.append((pname, ("V3_SCALAR",), pname in _SEED_WIDGET_NAMES))
                if p.default is inspect.Parameter.empty:
                    req_names.add(pname)
        return slots, req_names
    return [], set()


def _map_widgets_values(
    slots: list[tuple[str, Any, bool]],
    widgets_values: list[Any],
) -> dict[str, Any]:
    """Map positional widgets_values array to widget names (accounting for control_after_generate)."""
    out: dict[str, Any] = {}
    idx = 0
    for name, _spec, has_ctrl in slots:
        if idx >= len(widgets_values):
            break
        out[name] = widgets_values[idx]
        idx += 1
        if has_ctrl and idx < len(widgets_values) and widgets_values[idx] in (
            "fixed", "increment", "decrement", "randomize"
        ):
            idx += 1
    return out


def _expected_serialized_len_range(slots: list[tuple[str, Any, bool]]) -> tuple[int, int]:
    base = len(slots)
    extra = sum(1 for _n, _s, has_ctrl in slots if has_ctrl)
    return (base, base + extra)


@pytest.fixture(scope="module")
def live_node_classes() -> dict[str, Any]:
    import importlib.util

    with _sm.install_comfy_stubs():
        spec = importlib.util.spec_from_file_location(
            "qf_gate3_live_pkg",
            str(REPO_ROOT / "__init__.py"),
            submodule_search_locations=[str(REPO_ROOT)],
        )
        assert spec is not None and spec.loader is not None
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["qf_gate3_live_pkg"] = pkg
        try:
            spec.loader.exec_module(pkg)
            yield dict(getattr(pkg, "NODE_CLASS_MAPPINGS", {}) or {})
        finally:
            for k in list(sys.modules):
                if k == "qf_gate3_live_pkg" or k.startswith("qf_gate3_live_pkg."):
                    sys.modules.pop(k, None)


def _check_litegraph_link_integrity(
    wf_name: str,
    wf_doc: dict[str, Any],
    node_classes: dict[str, Any],
) -> list[str]:
    """Audit LiteGraph mode:2 (MUTE) / mode:4 (BYPASS) link hazards for a single workflow."""
    errors: list[str] = []
    nodes = wf_doc.get("nodes") or []
    links = wf_doc.get("links") or []

    node_by_id = {n["id"]: n for n in nodes if isinstance(n, dict) and "id" in n}
    link_by_id: dict[int, tuple[int, int, int, int, Any]] = {}
    for lk in links:
        if isinstance(lk, list) and len(lk) >= 5:
            link_by_id[int(lk[0])] = (int(lk[1]), int(lk[2]), int(lk[3]), int(lk[4]), lk[5] if len(lk) > 5 else None)

    for n in nodes:
        if not isinstance(n, dict):
            continue
        dst_mode = int(n.get("mode", 0) or 0)
        if dst_mode != 0:
            continue
        dst_type = str(n.get("type") or "")
        dst_cls = node_classes.get(dst_type)
        _, req_names = _widget_slots_for_node_cls(dst_cls) if dst_cls is not None else ([], set())

        for inp in n.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            lid = inp.get("link")
            if lid is None:
                continue
            lk = link_by_id.get(int(lid))
            if lk is None:
                errors.append(f"{wf_name}: node {n['id']}({dst_type}) input {inp.get('name')} references missing link {lid}")
                continue
            src_id, _src_slot, _dst_id, _dst_slot, lk_type = lk
            src = node_by_id.get(src_id)
            if src is None:
                continue
            src_mode = int(src.get("mode", 0) or 0)
            src_type = str(src.get("type") or "")
            if src_mode not in (2, 4):
                continue

            # Rule 1: No mode in (2, 4) node referencing "example.png" wired to an active node
            wvals = src.get("widgets_values")
            if isinstance(wvals, list) and any(isinstance(v, str) and "example.png" in v.lower() for v in wvals):
                errors.append(
                    f"{wf_name}: muted/bypassed node {src_id}({src_type}, mode={src_mode}) with example.png "
                    f"is wired into active node {n['id']}({dst_type}).{inp.get('name')}"
                )

            # Rule 2: No mode in (2, 4) QuantFuncNativeLoRA wired in an active MODEL chain
            if src_type == "QuantFuncNativeLoRA":
                errors.append(
                    f"{wf_name}: muted/bypassed QuantFuncNativeLoRA node {src_id}(mode={src_mode}) "
                    f"is wired into active node {n['id']}({dst_type}).{inp.get('name')}"
                )

            # Rule 3: No mode==2 (MUTE) or non-passthrough mode==4 (BYPASS) feeding a required input of active node
            inp_name = str(inp.get("name") or "")
            is_required = inp_name in req_names
            if is_required:
                if src_mode == 2:
                    errors.append(
                        f"{wf_name}: MUTE (mode=2) node {src_id}({src_type}) feeds required input "
                        f"{n['id']}({dst_type}).{inp_name}"
                    )
                elif src_mode == 4:
                    # Bypass passes through ONLY when src has an active matching-type input link
                    src_inputs = src.get("inputs") or []
                    has_passthrough = any(
                        isinstance(si, dict) and si.get("link") is not None and si.get("type") == lk_type
                        for si in src_inputs
                    )
                    if not has_passthrough:
                        errors.append(
                            f"{wf_name}: non-passthrough BYPASS (mode=4) node {src_id}({src_type}) feeds required input "
                            f"{n['id']}({dst_type}).{inp_name}"
                        )
    return errors


def _validate_node_widget_enums(
    wf_name: str,
    node: dict[str, Any],
    slots: list[tuple[str, Any, bool]],
    mapped: dict[str, Any],
) -> list[str]:
    """Validate static enum/combo widget values against live node INPUT_TYPES() candidate lists."""
    errors: list[str] = []
    ntype = str(node.get("type") or "")
    for name, spec, _has_ctrl in slots:
        if not (isinstance(spec, (tuple, list)) and spec and isinstance(spec[0], (list, tuple))):
            continue
        cands = list(spec[0])
        if len(cands) < 2:
            continue
        if name in mapped and mapped[name] not in cands:
            errors.append(
                f"{wf_name}: node {node.get('id')}({ntype}).{name}={mapped[name]!r} "
                f"not in allowed choices {cands!r}"
            )
    return errors


def test_all_44_workflows_schema_sacrosanct_defaults_and_litegraph_integrity(
    live_node_classes: dict[str, Any],
) -> None:
    wf_files = sorted(WORKFLOWS_DIR.glob("*.json"))
    assert len(wf_files) == _EXPECTED_WORKFLOW_COUNT, (
        f"Expected {_EXPECTED_WORKFLOW_COUNT} workflows, found {len(wf_files)}"
    )

    loader_count = 0
    refs_speedup_count = 0
    fastclip_count = 0
    errors: list[str] = []

    for wf_path in wf_files:
        doc = json.loads(wf_path.read_text(encoding="utf-8"))
        errors.extend(_check_litegraph_link_integrity(wf_path.name, doc, live_node_classes))

        for node in doc.get("nodes") or []:
            if not isinstance(node, dict):
                continue
            ntype = str(node.get("type") or "")
            if not ntype.startswith("QuantFunc"):
                continue
            cls = live_node_classes.get(ntype)
            if cls is None:
                errors.append(f"{wf_path.name}: unknown QuantFunc node type {ntype!r}")
                continue
            slots, _req = _widget_slots_for_node_cls(cls)
            wvals = node.get("widgets_values")
            if not isinstance(wvals, list):
                continue
            min_len, max_len = _expected_serialized_len_range(slots)
            if not (min_len <= len(wvals) <= max_len):
                errors.append(
                    f"{wf_path.name}: node {node.get('id')}({ntype}) widgets_values len={len(wvals)} "
                    f"outside expected [{min_len}, {max_len}]"
                )
            mapped = _map_widgets_values(slots, wvals)
            errors.extend(_validate_node_widget_enums(wf_path.name, node, slots, mapped))

            # Every QuantFunc DiT loader must be stamped qf_layout == 12
            if ntype in _DIT_LOADER_TYPES:
                loader_count += 1
                qf_layout = (node.get("properties") or {}).get("qf_layout")
                if qf_layout != 12:
                    errors.append(f"{wf_path.name}: loader {node.get('id')}({ntype}) qf_layout={qf_layout} != 12")
                if "refs_speedup" in mapped:
                    refs_speedup_count += 1
                    if mapped["refs_speedup"] is not True:
                        errors.append(
                            f"{wf_path.name}: loader {node.get('id')}({ntype}) refs_speedup={mapped['refs_speedup']!r} != True"
                        )
                if "refine_steps" in mapped:
                    expected_refine = 2 if wf_path.name in _H3_DOUBLE_SAMPLING_WFS else 0
                    if mapped["refine_steps"] != expected_refine or isinstance(mapped["refine_steps"], bool):
                        errors.append(
                            f"{wf_path.name}: loader {node.get('id')}({ntype}) refine_steps={mapped['refine_steps']!r} != {expected_refine}"
                        )

            # Sacrosanct S-2: 38/38 QuantFuncFastCLIP nodes default to attention_backend == "int8"
            if ntype == "QuantFuncFastCLIP":
                fastclip_count += 1
                if mapped.get("attention_backend") != "int8":
                    errors.append(
                        f"{wf_path.name}: QuantFuncFastCLIP node {node.get('id')} "
                        f"attention_backend={mapped.get('attention_backend')!r} != 'int8'"
                    )

    assert not errors, "Workflow semantic/schema lint failures:\n  " + "\n  ".join(errors)
    assert loader_count == _EXPECTED_LOADER_COUNT, f"Expected {_EXPECTED_LOADER_COUNT} loaders, got {loader_count}"
    assert refs_speedup_count == _EXPECTED_REFS_SPEEDUP_COUNT, (
        f"Expected {_EXPECTED_REFS_SPEEDUP_COUNT} refs_speedup loaders, got {refs_speedup_count}"
    )
    assert fastclip_count == _EXPECTED_FASTCLIP_COUNT, (
        f"Expected {_EXPECTED_FASTCLIP_COUNT} QuantFuncFastCLIP nodes, got {fastclip_count}"
    )


def test_mutation_arm_litegraph_muted_hazard_fails_closed(
    live_node_classes: dict[str, Any],
) -> None:
    # Mutation 1: muted LoadImage with example.png wired into active node MUST fail
    mut_img_wf = {
        "nodes": [
            {"id": 1, "type": "LoadImage", "mode": 2, "widgets_values": ["example.png", "image"], "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [10]}]},
            {"id": 2, "type": "QuantFuncRegionRefine", "mode": 0, "inputs": [{"name": "image", "type": "IMAGE", "link": 10}]},
        ],
        "links": [[10, 1, 0, 2, 0, "IMAGE"]],
    }
    errs1 = _check_litegraph_link_integrity("mut_img.json", mut_img_wf, live_node_classes)
    assert any("example.png" in e for e in errs1), f"Expected example.png hazard error, got {errs1}"

    # Mutation 2: muted QuantFuncNativeLoRA wired into active MODEL chain MUST fail
    mut_lora_wf = {
        "nodes": [
            {"id": 1, "type": "QuantFuncNativeLoRA", "mode": 2, "outputs": [{"name": "MODEL", "type": "MODEL", "links": [11]}]},
            {"id": 2, "type": "KSampler", "mode": 0, "inputs": [{"name": "model", "type": "MODEL", "link": 11}]},
        ],
        "links": [[11, 1, 0, 2, 0, "MODEL"]],
    }
    errs2 = _check_litegraph_link_integrity("mut_lora.json", mut_lora_wf, live_node_classes)
    assert any("QuantFuncNativeLoRA" in e for e in errs2), f"Expected muted LoRA hazard error, got {errs2}"

    # Mutation 3: bogus enum widget value on QuantFunc-Kandinsky-6.0-VSR-2.0.json MUST fail closed
    kvsr_doc = json.loads((WORKFLOWS_DIR / "QuantFunc-Kandinsky-6.0-VSR-2.0.json").read_text(encoding="utf-8"))
    unode = next(n for n in kvsr_doc["nodes"] if n.get("type") == "QuantFuncKandinskyVideoSRUpscale")
    u_cls = live_node_classes["QuantFuncKandinskyVideoSRUpscale"]
    u_slots, _ = _widget_slots_for_node_cls(u_cls)
    u_wvals = list(unode["widgets_values"])
    u_wvals[-1] = "bogus"  # stitch_mode enum
    u_mapped = _map_widgets_values(u_slots, u_wvals)
    errs3 = _validate_node_widget_enums("QuantFunc-Kandinsky-6.0-VSR-2.0.json", unode, u_slots, u_mapped)
    assert any("stitch_mode" in e and "bogus" in e for e in errs3), f"Expected bogus enum error, got {errs3}"


def test_public_opsec_ip_hygiene_zero_violations() -> None:
    all_errors: list[str] = []
    all_errors.extend(_opsec.check_tier1(REPO_ROOT))
    all_errors.extend(_opsec.check_tier2(REPO_ROOT))
    all_errors.extend(_opsec.check_tier3(REPO_ROOT))
    all_errors.extend(_opsec.check_auth_opsec(REPO_ROOT))
    assert not all_errors, "OpSec hygiene violations:\n  " + "\n  ".join(all_errors)


def _is_cache_rhs(node: ast.AST | None) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.IfExp):
        return _is_cache_rhs(node.body) or _is_cache_rhs(node.orelse)
    if isinstance(node, (ast.Dict, ast.List, ast.Set)):
        return True
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        return name in _CACHE_CTORS
    return False


def _find_module_caches_in_source(source: str, filename: str) -> set[str]:
    tree = ast.parse(source, filename=filename)
    found: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if _is_cache_rhs(stmt.value):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and _CACHE_NAME_RE.search(tgt.id) and tgt.id not in _CACHE_EXCLUDED:
                        found.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if _is_cache_rhs(stmt.value) and _CACHE_NAME_RE.search(stmt.target.id) and stmt.target.id not in _CACHE_EXCLUDED:
                found.add(stmt.target.id)
    return found


def test_arm_c_cache_registry_exact_100_percent_and_mutation() -> None:
    discovered: dict[str, list[str]] = {}
    py_files = sorted(list(REPO_ROOT.glob("*.py")) + list(QF_INTERNAL_DIR.rglob("*.py")))
    for p in py_files:
        for sym in _find_module_caches_in_source(p.read_text(encoding="utf-8"), str(p)):
            discovered.setdefault(sym, []).append(str(p.relative_to(REPO_ROOT)))

    with _sm.install_comfy_stubs():
        for p in sorted(QF_INTERNAL_DIR.rglob("*.py")):
            rel = p.relative_to(REPO_ROOT).with_suffix("")
            mod_name = ".".join(rel.parts)
            if mod_name.endswith(".__init__"):
                mod_name = mod_name[:-9]
            importlib.import_module(mod_name)
        import qf_internal.runtime_policy.cache_registry as cr

        registered = set(cr.CACHE_REGISTRY.registered_symbol_names())

    unregistered = sorted(set(discovered) - registered)
    assert len(discovered) >= 30, f"Expected >= 30 module-level caches, found {len(discovered)}"
    assert not unregistered, f"Arm C-CACHE-REGISTRY violation: unregistered caches {unregistered}"

    # Executable mutation arm: an unregistered _UNREG_TEST_CACHE = {} or NativeUpscalerPool MUST be flagged
    mut_syms = _find_module_caches_in_source(
        "_UNREG_TEST_CACHE = {}\n_UNREG_TEST_POOL = NativeUpscalerPool(name='mut', isolate_by_auth=True)\n",
        "<mut>",
    )
    assert "_UNREG_TEST_CACHE" in mut_syms
    assert "_UNREG_TEST_CACHE" not in registered
    assert "_UNREG_TEST_POOL" in mut_syms
    assert "_UNREG_TEST_POOL" not in registered


def _check_layer_imports_for_source(rel_path_posix: str, source: str) -> list[str]:
    """Check one qf_internal/**/*.py file for upward DAG imports."""
    parts = rel_path_posix.split("/")
    if len(parts) < 2 or parts[0] != "qf_internal":
        return []
    if len(parts) == 2:
        src_subpkg = parts[1].removesuffix(".py")
    else:
        src_subpkg = parts[1]
    if src_subpkg == "__init__":
        return []
    assert src_subpkg in _LAYER_OF_SUBPKG, f"Unknown qf_internal subpackage {src_subpkg!r} in {rel_path_posix}"
    src_layer = _LAYER_OF_SUBPKG[src_subpkg]

    # Package directory parts for resolving relative imports
    pkg_parts = parts[:-1] if parts[-1] != "__init__.py" else parts[:-1]
    tree = ast.parse(source, filename=rel_path_posix)
    violations: list[str] = []

    def _check_target(dst_subpkg: str, lineno: int, raw: str) -> None:
        if dst_subpkg == "_facade" or dst_subpkg not in _LAYER_OF_SUBPKG:
            return
        dst_layer = _LAYER_OF_SUBPKG[dst_subpkg]
        if src_layer < dst_layer:
            violations.append(
                f"Upward import violation in {rel_path_posix}:{lineno}: "
                f"L{src_layer}({src_subpkg}) -> L{dst_layer}({dst_subpkg}) via {raw!r}"
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name.startswith("qf_internal."):
                    dst = name.split(".")[1]
                    _check_target(dst, node.lineno, name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                mod = node.module or ""
                if mod == "qf_internal":
                    for alias in node.names:
                        _check_target(alias.name, node.lineno, f"from qf_internal import {alias.name}")
                elif mod.startswith("qf_internal."):
                    dst = mod.split(".")[1]
                    _check_target(dst, node.lineno, f"from {mod} import ...")
            else:
                # Relative import inside qf_internal
                up = node.level - 1
                if up >= len(pkg_parts):
                    continue
                base = pkg_parts[: len(pkg_parts) - up]
                if not base or base[0] != "qf_internal":
                    continue
                if len(base) >= 2:
                    dst = base[1]
                    _check_target(dst, node.lineno, f"from {'.' * node.level}{node.module or ''}")
                else:
                    if node.module:
                        dst = node.module.split(".")[0]
                        _check_target(dst, node.lineno, f"from {'.' * node.level}{node.module}")
                    else:
                        for alias in node.names:
                            _check_target(alias.name, node.lineno, f"from {'.' * node.level} import {alias.name}")
    return violations


def test_strict_5_layer_qf_internal_dag_and_mutation() -> None:
    violations: list[str] = []
    py_files = sorted(QF_INTERNAL_DIR.rglob("*.py"))
    assert len(py_files) >= 90, f"Expected >= 90 files under qf_internal/, found {len(py_files)}"
    for p in py_files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        violations.extend(_check_layer_imports_for_source(rel, p.read_text(encoding="utf-8")))
    assert not violations, "5-layer DAG violations:\n  " + "\n  ".join(violations)

    # Executable mutation arm: L1 (runtime_policy) importing L3 (enhance) MUST raise violation
    mut_viol = _check_layer_imports_for_source(
        "qf_internal/runtime_policy/mut_bad.py",
        "from ..enhance import detector\n",
    )
    assert any("Upward import violation" in v for v in mut_viol), f"Expected upward violation, got {mut_viol}"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
