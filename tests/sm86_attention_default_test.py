#!/usr/bin/env python3
"""PC Engine attention backend contract across all 4 consumer SMs (SM75/86/89/120).

QuantFunc PC Engine replaces crashing external backends with unified built-in attention
choices ["auto", "int8", "i4xi8", "int4", "fp16"] (default "auto" on every consumer SM and OS,
including SM86 Windows) plus compatibility aliases for saved workflows:
  legacy int8 aliases -> "int8"
  "int4_pv8" / "i4xi8" -> "i4xi8"
  "fp16_native" / "native" / "flash" -> "fp16"
  "auto" / None / "" -> "i4xi8"
Unknown backend names are refused loudly (ValueError).
"""
import ast
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PLUGIN = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from _source_map import read_logical_source  # noqa: E402
_INIT = os.path.join(_PLUGIN, "__init__.py")


def _source():
    return read_logical_source(_PLUGIN, "__init__.py")


def _extract_fn_src(src, name):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node)
    return None


def _extract_assign(src, name):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def _policy_namespace(src):
    ns = {}
    for const in ("_ATTN_BACKENDS", "_ATTN_BACKEND_ALIASES"):
        ns[const] = _extract_assign(src, const)
        if ns[const] is None:
            raise AssertionError(f"{const} not found in __init__.py")
    for fn in ("_attn_backend_default", "_attn_backend_choices", "_attn_backend_to_engine", "_validate_attn_backend"):
        code = _extract_fn_src(src, fn)
        if not code:
            raise AssertionError(f"{fn} not found in __init__.py")
        exec(compile(code, _INIT, "exec"), ns)  # noqa: S102
    return ns


def _load_plugin():
    comfy_root = os.environ.get("COMFY_ROOT")
    if not comfy_root:
        guess = os.path.dirname(os.path.dirname(_PLUGIN))
        comfy_root = guess if os.path.isfile(os.path.join(guess, "folder_paths.py")) else None
    if not comfy_root:
        return None, "no COMFY_ROOT"
    for p in (comfy_root, _PLUGIN):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.argv = [sys.argv[0], "--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths  # noqa: F401
    spec = importlib.util.spec_from_file_location("qf_plugin_attn_under_test", _INIT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qf_plugin_attn_under_test"] = mod
    spec.loader.exec_module(mod)
    if not getattr(mod, "_IMPORT_OK", False):
        return None, "_IMPORT_OK is False"
    return mod, None


def main():
    failures, passed = [], [0]

    def check(label, ok):
        print(f"{'PASS' if ok else 'FAIL'} {label}")
        if ok:
            passed[0] += 1
        else:
            failures.append(label)

    src = _source()
    ns = _policy_namespace(src)
    want_choices = ["auto", "int8", "i4xi8", "int4", "fp16"]
    check(f"canonical choices are {want_choices}",
          ns["_ATTN_BACKENDS"] == want_choices)

    for cc in ((7, 5), (8, 6), (8, 9), (12, 0), None):
        for plat in ("win32", "linux"):
            check(f"default auto on cc={cc} plat={plat}", ns["_attn_backend_default"](cc, plat)[0] == "auto")
            check(f"choices unified on cc={cc}", ns["_attn_backend_choices"](cc) == want_choices)

    to_engine = ns["_attn_backend_to_engine"]
    expected = {
        None: "i4xi8", "": "i4xi8", "auto": "i4xi8",
        "int8": "int8", "i4xi8": "i4xi8", "int4_pv8": "i4xi8", "int4": "int4", "fp16": "fp16",
        "I4XI8": "i4xi8", "INT4_PV8": "i4xi8", "  i4xi8  ": "i4xi8", "  INT4_PV8\t": "i4xi8",
        "qfa": "int8", "sage": "int8",
        "fp16_native": "fp16", "native": "fp16", "flash": "fp16",
    }
    for raw, want in expected.items():
        check(f"alias {raw!r} -> {want!r}", to_engine(raw) == want and ns["_validate_attn_backend"](raw) is True)

    for bad in ("xformers", "triton", "sdpa", "bogus", "   ", 123, False):
        try:
            to_engine(bad)
            ok = False
        except ValueError:
            ok = True
        check(f"invalid backend {bad!r} refused loudly", ok and isinstance(ns["_validate_attn_backend"](bad), str))

    # Tooltip carries no banned terms (default + QuantFuncIdeogram46Loader custom tooltip)
    import _banned_terms as bt
    input_src = _extract_fn_src(src, "_attn_backend_input") or ""
    strings = "".join(v.value for v in ast.walk(ast.parse(input_src))
                      if isinstance(v, ast.Constant) and isinstance(v.value, str))
    hits = bt.desc_hits(strings) + bt.term_hits(strings) + bt.mode_id_hits(strings)
    check(f"tooltip clean of banned terms (hits={hits})", not hits)

    # All 14 loaders call _attn_backend_input() and validate attention_backend
    tree = ast.parse(src)
    loaders = (
        "QuantFuncLTXLoader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader",
        "QuantFuncH3Loader", "QuantFuncH3ImageLoader", "QuantFuncMOSSImageLoader",
        "QuantFuncFlux2Loader", "QuantFuncFlux3Loader", "QuantFuncQwenImageLoader",
        "QuantFuncWan22Loader", "QuantFuncScail2Loader", "QuantFuncIdeogram46Loader",
        "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
    )
    per = {c: 0 for c in loaders}
    ideo_tooltip_strs = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name in per]:
        calls = [n for n in ast.walk(cls) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "_attn_backend_input"]
        per[cls.name] = len(calls)
        if cls.name == "QuantFuncIdeogram46Loader":
            for call in calls:
                for kw in call.keywords:
                    if kw.arg == "tooltip":
                        ideo_tooltip_strs.extend(
                            v.value for v in ast.walk(kw.value)
                            if isinstance(v, ast.Constant) and isinstance(v.value, str)
                        )
    check(f"all 14 loaders use _attn_backend_input() ({per})", all(v == 1 for v in per.values()))
    ideo_tooltip_text = "".join(ideo_tooltip_strs)
    ideo_hits = (
        bt.desc_hits(ideo_tooltip_text)
        + bt.term_hits(ideo_tooltip_text)
        + bt.mode_id_hits(ideo_tooltip_text)
    )
    check(
        f"QuantFuncIdeogram46Loader custom tooltip present and clean of banned terms (hits={ideo_hits})",
        bool(ideo_tooltip_text.strip()) and not ideo_hits,
    )
    check(
        "loaders.py has no hardcoded _TAG == 'ideogram46' check",
        '_TAG", None) == "ideogram46"' not in src and "_TAG == 'ideogram46'" not in src,
    )
    load_common_src = _extract_fn_src(src, "_load_common") or ""
    idx_resolve = load_common_src.find("_resolve_loader_attn_backend(")
    idx_run = load_common_src.find("_run_family_load(")
    check(
        "_load_common validates attention_backend before _run_family_load",
        0 <= idx_resolve < idx_run,
    )

    class _FakeStr:
        def __str__(self):
            return "auto"

    # Bug 2B headless checks + executable M8 sub-mutations (zero QwenImage21/ComfyUI dependency).
    import copy as _copy
    import types as _types

    loaders_tree = ast.parse(src)
    resolve_src = _extract_fn_src(src, "_resolve_loader_attn_backend") or ""
    resolve_ns = {
        "_ATTN_BACKENDS": ns["_ATTN_BACKENDS"],
        "_ATTN_BACKEND_ALIASES": ns["_ATTN_BACKEND_ALIASES"],
    }
    exec(compile(resolve_src, "loaders_resolve", "exec"), resolve_ns)  # noqa: S102
    resolve_fn = resolve_ns["_resolve_loader_attn_backend"]

    # Reject "auto" / None / "" / "  AUTO  " when "auto" is excluded from allowed_backends.
    auto_excluded_ok = True
    for auto_val in ("auto", None, "", "  AUTO  "):
        try:
            resolve_fn(auto_val, ("fp16",))
            auto_excluded_ok = False
        except ValueError:
            pass
    check(
        "_resolve_loader_attn_backend refuses auto/None/''/'  AUTO  ' when 'auto' not in allowed_backends",
        auto_excluded_ok and resolve_fn("auto", ("auto", "fp16")) == "auto" and resolve_fn("fp16", ("fp16",)) == "fp16",
    )

    def _build_loader_classes(resolve_impl, *, drop_load_common_check=False):
        base_cls_node = next(
            n for n in ast.walk(loaders_tree) if isinstance(n, ast.ClassDef) and n.name == "_QuantFuncLoaderBase"
        )
        ideo_cls_node = next(
            n for n in ast.walk(loaders_tree) if isinstance(n, ast.ClassDef) and n.name == "QuantFuncIdeogram46Loader"
        )
        base_copy = _copy.deepcopy(base_cls_node)
        ideo_copy = _copy.deepcopy(ideo_cls_node)
        if drop_load_common_check:
            lc_fn = next(
                m for m in base_copy.body if isinstance(m, ast.FunctionDef) and m.name == "_load_common"
            )
            lc_fn.body = [
                st for st in lc_fn.body
                if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
                        and isinstance(st.value.func, ast.Name)
                        and st.value.func.id == "_resolve_loader_attn_backend")
            ]
        spy = {"called": 0}

        def _spy_run_family_load(*_a, **_k):
            spy["called"] += 1
            return _types.SimpleNamespace(model=None)

        if _PLUGIN not in sys.path:
            sys.path.insert(0, _PLUGIN)
        import qf_multigpu as _qmg_mod
        lns = {
            "_qmg": _qmg_mod,
            "_resolve_loader_attn_backend": resolve_impl,
            "_COMMON_LIMITS": "",
            "_validate_cache_thresh": lambda _name, val: 0.0 if val is None else (
                (_ for _ in ()).throw(ValueError("bad cache")) if float(val) > 1.0 else float(val)
            ),
            "_run_family_load": _spy_run_family_load,
            "_apply_common_loader_dials": lambda *_a, **_k: None,
            "_arm_session_caches": lambda *_a, **_k: None,
            "_util": _types.SimpleNamespace(
                qf_sol=_types.SimpleNamespace(from_loader=lambda **_k: None),
                qfe=_types.SimpleNamespace(normalize_refine_options=lambda d: d),
                _coerce_bool_switch=lambda v, d, _n, allow_none=False: d if v is None else bool(v),
                _transformer_choices=lambda *a, **k: [],
            ),
        }
        mod_ast = ast.fix_missing_locations(ast.Module(body=[base_copy, ideo_copy], type_ignores=[]))
        exec(compile(mod_ast, "loaders_m8", "exec"), lns)  # noqa: S102
        return lns["QuantFuncIdeogram46Loader"], spy

    def _call_load_common(loader_cls, attn_val):
        inst = loader_cls()
        return inst._load_common(
            "t.safetensors", "cfg", attn_val, False, None, False, "off",
            None, None, None, None, None, None, None, None,
        )

    real_ideo_cls, real_spy = _build_loader_classes(resolve_fn)
    real_val_refuses = isinstance(real_ideo_cls.VALIDATE_INPUTS("int8"), str)
    real_fake_refuses = isinstance(real_ideo_cls.VALIDATE_INPUTS(_FakeStr()), str)
    try:
        _call_load_common(real_ideo_cls, "int8")
        real_lc_refuses = False
    except ValueError:
        real_lc_refuses = True
    check(
        "M8 baseline: headless QuantFuncIdeogram46Loader refuses int8 & FakeStr before _run_family_load",
        real_val_refuses and real_fake_refuses and real_lc_refuses and real_spy["called"] == 0,
    )

    # M8(a): setting QuantFuncIdeogram46Loader._ALLOWED_ATTN_BACKENDS = None lets 'int8' bypass rejection.
    m8a_cls, m8a_spy = _build_loader_classes(resolve_fn)
    m8a_cls._ALLOWED_ATTN_BACKENDS = None
    m8a_val_ok = m8a_cls.VALIDATE_INPUTS("int8") is True
    _call_load_common(m8a_cls, "int8")
    check("M8(a) killed: _ALLOWED_ATTN_BACKENDS=None breaks int8 rejection", m8a_val_ok and m8a_spy["called"] == 1)

    # M8(b): removing validation from _load_common lets 'int8' reach _run_family_load.
    m8b_cls, m8b_spy = _build_loader_classes(resolve_fn, drop_load_common_check=True)
    _call_load_common(m8b_cls, "int8")
    check("M8(b) killed: dropping _load_common guard invokes _run_family_load", m8b_spy["called"] == 1)

    # M8(c): dropping isinstance(v, str) guard (coercing str(v)) lets _FakeStr() bypass refusal.
    m8c_src = resolve_src.replace(
        "elif not isinstance(v, str):",
        "elif False:",
    ).replace(
        "key = v.strip().lower()",
        "key = str(v).strip().lower()",
    )
    assert m8c_src != resolve_src, "M8(c) mutation anchor missing"
    m8c_ns = {
        "_ATTN_BACKENDS": ns["_ATTN_BACKENDS"],
        "_ATTN_BACKEND_ALIASES": ns["_ATTN_BACKEND_ALIASES"],
    }
    exec(compile(m8c_src, "loaders_m8c", "exec"), m8c_ns)  # noqa: S102
    m8c_cls, _ = _build_loader_classes(m8c_ns["_resolve_loader_attn_backend"])
    check(
        "M8(c) killed: dropping isinstance(v, str) lets _FakeStr() pass VALIDATE_INPUTS",
        m8c_cls.VALIDATE_INPUTS(_FakeStr()) is True,
    )

    plugin, reason = _load_plugin()
    if plugin is None:
        print(f"[SKIP] wiring: {reason}")
    else:
        for name in loaders:
            cls = plugin.NODE_CLASS_MAPPINGS[name]
            choices, opts = cls.INPUT_TYPES()["optional"]["attention_backend"]
            check(f"{name} offers {want_choices} default='auto'",
                  choices == want_choices and opts["default"] == "auto")
            if name == "QuantFuncIdeogram46Loader":
                check(
                    "QuantFuncIdeogram46Loader restricts _ALLOWED_ATTN_BACKENDS to ('auto', 'fp16')",
                    cls._ALLOWED_ATTN_BACKENDS == ("auto", "fp16"),
                )
                check(
                    "QuantFuncIdeogram46Loader.VALIDATE_INPUTS accepts auto/fp16/aliases, preserves base checks, and refuses quantized/invalid/FakeStr",
                    all(cls.VALIDATE_INPUTS(v) is True for v in (
                        "auto", None, "", "  AUTO  ", "fp16", "FP16", "fp16_native", "native", "flash"
                    ))
                    and isinstance(cls.VALIDATE_INPUTS("auto", step_cache=2.5), str)
                    and all(isinstance(cls.VALIDATE_INPUTS(bad), str) for bad in (
                        "int8", "i4xi8", "int4", "int4_pv8", "qfa", "sage",
                        "bogus", "   ", 123, False, _FakeStr(),
                    )),
                )
            else:
                check(f"{name} leaves _ALLOWED_ATTN_BACKENDS unrestricted (None)",
                      cls._ALLOWED_ATTN_BACKENDS is None)
                check(f"{name}.VALIDATE_INPUTS accepts auto/None/''/i4xi8/int4_pv8 (cased/padded) + legacy aliases and refuses invalid",
                      cls.VALIDATE_INPUTS("auto") is True and cls.VALIDATE_INPUTS(None) is True
                      and cls.VALIDATE_INPUTS("") is True
                      and cls.VALIDATE_INPUTS("i4xi8") is True and cls.VALIDATE_INPUTS("int4_pv8") is True
                      and cls.VALIDATE_INPUTS("I4XI8") is True and cls.VALIDATE_INPUTS("INT4_PV8") is True
                      and cls.VALIDATE_INPUTS("  i4xi8  ") is True and cls.VALIDATE_INPUTS("  INT4_PV8\t") is True
                      and cls.VALIDATE_INPUTS("qfa") is True and cls.VALIDATE_INPUTS("sage") is True
                      and cls.VALIDATE_INPUTS("flash") is True and cls.VALIDATE_INPUTS("fp16_native") is True
                      and isinstance(cls.VALIDATE_INPUTS("bogus"), str)
                      and isinstance(cls.VALIDATE_INPUTS("   "), str)
                      and isinstance(cls.VALIDATE_INPUTS(123), str)
                      and isinstance(cls.VALIDATE_INPUTS(False), str)
                      and isinstance(cls.VALIDATE_INPUTS(_FakeStr()), str))

    print(f"SM86_ATTENTION_DEFAULT: {'PASS' if not failures else 'FAIL'} ({passed[0]} pass, {len(failures)} fail)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
