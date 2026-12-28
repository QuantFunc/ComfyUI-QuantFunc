#!/usr/bin/env python3
"""Contract rules for the enhance SWITCHES and full-quality guard:

  1. Production code carries NO retired option key or helper (tests/_banned_terms.py KEYS/NAMES) and all
     four family loaders wire quality_enhance via _apply_common_loader_dials -> set_video_enhance;
  1b. User-visible text: no "almost the same" claim anywhere; the 5 QI-2.1 workflow notes and README
     describe quality_enhance cleanly;
  2. QFSessionModelMixin.dial_opts() ALWAYS sends the canonical session ratio dial (False -> 0.80, True -> 1.0)
     and NEVER sends retired video_enhance / quality / banned keys; an unconfigured model refuses;
  2b. Full-quality guard on QFQwenImage21Model:
     - quality_enhance=False + t2i (no refs, batch==1, single cond group) -> 0.85
     - quality_enhance=True  + t2i -> 1.0
     - quality_enhance=False + edit (reference_latents / ref_latents non-empty) -> 1.0
     - quality_enhance=False + CFG > 1 (single_cond_group=False) -> 1.0
     - quality_enhance=False + batch > 1 -> 1.0
  3. QuantFuncH3Loader.audio_enhance is a compatibility-only boolean: set_audio_enhance stores bool(...),
     emits a deprecation warning once when True, and NEVER forwards audio_enhance to the engine.

Run: python3 tests/enhance_switch_test.py
"""
import ast
import glob
import json
import os
import re
import sys
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
_PLUGIN = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import _banned_terms as bt  # noqa: E402
from _source_map import read_logical_source  # noqa: E402

fails = 0


def check(cond, msg):
    global fails
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        fails += 1


# ---- arm 1: AST scan — retired keys and helpers are unreachable from the plugin path ----
hits, trees = [], {}
for root, _dirs, files in os.walk(_PLUGIN):
    if "/tests" in root or "/.git" in root:
        continue
    for fn in files:
        if not fn.endswith(".py"):
            continue
        path = os.path.join(root, fn)
        try:
            with open(path, encoding="utf-8") as fh:
                tree = trees[os.path.relpath(path, _PLUGIN)] = ast.parse(fh.read(), filename=path)
        except SyntaxError as e:
            hits.append(f"{path}: SyntaxError {e}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and bt.h(node.value) in bt.KEYS:
                hits.append(f"{path}:{node.lineno}: retired key constant")
            if isinstance(node, ast.Name) and bt.h(node.id) in bt.NAMES:
                hits.append(f"{path}:{node.lineno}: retired name {node.id}")
            if isinstance(node, ast.Attribute) and bt.h(node.attr) in bt.NAMES:
                hits.append(f"{path}:{node.lineno}: retired attribute .{node.attr}")
check(not hits, "arm1: no retired option key or helper reachable from the plugin path (%s)" % (hits or "clean"))

_init_tree = ast.parse(read_logical_source(_PLUGIN, "__init__.py"))
_loader_names = (
    "QuantFuncLTXLoader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader",
    "QuantFuncH3Loader", "QuantFuncH3ImageLoader", "QuantFuncMOSSImageLoader",
    "QuantFuncFlux2Loader", "QuantFuncFlux3Loader", "QuantFuncQwenImageLoader",
    "QuantFuncWan22Loader", "QuantFuncScail2Loader", "QuantFuncIdeogram46Loader",
    "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
)
_loader_classes = {c.name: c for c in ast.walk(_init_tree) if isinstance(c, ast.ClassDef) and c.name in _loader_names}
_loader_bases_ok = (len(_loader_classes) == 14 and all(
    any(isinstance(b, ast.Name) and b.id == "_QuantFuncLoaderBase" for b in c.bases)
    for c in _loader_classes.values()))
_load_common_calls = [
    c for cls_node in _loader_classes.values()
    for fn_node in cls_node.body if isinstance(fn_node, ast.FunctionDef) and fn_node.name == "load"
    for c in ast.walk(fn_node)
    if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
    and isinstance(c.func.value, ast.Name) and c.func.value.id == "self" and c.func.attr == "_load_common"
]
_base_cls = next((c for c in ast.walk(_init_tree) if isinstance(c, ast.ClassDef) and c.name == "_QuantFuncLoaderBase"), None)
_base_common_fn = (_base_cls and next(
    (fn for fn in _base_cls.body if isinstance(fn, ast.FunctionDef) and fn.name == "_load_common"), None))
_common_calls = [c for c in ast.walk(_init_tree)
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id == "_apply_common_loader_dials"]
_base_dials_calls = (_base_common_fn and [
    c for c in ast.walk(_base_common_fn)
    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "_apply_common_loader_dials"
]) or []
_sets = [c for c in ast.walk(_init_tree)
         if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
         and c.func.attr == "set_video_enhance"]
check(_loader_bases_ok and len(_load_common_calls) == 14 and len(_common_calls) == 1
      and len(_base_dials_calls) == 1 and len(_sets) == 1,
      f"arm1: all 14 loaders inherit _QuantFuncLoaderBase -> _load_common (x{len(_load_common_calls)}) -> "
      f"_apply_common_loader_dials (x{len(_common_calls)}) wiring set_video_enhance (x{len(_sets)})")

# ---- arm 1b: user-visible text ----
_CLAIM = ("almost the same", "nearly the same", "closer to best", "picture stays the same")
_claims = []
for _root, _dirs, _files in os.walk(_PLUGIN):
    if "/tests" in _root or "/.git" in _root:
        continue
    for _fn in _files:
        _path = os.path.join(_root, _fn)
        if _fn.endswith(".py"):
            with open(_path, encoding="utf-8") as _f:
                for _node in ast.walk(ast.parse(_f.read(), filename=_path)):
                    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) \
                            and any(c in _node.value.lower() for c in _CLAIM):
                        _claims.append(f"{os.path.relpath(_path, _PLUGIN)}:{_node.lineno}")
        elif _fn.endswith((".md", ".json")):
            with open(_path, encoding="utf-8", errors="replace") as _f:
                _t = _f.read().lower()
            _claims += [f"{os.path.relpath(_path, _PLUGIN)}: {c!r}" for c in _CLAIM if c in _t]
check(not _claims, "arm1b: no text claims the faster default gives almost / nearly the same result (%s)" % (_claims or "clean"))

_PLAIN = re.compile(r"(?<![\d.])0\.(?!0\b)\d+\b(?!\.)|\d\s*%|\bquality`? option", re.I)
_notes = []
_all_wf_notes = []
for _wf in sorted(glob.glob(os.path.join(_PLUGIN, "example_workflows", "*.json"))):
    with open(_wf, encoding="utf-8") as _f:
        _doc = json.load(_f)
    _bn = os.path.basename(_wf)
    _txt = " ".join(str(v) for n in _doc.get("nodes", [])
                    for v in (n.get("widgets_values") or []) if isinstance(v, str) and "`quality_enhance`" in v)
    _all_wf_notes.append((_bn, _txt))
    if _bn.startswith("QuantFunc-QwenImage21-"):
        _notes.append((_bn, _txt))
_doc_qe = []
for _rel in ("README.md", os.path.join("docs", "USER_GUIDE.md")):
    with open(os.path.join(_PLUGIN, _rel), encoding="utf-8") as _f:
        _doc_txt = _f.read()
    _paras = [p for p in re.split(r"\n\s*\n", _doc_txt) if "quality_enhance" in p]
    _doc_qe.extend((_rel, p) for p in _paras)
    if not _paras:
        _doc_qe.append((_rel, ""))
_bad = [(w, t[:80]) for w, t in _notes if not t or "subject and scene stay the same" not in t or "highest quality" not in t]
_bad += [(w, "no quality_enhance paragraph") for w, p in _doc_qe if not p]
for _w, _t in _notes + [(w, p) for w, p in _doc_qe if p]:
    _bad += [(_w, m.group(0)) for m in [_PLAIN.search(_t)] if m]
for _w, _t in _all_wf_notes + [(w, p) for w, p in _doc_qe if p]:
    _bad += [(_w, x) for x in bt.term_hits(_t) + bt.mode_id_hits(_t) + bt.desc_hits(_t, set(), bt.NOTE_PARTS, set())]
check(len(_notes) == 5 and len(_all_wf_notes) == 49 and not _bad,
      "arm1b: all 49 workflow notes, README and USER_GUIDE describe quality_enhance cleanly and carry no banned term, "
      "NOTE_PARTS hit, number or earlier option name (%s)" % (_bad or "clean"))

# ---- arm 1c (C03 / M9d): _PLAIN allows exact default "0.0" while rejecting non-zero ratios ----
_plain_zero_ok = _PLAIN.search("default `0.0` / `0.0` (off)") is None
_plain_nonzero_blocked = all(
    _PLAIN.search(f"internal ratio {tok}") is not None
    for tok in ("0.80", "0.85", "0.05", "0.75", "0.00")
)
_legacy_plain_re = re.compile(r"(?<![\d.])0\.\d+\b(?!\.)|\d\s*%|\bquality`? option", re.I)
_m9d_old_rejects_zero = _legacy_plain_re.search("default `0.0`") is not None
check(_plain_zero_ok and _plain_nonzero_blocked and _m9d_old_rejects_zero,
      "arm1c (C03/M9d): _PLAIN allows exact 0.0 default, blocks 0.80/0.85/0.05/0.75, and proves legacy regex falsely rejected 0.0")

# ---- arm 1d (C02 / M9a static): all 10 image patchers chain super()._prepare_begin_context and never call dial_opts() in _begin ----
_IMG_PATCHER_FILES = (
    "qf_krea2_modelpatcher.py",
    "qf_qwenimage21_modelpatcher.py",
    "qf_h3_image_modelpatcher.py",
    "qf_moss_modelpatcher.py",
    "qf_qwen_image_modelpatcher.py",
    "qf_flux2_modelpatcher.py",
    "qf_flux3_modelpatcher.py",
    "qf_zimage_modelpatcher.py",
    "qf_fibo2_modelpatcher.py",
    "qf_ideogram46_modelpatcher.py",
)
_super_missing = []
_begin_dial_opts_hits = []
for _fname in _IMG_PATCHER_FILES + ("qf_modelpatcher.py",):
    _tr = trees[_fname]
    for _cls in (n for n in _tr.body if isinstance(n, ast.ClassDef)):
        for _fn in (m for m in _cls.body if isinstance(m, ast.FunctionDef)):
            if _fn.name == "_prepare_begin_context" and _fname != "qf_modelpatcher.py":
                _calls_super = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "_prepare_begin_context"
                    and isinstance(c.func.value, ast.Call)
                    and isinstance(c.func.value.func, ast.Name)
                    and c.func.value.func.id == "super"
                    for c in ast.walk(_fn)
                )
                if not _calls_super:
                    _super_missing.append(f"{_fname}:{_cls.name}._prepare_begin_context")
            if _fn.name == "_begin" and (_fname != "qf_modelpatcher.py" or _cls.name == "QFImageSessionModel"):
                for c in ast.walk(_fn):
                    if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                            and c.func.attr == "dial_opts"):
                        _begin_dial_opts_hits.append(f"{_fname}:{_cls.name}._begin:{c.lineno}")
check(not _super_missing and not _begin_dial_opts_hits,
      f"arm1d (C02/M9a): all image _prepare_begin_context overrides call super() ({_super_missing or 'clean'}) "
      f"and zero image _begin calls dial_opts() ({_begin_dial_opts_hits or 'clean'})")

try:
    sys.argv = [sys.argv[0], "--cpu"]
    if os.environ.get("COMFY_ROOT"):
        sys.path.insert(0, os.environ["COMFY_ROOT"])
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management  # noqa: F401
    import torch
    _pkg = os.path.basename(_PLUGIN)
    sys.path.insert(0, os.path.dirname(_PLUGIN))
    qfmp = __import__(f"{_pkg}.qf_modelpatcher", fromlist=["QFSessionModelMixin"])
    qfk2 = __import__(f"{_pkg}.qf_krea2_modelpatcher", fromlist=["QFKrea2Model"])
    qfq = __import__(f"{_pkg}.qf_qwenimage21_modelpatcher", fromlist=["QFQwenImage21Model"])
    qfh3 = __import__(f"{_pkg}.qf_h3_modelpatcher", fromlist=["QFH3Model"])
    qfltx = __import__(f"{_pkg}.qf_ltx_modelpatcher", fromlist=["QFLTXModel", "QFLTXAVModel"])
    qfh3i = __import__(f"{_pkg}.qf_h3_image_modelpatcher", fromlist=["QFH3ImageModel"])
    qfmoss = __import__(f"{_pkg}.qf_moss_modelpatcher", fromlist=["QFMossImageModel"])
    qfqimg = __import__(f"{_pkg}.qf_qwen_image_modelpatcher", fromlist=["QFQwenImageModel"])
    qffl2 = __import__(f"{_pkg}.qf_flux2_modelpatcher", fromlist=["QFFlux2Model"])
    qffl3 = __import__(f"{_pkg}.qf_flux3_modelpatcher", fromlist=["QFFlux3Model"])
    qfzimg = __import__(f"{_pkg}.qf_zimage_modelpatcher", fromlist=["QFZImageModel"])
    qffib2 = __import__(f"{_pkg}.qf_fibo2_modelpatcher", fromlist=["QFFibo2Model"])
    qfid46 = __import__(f"{_pkg}.qf_ideogram46_modelpatcher", fromlist=["QFIdeogram46Model"])
except Exception as e:  # noqa: BLE001
    print(f"ENHANCE_SWITCH: arms 2-3 SKIP — comfy/plugin not importable here ({e!r})")
    print("ENHANCE_SWITCH: %s (%d failing checks)" % ("PASS" if fails == 0 else "FAIL", fails))
    sys.exit(77 if fails == 0 else 1)


class _Model(qfmp.QFSessionModelMixin):
    pass


# ---- arm 2: dial_opts sends canonical session ratio dial, never retired video_enhance / quality ----
sent = {}
for on in (False, True):
    m = _Model()
    m._qf = SimpleNamespace(current_session=None)
    m.set_video_enhance(on)
    sent[on] = m.dial_opts()
check(sent[False].get("cat_keep_ratio") == 0.80 and sent[True].get("cat_keep_ratio") == 1.0
      and all("video_enhance" not in o and "quality" not in o
              and not any(bt.h(k) in bt.KEYS for k in o) for o in sent.values()),
      f"arm2: dial_opts emits canonical session ratio (False->0.80, True->1.0), never video_enhance/quality (-> {sent})")

m2 = _Model()
m2._qf = SimpleNamespace(current_session=None)
try:
    m2.dial_opts()
    refused = False
except RuntimeError:
    refused = True
check(refused, "arm2: a model its loader never configured refuses to begin (never a silent default)")

# ---- arm 2b: QI-2.1 plugin-layer full-quality guard ----
def _qi21_ratio(quality_enhance, *, has_refs=False, batch=1, cond_or_uncond=(0,),
                uuids=("a",), cond_groups=1, via_extra_conds=False):
    qm = qfq.QFQwenImage21Model.__new__(qfq.QFQwenImage21Model)
    qm._qf = SimpleNamespace(current_session=None)
    qm._run_has_refs = False
    qm._run_batch = 1
    qm._run_single_cond_group = True
    qm._run_cond_groups = cond_groups
    qm.set_video_enhance(quality_enhance)
    x = torch.zeros(batch, 16, 1, 8, 8, dtype=torch.bfloat16)
    ctx = torch.zeros(batch, 4, 16, dtype=torch.bfloat16)
    opts = {"cond_or_uncond": list(cond_or_uncond), "uuids": list(uuids)}
    kw = {}
    if via_extra_conds:
        qm._run_has_refs = True
    elif has_refs:
        kw["ref_latents"] = [torch.zeros(batch, 16, 1, 8, 8, dtype=torch.bfloat16)]
    qm._prepare_begin_context(x, ctx, opts, kw)
    return qm.dial_opts().get("cat_keep_ratio")


check(_qi21_ratio(False) == 0.85,
      f"arm2b: QI-2.1 t2i (no refs, B=1, single cond, quality_enhance=False) -> 0.85 (got {_qi21_ratio(False)})")
check(_qi21_ratio(True) == 1.0,
      "arm2b: QI-2.1 quality_enhance=True -> 1.0")
check(_qi21_ratio(False, has_refs=True) == 1.0,
      "arm2b: QI-2.1 edit (ref_latents) -> 1.0 even when quality_enhance=False")
check(_qi21_ratio(False, via_extra_conds=True) == 1.0,
      "arm2b: QI-2.1 edit (extra_conds reference_latents) -> 1.0 even when quality_enhance=False")
check(_qi21_ratio(False, cond_or_uncond=(0, 1), uuids=("a", "b")) == 1.0,
      "arm2b: QI-2.1 CFG>1 (cond_or_uncond=[0,1]) -> 1.0")
check(_qi21_ratio(False, cond_or_uncond=(0,), uuids=("a", "b")) == 1.0,
      "arm2b: QI-2.1 multi-uuid -> 1.0")
check(_qi21_ratio(False, cond_groups=2) == 0.85,
      "arm2b: QI-2.1 KSampler CFG=1.0 (extra_conds called for pos+neg, single active cond) -> 0.85")
check(_qi21_ratio(False, batch=2) == 1.0,
      "arm2b: QI-2.1 batch>1 (B=2) -> 1.0")

# ---- arm 2c (C02): unified CAT guard + residency_opts() across all 10 image patchers ----
def _img_patcher_ratio(cls, quality_enhance, *, has_refs=False, minimax_refs=False, batch=1,
                       cond_or_uncond=(0,), uuids=("a",)):
    m_inst = cls.__new__(cls)
    m_inst._qf = SimpleNamespace(current_session=None)
    m_inst._run_has_refs = False
    m_inst._run_batch = 1
    m_inst._run_single_cond_group = True
    m_inst._latent_channels = 16
    m_inst._rope_scale_min = 0.01
    m_inst._rope_scale_max = 100.0
    m_inst._min_sigmas_len = 2
    m_inst._max_sigmas_len = 256
    m_inst._guidance_embed = False
    m_inst._default_guidance = 1.0
    m_inst._run_guidance = None
    m_inst._run_ref_latents_method = None
    m_inst._run_additional_t_cond = None
    m_inst._use_additional_t_cond = False
    m_inst._begin_ref_latents = None
    m_inst._run_rope_options = None
    m_inst._sample_sigmas = None
    m_inst._bound_payload = {}
    m_inst.set_video_enhance(quality_enhance)
    m_inst.set_step_cache(0.05)
    m_inst.set_block_cache(0.04)
    if cls is qfh3i.QFH3ImageModel:
        x = torch.zeros(batch, 24, 1, 8, 8, dtype=torch.bfloat16)
    else:
        x = torch.zeros(batch, 16, 8, 8, dtype=torch.bfloat16)
    ctx = torch.zeros(batch, 4, 16, dtype=torch.bfloat16)
    opts = {"cond_or_uncond": list(cond_or_uncond), "uuids": list(uuids), "sample_sigmas": [1.0, 0.5, 0.0]}
    kw = {}
    if minimax_refs:
        kw["minimax_payload"] = {"refs": [{"kind": "image", "latent": torch.zeros(1, 24, 1, 8, 8, dtype=torch.bfloat16)}]}
    elif has_refs:
        kw["ref_latents"] = [torch.zeros(1, 16, 8, 8, dtype=torch.bfloat16)]
    m_inst._prepare_begin_context(x, ctx, opts, kw)
    ro = m_inst.residency_opts()
    return ro.get("cat_keep_ratio"), ro.get("step_cache_thresh"), ro.get("block_cache_thresh")


_ALL_10_IMG_SPECS = (
    ("krea2", qfk2.QFKrea2Model, 0.80, False),
    ("qwenimage21", qfq.QFQwenImage21Model, 0.85, False),
    ("h3_image", qfh3i.QFH3ImageModel, 0.85, True),
    ("moss_image", qfmoss.QFMossImageModel, 0.85, False),
    ("qwen_image", qfqimg.QFQwenImageModel, 0.85, False),
    ("flux2", qffl2.QFFlux2Model, 0.85, False),
    ("flux3", qffl3.QFFlux3Model, 0.85, False),
    ("zimage", qfzimg.QFZImageModel, 0.85, False),
    ("fibo2", qffib2.QFFibo2Model, 0.85, False),
    ("ideogram46", qfid46.QFIdeogram46Model, 0.85, False),
)
_arm2c_bad = []
for _name, _cls, _exp_t2i, _is_h3i in _ALL_10_IMG_SPECS:
    r_t2i, sc, bc = _img_patcher_ratio(_cls, False)
    if r_t2i != _exp_t2i or sc != 0.05 or bc != 0.04:
        _arm2c_bad.append((_name, "t2i", (r_t2i, sc, bc), (_exp_t2i, 0.05, 0.04)))
    if _img_patcher_ratio(_cls, True)[0] != 1.0:
        _arm2c_bad.append((_name, "qe_true"))
    if _img_patcher_ratio(_cls, False, has_refs=not _is_h3i, minimax_refs=_is_h3i)[0] != 1.0:
        _arm2c_bad.append((_name, "refs"))
    if _img_patcher_ratio(_cls, False, cond_or_uncond=(0, 1), uuids=("a", "b"))[0] != 1.0:
        _arm2c_bad.append((_name, "cfg"))
    if not _is_h3i and _img_patcher_ratio(_cls, False, batch=2)[0] != 1.0:
        _arm2c_bad.append((_name, "batch2"))
check(not _arm2c_bad,
      f"arm2c (C02): all 10 image patchers enforce unified CAT guard & emit cache thresholds ({_arm2c_bad or 'all 10 pass'})")

# ---- arm 3: H3 audio_enhance compatibility switch never reaches engine ----
h = qfh3.QFH3Model.__new__(qfh3.QFH3Model)
h._qf = SimpleNamespace(current_session=None)
h.set_video_enhance(False)
h.set_audio_enhance("yes")
h_opts = h.dial_opts()
check(h._audio_enhance is True and "audio_enhance" not in h_opts,
      f"arm3: set_audio_enhance stores bool and never sends audio_enhance to engine (opts={h_opts})")

# ---- arm 3b: LTX-2.5 always returns 1.0 regardless of quality_enhance ----
_ltx_bad = []
for _ltx_cls in (qfltx.QFLTXModel, qfltx.QFLTXAVModel):
    for _qe in (False, True):
        _lm = _ltx_cls.__new__(_ltx_cls)
        _lm._qf = SimpleNamespace(current_session=None)
        _lm.set_video_enhance(_qe)
        _er = _lm._effective_cat_ratio(_qe)
        _do = _lm.dial_opts().get("cat_keep_ratio")
        if _er != 1.0 or _do != 1.0:
            _ltx_bad.append((_ltx_cls.__name__, _qe, _er, _do))
check(not _ltx_bad,
      f"arm3b: QFLTXModel/QFLTXAVModel always emit 1.0 ({_ltx_bad or 'all 4 pass'})")

print("ENHANCE_SWITCH: %s (%d failing checks)" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(0 if fails == 0 else 1)
