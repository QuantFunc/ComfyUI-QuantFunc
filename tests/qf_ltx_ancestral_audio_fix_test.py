#!/usr/bin/env python3
"""Unit + regression for the Variant-A euler-force LTX-2.5 AV audio fix (no comfy / no GPU / no torch).

Relocated to tests/ with the *_test.py suffix so run_plugin_tests.py DISCOVERS + RUNS it — a repo-root
test_*.py was ORPHANED (the runner globs tests/*_test.py only, so it would never re-run: the exact
tests-written-but-never-run trap run_plugin_tests.py exists to close). Covers:
  (1) eta-gated  -> eta=0 + s_churn=0, sampler's own (now deterministic) body runs;
  (2) the iter1 CRASH regression — comfy delegates to *_RF POSITIONALLY (sampling.py:218) so the wrapper
      must normalise via Signature.bind and NOT double-bind eta ("multiple values for argument 'eta'");
  (3) non-QF-AV -> byte-unchanged;
  (4) the NO-ETA+ns branch -> SUBSTITUTES sample_euler (zeroing lcm/ddpm/er_sde's own noise integrator
      degenerates — as measured in A/B validation — so we run the proven euler trajectory);
  (5) churn-only (heun/dpm_2/heunpp2: s_churn, NO eta, NO noise_sampler) -> s_churn=0 KEEPS its own
      2nd-order body, NOT euler-subbed (the iter3 over-substitution regression guard);
  (6) the _FORCE_EULER override -> a has_eta sampler MEASURED broken (dpm_2_ancestral) routes to euler-sub,
      NOT eta=0 (empirical override beats the has_eta proxy), and BEFORE the has_eta branch.
Exit 0 = pass (run_plugin_tests.py convention).
"""
import importlib.machinery
import importlib.util
import math
import os
import sys
import types
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # plugin root importable from tests/
import qf_ltx_ancestral_audio_fix as fix


class _X:  # minimal stand-in for a latent tensor (the fix never calls tensor methods on it)
    shape = (1, 100)


class _FakeNested:
    """Minimal NestedTensor-like object: supports left-hand tensor math and .float()/.to(dtype), NO __rmul__."""

    def __init__(self, vals, dtype="f16"):
        self.vals = [float(v) for v in vals]
        self.dtype = dtype
        self.shape = (len(self.vals),)

    def _quant(self, vals, dtype):
        if dtype == "f16":
            import struct
            return [struct.unpack("<e", struct.pack("<e", max(-65504.0, min(65504.0, v))))[0] for v in vals]
        if dtype == "bf16":
            import struct
            out = []
            for v in vals:
                u = struct.unpack("<I", struct.pack("<f", v))[0]
                out.append(struct.unpack("<f", struct.pack("<I", u & 0xFFFF0000))[0])
            return out
        return [float(v) for v in vals]

    def float(self):
        return _FakeNested(self.vals, dtype="f32")

    def to(self, dtype=None):
        target = self.dtype if dtype is None else dtype
        return _FakeNested(self._quant(self.vals, target), dtype=target)

    def __add__(self, other):
        if isinstance(other, _FakeNested):
            return _FakeNested([a + b for a, b in zip(self.vals, other.vals)], dtype=self.dtype)
        return _FakeNested([a + float(other) for a in self.vals], dtype=self.dtype)

    def __sub__(self, other):
        if isinstance(other, _FakeNested):
            return _FakeNested([a - b for a, b in zip(self.vals, other.vals)], dtype=self.dtype)
        return _FakeNested([a - float(other) for a in self.vals], dtype=self.dtype)

    def __mul__(self, other):
        if isinstance(other, _FakeNested):
            return _FakeNested([a * b for a, b in zip(self.vals, other.vals)], dtype=self.dtype)
        return _FakeNested([a * float(other) for a in self.vals], dtype=self.dtype)

    def __truediv__(self, other):
        return _FakeNested([a / float(other) for a in self.vals], dtype=self.dtype)


class _BareTensor:
    """Fake tensor WITHOUT .dtype or .float() or __rmul__."""

    def __init__(self, val):
        self.val = float(val)
        self.shape = (1,)

    def __add__(self, other):
        o = other.val if isinstance(other, _BareTensor) else float(other)
        return _BareTensor(self.val + o)

    def __sub__(self, other):
        o = other.val if isinstance(other, _BareTensor) else float(other)
        return _BareTensor(self.val - o)

    def __mul__(self, other):
        o = other.val if isinstance(other, _BareTensor) else float(other)
        return _BareTensor(self.val * o)

    def __truediv__(self, other):
        return _BareTensor(self.val / float(other))


def _load_fresh_module(mod_name, package=None):
    path = os.path.abspath(fix.__file__)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    if package is not None:
        mod.__package__ = package
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _res_2m_ref_scalar(x_f, den_f, old_den_f, sigma, sigma_next, prev_sigma, min_step_ratio=0.35):
    t = -math.log(sigma)
    t_next = -math.log(sigma_next)
    t_prev = -math.log(prev_sigma)
    h = t_next - t
    if h <= 1e-8:
        return x_f + ((x_f - den_f) / sigma) * (sigma_next - sigma), False, 0.0
    c2 = (t_prev - t) / h
    if abs(c2) < max(min_step_ratio, 1e-8):
        return x_f + ((x_f - den_f) / sigma) * (sigma_next - sigma), False, 0.0
    neg_h = -h
    if abs(neg_h) < 1e-5:
        u = neg_h
        u2 = u * u
        phi1 = 1.0 + u * 0.5 + u2 / 6.0 + (u2 * u) / 24.0
        phi2 = 0.5 + u / 6.0 + u2 / 24.0 + (u2 * u) / 120.0
    else:
        phi1 = math.expm1(neg_h) / neg_h
        phi2 = (phi1 - 1.0) / neg_h
    b1 = phi1 - phi2 / c2
    b2 = phi2 / c2
    out = x_f * math.exp(-h) + (den_f * b1 + old_den_f * b2) * h
    return out, True, h * b2


def _test_resolve_qf_av_and_m1():
    class _QFLTXAVFake:
        _QF_LTX_AV_MODEL = True
        _TAG = "LTX-AV"

    class _QFLTXAVTagOnly:
        _TAG = "LTX-AV"

    class _QFLTXAVSub(_QFLTXAVFake):
        pass

    class _ForwardingProxy:
        def __init__(self, inner, also_tagged=False):
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "inner_model", inner)
            object.__setattr__(self, "getattr_calls", 0)
            if also_tagged:
                object.__setattr__(self, "_QF_LTX_AV_MODEL", True)
                object.__setattr__(self, "_TAG", "LTX-AV")

        def __getattr__(self, name):
            object.__setattr__(self, "getattr_calls", object.__getattribute__(self, "getattr_calls") + 1)
            return getattr(object.__getattribute__(self, "_inner"), name)

    class _SelfCycleAttrProxy:
        def __getattr__(self, name):
            if name == "inner_model":
                return self
            return getattr(self, name)

    class _FakePlain:
        pass

    class _FakeNode:
        def __init__(self, inner=None, tag=None):
            self.inner_model = inner
            if tag is not None:
                self._TAG = tag

    # UT-01: positive resolution (depth 0, tag-only, depth 5 exact boundary, forwarding proxy, untagged isinstance)
    inner = _QFLTXAVFake()
    assert fix._resolve_qf_av(inner) is inner
    tag_only = _QFLTXAVTagOnly()
    assert fix._resolve_qf_av(tag_only) is tag_only

    chain_d5 = inner
    for _ in range(5):
        chain_d5 = _FakeNode(chain_d5)
    assert fix._resolve_qf_av(chain_d5) is inner

    # Static-tagged outer forwarding proxy MUST resolve innermost `inner` AND never fire __getattr__
    proxy = _ForwardingProxy(inner, also_tagged=True)
    assert fix._resolve_qf_av(proxy) is inner
    assert object.__getattribute__(proxy, "getattr_calls") == 0

    untagged_proxy = _ForwardingProxy(inner, also_tagged=False)
    assert fix._resolve_qf_av(untagged_proxy) is inner
    assert object.__getattribute__(untagged_proxy, "getattr_calls") == 0

    # Untagged same-module isinstance branch (no _QF_LTX_AV_MODEL / _TAG static attrs)
    class _UntaggedAV:
        pass
    pkg_name = "_qf_test_pkg_untagged"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = []
    mp_mod = types.ModuleType(pkg_name + ".qf_ltx_modelpatcher")
    mp_mod.QFLTXAVModel = _UntaggedAV
    sys.modules[pkg_name] = pkg_mod
    sys.modules[pkg_name + ".qf_ltx_modelpatcher"] = mp_mod
    try:
        mod_u = _load_fresh_module(pkg_name + ".qf_ltx_ancestral_audio_fix", package=pkg_name)
        u_inst = _UntaggedAV()
        assert mod_u._resolve_qf_av(u_inst) is u_inst
        assert mod_u._resolve_qf_av(_UntaggedAV) is None
    finally:
        for k in (pkg_name, pkg_name + ".qf_ltx_modelpatcher", pkg_name + ".qf_ltx_ancestral_audio_fix"):
            sys.modules.pop(k, None)

    # UT-02: negative & fail-closed cases
    assert fix._resolve_qf_av(None) is None
    assert fix._resolve_qf_av(_QFLTXAVFake) is None
    assert fix._resolve_qf_av(_QFLTXAVSub) is None
    assert fix._resolve_qf_av(_ForwardingProxy(_QFLTXAVFake)) is None
    assert fix._resolve_qf_av(object()) is None
    for non_av_tag in ("LTX", "H3", "wan", "qwen_image_21", "scail2", "ideogram46", "fibo2", "krea2", "moss", "z_image", "flux2", "flux3", "qwen_image", "h3_image"):
        assert fix._resolve_qf_av(_FakeNode(tag=non_av_tag)) is None
    assert fix._resolve_qf_av(mock.MagicMock()) is None

    # Depth 6 truncated chain WITH depth-5 static-tagged proxy AND depth-6 successor -> MUST return None (kills M1c!)
    depth6_leaf = _FakeNode(None)
    depth5_tagged = _ForwardingProxy(depth6_leaf, also_tagged=True)
    chain_d6 = depth5_tagged
    for _ in range(5):
        chain_d6 = _FakeNode(chain_d6)
    assert fix._resolve_qf_av(chain_d6) is None

    # Cyclic inner_model chain & self-cyclic __getattr__ proxy -> immediate None, zero RecursionError
    cyc_a = _FakeNode()
    cyc_b = _FakeNode(cyc_a)
    cyc_a.inner_model = cyc_b
    assert fix._resolve_qf_av(cyc_a) is None
    assert fix._resolve_qf_av(_SelfCycleAttrProxy()) is None

    # UT-04: Mutation M1(a/b/c) killed
    src = open(fix.__file__, encoding="utf-8").read()
    # M1(a): remove static tag checks (only isinstance) -> fails on double-import clone
    ns_m1a = {}
    exec(src.replace('if inspect.getattr_static(node, "_QF_LTX_AV_MODEL", None) is True:', "if False:").replace('if inspect.getattr_static(node, "_TAG", None) == "LTX-AV":', "if False:"), ns_m1a)
    assert ns_m1a["_resolve_qf_av"](inner) is None, "M1(a) must break cross-module tag resolution"
    # M1(b): outer-to-inner traversal instead of reversed(chain) -> returns outer static-tagged proxy instead of inner!
    ns_m1b = {}
    exec(src.replace("for candidate in reversed(chain):", "for candidate in chain:"), ns_m1b)
    assert ns_m1b["_resolve_qf_av"](proxy) is not inner, "M1(b) must return outer proxy instead of innermost instance"
    # M1(c): drop truncated-chain rejection -> wrongly accepts depth-5 static-tagged proxy with depth-6 successor!
    ns_m1c = {}
    exec(src.replace("    else:\n        return None\n    for candidate in reversed(chain):", "    for candidate in reversed(chain):"), ns_m1c)
    assert ns_m1c["_resolve_qf_av"](chain_d6) is depth5_tagged, "M1(c) must falsely accept truncated depth-6 chain"


def _test_c03_zero_top_level_imports():
    # UT-06: C03 strict top-level import isolation using sys.meta_path spy even when importable stubs exist
    attempts = []

    class _ImportSpy:
        def find_spec(self, fullname, path, target=None):
            top = fullname.split(".", 1)[0]
            if top in ("torch", "comfy", "qf_internal"):
                attempts.append(fullname)
            return None

    fake_torch = types.ModuleType("torch")
    fake_comfy = types.ModuleType("comfy")
    fake_qfi = types.ModuleType("qf_internal")
    saved = {k: sys.modules.get(k) for k in ("torch", "comfy", "qf_internal")}
    spy = _ImportSpy()
    sys.meta_path.insert(0, spy)
    try:
        for k in ("torch", "comfy", "qf_internal"):
            sys.modules.pop(k, None)
        _load_fresh_module("_qf_c03_standalone_ltx_fix")
        assert attempts == [], f"Top-level forbidden imports attempted: {attempts!r}"
        # Even if stubs exist in sys.modules, importing does not reference them
        sys.modules["torch"] = fake_torch
        sys.modules["comfy"] = fake_comfy
        sys.modules["qf_internal"] = fake_qfi
        attempts.clear()
        _load_fresh_module("_qf_c03_standalone_ltx_fix_2")
        assert attempts == [], f"Top-level forbidden imports attempted with stubs: {attempts!r}"
    finally:
        sys.meta_path.remove(spy)
        sys.modules.pop("_qf_c03_standalone_ltx_fix", None)
        sys.modules.pop("_qf_c03_standalone_ltx_fix_2", None)
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _test_dual_install_and_guard_box():
    # UT-03: cross-module & same-module install idempotency + guard_box + never overwrite _ORIG_EULER
    class _AV:
        _QF_LTX_AV_MODEL = True

    euler_calls = []

    def raw_euler(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0.0, s_noise=1.0):
        euler_calls.append((model, sigmas, s_churn))
        return "RAW_EULER"

    def raw_lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
        return "RAW_LCM"

    def raw_dpm2_anc(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, noise_sampler=None):
        return "RAW_DPM2_ANC"

    def raw_rm_no_ns(model, x, sigmas, extra_args=None, callback=None, disable=None):
        return "RAW_RM_NO_NS"

    saved_mods = {k: sys.modules.get(k) for k in ("comfy", "comfy.k_diffusion", "comfy.k_diffusion.sampling", "comfy.samplers")}
    comfy_mod = types.ModuleType("comfy")
    kd_mod = types.ModuleType("comfy.k_diffusion")
    samp_mod = types.ModuleType("comfy.k_diffusion.sampling")
    samp_mod.sample_euler = raw_euler
    samp_mod.sample_lcm = raw_lcm
    samp_mod.sample_dpm_2_ancestral = raw_dpm2_anc
    samp_mod.sample_res_multistep = raw_rm_no_ns
    samplers_mod = types.ModuleType("comfy.samplers")
    samplers_mod.KSampler = types.SimpleNamespace(SAMPLERS=["euler", "lcm", "dpm_2_ancestral", "res_multistep"])
    sys.modules["comfy"] = comfy_mod
    sys.modules["comfy.k_diffusion"] = kd_mod
    sys.modules["comfy.k_diffusion.sampling"] = samp_mod
    sys.modules["comfy.samplers"] = samplers_mod

    try:
        mod_a = _load_fresh_module("_qf_alias_a_ltx")
        mod_b = _load_fresh_module("_qf_alias_b_ltx")
        spy_calls = []

        def spy(fn):
            def _inner(*a, **kw):
                spy_calls.append(getattr(fn, "__name__", str(fn)))
                return fn(*a, **kw)
            return _inner

        # 1) Cross-module: A(None) -> B(spy)
        mod_a.install(None)
        assert samp_mod.sample_res_multistep._qf_av_wrapped is True  # wrapped even without noise_sampler!
        assert mod_a._ORIG_EULER is raw_euler
        mod_b.install(spy)
        assert mod_b._ORIG_EULER is None  # NEVER overwritten with wrapped sample_euler
        assert mod_a._ORIG_EULER is raw_euler
        av = _AV()
        spy_calls.clear()
        euler_calls.clear()
        assert samp_mod.sample_lcm(av, _FakeNested([1.0]), [1.0, 0.0]) == "RAW_EULER"
        assert spy_calls == ["raw_euler"], spy_calls
        assert len(euler_calls) == 1
        spy_calls.clear()
        assert samp_mod.sample_dpm_2_ancestral(av, _FakeNested([1.0]), [1.0, 0.0]) == "RAW_EULER"
        assert spy_calls == ["raw_euler"], spy_calls

        # 2) Cross-module: B(spy) -> A(None) preserves spy
        mod_a.install(None)
        spy_calls.clear()
        assert samp_mod.sample_lcm(av, _FakeNested([1.0]), [1.0, 0.0]) == "RAW_EULER"
        assert spy_calls == ["raw_euler"], spy_calls

        # 3) Same-module: A(None) -> A(spy) -> A(None) calls spy EXACTLY ONCE
        samp_mod.sample_euler = raw_euler
        samp_mod.sample_lcm = raw_lcm
        samp_mod.sample_dpm_2_ancestral = raw_dpm2_anc
        samp_mod.sample_res_multistep = raw_rm_no_ns
        mod_c = _load_fresh_module("_qf_alias_c_ltx")
        mod_c.install(None)
        assert mod_c._ORIG_EULER is raw_euler
        mod_c.install(spy)
        assert mod_c._ORIG_EULER is raw_euler
        mod_c.install(None)
        assert mod_c._ORIG_EULER is raw_euler
        for target_fn in (samp_mod.sample_lcm, samp_mod.sample_dpm_2_ancestral):
            spy_calls.clear()
            assert target_fn(av, _FakeNested([1.0]), [1.0, 0.0]) == "RAW_EULER"
            assert spy_calls == ["raw_euler"], spy_calls

        # 4) Exception inside sample_res_multistep passes through spy guard
        seen_err = []

        def boom_guard(fn):
            def _g(*a, **kw):
                try:
                    return fn(*a, **kw)
                except RuntimeError as exc:
                    seen_err.append(str(exc))
                    raise
            return _g

        class _BoomAV:
            _QF_LTX_AV_MODEL = True

            def __call__(self, *a, **kw):
                raise RuntimeError("STEP_BOOM")

        mod_c.install(boom_guard)
        try:
            samp_mod.sample_res_multistep(_BoomAV(), _FakeNested([1.0]), [1.0, 0.0])
            raise AssertionError("expected RuntimeError")
        except RuntimeError as exc:
            assert str(exc) == "STEP_BOOM"
        assert seen_err == ["STEP_BOOM"]

        # 5) Direct _wrap(..., guard=explicit) isolation
        def exp_guard(fn):
            def _e(*a, **kw):
                return ("EXP", fn(*a, **kw))
            return _e

        mod_c._resolve_qf_av = lambda m: m
        w_exp = mod_c._wrap(raw_lcm, "sample_lcm", mod_c.inspect.signature(raw_lcm), mod_c.inspect.signature(raw_lcm).parameters, guard=exp_guard)
        assert w_exp(av, _X(), [1.0, 0.0]) == ("EXP", "RAW_EULER")
    finally:
        for k in ("_qf_alias_a_ltx", "_qf_alias_b_ltx", "_qf_alias_c_ltx"):
            sys.modules.pop(k, None)
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def _test_res_multistep_safe_and_mutations():
    # UT-05 / UT-06 / UT-07 / UT-09 / UT-10
    stage1_sigmas = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
    stage2_sigmas = [0.909375, 0.725, 0.421875, 0.0]

    # Pre-loop non-finite sigma fail-closed (model_calls==0, cb_calls==0)
    for bad_sched in ([float("nan")], [float("inf"), 0.0], [1.0, float("-inf"), 0.0]):
        mc = cb = 0

        def _bad_m(*a, **kw):
            nonlocal mc
            mc += 1
            return a[0]

        def _bad_cb(*a, **kw):
            nonlocal cb
            cb += 1

        try:
            fix._sample_res_multistep_safe(_bad_m, _FakeNested([1.0]), bad_sched, callback=_bad_cb)
            raise AssertionError(f"Expected ValueError for {bad_sched}")
        except ValueError:
            pass
        assert mc == 0 and cb == 0

    # Valid len <= 1 returns x unchanged
    x0 = _FakeNested([2.0], dtype="f16")
    assert fix._sample_res_multistep_safe(lambda *a, **kw: (_ for _ in ()).throw(AssertionError()), x0, [1.0]) is x0
    assert fix._sample_res_multistep_safe(lambda *a, **kw: (_ for _ in ()).throw(AssertionError()), x0, []) is x0

    # Stage 1 & Stage 2 exact reference parity + FP16/BF16 rounding-sensitive vector + per-step callback
    def _run_sched(sigmas, dtype="f16", min_step_ratio=0.35, use_bare=False):
        cbs = []
        den_table = [0.25 + 0.17 * i + 0.03 * (i * i) for i in range(len(sigmas))]

        def _model(x_cur, s_in, **_kw):
            idx = len(cbs)
            return _BareTensor(den_table[idx]) if use_bare else _FakeNested([den_table[idx]], dtype=dtype)

        def _cb(info):
            assert set(info) == {"x", "i", "sigma", "sigma_hat", "denoised"}
            cbs.append(info)

        x_init = _BareTensor(1.234567) if use_bare else _FakeNested([1.234567], dtype=dtype)
        # Also test with sys.modules["torch"] = None tombstone
        saved_t = sys.modules.get("torch", "__MISSING__")
        sys.modules["torch"] = None
        try:
            out = fix._sample_res_multistep_safe(
                _model, x_init, sigmas, callback=_cb, min_step_ratio=min_step_ratio,
            )
        finally:
            if saved_t == "__MISSING__":
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_t
        return out, cbs, den_table

    out_s1, cbs_s1, dens_s1 = _run_sched(stage1_sigmas, dtype="f16", min_step_ratio=0.35)
    assert out_s1.dtype == "f16" and len(cbs_s1) == len(stage1_sigmas) - 1
    # Verify every Stage-1 intermediate callback x matches analytical reference (FP32->FP16 per step)
    x_s1_ref = 1.234567
    old_den_s1 = None
    prev_sig_s1 = None
    for i in range(len(stage1_sigmas) - 1):
        assert abs(cbs_s1[i]["x"].vals[0] - x_s1_ref) <= 1e-6, (i, cbs_s1[i]["x"].vals[0], x_s1_ref)
        assert cbs_s1[i]["i"] == i
        den_i = dens_s1[i]
        sig_i, sig_n = stage1_sigmas[i], stage1_sigmas[i + 1]
        if sig_n == 0.0 or sig_i <= 0.0:
            x_n = den_i
        elif old_den_s1 is None or prev_sig_s1 is None:
            x_n = x_s1_ref + ((x_s1_ref - den_i) / sig_i) * (sig_n - sig_i)
        else:
            x_n, _, _ = _res_2m_ref_scalar(x_s1_ref, den_i, old_den_s1, sig_i, sig_n, prev_sig_s1, 0.35)
        x_s1_ref = _FakeNested([x_n], dtype="f32").to("f16").float().vals[0]
        if sig_n == 0.0:
            old_den_s1 = prev_sig_s1 = None
        else:
            old_den_s1, prev_sig_s1 = den_i, sig_i
    assert abs(out_s1.vals[0] - x_s1_ref) <= 1e-6

    out_s2, cbs_s2, dens_s2 = _run_sched(stage2_sigmas, dtype="bf16", min_step_ratio=0.35)
    assert out_s2.dtype == "bf16" and len(cbs_s2) == len(stage2_sigmas) - 1
    # Verify FP16/BF16 rounding-sensitive step matches exact FP32 accumulation + multiply-add order
    for dt_s in ("f16", "bf16"):
        x_s0 = _FakeNested([1.234567], dtype=dt_s).to(dt_s)
        d0_s = _FakeNested([dens_s2[0]], dtype=dt_s).to(dt_s)
        d1_s = _FakeNested([dens_s2[1]], dtype=dt_s).to(dt_s)
        out_dt, _, _ = _run_sched(stage2_sigmas[:3], dtype=dt_s, min_step_ratio=0.35)
        x_0f = x_s0.float().vals[0]
        x_1f = x_0f + ((x_0f - d0_s.vals[0]) / stage2_sigmas[0]) * (stage2_sigmas[1] - stage2_sigmas[0])
        x_1q = _FakeNested([x_1f], dtype="f32").to(dt_s).float().vals[0]
        exp_2f, _, _ = _res_2m_ref_scalar(x_1q, d1_s.vals[0], d0_s.vals[0], stage2_sigmas[1], stage2_sigmas[2], stage2_sigmas[0])
        exp_2q = _FakeNested([exp_2f], dtype="f32").to(dt_s).vals[0]
        assert abs(out_dt.vals[0] - exp_2q) <= 1e-6, (dt_s, out_dt.vals[0], exp_2q)
    # Verify Stage 2 Step 1 is genuine 2nd-order RES_2M (deviates from Euler > 1e-3)
    out_s2_f32, _, d2_f32 = _run_sched(stage2_sigmas, dtype="f32", min_step_ratio=0.35)
    x_ref = 1.234567
    x_step0 = x_ref + ((x_ref - d2_f32[0]) / stage2_sigmas[0]) * (stage2_sigmas[1] - stage2_sigmas[0])
    euler_step1 = x_step0 + ((x_step0 - d2_f32[1]) / stage2_sigmas[1]) * (stage2_sigmas[2] - stage2_sigmas[1])
    res_step1, used_res, _ = _res_2m_ref_scalar(x_step0, d2_f32[1], d2_f32[0], stage2_sigmas[1], stage2_sigmas[2], stage2_sigmas[0])
    assert used_res is True
    assert abs(res_step1 - euler_step1) > 1e-3
    assert abs(out_s2_f32.vals[0] - d2_f32[2]) <= 1e-6

    # Bare tensor without .float() / .dtype works cleanly
    out_bare, cbs_bare, _ = _run_sched(stage2_sigmas, use_bare=True)
    assert isinstance(out_bare, _BareTensor) and len(cbs_bare) == 3

    # Verify 0-D .item() sigmas and x.new_ones(...) path (qf_ltx_ancestral_audio_fix.py L148, L177-180)
    class _ZeroDSigma:
        def __init__(self, v):
            self.v = float(v)
            self.item_calls = 0

        def item(self):
            self.item_calls += 1
            return self.v

    class _NewOnesTensor(_FakeNested):
        def __init__(self, vals, dtype="f32", log_list=None):
            super().__init__(vals, dtype=dtype)
            self.log_list = [] if log_list is None else log_list

        def new_ones(self, shape):
            self.log_list.append(tuple(shape))
            return _FakeNested([1.0] * shape[0], dtype=self.dtype)

    zero_d_sigmas = [_ZeroDSigma(s) for s in stage2_sigmas[:2]]
    new_ones_log = []
    seen_sigma_ins = []
    x_no = _NewOnesTensor([1.5], dtype="f32", log_list=new_ones_log)
    out_no = fix._sample_res_multistep_safe(
        lambda x_c, s_in: (seen_sigma_ins.append(s_in.vals[0]) or _FakeNested([0.5], dtype="f32")),
        x_no,
        zero_d_sigmas,
    )
    assert all(z.item_calls >= 1 for z in zero_d_sigmas), "0-D sigma .item() must be invoked"
    assert new_ones_log == [(1,)], new_ones_log
    assert len(seen_sigma_ins) == 1 and abs(seen_sigma_ins[0] - stage2_sigmas[0]) <= 1e-12
    exp_no = 1.5 + ((1.5 - 0.5) / stage2_sigmas[0]) * (stage2_sigmas[1] - stage2_sigmas[0])
    assert abs(out_no.vals[0] - exp_no) <= 1e-12

    # Verify Stage 1 exact step classification: Steps 0/4/5/7 Euler, Steps 1/2/3/6 RES_2M
    res_flags = []
    for i in range(1, len(stage1_sigmas) - 2):
        _, is_res, _ = _res_2m_ref_scalar(1.0, 0.5, 0.2, stage1_sigmas[i], stage1_sigmas[i + 1], stage1_sigmas[i - 1], 0.35)
        res_flags.append((i, is_res))
    assert res_flags == [(1, True), (2, True), (3, True), (4, False), (5, False), (6, True)], res_flags

    # UT-07: Taylor small-h branch (h = 5e-6 < 1e-5, c2 = 1.0 >= 0.35)
    s0 = 1.0
    s1 = math.exp(-5e-6)
    s2 = math.exp(-10e-6)
    out_t = fix._sample_res_multistep_safe(
        lambda x_c, s_i: _FakeNested([0.3 if s_i == s0 else 0.7], dtype="f32"),
        _FakeNested([1.5], dtype="f32"),
        [s0, s1, s2],
    )
    x_s1 = 1.5 + ((1.5 - 0.3) / s0) * (s1 - s0)
    exp_t, used_t, _ = _res_2m_ref_scalar(x_s1, 0.7, 0.3, s1, s2, s0, 0.35)
    euler_t = x_s1 + ((x_s1 - 0.7) / s1) * (s2 - s1)
    assert used_t is True and abs(exp_t - euler_t) > 1e-7
    assert abs(out_t.vals[0] - exp_t) <= 1e-12

    # UT-07: Degenerate & non-monotonic Euler fallback schedules with NON-CONSTANT denoised outputs
    #        (kills removing h <= DEGENERATE_H OR h_prev <= DEGENERATE_H guards!)
    den_seq = (0.25, 0.75, 0.6, 0.1)
    for sched, m_ratio in (
        ([1.0, math.exp(-5e-9), math.exp(-10e-9)], 0.35),
        ([0.9, 0.8, 0.8], 0.35),
        ([0.9, 0.8, 0.85], 0.35),
        ([0.9, 0.9, 0.8], 0.0),  # c2 == 0.0 with min_step_ratio == 0.0
        ([0.5, 1.0, 0.5, 0.0], 0.35),  # non-monotonic h_prev < 0 while h > 0 and c2 == 1.0!
        ([0.5, 0.8, 0.4, 0.0], 0.35),  # non-monotonic h_prev < 0 while h > 0 and c2 > 0!
        ([0.5, 0.0, 0.2], 0.35),
    ):
        call_idx = [0]

        def _nonconst_model(x_c, s_i, _idx=call_idx):
            val = den_seq[_idx[0] % len(den_seq)]
            _idx[0] += 1
            return _FakeNested([val], dtype="f32")

        o = fix._sample_res_multistep_safe(
            _nonconst_model,
            _FakeNested([1.0], dtype="f32"),
            sched,
            min_step_ratio=m_ratio,
        )
        # Analytical expected output when every step takes safe Euler/denoised fallback
        exp_val = 1.0
        for step_k, (si, sn) in enumerate(zip(sched[:-1], sched[1:])):
            dv = den_seq[step_k % len(den_seq)]
            exp_val = dv if (sn == 0.0 or si <= 0.0) else exp_val + ((exp_val - dv) / si) * (sn - si)
        assert abs(o.vals[0] - exp_val) <= 1e-6, (sched, m_ratio, o.vals[0], exp_val)

    # Tiny positive history step with ratio >= 0.35 MUST keep 2nd-order multistep (not Euler fallback)
    tiny_sched = [1.0, math.exp(-9e-9), math.exp(-27e-9)]
    c_tiny = [0]
    o_tiny = fix._sample_res_multistep_safe(
        lambda _x, _s, _i=c_tiny: _FakeNested([den_seq[_i.__setitem__(0, _i[0] + 1) or ((_i[0] - 1) % len(den_seq))]], dtype="f32"),
        _FakeNested([1.0], dtype="f32"), tiny_sched,
    )
    x1_ti = 1.0 + ((1.0 - den_seq[0]) / tiny_sched[0]) * (tiny_sched[1] - tiny_sched[0])
    eul_ti = x1_ti + ((x1_ti - den_seq[1]) / tiny_sched[1]) * (tiny_sched[2] - tiny_sched[1])
    t0_ti, t1_ti, t2_ti = -math.log(tiny_sched[0]), -math.log(tiny_sched[1]), -math.log(tiny_sched[2])
    h_ti = t2_ti - t1_ti
    c2_ti = (t0_ti - t1_ti) / h_ti
    u_ti = -h_ti
    p1_ti = 1.0 + u_ti * 0.5 + (u_ti * u_ti) / 6.0 + (u_ti * u_ti * u_ti) / 24.0
    p2_ti = 0.5 + u_ti / 6.0 + (u_ti * u_ti) / 24.0 + (u_ti * u_ti * u_ti) / 120.0
    ref_ti = x1_ti * math.exp(-h_ti) + (den_seq[1] * (p1_ti - p2_ti / c2_ti) + den_seq[0] * (p2_ti / c2_ti)) * h_ti
    assert abs(o_tiny.vals[0] - ref_ti) <= 1e-12 and abs(o_tiny.vals[0] - eul_ti) > 1e-9

    # Real PyTorch FP16/BF16 randn operator-order check (optional under python -S without site-packages)
    prod_src_fma = open(fix.__file__, encoding="utf-8").read()
    assert "(den_work * b1 + old_denoised * b2) * h" in prod_src_fma
    try:
        import torch as _torch
    except ImportError:
        _torch = None
    if _torch is not None:
        ns_fma_mut = {}
        exec(
            prod_src_fma.replace(
                "x_work * math.exp(-h) + (den_work * b1 + old_denoised * b2) * h",
                "x_work * math.exp(-h) + den_work * (b1 * h) + old_denoised * (b2 * h)",
                1,
            ),
            ns_fma_mut,
        )
        t0, t1, t2 = -math.log(stage2_sigmas[0]), -math.log(stage2_sigmas[1]), -math.log(stage2_sigmas[2])
        h1 = t2 - t1
        c2_1 = (t0 - t1) / h1
        phi1_1 = math.expm1(-h1) / (-h1)
        phi2_1 = (phi1_1 - 1.0) / (-h1)
        b1_1, b2_1 = phi1_1 - phi2_1 / c2_1, phi2_1 / c2_1
        for t_dt in (_torch.float16, _torch.bfloat16):
            g_t = _torch.Generator(device="cpu").manual_seed(42)
            x0_t = _torch.randn((3, 1, 65536), generator=g_t, dtype=t_dt)
            d_seq = [
                _torch.randn((3, 1, 65536), generator=g_t, dtype=t_dt),
                _torch.randn((3, 1, 65536), generator=g_t, dtype=t_dt),
                _torch.randn((3, 1, 65536), generator=g_t, dtype=t_dt),
            ]
            cap_ok, cap_mut = [], []
            out_t_ok = fix._sample_res_multistep_safe(
                lambda _x, _s, _i=[0], _ds=d_seq: _ds[_i.__setitem__(0, _i[0] + 1) or (_i[0] - 1)],
                x0_t.clone(), stage2_sigmas, callback=lambda info: cap_ok.append(info["x"]),
            )
            out_t_mut = ns_fma_mut["_sample_res_multistep_safe"](
                lambda _x, _s, _i=[0], _ds=d_seq: _ds[_i.__setitem__(0, _i[0] + 1) or (_i[0] - 1)],
                x0_t.clone(), stage2_sigmas, callback=lambda info: cap_mut.append(info["x"]),
            )
            assert out_t_ok.dtype == t_dt and bool(_torch.isfinite(out_t_ok).all())
            assert out_t_mut.dtype == t_dt and not _torch.equal(cap_ok[2], cap_mut[2]), t_dt
            x1_ref = (x0_t.float() + ((x0_t.float() - d_seq[0].float()) / stage2_sigmas[0]) * (stage2_sigmas[1] - stage2_sigmas[0])).to(t_dt).float()
            x2_ref = (x1_ref * math.exp(-h1) + (d_seq[1].float() * b1_1 + d_seq[0].float() * b2_1) * h1).to(t_dt)
            assert _torch.equal(cap_ok[2], x2_ref)
    # Non-monotonic guard mutation MUST fail against analytical Euler fallback
    ns_no_hprev = {}
    exec(prod_src_fma.replace(" or h_prev <= 0.0", "", 1), ns_no_hprev)
    c_m = [0]
    out_nhp = ns_no_hprev["_sample_res_multistep_safe"](
        lambda _x, _s, _i=c_m: _FakeNested([den_seq[_i.__setitem__(0, _i[0] + 1) or ((_i[0] - 1) % len(den_seq))]], dtype="f32"),
        _FakeNested([1.0], dtype="f32"), [0.5, 1.0, 0.5, 0.0],
    )
    # Step 2 goes to 0.0 -> compare at [0.5, 1.0, 0.5]
    c_ok2, c_bad2 = [0], [0]
    o_ok2 = fix._sample_res_multistep_safe(
        lambda _x, _s, _i=c_ok2: _FakeNested([den_seq[_i.__setitem__(0, _i[0] + 1) or ((_i[0] - 1) % len(den_seq))]], dtype="f32"),
        _FakeNested([1.0], dtype="f32"), [0.5, 1.0, 0.5],
    )
    o_bad2 = ns_no_hprev["_sample_res_multistep_safe"](
        lambda _x, _s, _i=c_bad2: _FakeNested([den_seq[_i.__setitem__(0, _i[0] + 1) or ((_i[0] - 1) % len(den_seq))]], dtype="f32"),
        _FakeNested([1.0], dtype="f32"), [0.5, 1.0, 0.5],
    )
    assert abs(o_bad2.vals[0] - o_ok2.vals[0]) > 0.1, (o_bad2.vals[0], o_ok2.vals[0])

    # UT-06: tqdm.auto missing fallback does NOT swallow loop exception
    saved_tqdm = sys.modules.get("tqdm.auto", "__MISSING__")
    sys.modules["tqdm.auto"] = None
    try:
        try:
            fix._sample_res_multistep_safe(lambda *a, **kw: (_ for _ in ()).throw(KeyError("LOOP_ERR")), _FakeNested([1.0], dtype="f32"), [1.0, 0.5, 0.0])
            raise AssertionError("expected KeyError")
        except KeyError as exc:
            assert "LOOP_ERR" in str(exc)
    finally:
        if saved_tqdm == "__MISSING__":
            sys.modules.pop("tqdm.auto", None)
        else:
            sys.modules["tqdm.auto"] = saved_tqdm

    # UT-09: Mutation M2 directly on PRODUCTION fix._sample_res_multistep_safe (kills _RES_MULTISTEP_MIN_STEP_RATIO = 0.0!)
    s4_sched = [stage1_sigmas[3], stage1_sigmas[4], stage1_sigmas[5]]  # [0.98125, 0.975, 0.909375]
    s4_cbs_safe, s4_cbs_mut = [], []
    out_s4_safe = fix._sample_res_multistep_safe(
        lambda x_c, s_i: _FakeNested([0.9 if len(s4_cbs_safe) == 0 else 0.2], dtype="f32"),
        _FakeNested([0.8], dtype="f32"),
        s4_sched,
        callback=lambda info: s4_cbs_safe.append(info["x"].vals[0]),
    )
    x_s4_in = s4_cbs_safe[1]
    euler_s4_exp = x_s4_in + ((x_s4_in - 0.2) / s4_sched[1]) * (s4_sched[2] - s4_sched[1])
    assert abs(out_s4_safe.vals[0] - euler_s4_exp) <= 1e-12, "Default _RES_MULTISTEP_MIN_STEP_RATIO=0.35 must fall back to Euler at Stage 1 Step 4"

    # Mutate _RES_MULTISTEP_MIN_STEP_RATIO=0.0 in fresh exec'd production module -> MUST diverge by h*b2*(old_den-den) (>0.1)!
    prod_src = open(fix.__file__, encoding="utf-8").read()
    ns_m2 = {}
    exec(prod_src.replace("_RES_MULTISTEP_MIN_STEP_RATIO = 0.35", "_RES_MULTISTEP_MIN_STEP_RATIO = 0.0", 1), ns_m2)
    out_s4_mut = ns_m2["_sample_res_multistep_safe"](
        lambda x_c, s_i: _FakeNested([0.9 if len(s4_cbs_mut) == 0 else 0.2], dtype="f32"),
        _FakeNested([0.8], dtype="f32"),
        s4_sched,
        callback=lambda info: s4_cbs_mut.append(info["x"].vals[0]),
    )
    x_res_ref, used_bad, h_b2 = _res_2m_ref_scalar(x_s4_in, 0.2, 0.9, s4_sched[1], s4_sched[2], s4_sched[0], min_step_ratio=0.0)
    assert used_bad is True
    assert abs(out_s4_mut.vals[0] - x_res_ref) <= 1e-12
    assert abs((out_s4_mut.vals[0] - out_s4_safe.vals[0]) - h_b2 * (0.9 - 0.2)) <= 1e-12
    assert abs(out_s4_mut.vals[0] - euler_s4_exp) > 0.1, "M2 (_RES_MULTISTEP_MIN_STEP_RATIO=0.0) must fail Euler check"

    # UT-05 / UT-10: sample_res_multistep routes to _sample_res_multistep_safe (never _ORIG_EULER, works with _ORIG_EULER=None)
    orig_euler_saved = fix._ORIG_EULER
    orig_resolve = fix._resolve_qf_av
    try:
        euler_called = 0
        fix._ORIG_EULER = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("_ORIG_EULER must not run for sample_res_multistep"))
        fix._resolve_qf_av = lambda m: m

        def rm_orig(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0, noise_sampler=None):
            raise AssertionError("original res_multistep must not run on QF-AV")

        sig_rm = fix.inspect.signature(rm_orig)
        w_rm = fix._wrap(rm_orig, "sample_res_multistep", sig_rm, sig_rm.parameters)
        ns_called = 0
        out_rm = w_rm(
            lambda x_c, s_i: _FakeNested([0.25], dtype="f32"),
            _FakeNested([1.0], dtype="f32"),
            stage2_sigmas,
            noise_sampler=lambda *a: (_ for _ in ()).throw(AssertionError("noise_sampler must not run")),
        )
        assert math.isfinite(out_rm.vals[0]) and euler_called == 0 and ns_called == 0
        fix._ORIG_EULER = None
        out_rm2 = w_rm(lambda x_c, s_i: _FakeNested([0.25], dtype="f32"), _FakeNested([1.0], dtype="f32"), stage2_sigmas)
        assert abs(out_rm2.vals[0] - out_rm.vals[0]) <= 1e-12

        # M3: removing Rule 0.5 routes sample_res_multistep to _ORIG_EULER -> must trigger AssertionError above!
        src = open(fix.__file__, encoding="utf-8").read()
        ns_m3 = {}
        exec(src.replace('elif name == "sample_res_multistep":', "elif False:"), ns_m3)
        ns_m3["_resolve_qf_av"] = lambda m: m
        ns_m3["_ORIG_EULER"] = lambda *a, **kw: "EULER_FALLBACK"
        w_m3 = ns_m3["_wrap"](rm_orig, "sample_res_multistep", sig_rm, sig_rm.parameters)
        assert w_m3("M", _X(), stage2_sigmas) == "EULER_FALLBACK", "M3 must fail Rule 0.5 routing"
    finally:
        fix._ORIG_EULER = orig_euler_saved
        fix._resolve_qf_av = orig_resolve


def _run():
    orig_resolve_saved = fix._resolve_qf_av
    orig_euler_saved = fix._ORIG_EULER
    x = _X()
    cap = {}

    def eta_sampler(model, x, sigmas, extra_args=None, callback=None, disable=None,
                    eta=1.0, s_noise=1.0, noise_sampler=None, s_churn=0.0):
        cap.clear()
        cap.update(which="eta_body", eta=eta, s_churn=s_churn)
        return "ETA_ORIG"

    sig = fix.inspect.signature(eta_sampler)
    w_eta = fix._wrap(eta_sampler, "sample_x_eta", sig, sig.parameters)

    # (1) QF-AV eta-gated -> eta=0 + s_churn=0, runs the sampler's own (now deterministic) body
    fix._resolve_qf_av = lambda m: m
    assert w_eta("M", x, [1.0, 0.0], extra_args={}, callback=None, disable=True) == "ETA_ORIG"
    assert cap["eta"] == 0.0 and cap["s_churn"] == 0.0, cap

    # (2) REGRESSION — eta+s_churn passed POSITIONALLY (as the _RF delegation does) must NOT raise
    out = w_eta("M", x, [1.0, 0.0], {}, None, False, 0.7, 1.0, None, 3.0)
    assert out == "ETA_ORIG" and cap["eta"] == 0.0 and cap["s_churn"] == 0.0, cap

    # (3) non-QF -> byte-unchanged
    fix._resolve_qf_av = lambda m: None
    w_eta("PLAIN", x, [1.0, 0.0])
    assert cap["eta"] == 1.0 and cap["s_churn"] == 0.0, cap

    # (4) Rule 1 NO-ETA+ns samplers -> SUBSTITUTES sample_euler
    euler_calls = {}
    fix._ORIG_EULER = lambda model, x, sigmas, extra_args=None, callback=None, disable=None: (
        euler_calls.update(model=model, sigmas=sigmas, extra_args=extra_args, disable=disable) or "EULER_SUB")

    def ns_like(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None, s_noise=1.0):
        cap.clear()
        cap.update(which="ns_body_RAN")
        return "NS_ORIG"

    sig2 = fix.inspect.signature(ns_like)
    fix._resolve_qf_av = lambda m: m
    for r1_name in ("sample_res_multistep_cfg_pp", "sample_lcm", "sample_ddpm", "sample_er_sde", "sample_sa_solver"):
        w_r1 = fix._wrap(ns_like, r1_name, sig2, sig2.parameters)
        cap.clear()
        assert w_r1("M", x, [1.0, 0.0], extra_args={"seed": 7}, callback=None, disable=True) == "EULER_SUB", r1_name
        assert "which" not in cap, f"{r1_name} body must NOT run on QF-AV"

    # (4b) NO-ETA+ns on non-QF -> byte-unchanged
    fix._resolve_qf_av = lambda m: None
    w_lcm = fix._wrap(ns_like, "sample_lcm", sig2, sig2.parameters)
    assert w_lcm("PLAIN", x, [1.0, 0.0]) == "NS_ORIG"

    # (5) Rule 3 churn-only (euler/heun/dpm_2/heunpp2) -> s_churn=0 keeps own body
    def churn_like(model, x, sigmas, extra_args=None, callback=None, disable=None,
                   s_churn=0.0, s_tmin=0.0, s_tmax=1e30, s_noise=1.0):
        cap.clear()
        cap.update(which="churn_body_RAN", s_churn=s_churn)
        return "CHURN_ORIG"
    sig3 = fix.inspect.signature(churn_like)
    fix._resolve_qf_av = lambda m: m
    for r3_name in ("sample_euler", "sample_heun", "sample_dpm_2", "sample_heunpp2"):
        w_r3 = fix._wrap(churn_like, r3_name, sig3, sig3.parameters)
        cap.clear()
        assert w_r3("M", x, [1.0, 0.0], extra_args={}, callback=None, disable=True) == "CHURN_ORIG", r3_name
        assert cap.get("which") == "churn_body_RAN" and cap["s_churn"] == 0.0, cap

    # (6) Rule 0 all 5 _FORCE_EULER overrides -> euler-sub
    expected_force = {
        "sample_dpm_2_ancestral",
        "sample_res_multistep_ancestral",
        "sample_euler_ancestral_cfg_pp",
        "sample_dpmpp_2s_ancestral_cfg_pp",
        "sample_res_multistep_ancestral_cfg_pp",
    }
    assert fix._FORCE_EULER == expected_force

    def dpm2anc_like(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
        cap.clear()
        cap.update(which="dpm2anc_body_RAN")
        return "DPM2ANC_ORIG"
    sig4 = fix.inspect.signature(dpm2anc_like)
    fix._resolve_qf_av = lambda m: m
    for f_name in sorted(expected_force):
        w_force = fix._wrap(dpm2anc_like, f_name, sig4, sig4.parameters)
        cap.clear()
        assert w_force("M", x, [1.0, 0.0], extra_args={}, callback=None, disable=True) == "EULER_SUB", f_name
        assert "which" not in cap, f"{f_name} must NOT run its own body on QF-AV"

    fix._resolve_qf_av = orig_resolve_saved
    fix._ORIG_EULER = orig_euler_saved
    _test_resolve_qf_av_and_m1()
    _test_c03_zero_top_level_imports()
    _test_dual_install_and_guard_box()
    _test_res_multistep_safe_and_mutations()

    print("PASS: eta-gated->eta0; no-eta+ns->euler-sub; churn-only->s_churn0 (own body); "
          "_FORCE_EULER(5)->euler-sub; sample_res_multistep->safe-FP32; resolve_qf_av+M1-M3; "
          "dual-install guard_box; C03 zero imports; non-QF unchanged")


if __name__ == "__main__":
    _run()
