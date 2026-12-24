#!/usr/bin/env python3
"""Unit, negative, standalone-import, and mutation tests for the ComfyUI sampler policy guard.

Covers Rev 3.1 Section 4.2:
  C01: all 42 built-in KSAMPLER_NAMES + ddim, uni_pc, uni_pc_bh2 (45 total).
  C02: anti-spoof dual-source checks, wrapper chain bounds/cycles, extra_options hardening, eta=0.0 rule.
  C03: qf_ltx_ancestral_audio_fix standalone import (clean subprocess, zero qf_internal imports) + wrapper attrs.
  C04: capability-driven residency_opts()/dial_opts() override across OUTER_SAMPLE & QuantFuncH3ProgressiveSampler,
       including legacy DLL fail-closed, single-line per-run info logging, and ContextVar exception cleanup.
  C05: executable mutation arms M11-M13.

Run:
  CUDA_VISIBLE_DEVICES="" pytest tests/sampler_policy_guard_test.py -v
"""
from __future__ import annotations

import ast
import copy
import functools
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
import types
from unittest import mock

import pytest
import torch

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(PLUGIN_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT / "tests"))

import _source_map as _sm  # noqa: E402
from qf_internal.runtime_policy import sampler_policy as sp  # noqa: E402

BUILTIN_KSAMPLER_NAMES = (
    "euler",
    "euler_cfg_pp",
    "euler_ancestral",
    "euler_ancestral_cfg_pp",
    "heun",
    "heunpp2",
    "exp_heun_2_x0",
    "exp_heun_2_x0_sde",
    "dpm_2",
    "dpm_2_ancestral",
    "lms",
    "dpm_fast",
    "dpm_adaptive",
    "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "dpmpp_2m",
    "dpmpp_2m_cfg_pp",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "ddpm",
    "lcm",
    "ipndm",
    "ipndm_v",
    "deis",
    "cfgpp_ud10_ab",
    "res_multistep",
    "res_multistep_cfg_pp",
    "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp",
    "gradient_estimation",
    "gradient_estimation_cfg_pp",
    "er_sde",
    "seeds_2",
    "seeds_3",
    "sa_solver",
    "sa_solver_pece",
)
EXTRA_BUILTIN_SAMPLERS = ("ddim", "uni_pc", "uni_pc_bh2")
EXPECTED_DETERMINISTIC = frozenset({
    "euler",
    "euler_cfg_pp",
    "heun",
    "heunpp2",
    "exp_heun_2_x0",
    "dpm_2",
    "lms",
    "dpm_fast",
    "dpm_adaptive",
    "dpmpp_2m",
    "dpmpp_2m_cfg_pp",
    "ipndm",
    "ipndm_v",
    "deis",
    "cfgpp_ud10_ab",
    "res_multistep",
    "res_multistep_cfg_pp",
    "gradient_estimation",
    "gradient_estimation_cfg_pp",
    "ddim",
    "uni_pc",
    "uni_pc_bh2",
})
EXPECTED_STOCHASTIC = frozenset({
    "euler_ancestral",
    "euler_ancestral_cfg_pp",
    "exp_heun_2_x0_sde",
    "dpm_2_ancestral",
    "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "ddpm",
    "lcm",
    "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp",
    "er_sde",
    "seeds_2",
    "seeds_3",
    "sa_solver",
    "sa_solver_pece",
})


def _sample_euler():
    return None


def _sample_lcm():
    return None


def _assert_all_builtin_classified(policy_mod) -> None:
    all_names = set(BUILTIN_KSAMPLER_NAMES) | set(EXTRA_BUILTIN_SAMPLERS)
    assert len(BUILTIN_KSAMPLER_NAMES) == 42
    assert len(all_names) == 45
    assert EXPECTED_DETERMINISTIC.isdisjoint(EXPECTED_STOCHASTIC)
    assert EXPECTED_DETERMINISTIC | EXPECTED_STOCHASTIC == all_names
    assert policy_mod.DETERMINISTIC_SAMPLERS.isdisjoint(policy_mod.STOCHASTIC_SAMPLERS)

    for name in sorted(EXPECTED_DETERMINISTIC):
        is_stoch, reason = policy_mod.classify_comfy_sampler(sampler_name=name)
        assert is_stoch is False, f"{name} expected deterministic, got {(is_stoch, reason)}"
        is_stoch_pref, reason_pref = policy_mod.classify_comfy_sampler(sampler_name=f"sample_{name}")
        assert is_stoch_pref is False, f"sample_{name} expected deterministic, got {(is_stoch_pref, reason_pref)}"

    for name in sorted(EXPECTED_STOCHASTIC):
        is_stoch, reason = policy_mod.classify_comfy_sampler(sampler_name=name)
        assert is_stoch is True, f"{name} expected stochastic, got {(is_stoch, reason)}"
        is_stoch_rf, reason_rf = policy_mod.classify_comfy_sampler(sampler_name=f"sample_{name}_RF")
        assert is_stoch_rf is True, f"sample_{name}_RF expected stochastic, got {(is_stoch_rf, reason_rf)}"


def test_all_builtin_comfy_samplers() -> None:
    """C01: all 42 KSAMPLER_NAMES + ddim + uni_pc* classify accurately."""
    _assert_all_builtin_classified(sp)
    assert sp.classify_comfy_sampler(sampler_name="dpm_fast_function")[0] is False
    assert sp.classify_comfy_sampler(sampler_name="dpm_adaptive_function")[0] is False
    assert sp.classify_comfy_sampler(sampler_name="sample_unipc")[0] is False
    assert sp.classify_comfy_sampler(sampler_name="sample_unipc_bh2")[0] is False


def _assert_spoof_rejected(policy_mod) -> None:
    def sample_lcm(model, x, sigmas, **kwargs):
        return x

    is_stoch, _ = policy_mod.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=sample_lcm,
    )
    assert is_stoch is True


def test_spoofed_name_and_malformed_extra_options() -> None:
    """C02: dual-source anti-spoof, wrapper chain limits/cycles, and extra_options hardening."""
    _assert_spoof_rejected(sp)

    def sample_euler(model, x, sigmas, **kwargs):
        return x

    def sample_lcm(model, x, sigmas, **kwargs):
        return x

    def sample_euler_ancestral(model, x, sigmas, **kwargs):
        return x

    def custom_mystery_solver(model, x, sigmas, **kwargs):
        return x

    assert sp.classify_comfy_sampler(sampler_name="euler_ancestral", sampler_function=sample_euler)[0] is True
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=custom_mystery_solver)[0] is True
    assert sp.classify_comfy_sampler(sampler_name=None, sampler_function=None)[0] is True
    assert sp.classify_comfy_sampler(sampler_name=123)[0] is True

    # Spoofed _qf_orig_sampler_name cannot hide a stochastic __name__.
    spoof_attr = functools.wraps(sample_lcm)(lambda *a, **kw: None)
    spoof_attr._qf_orig_sampler_name = "sample_euler"
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=spoof_attr)[0] is True

    # Deep wrapper chain boundary: 8 hops allowed, 9 hops rejected fail-closed.
    def _build_chain(base, depth):
        fn = base
        for _ in range(depth):
            fn = functools.wraps(fn)(lambda *a, **kw: None)
        return fn

    euler_8 = _build_chain(sample_euler, 8)
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=euler_8)[0] is False
    euler_9 = _build_chain(sample_euler, 9)
    is_deep_e, deep_e_reason = sp.classify_comfy_sampler(sampler_name="euler", sampler_function=euler_9)
    assert is_deep_e is True and deep_e_reason == "wrapper_chain_too_deep"

    deep_fn = _build_chain(sample_lcm, 10)
    is_deep, deep_reason = sp.classify_comfy_sampler(sampler_name="euler", sampler_function=deep_fn)
    assert is_deep is True and deep_reason == "wrapper_chain_too_deep"

    # Anonymous callable instance & empty/whitespace/None __name__ fail closed even with sampler_name="euler".
    class _AnonCallable:
        def __call__(self, *a, **kw):
            return None

    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=_AnonCallable()) == (
        True, "unknown_sampler"
    )
    for bad_name in ("", "   ", None):
        class _BadNameCallable:
            __name__ = bad_name

            def __call__(self, *a, **kw):
                return None

        assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=_BadNameCallable()) == (
            True, "unknown_sampler"
        )

    # Cyclic __wrapped__ terminates cleanly.
    cyc_a = functools.wraps(sample_euler)(lambda *a, **kw: None)
    cyc_b = functools.wraps(cyc_a)(lambda *a, **kw: None)
    cyc_a.__wrapped__ = cyc_b
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=cyc_a)[0] is False

    # functools.partial chain unwraps names AND inspects partial.keywords at every hop.
    part = functools.partial(sample_lcm, extra_args={})
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=part)[0] is True
    # update_wrapper on partial must traverse BOTH __wrapped__ (sample_euler) AND .func (sample_lcm).
    wrapped_partial = functools.update_wrapper(functools.partial(sample_lcm), sample_euler)
    assert sp.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=wrapped_partial,
    ) == (True, "stochastic:lcm")
    assert sp.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=functools.partial(sample_euler, s_churn=1.0),
        extra_options={},
    )[0] is True
    assert sp.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=functools.partial(functools.partial(sample_euler, s_churn=1.0), eta=0.0),
        extra_options={},
    )[0] is True
    for bad_kw in (float("nan"), float("inf"), -float("inf"), True, "bad", -0.5):
        assert sp.classify_comfy_sampler(
            sampler_name="euler",
            sampler_function=functools.partial(sample_euler, s_churn=bad_kw),
            extra_options={},
        )[0] is True, f"partial s_churn={bad_kw!r} must fail closed"
    assert sp.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=functools.partial(sample_euler, s_churn=0.0),
        extra_options={},
    )[0] is False
    assert sp.classify_comfy_sampler(
        sampler_name="euler_ancestral",
        sampler_function=functools.partial(sample_euler_ancestral, eta=0.0),
        extra_options={},
    )[0] is False

    # Callable sampler_obj carrying .extra_options or .sampler_function must NOT drop those attributes.
    _UNSET = object()

    class _CallableWithOpts:
        __name__ = "sample_euler"

        def __init__(self, extra=_UNSET, sf=_UNSET):
            if extra is not _UNSET:
                self.extra_options = extra
            if sf is not _UNSET:
                self.sampler_function = sf

        def __call__(self, *a, **kw):
            return None

    with sp.ActiveSamplerContext(_CallableWithOpts(extra={"s_churn": 5.0})) as st_c1:
        assert st_c1 is not None and st_c1.is_stochastic is True
    with sp.ActiveSamplerContext(_CallableWithOpts(sf=sample_lcm)) as st_c2:
        assert st_c2 is not None and st_c2.is_stochastic is True
    with sp.ActiveSamplerContext(_CallableWithOpts(extra={}, sf=None)) as st_c3:
        assert st_c3 is not None and st_c3.is_stochastic is True

    # Non-string custom Sampler with sampler_function=None fails closed even if sampler_name="euler".
    spoof_obj = types.SimpleNamespace(sampler_name="euler", sampler_function=None, extra_options={})
    with sp.ActiveSamplerContext(spoof_obj) as st_spoof:
        assert st_spoof is not None and st_spoof.is_stochastic is True and st_spoof.reason == "unknown_sampler"
    # Plain string built-in names (ddim/uni_pc/uni_pc_bh2) remain deterministic.
    for s_name in ("ddim", "uni_pc", "uni_pc_bh2"):
        with sp.ActiveSamplerContext(s_name) as st_str:
            assert st_str is not None and st_str.is_stochastic is False

    # Hostile Mapping raising inside __contains__ or __getitem__ fails closed with zero uncaught exception.
    from collections.abc import Mapping

    class _RaisingContains(Mapping):
        def __contains__(self, _key):
            raise RuntimeError("boom_contains")

        def __getitem__(self, _key):
            raise KeyError(_key)

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 0

    class _RaisingGetItem(Mapping):
        def __contains__(self, _key):
            return True

        def __getitem__(self, _key):
            raise RuntimeError("boom_getitem")

        def __iter__(self):
            return iter(("s_churn",))

        def __len__(self):
            return 1

    assert sp.classify_comfy_sampler(sampler_name="euler", extra_options=_RaisingContains())[0] is True
    assert sp.classify_comfy_sampler(sampler_name="euler", extra_options=_RaisingGetItem())[0] is True

    # Malformed extra_options fail closed with zero TypeError.
    for key in ("s_churn", "eta"):
        for bad_val in (float("nan"), float("inf"), -float("inf"), True, False, "0.0", "bad", -0.5, object()):
            is_stoch, reason = sp.classify_comfy_sampler(
                sampler_name="euler",
                extra_options={key: bad_val},
            )
            assert is_stoch is True, f"{key}={bad_val!r} must fail closed, got {(is_stoch, reason)}"
    assert sp.classify_comfy_sampler(sampler_name="euler", extra_options="not_a_mapping")[0] is True

    # Positive churn/eta trigger stochastic on deterministic samplers.
    assert sp.classify_comfy_sampler(sampler_name="euler", extra_options={"s_churn": 1.0})[0] is True
    assert sp.classify_comfy_sampler(sampler_name="euler", extra_options={"eta": 0.5})[0] is True

    # eta=0.0 overrides ONLY *_ancestral* samplers when no conflicting stochastic/unknown source exists.
    assert sp.classify_comfy_sampler(
        sampler_name="euler_ancestral",
        extra_options={"eta": 0.0},
    )[0] is False
    assert sp.classify_comfy_sampler(
        sampler_name="euler_ancestral",
        sampler_function=sample_euler_ancestral,
        extra_options={"eta": 0.0},
    )[0] is False
    assert sp.classify_comfy_sampler(
        sampler_name="euler_ancestral",
        extra_options={"eta": 0.0, "s_churn": 1.0},
    )[0] is True
    assert sp.classify_comfy_sampler(
        sampler_name="euler_ancestral",
        sampler_function=sample_lcm,
        extra_options={"eta": 0.0},
    )[0] is True
    assert sp.classify_comfy_sampler(sampler_name="lcm", extra_options={"eta": 0.0})[0] is True
    assert sp.classify_comfy_sampler(sampler_name="dpmpp_2m_sde", extra_options={"eta": 0.0})[0] is True


def test_wrapped_sampler_after_ltx_audio_fix_install() -> None:
    """C03: qf_ltx_ancestral_audio_fix loads standalone (zero qf_internal) and preserves wrapper metadata."""
    fix_path = PLUGIN_ROOT / "qf_ltx_ancestral_audio_fix.py"
    probe_code = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('qf_ltx_standalone_probe', {str(fix_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "def sample_lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, "
        "noise_sampler=None, s_noise=1.0):\n"
        "    return 'lcm'\n"
        "sig = mod.inspect.signature(sample_lcm)\n"
        "w = mod._wrap(sample_lcm, 'sample_lcm', sig, sig.parameters)\n"
        "leaked = sorted(k for k in sys.modules if k == 'qf_internal' or k.startswith('qf_internal.'))\n"
        "print(json.dumps({'leaked': leaked, 'name': w.__name__, 'wrapped_ok': w.__wrapped__ is sample_lcm, "
        "'orig_attr': getattr(w, '_qf_orig_sampler_name', None)}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe_code], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    import json

    payload = json.loads(proc.stdout.strip())
    assert payload == {
        "leaked": [],
        "name": "sample_lcm",
        "wrapped_ok": True,
        "orig_attr": "sample_lcm",
    }, payload

    spec = importlib.util.spec_from_file_location("qf_ltx_fix_guard_test", fix_path)
    fix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)

    def sample_lcm(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None, s_noise=1.0):
        return "lcm"

    def sample_euler_ancestral(
        model, x, sigmas, extra_args=None, callback=None, disable=None,
        eta=1.0, s_noise=1.0, noise_sampler=None,
    ):
        return "anc"

    def sample_euler(
        model, x, sigmas, extra_args=None, callback=None, disable=None,
        s_churn=0.0, s_tmin=0.0, s_tmax=1e30, s_noise=1.0,
    ):
        return "euler"

    fake_sampling = types.ModuleType("comfy.k_diffusion.sampling")
    fake_sampling.sample_lcm = sample_lcm
    fake_sampling.sample_euler_ancestral = sample_euler_ancestral
    fake_sampling.sample_euler = sample_euler
    fake_samplers = types.ModuleType("comfy.samplers")
    fake_samplers.KSampler = types.SimpleNamespace(SAMPLERS=["lcm", "euler_ancestral", "euler"])
    fake_kdiff = types.ModuleType("comfy.k_diffusion")
    fake_kdiff.sampling = fake_sampling
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.k_diffusion = fake_kdiff
    fake_comfy.samplers = fake_samplers

    with mock.patch.dict(
        sys.modules,
        {
            "comfy": fake_comfy,
            "comfy.k_diffusion": fake_kdiff,
            "comfy.k_diffusion.sampling": fake_sampling,
            "comfy.samplers": fake_samplers,
        },
    ):
        fix.install()

    assert fake_sampling.sample_lcm.__name__ == "sample_lcm"
    assert fake_sampling.sample_lcm.__wrapped__ is sample_lcm
    assert fake_sampling.sample_lcm._qf_orig_sampler_name == "sample_lcm"
    assert fake_sampling.sample_euler_ancestral.__name__ == "sample_euler_ancestral"
    assert fake_sampling.sample_euler_ancestral.__wrapped__ is sample_euler_ancestral
    assert fake_sampling.sample_euler_ancestral._qf_orig_sampler_name == "sample_euler_ancestral"
    assert fake_sampling.sample_euler.__name__ == "sample_euler"
    assert fake_sampling.sample_euler.__wrapped__ is sample_euler
    assert fake_sampling.sample_euler._qf_orig_sampler_name == "sample_euler"

    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=fake_sampling.sample_lcm)[0] is True
    assert sp.classify_comfy_sampler(
        sampler_name="euler",
        sampler_function=fake_sampling.sample_euler_ancestral,
    )[0] is True
    assert sp.classify_comfy_sampler(sampler_name="euler", sampler_function=fake_sampling.sample_euler)[0] is False


def _make_fake_sampler(fn, extra_options=None):
    return types.SimpleNamespace(
        sampler_function=fn,
        extra_options={} if extra_options is None else extra_options,
        sample=lambda *a, **kw: None,
    )


def _make_mixin_instance(session_mixin_mod, *, tag="minimax_h3", policy=None, has_capi=True, raise_err=False):
    class _Model(session_mixin_mod.QFSessionModelMixin):
        _TAG = tag

    m = _Model()
    m._step_cache = 0.08
    m._block_cache = 0.05
    m._video_enhance = False
    m._attn_backend = "i4xi8"
    m._sol_tau = None
    m._sol_options = None
    m._num_steps = 6
    m._qf_rank_pin = None
    m._run_has_refs = False
    m._qf = types.SimpleNamespace(lib=object())
    m._policy_cfg = (policy, has_capi, raise_err)
    return m


def _patch_policy_query(session_mixin_mod, *, policy, has_capi=True, raise_err=False):
    def _has(_lib, name):
        return bool(has_capi and name == "qf_query_model_runtime_policy_json")

    def _query(_arch, _sm, lib=None):
        if raise_err:
            raise RuntimeError("policy query failed")
        return policy

    return (
        mock.patch.object(session_mixin_mod.qfe, "has_introspection_capi", side_effect=_has),
        mock.patch.object(session_mixin_mod.qfe, "query_model_runtime_policy_json", side_effect=_query),
    )


def test_capability_driven_x0_cat_override_and_cleanup() -> None:
    """C04: supports_x0_space_cat controls ratio retention, legacy DLL fails closed, hooks reset ContextVar."""
    def sample_lcm(*a, **kw):
        return None

    def sample_euler(*a, **kw):
        return None

    def sample_res_multistep(*a, **kw):
        return None

    with _sm.install_comfy_stubs():
        import qf_internal.model_patchers.cfg_parallel as cp
        import qf_internal.model_patchers.lazy_engine as le
        import qf_internal.model_patchers.session_mixin as sm
        import qf_internal.model_patchers.families.ideogram46 as ideo

        info_msgs: list[str] = []

        with mock.patch.object(sm.qfe, "info", side_effect=lambda msg: info_msgs.append(str(msg))):
            # Outside any ActiveSamplerContext: legacy defaults preserved.
            assert sp.get_active_sampler() is None
            m_idle = _make_mixin_instance(sm)
            opts_idle = m_idle.residency_opts()
            assert opts_idle["step_cache_thresh"] == 0.08
            assert opts_idle["block_cache_thresh"] == 0.05
            assert opts_idle["cat_keep_ratio"] == pytest.approx(0.80)

            # Stochastic lcm + supports_x0_space_cat=True -> drop cache thresholds, preserve ratio=0.80.
            m_on = _make_mixin_instance(sm, tag="minimax_h3")
            p1, p2 = _patch_policy_query(sm, policy={"supports_x0_space_cat": True})
            with p1, p2, sp.ActiveSamplerContext(_make_fake_sampler(sample_lcm)):
                opts_on = m_on.residency_opts()
                opts_on_2 = m_on.residency_opts()
            assert "step_cache_thresh" not in opts_on
            assert "block_cache_thresh" not in opts_on
            assert opts_on["cat_keep_ratio"] == pytest.approx(0.80)
            assert opts_on_2["cat_keep_ratio"] == pytest.approx(0.80)
            assert len(info_msgs) == 1
            assert "1.0" not in info_msgs[0]

            # quality_enhance=True remains 1.0 even when supports_x0_space_cat=True.
            m_qe = _make_mixin_instance(sm, tag="minimax_h3")
            m_qe._video_enhance = True
            with p1, p2, sp.ActiveSamplerContext(_make_fake_sampler(sample_lcm)):
                assert m_qe.residency_opts()["cat_keep_ratio"] == pytest.approx(1.0)

            # Stochastic lcm + supports_x0_space_cat=False / legacy missing key / missing C-API / error / non-bool.
            cases = [
                ("explicit_false", {"supports_x0_space_cat": False}, True, False),
                ("legacy_missing_key", {"default_refine_steps": 0}, True, False),
                ("legacy_no_capi", {"supports_x0_space_cat": True}, False, False),
                ("query_raises", {"supports_x0_space_cat": True}, True, True),
                ("nonbool_string_true_spoof", {"supports_x0_space_cat": "true"}, True, False),
                ("nonbool_string_spoof", {"supports_x0_space_cat": "false"}, True, False),
                ("nonbool_int_spoof", {"supports_x0_space_cat": 1}, True, False),
            ]
            for label, pol, has_capi, raise_err in cases:
                info_msgs.clear()
                m_off = _make_mixin_instance(sm, tag="qwen_image_21")
                q1, q2 = _patch_policy_query(sm, policy=pol, has_capi=has_capi, raise_err=raise_err)
                with q1, q2, sp.ActiveSamplerContext(_make_fake_sampler(sample_lcm)):
                    opts_off = m_off.residency_opts()
                    dial_off = m_off.dial_opts()
                assert "step_cache_thresh" not in opts_off, label
                assert "block_cache_thresh" not in opts_off, label
                assert opts_off["cat_keep_ratio"] == pytest.approx(1.0), label
                assert dial_off["cat_keep_ratio"] == pytest.approx(1.0), label
                assert len(info_msgs) == 1 and "1.0" in info_msgs[0], (label, info_msgs)

            # Deterministic euler & res_multistep preserve cache thresholds and ratio=0.80.
            info_msgs.clear()
            for det_fn in (sample_euler, sample_res_multistep):
                m_det = _make_mixin_instance(sm, tag="qwen_image_21")
                q1, q2 = _patch_policy_query(sm, policy={"supports_x0_space_cat": False})
                with q1, q2, sp.ActiveSamplerContext(_make_fake_sampler(det_fn)):
                    opts_det = m_det.residency_opts()
                assert opts_det["step_cache_thresh"] == 0.08
                assert opts_det["block_cache_thresh"] == 0.05
                assert opts_det["cat_keep_ratio"] == pytest.approx(0.80)
            assert info_msgs == []

            # Spoofed sampler_name="euler" + sample_lcm logs detected stochastic:lcm, not misleading "(euler)".
            info_msgs.clear()
            m_spoof = _make_mixin_instance(sm, tag="minimax_h3")
            spoof_s = _make_fake_sampler(sample_lcm)
            spoof_s.sampler_name = "euler"
            with p1, p2, sp.ActiveSamplerContext(spoof_s):
                _ = m_spoof.residency_opts()
            assert len(info_msgs) == 1
            assert "stochastic:lcm" in info_msgs[0] and "declared=euler" in info_msgs[0]
            assert "stochastic sampler (euler)" not in info_msgs[0]

            # Subclass dial_opts (ideogram46) inherits both False -> 1.0 and True -> image ratio (0.85).
            m_ideo = object.__new__(ideo.QFIdeogram46Model)
            m_ideo._TAG = "ideogram46"
            m_ideo._step_cache = 0.08
            m_ideo._block_cache = 0.05
            m_ideo._video_enhance = False
            m_ideo._attn_backend = "auto"
            m_ideo._sol_tau = None
            m_ideo._sol_options = None
            m_ideo._num_steps = 8
            m_ideo._run_has_refs = False
            m_ideo._run_batch = 1
            m_ideo._run_single_cond_group = True
            m_ideo._qf = types.SimpleNamespace(lib=object())
            q1, q2 = _patch_policy_query(sm, policy={"supports_x0_space_cat": False})
            with q1, q2, sp.ActiveSamplerContext(_make_fake_sampler(sample_lcm)):
                ideo_dial = m_ideo.dial_opts()
            assert ideo_dial["cat_keep_ratio"] == pytest.approx(1.0)
            q1_on, q2_on = _patch_policy_query(sm, policy={"supports_x0_space_cat": True})
            with q1_on, q2_on, sp.ActiveSamplerContext(_make_fake_sampler(sample_lcm)):
                ideo_dial_on = m_ideo.dial_opts()
            assert ideo_dial_on["cat_keep_ratio"] < 1.0
            assert ideo_dial_on["cat_keep_ratio"] == pytest.approx(m_ideo._effective_cat_ratio(False))

            # OUTER_SAMPLE (_sampling_geometry) binds _QF_ACTIVE_SAMPLER (kwarg + positional) and resets on error.
            m_sg = _make_mixin_instance(sm, tag="minimax_h3")
            seen_states: list[sp.ActiveSamplerState | None] = []

            class _Exec:
                class_obj = types.SimpleNamespace(
                    model_patcher=types.SimpleNamespace(model=m_sg),
                    model_options={},
                )

                def __call__(self, *a, **kw):
                    seen_states.append(sp.get_active_sampler())
                    return "ok"

            class _BoomExec(_Exec):
                def __call__(self, *a, **kw):
                    seen_states.append(sp.get_active_sampler())
                    raise RuntimeError("boom")

            lcm_s = _make_fake_sampler(sample_lcm)
            assert le.QFModelPatcher._sampling_geometry(_Exec(), sampler=lcm_s) == "ok"
            assert seen_states[-1] is not None and seen_states[-1].is_stochastic is True
            assert sp.get_active_sampler() is None

            euler_s = _make_fake_sampler(sample_euler)
            assert le.QFModelPatcher._sampling_geometry(_Exec(), None, None, euler_s) == "ok"
            assert seen_states[-1] is not None and seen_states[-1].is_stochastic is False
            assert sp.get_active_sampler() is None

            with pytest.raises(RuntimeError, match="boom"):
                le.QFModelPatcher._sampling_geometry(_BoomExec(), sampler=lcm_s)
            assert seen_states[-1] is not None and seen_states[-1].is_stochastic is True
            assert sp.get_active_sampler() is None
            assert cp._QF_RUN_ID.get() is None
            assert cp._QF_SAMPLING_GEOMETRY.get() is None

            # QuantFuncH3ProgressiveSampler binds ActiveSamplerContext across Stage 1 & Stage 2 and resets on error.
            _verify_progressive_sampler_binding(sample_lcm, sample_euler)


def _verify_progressive_sampler_binding(sample_lcm, sample_euler) -> None:
    prog_path = PLUGIN_ROOT / "qf_h3_progressive_sampler.py"
    # Standalone load from cwd=/tmp with no plugin root in sys.path must resolve sampler_policy via file fallback.
    standalone_probe = (
        "import importlib.util, json\n"
        f"spec = importlib.util.spec_from_file_location('qf_h3_prog_tmp_probe', {str(prog_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "sp_mod = mod._import_sampler_policy()\n"
        "print(json.dumps({'ok': sp_mod is not None, 'has_ctx': hasattr(sp_mod, 'ActiveSamplerContext')}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", standalone_probe],
        cwd="/tmp",
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    import json

    assert json.loads(proc.stdout.strip()) == {"ok": True, "has_ctx": True}

    # Package-prefixed ComfyUI sampler_policy already loaded in sys.modules must be reused (zero ContextVar split-brain).
    sp_path = PLUGIN_ROOT / "qf_internal" / "runtime_policy" / "sampler_policy.py"
    shared_probe = (
        "import importlib.util, json, sys\n"
        "sp_key = 'custom_nodes.ComfyUI_QuantFunc.qf_internal.runtime_policy.sampler_policy'\n"
        f"sp_spec = importlib.util.spec_from_file_location(sp_key, {str(sp_path)!r})\n"
        "sp_comfy = importlib.util.module_from_spec(sp_spec)\n"
        "sys.modules[sp_key] = sp_comfy\n"
        "sp_spec.loader.exec_module(sp_comfy)\n"
        f"prog_spec = importlib.util.spec_from_file_location('qf_h3_prog_shared_probe', {str(prog_path)!r})\n"
        "prog_mod = importlib.util.module_from_spec(prog_spec)\n"
        "prog_spec.loader.exec_module(prog_mod)\n"
        "sp_iso = prog_mod._import_sampler_policy()\n"
        "with sp_iso.ActiveSamplerContext(sampler_name='lcm'):\n"
        "    st = sp_comfy.get_active_sampler()\n"
        "    stoch = bool(st is not None and st.is_stochastic)\n"
        "print(json.dumps({'same_mod': sp_iso is sp_comfy, 'stoch': stoch, 'after_none': sp_comfy.get_active_sampler() is None}))\n"
    )
    proc_shared = subprocess.run(
        [sys.executable, "-c", shared_probe],
        cwd="/tmp",
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert json.loads(proc_shared.stdout.strip()) == {"same_mod": True, "stoch": True, "after_none": True}

    spec = importlib.util.spec_from_file_location("qf_h3_prog_guard_test", prog_path)
    prog_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prog_mod)

    observed: list[tuple[str, sp.ActiveSamplerState | None]] = []
    vid = torch.zeros((1, 4, 1, 8, 8), dtype=torch.float32)
    latent = {"samples": vid}

    def _make_guider(label: str, *, boom: bool = False):
        class _G:
            model_patcher = types.SimpleNamespace(model=types.SimpleNamespace())

            def sample(self, noise, lat, sampler, sigmas, denoise_mask=None, callback=None,
                       disable_pbar=False, seed=None):
                observed.append((label, sp.get_active_sampler()))
                if boom:
                    raise RuntimeError("stage_boom")
                callback(0, lat, lat, 1)
                return lat

        return _G()

    fake_sample = types.ModuleType("comfy.sample")
    fake_sample.prepare_noise = lambda x, _seed: torch.zeros_like(x)
    fake_sample.prepare_empty_noise = lambda x: torch.zeros_like(x)
    fake_samplers = types.ModuleType("comfy.samplers")
    fake_samplers.ksampler = lambda name: _make_fake_sampler(sample_lcm if name == "lcm" else sample_euler)
    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.PROGRESS_BAR_ENABLED = False
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.intermediate_device = lambda: "cpu"
    fake_comfy = sys.modules["comfy"]

    node = prog_mod.QuantFuncH3ProgressiveSampler()
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    with (
        mock.patch.dict(
            sys.modules,
            {
                "comfy": fake_comfy,
                "comfy.sample": fake_sample,
                "comfy.samplers": fake_samplers,
                "comfy.utils": fake_utils,
                "comfy.model_management": fake_mm,
            },
        ),
        mock.patch.object(fake_comfy, "sample", fake_sample, create=True),
        mock.patch.object(fake_comfy, "samplers", fake_samplers, create=True),
        mock.patch.object(fake_comfy, "utils", fake_utils, create=True),
        mock.patch.object(fake_comfy, "model_management", fake_mm, create=True),
        mock.patch.object(prog_mod, "_require_enhance_lib", return_value=object()),
        mock.patch.object(prog_mod, "_resolve_audio_and_noise_scales", return_value=(1.0, 1.0)),
        mock.patch.object(prog_mod, "_resolve_latent_format", return_value=None),
        mock.patch.object(prog_mod, "_upscale_video_x0", side_effect=lambda x, *_a, **_k: x),
        mock.patch.object(
            prog_mod,
            "compute_progressive_handoff_native",
            side_effect=lambda video_x0_high, **_k: (video_x0_high, None),
        ),
    ):
        # Default sampler=None -> lcm (stochastic) for BOTH stages, reset after exit.
        observed.clear()
        node.sample(
            model=types.SimpleNamespace(),
            guider_low=_make_guider("s1"),
            guider_high=_make_guider("s2"),
            sigmas=sigmas,
            latent_low=latent,
            latent_high_template=latent,
            noise_seed=1,
            split_step=1,
            sampler=None,
        )
        assert [lbl for lbl, _ in observed] == ["s1", "s2"]
        assert all(st is not None and st.is_stochastic is True for _, st in observed)
        assert sp.get_active_sampler() is None

        # Explicit euler -> deterministic for BOTH stages.
        observed.clear()
        node.sample(
            model=types.SimpleNamespace(),
            guider_low=_make_guider("s1"),
            guider_high=_make_guider("s2"),
            sigmas=sigmas,
            latent_low=latent,
            latent_high_template=latent,
            noise_seed=1,
            split_step=1,
            sampler=_make_fake_sampler(sample_euler),
        )
        assert [lbl for lbl, _ in observed] == ["s1", "s2"]
        assert all(st is not None and st.is_stochastic is False for _, st in observed)
        assert sp.get_active_sampler() is None

        # Exception in Stage 2 resets _QF_ACTIVE_SAMPLER cleanly.
        observed.clear()
        with pytest.raises(RuntimeError, match="stage_boom"):
            node.sample(
                model=types.SimpleNamespace(),
                guider_low=_make_guider("s1"),
                guider_high=_make_guider("s2", boom=True),
                sigmas=sigmas,
                latent_low=latent,
                latent_high_template=latent,
                noise_seed=1,
                split_step=1,
                sampler=None,
            )
        assert sp.get_active_sampler() is None


def test_mutations() -> None:
    """C05: executable mutation arms M11-M13 must fail the corresponding assertions."""
    sp_src = (PLUGIN_ROOT / "qf_internal" / "runtime_policy" / "sampler_policy.py").read_text(encoding="utf-8")

    # M11: dropping res_multistep from DETERMINISTIC_SAMPLERS must break C01.
    ns_m11: dict = {}
    exec(compile(sp_src, "sampler_policy_m11.py", "exec"), ns_m11)
    ns_m11["DETERMINISTIC_SAMPLERS"] = ns_m11["DETERMINISTIC_SAMPLERS"] - {"res_multistep"}
    with pytest.raises(AssertionError, match="res_multistep"):
        _assert_all_builtin_classified(types.SimpleNamespace(**ns_m11))

    # M12: ignoring sampler_function in classify_comfy_sampler must break C02 anti-spoof.
    tree_m12 = ast.parse(sp_src)
    cls_fn = next(
        n for n in tree_m12.body if isinstance(n, ast.FunctionDef) and n.name == "classify_comfy_sampler"
    )
    mut_fn = copy.deepcopy(cls_fn)
    mut_fn.body = [
        stmt for stmt in mut_fn.body
        if not (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name) and stmt.test.left.id == "sampler_function")
    ]
    assert len(mut_fn.body) < len(cls_fn.body), "M12 mutation did not remove sampler_function check"
    ns_m12: dict = {}
    exec(compile(sp_src, "sampler_policy_m12_base.py", "exec"), ns_m12)
    ast.fix_missing_locations(mut_fn)
    exec(compile(ast.Module(body=[mut_fn], type_ignores=[]), "sampler_policy_m12.py", "exec"), ns_m12)
    with pytest.raises(AssertionError):
        _assert_spoof_rejected(types.SimpleNamespace(**ns_m12))

    # M13: defaulting missing supports_x0_space_cat OR exception handler to True (fail-open)
    # must break C04 end-to-end through dial_opts().
    with _sm.install_comfy_stubs():
        import qf_internal.model_patchers.session_mixin as sm

        sm_src = (PLUGIN_ROOT / "qf_internal" / "model_patchers" / "session_mixin.py").read_text(encoding="utf-8")
        sm_tree = ast.parse(sm_src)
        mixin_cls = next(
            n for n in sm_tree.body if isinstance(n, ast.ClassDef) and n.name == "QFSessionModelMixin"
        )
        sup_fn = next(
            n for n in mixin_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_supports_x0_space_cat"
        )

        def _exec_mutated_support(mut_node):
            ns_m = dict(sm.__dict__)
            ast.fix_missing_locations(mut_node)
            exec(compile(ast.Module(body=[mut_node], type_ignores=[]), "session_mixin_m13.py", "exec"), ns_m)
            return ns_m["_supports_x0_space_cat"]

        # M13(a): flip trailing `return False` to `return True` (legacy DLL missing key).
        mut_tail = copy.deepcopy(sup_fn)
        assert isinstance(mut_tail.body[-1], ast.Return) and mut_tail.body[-1].value.value is False
        mut_tail.body[-1].value = ast.Constant(value=True)
        mut_tail_fn = _exec_mutated_support(mut_tail)

        m_legacy = _make_mixin_instance(sm, tag="qwen_image_21")
        q1, q2 = _patch_policy_query(sm, policy={"default_refine_steps": 0}, has_capi=True)
        with q1, q2, sp.ActiveSamplerContext(_make_fake_sampler(_sample_lcm)):
            assert m_legacy.dial_opts()["cat_keep_ratio"] == pytest.approx(1.0)
            m_legacy._supports_x0_space_cat = mut_tail_fn.__get__(m_legacy, type(m_legacy))
            assert m_legacy.dial_opts()["cat_keep_ratio"] == pytest.approx(0.80)

        # M13(b): flip `except Exception: return False` to `return True` (policy query raises).
        mut_exc = copy.deepcopy(sup_fn)
        exc_ret = next(
            n for n in ast.walk(mut_exc)
            if isinstance(n, ast.ExceptHandler)
        ).body[0]
        assert isinstance(exc_ret, ast.Return) and exc_ret.value.value is False
        exc_ret.value = ast.Constant(value=True)
        mut_exc_fn = _exec_mutated_support(mut_exc)

        m_err = _make_mixin_instance(sm, tag="qwen_image_21")
        e1, e2 = _patch_policy_query(sm, policy={"supports_x0_space_cat": True}, raise_err=True)
        with e1, e2, sp.ActiveSamplerContext(_make_fake_sampler(_sample_lcm)):
            assert m_err.dial_opts()["cat_keep_ratio"] == pytest.approx(1.0)
            m_err._supports_x0_space_cat = mut_exc_fn.__get__(m_err, type(m_err))
            assert m_err.dial_opts()["cat_keep_ratio"] == pytest.approx(0.80)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__, "-v"]))
