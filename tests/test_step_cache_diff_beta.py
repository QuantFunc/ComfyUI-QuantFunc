#!/usr/bin/env python3
"""Unit & mutation tests for v0.0.31 session allowlist (50/27), step_cache_diff_beta, and ref_mask_flag."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qf_internal.capi import version_probe as vp  # noqa: E402
from qf_internal.runtime_policy import allowlists as al  # noqa: E402
from qf_internal.runtime_policy import handle as hd  # noqa: E402


class _FakeVerLib:
    def __init__(self, version_bytes):
        self._ver = version_bytes

    def qf_version(self):
        return self._ver


def test_allowlist_counts_and_v031_keys():
    assert len(al.CREATE_CONFIG_ALLOWLIST) == 23
    assert len(al.SESSION_OPTIONS_ALLOWLIST) == 50
    assert len(hd._FORBIDDEN_CREATE_KEYS) == 27
    assert al.V031_SESSION_KEYS == frozenset({"ref_mask_flag", "step_cache_diff_beta"})
    assert "ref_mask_flag" in al.SESSION_OPTIONS_ALLOWLIST
    assert "step_cache_diff_beta" in al.SESSION_OPTIONS_ALLOWLIST
    assert "step_cache_diff_beta" in hd._FORBIDDEN_CREATE_KEYS
    assert "ref_mask_flag" in hd._FORBIDDEN_CREATE_KEYS


def test_version_probe_v031():
    assert vp.engine_supports_v031(_FakeVerLib(b"0.0.31")) is True
    assert vp.engine_supports_v031(_FakeVerLib(b"0.0.32")) is True
    assert vp.engine_supports_v031(_FakeVerLib(b"0.1.0")) is True
    assert vp.engine_supports_v031(_FakeVerLib(b"0.0.30")) is False
    assert vp.engine_supports_v031(_FakeVerLib(b"0.0.29")) is False
    assert vp.engine_supports_v031(_FakeVerLib(b"quantfunc 0.0.31-pc")) is False
    assert vp.engine_supports_v031(_FakeVerLib(b"")) is False
    assert vp.engine_supports_v031(None) is False
    with pytest.raises(RuntimeError, match=">= 0.0.31"):
        vp.assert_engine_supports_v031(_FakeVerLib(b"0.0.30"), "step_cache_diff_beta=0.25")


def test_step_cache_diff_beta_passthrough_strip_and_reject():
    lib31 = _FakeVerLib(b"0.0.31")
    lib30 = _FakeVerLib(b"0.0.30")

    # Positive passthrough on >= 0.0.31
    for ok_val in (0, 0.0, 0.25, 1, 1.0):
        out = hd.validate_session_options({"step_cache_diff_beta": ok_val}, lib=lib31)
        assert out["step_cache_diff_beta"] == float(ok_val)
        assert isinstance(out["step_cache_diff_beta"], float)

    # Zero and None are safely stripped on legacy < 0.0.31 engines
    out_strip = hd.validate_session_options({"step_cache_diff_beta": 0.0}, lib=lib30)
    assert "step_cache_diff_beta" not in out_strip
    out_strip_int = hd.validate_session_options({"step_cache_diff_beta": 0}, lib=lib30)
    assert "step_cache_diff_beta" not in out_strip_int
    out_strip_none = hd.validate_session_options({"step_cache_diff_beta": None}, lib=lib30)
    assert "step_cache_diff_beta" not in out_strip_none

    # JSON string & bytes inputs behave identically
    import json
    assert hd.validate_session_options(json.dumps({"step_cache_diff_beta": 0.25}), lib=lib31)["step_cache_diff_beta"] == 0.25
    assert "step_cache_diff_beta" not in hd.validate_session_options(b'{"step_cache_diff_beta": 0.0}', lib=lib30)
    with pytest.raises(RuntimeError, match=">= 0.0.31"):
        hd.validate_session_options('{"step_cache_diff_beta": 0.25}', lib=lib30)

    # Non-zero rejected on legacy < 0.0.31 engines
    for nz in (0.25, 1.0):
        with pytest.raises(RuntimeError, match=">= 0.0.31"):
            hd.validate_session_options({"step_cache_diff_beta": nz}, lib=lib30)

    # Invalid values rejected with CA_OPT_SCB on all engines
    for bad in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), "0.25", True, False, []):
        with pytest.raises(ValueError, match="CA_OPT_SCB"):
            hd.validate_session_options({"step_cache_diff_beta": bad}, lib=lib31)

    # Create config misuse rejected (both top-level and nested)
    with pytest.raises(RuntimeError, match="create config_json"):
        hd.validate_create_config({"step_cache_diff_beta": 0.25})
    with pytest.raises(RuntimeError, match="create config_json"):
        hd.validate_create_config({"parallel": {"step_cache_diff_beta": 0.25}})


def test_ref_mask_flag_passthrough_and_reject():
    lib31 = _FakeVerLib(b"0.0.31")
    lib30 = _FakeVerLib(b"0.0.30")

    assert hd.validate_session_options({"ref_mask_flag": True}, lib=lib31)["ref_mask_flag"] is True
    assert hd.validate_session_options({"ref_mask_flag": False}, lib=lib31)["ref_mask_flag"] is False
    assert "ref_mask_flag" not in hd.validate_session_options({"ref_mask_flag": None}, lib=lib30)
    assert hd.validate_session_options('{"ref_mask_flag": true}', lib=lib31)["ref_mask_flag"] is True

    for val in (True, False):
        with pytest.raises(RuntimeError, match=">= 0.0.31"):
            hd.validate_session_options({"ref_mask_flag": val}, lib=lib30)

    for bad in (0, 1, "true", "false", []):
        with pytest.raises(ValueError, match="CA_OPT_RMF_T"):
            hd.validate_session_options({"ref_mask_flag": bad}, lib=lib31)

    # Create config misuse rejected (both top-level and nested parallel.ref_mask_flag / list)
    for bad_create in (
        {"ref_mask_flag": True},
        {"parallel": {"ref_mask_flag": False}},
        '{"parallel": {"ref_mask_flag": true}}',
        {"parallel": {"devices": [{"ref_mask_flag": True}]}},
    ):
        with pytest.raises(RuntimeError, match="create config_json"):
            hd.validate_create_config(bad_create)
    with pytest.raises(RuntimeError, match="create config_json"):
        hd.make_create_params(weights_path="/tmp/m.safetensors", config_json={"parallel": {"ref_mask_flag": True}})


def test_session_mixin_set_step_cache_diff_beta_reaches_session_begin():
    """Item 7: set_step_cache(0.2, diff_beta=0.25) flows through residency_opts -> _open_native_session -> options_json."""
    import ctypes
    import inspect
    import json
    import os
    import sys
    import textwrap
    from types import ModuleType, SimpleNamespace
    from unittest import mock

    comfy_root = os.environ.get("COMFY_ROOT")
    added_comfy = []
    if comfy_root and os.path.isdir(comfy_root) and comfy_root not in sys.path:
        sys.path.insert(0, comfy_root)
        added_comfy.append(comfy_root)
    import torch

    stub_mods = {}
    if "comfy.conds" not in sys.modules:
        try:
            if not torch.cuda.is_available():
                raise ModuleNotFoundError("pure-CPU test uses lightweight comfy stubs")
            if comfy_root and os.path.isdir(comfy_root) and comfy_root not in sys.path:
                sys.path.insert(0, comfy_root)
                added_comfy.append(comfy_root)
            import comfy.conds  # noqa: F401, PLC0415
        except (ModuleNotFoundError, RuntimeError):
            comfy_pkg = ModuleType("comfy")
            comfy_pkg.__path__ = []
            stub_mods["comfy"] = comfy_pkg
            for sub in ("conds", "model_base", "model_management", "model_patcher", "nested_tensor", "patcher_extension"):
                m = ModuleType(f"comfy.{sub}")
                setattr(comfy_pkg, sub, m)
                stub_mods[f"comfy.{sub}"] = m
            stub_mods["comfy.model_patcher"].ModelPatcher = object
    try:
        with mock.patch.dict(sys.modules, stub_mods):
            from qf_internal.model_patchers import session_mixin as sm  # noqa: PLC0415
    finally:
        for p in added_comfy:
            if p in sys.path:
                sys.path.remove(p)

    class _DummyModel(sm.QFSessionModelMixin):
        _SUPPORTS_COND_SELECT = False
        _SUPPORTS_AUDIO_COND_SELECT = False

        def __init__(self, version_bytes):
            self.captured_opts = []
            self._num_steps = 4
            self._video_enhance = False
            self._attn_backend = "i4xi8"
            self._sol_tau = 1.0
            self._sol_options = None
            self._stage_last_sigma = None
            self._run_has_refs = False
            self._step_cache = 0.0
            self._step_cache_diff_beta = 0.0
            self._block_cache = 0.0
            self._ctx_key_assigner = SimpleNamespace(reset=lambda: None)
            self._pending_cfg_begin_pairs = None
            self._pending_cfg_begin_pairs_map = None
            self._pending_cfg_begin_biases = None
            self._pending_cfg_begin_bias_digests = None
            self._pending_cfg_max_ctx_seq = 0
            self._pending_cfg_keep_keys = False
            self._pending_cfg_preserve_step_state = False
            self.device = None

            outer = self

            class _FakeLib:
                def qf_version(self):
                    return version_bytes

                def qf_xfm_session_begin(self, _xfm_ptr, params_p, out_sess_p):
                    raw = ctypes.cast(params_p, ctypes.POINTER(sm.qfe.QFSessionBeginParams)).contents.options_json
                    outer.captured_opts.append(json.loads(raw.decode("utf-8")))
                    out_sess_p._obj.value = 101
                    return sm.qfe.QF_OK

                def qf_last_error(self):
                    return b""

            self._qf = SimpleNamespace(
                lib=_FakeLib(),
                xfm=ctypes.c_void_p(1),
                device_id=0,
                end_session_if_open=lambda: None,
            )

        def _has_ref_only_lora(self):
            return False

    # 1) Default diff_beta=0.0 omits step_cache_diff_beta (100% backward-compatible with Engine 0.0.30)
    m30_def = _DummyModel(b"0.0.30")
    m30_def.set_step_cache(0.2)
    opts_def = m30_def.residency_opts()
    assert opts_def["step_cache_thresh"] == 0.2
    assert "step_cache_diff_beta" not in opts_def
    m30_def._open_native_session("TEST", (0, 0, 0), 0, 512, 512, opts_def)
    assert m30_def.captured_opts[-1]["step_cache_thresh"] == 0.2
    assert "step_cache_diff_beta" not in m30_def.captured_opts[-1]

    # 2) Positive diff_beta=0.25 flows into options_json on Engine 0.0.31 and fails closed on Engine 0.0.30
    m31 = _DummyModel(b"0.0.31")
    m31.set_step_cache(0.2, diff_beta=0.25)
    opts31 = m31.residency_opts()
    assert opts31["step_cache_thresh"] == 0.2
    assert opts31["step_cache_diff_beta"] == 0.25
    assert "_step_cache_diff_beta" in sm.QFSessionModelMixin._SESSION_DIALS
    m31._open_native_session("TEST", (0, 0, 0), 0, 512, 512, opts31)
    assert m31.captured_opts[-1]["step_cache_thresh"] == 0.2
    assert m31.captured_opts[-1]["step_cache_diff_beta"] == 0.25

    m30_nz = _DummyModel(b"0.0.30")
    m30_nz.set_step_cache(0.2, diff_beta=0.25)
    with pytest.raises(RuntimeError, match=">= 0.0.31"):
        m30_nz._open_native_session("TEST", (0, 0, 0), 0, 512, 512, m30_nz.residency_opts())

    # 3) Negative: invalid diff_beta rejected immediately by set_step_cache
    for bad_beta in (-0.1, 1.01, float("nan"), True, "0.25"):
        with pytest.raises(ValueError, match="CA_OPT_SCB"):
            m31.set_step_cache(0.2, diff_beta=bad_beta)

    # 4) Stochastic sampler suppresses step_cache_diff_beta even when step_cache > 0 and diff_beta > 0
    stoch_state = SimpleNamespace(is_stochastic=True, sampler_name="euler_ancestral", reason="sampler:euler_ancestral")
    with mock.patch.object(sm._qf_sampler_policy, "get_active_sampler", return_value=stoch_state):
        opts_stoch = m31.residency_opts()
        assert "step_cache_thresh" not in opts_stoch
        assert "step_cache_diff_beta" not in opts_stoch
        assert "block_cache_thresh" not in opts_stoch

    # 5) step_cache=0.0 with diff_beta=0.25 (e.g., _temporary_dense_model) omits step_cache_diff_beta & passes on 0.0.30
    m30_dense = _DummyModel(b"0.0.30")
    m30_dense.set_step_cache(0.0, diff_beta=0.25)
    opts_dense = m30_dense.residency_opts()
    assert "step_cache_thresh" not in opts_dense
    assert "step_cache_diff_beta" not in opts_dense
    m30_dense._open_native_session("TEST", (0, 0, 0), 0, 512, 512, opts_dense)
    assert "step_cache_diff_beta" not in m30_dense.captured_opts[-1]

    # 6) adopt_session_dials_from() copies _step_cache_diff_beta=0.25 to cloned model and flows into options_json
    m31_clone = _DummyModel(b"0.0.31")
    m31_clone.adopt_session_dials_from(m31)
    assert m31_clone._step_cache_diff_beta == 0.25
    clone_opts = m31_clone.residency_opts()
    assert clone_opts["step_cache_diff_beta"] == 0.25
    m31_clone._open_native_session("TEST", (0, 0, 0), 0, 512, 512, clone_opts)
    assert m31_clone.captured_opts[-1]["step_cache_diff_beta"] == 0.25

    # Mutation: skipping _step_cache_diff_beta during adopt_session_dials_from breaks clone propagation
    m31_mut_clone = _DummyModel(b"0.0.31")
    with mock.patch.object(
        _DummyModel,
        "_SESSION_DIALS",
        tuple(d for d in sm.QFSessionModelMixin._SESSION_DIALS if d != "_step_cache_diff_beta"),
    ):
        m31_mut_clone.adopt_session_dials_from(m31)
    assert m31_mut_clone._step_cache_diff_beta == 0.0
    assert "step_cache_diff_beta" not in m31_mut_clone.residency_opts()

    # 7) Live mutation kill: removing o["step_cache_diff_beta"] = scb from residency_opts MUST fail assertion
    orig_res_fn = inspect.unwrap(sm.QFSessionModelMixin.residency_opts)
    res_src = textwrap.dedent(inspect.getsource(orig_res_fn))
    target = '            if scb > 0.0:\n                o["step_cache_diff_beta"] = scb'
    assert target in res_src
    mut_src = res_src.replace(target, "", 1)
    mut_ns = {}
    exec(compile(mut_src, "<mut_residency_opts>", "exec"), orig_res_fn.__globals__, mut_ns)
    mut_opts = mut_ns["residency_opts"](m31)
    assert "step_cache_diff_beta" not in mut_opts


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
