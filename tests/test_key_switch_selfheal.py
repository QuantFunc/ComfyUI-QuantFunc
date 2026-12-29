#!/usr/bin/env python3
"""Unit & mutation tests for Track 2 cross-account API key refresh & VAE auth propagation (U29, M09)."""
from __future__ import annotations

import asyncio
import ctypes
import json
import os
from pathlib import Path
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import qf_api_key as ak  # noqa: E402
from qf_internal.capi import structs as cs  # noqa: E402
from qf_internal.runtime_policy import auth_ui as au  # noqa: E402
from qf_internal.runtime_policy import handle as hd  # noqa: E402
from qf_internal.vae import h3_image_vae as h3v  # noqa: E402

KEY_A = "qf_" + "a1" * 32
KEY_B = "qf_" + "b2" * 32
KEY_ENV = "qf_" + "e3" * 32


class _FakeAuthLib:
    def __init__(self, *, include_vae=False, include_audio=False):
        self.auth_calls = []
        self.vae_create_cfgs = []
        self.audio_create_cfgs = []
        self.include_vae = include_vae
        self.include_audio = include_audio
        if include_vae:
            self.qf_vae_estimate_vram = self._est_vae
            self.qf_vae_create = self._create_vae
            self.qf_vae_destroy = lambda _h: None
            self.qf_vae_resident_vram_bytes = self._resident
        if include_audio:
            self.qf_audio_vae_estimate_vram = self._est_audio
            self.qf_audio_vae_create = self._create_audio
            self.qf_audio_vae_destroy = lambda _h: None
            self.qf_audio_vae_resident_vram_bytes = self._resident

    def qf_auth_configure(self, cfg_ptr):
        cfg = ctypes.cast(cfg_ptr, ctypes.POINTER(cs.QFAuthConfig)).contents
        raw_key = cfg.api_key.decode("utf-8") if cfg.api_key else ""
        raw_url = cfg.server_url.decode("utf-8") if cfg.server_url else ""
        raw_cache = cfg.cache_dir.decode("utf-8") if cfg.cache_dir else ""
        self.auth_calls.append({"api_key": raw_key, "server_url": raw_url, "cache_dir": raw_cache})
        return cs.QF_OK

    def qf_last_error(self):
        return b""

    def _resident(self, _h, out_ptr):
        ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = 0
        return cs.QF_OK

    def _est_vae(self, _params, est_ptr):
        est = ctypes.cast(est_ptr, ctypes.POINTER(cs.QFVramEstimate)).contents
        est.resident_weight_bytes = 1024
        est.working_set_floor_bytes = 2048
        return cs.QF_OK

    def _create_vae(self, params_ptr, out_h):
        p = ctypes.cast(params_ptr, ctypes.POINTER(cs._QFVaeCreateParams)).contents
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        self.vae_create_cfgs.append(cfg)
        ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x2222
        return cs.QF_OK

    def _est_audio(self, _params, est_ptr):
        est = ctypes.cast(est_ptr, ctypes.POINTER(cs.QFVramEstimate)).contents
        est.resident_weight_bytes = 512
        est.working_set_floor_bytes = 1024
        return cs.QF_OK

    def _create_audio(self, params_ptr, out_h):
        p = ctypes.cast(params_ptr, ctypes.POINTER(cs.QFAudioVaeCreateParams)).contents
        cfg = json.loads(p.config_json.decode("utf-8")) if p.config_json else {}
        self.audio_create_cfgs.append(cfg)
        ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x3333
        return cs.QF_OK


class _FakeRoutes:
    def __init__(self):
        self.handlers = {}

    def get(self, path):
        def _dec(fn):
            self.handlers[("GET", path)] = fn
            return fn
        return _dec

    def post(self, path):
        def _dec(fn):
            self.handlers[("POST", path)] = fn
            return fn
        return _dec


class _FakeRequest:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


def test_post_api_key_save_and_clear_refreshes_loaded_native_libs(tmp_path):
    keyfile = tmp_path / "config.json"
    keyfile.write_text(json.dumps({"api_key": KEY_A, "server_url": "https://service.quantfunc.com"}), encoding="utf-8")

    lib = _FakeAuthLib()
    au._register_loaded_auth_lib(lib)
    au._sync_native_auth_config(lib, api_key_override=KEY_A, cache_dir=str(tmp_path))
    assert lib.auth_calls[-1]["api_key"] == KEY_A

    routes = _FakeRoutes()
    ak.register_route(routes, lambda: str(keyfile))
    ep0 = ak.session_key_epoch()

    with mock.patch.dict(os.environ, {"QUANTFUNC_API_KEY": KEY_ENV}, clear=False):
        # Garbage key must not push/wipe native globalAuth
        r_bad = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": "not_a_key"})))
        assert r_bad.status == 200
        assert len(lib.auth_calls) == 1

        # Saving valid KEY_B clears stale _AUTH_SYNC_CACHE entry, refreshes native lib & bumps epoch
        import weakref
        sentinel_key = id(lib)
        au._AUTH_SYNC_CACHE[sentinel_key] = (weakref.ref(lib), ("stale_fp",))
        sync_epoch_0 = au._AUTH_SYNC_STATE.epoch
        r_save = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_B})))
        assert r_save.status == 200
        assert ak.session_key_epoch() == ep0 + 1
        assert au._AUTH_SYNC_STATE.epoch > sync_epoch_0
        assert sentinel_key not in au._AUTH_SYNC_CACHE
        assert json.loads(keyfile.read_text(encoding="utf-8"))["api_key"] == KEY_B
        assert lib.auth_calls[-1]["api_key"] == KEY_B

        # Clearing wipes _AUTH_SYNC_CACHE & pushes api_key="" even when QUANTFUNC_API_KEY env is set
        au._AUTH_SYNC_CACHE[sentinel_key] = (weakref.ref(lib), ("stale_fp_2",))
        sync_epoch_1 = au._AUTH_SYNC_STATE.epoch
        r_clr = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": "", "clear": True})))
        assert r_clr.status == 200
        assert ak.session_key_epoch() == ep0 + 2
        assert au._AUTH_SYNC_STATE.epoch > sync_epoch_1
        assert json.loads(keyfile.read_text(encoding="utf-8"))["api_key"] == ""
        assert lib.auth_calls[-1]["api_key"] == ""
        assert sentinel_key not in au._AUTH_SYNC_CACHE

        # OSError during save_key / clear_key must still bump epoch, refresh live lib, and return saved=False
        try:
            with mock.patch.object(ak, "save_key", side_effect=OSError("disk read-only")):
                r_os_save = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_A})))
            assert r_os_save.status == 200
            assert json.loads(r_os_save.text)["saved"] is False
            assert ak.session_key_epoch() == ep0 + 3
            assert ak.effective_api_key() == KEY_A
            assert lib.auth_calls[-1]["api_key"] == KEY_A
            with mock.patch.object(ak, "clear_key", side_effect=OSError("disk read-only")):
                r_os_clr = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": "", "clear": True})))
            assert r_os_clr.status == 200
            assert json.loads(r_os_clr.text)["saved"] is False
            assert ak.session_key_epoch() == ep0 + 4
            assert ak.effective_api_key() == ""
            assert lib.auth_calls[-1]["api_key"] == ""
            assert id(lib) not in au._AUTH_SYNC_CACHE
        finally:
            ak.set_session_key_override(None)


def test_vae_and_audio_vae_override_stale_json_key_and_preserve_estimate_auth(tmp_path):
    lib = _FakeAuthLib(include_vae=True, include_audio=True)
    stale_cfg = {
        "vae_arch": "auto",
        "api_key": KEY_A,
        "server_url": "https://auth.example.test",
        "cache_dir": str(tmp_path / "cache"),
    }

    # QFVaeEngineHandle.create overwrites stale JSON api_key with explicit KEY_B and forwards URL/cache
    with (
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(hd._dl, "has_native_audio_api", return_value=True),
    ):
        vh = hd.QFVaeEngineHandle.create(
            lib, weights_path=str(tmp_path / "v.safetensors"), device_id=0, config_json=stale_cfg, api_key_override=KEY_B
        )
        try:
            assert lib.auth_calls[-1]["api_key"] == KEY_B
            assert lib.auth_calls[-1]["server_url"] == "https://auth.example.test"
            assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B
        finally:
            vh.destroy()

        # Empty override strips stale JSON api_key completely
        vh2 = hd.QFVaeEngineHandle.create(
            lib, weights_path=str(tmp_path / "v.safetensors"), device_id=0, config_json=stale_cfg, api_key_override=""
        )
        try:
            assert "api_key" not in lib.vae_create_cfgs[-1]
        finally:
            vh2.destroy()

        # QFAudioVaeEngineHandle.create forwards KEY_B, server_url, and cache_dir despite allowlist filtering
        ah = hd.QFAudioVaeEngineHandle.create(
            lib,
            weights_path=str(tmp_path / "a.safetensors"),
            device_id=0,
            config_json={"api_key": KEY_A, "server_url": "https://audio.example.test", "cache_dir": str(tmp_path / "ac")},
            api_key_override=KEY_B,
        )
        try:
            assert lib.auth_calls[-1]["api_key"] == KEY_B
            assert lib.auth_calls[-1]["server_url"] == "https://audio.example.test"
            assert lib.auth_calls[-1]["cache_dir"] == str(tmp_path / "ac")
            assert "api_key" not in lib.audio_create_cfgs[-1]
        finally:
            ah.destroy()

        # _estimate_vae_vram_cached extracts auth overrides BEFORE AUDIO_VAE_CREATE_CONFIG_ALLOWLIST strips them
        lib.auth_calls.clear()
        h3v._estimate_vae_vram_cached(
            lib,
            str(tmp_path / "a.safetensors"),
            0,
            {"api_key": KEY_B, "server_url": "https://est.example.test", "cache_dir": str(tmp_path / "ec")},
            is_audio=True,
        )
        assert lib.auth_calls[-1]["api_key"] == KEY_B
        assert lib.auth_calls[-1]["server_url"] == "https://est.example.test"
        assert lib.auth_calls[-1]["cache_dir"] == str(tmp_path / "ec")


def test_lazy_vae_engine_reads_live_default_key_on_ensure_not_stale_load_key(tmp_path):
    wpath = tmp_path / "lazy_v.safetensors"
    wpath.write_bytes(b"stub")
    lib = _FakeAuthLib(include_vae=True)

    # Inherited defaults (explicit_api_key=False, auth_from_defaults=True) must NOT freeze KEY_A
    lazy = h3v.QFLazyVaeEngine(
        lib=lib,
        weights_path=str(wpath),
        device_id=0,
        create_cfg={"vae_arch": "auto", "api_key": KEY_A},
        explicit_api_key=False,
        auth_from_defaults=True,
    )
    assert lazy._secret_api_key is None
    with (
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(
            h3v.qfe,
            "_read_auth_config_defaults",
            return_value=(KEY_B, "https://live.example.test", str(tmp_path / "lc")),
        ),
    ):
        assert lazy._effective_create_cfg()["api_key"] == KEY_B
        lazy.ensure()
        try:
            assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B
            assert lib.auth_calls[-1]["api_key"] == KEY_B
        finally:
            lazy.destroy()

    # Explicit override key remains pinned for explicit callers
    lazy_exp = h3v.QFLazyVaeEngine(
        lib=lib,
        weights_path=str(wpath),
        device_id=0,
        create_cfg={"vae_arch": "auto", "api_key": KEY_A},
        explicit_api_key=True,
    )
    assert lazy_exp._effective_create_cfg()["api_key"] == KEY_A

    # Mutation check (M09): clearing live defaults removes api_key, server_url, and cache_dir instead of keeping stale values
    with mock.patch.object(
        h3v.qfe,
        "_read_auth_config_defaults",
        return_value=("", "", ""),
    ):
        cleared_cfg = lazy._effective_create_cfg()
        assert "api_key" not in cleared_cfg
        assert "server_url" not in cleared_cfg
        assert "cache_dir" not in cleared_cfg


def test_rewrite_config_api_key_resolves_qfk_handles_json_str_bytes_and_rejects_bad_types():
    ref_b = ak.remember(KEY_B)
    stale_dict = {"vae_arch": "auto", "api_key": KEY_A, "server_url": "https://a.example"}

    # qfk: token resolved to real key (never leaks literal qfk: prefix)
    out_d, eff_k, eff_u, _ = hd._rewrite_config_api_key(stale_dict, ref_b)
    assert out_d["api_key"] == KEY_B
    assert eff_k == KEY_B
    assert eff_u == "https://a.example"
    assert not out_d["api_key"].startswith("qfk:")

    # Unknown qfk: token fails loudly
    with pytest.raises(RuntimeError, match="another ComfyUI session"):
        hd._rewrite_config_api_key(stale_dict, "qfk:" + "0" * 16)

    # JSON str & bytes overwrite/strip
    raw_s = json.dumps(stale_dict)
    out_s, eff_s, _, _ = hd._rewrite_config_api_key(raw_s, ref_b)
    assert json.loads(out_s)["api_key"] == KEY_B and eff_s == KEY_B
    out_b, eff_b, _, _ = hd._rewrite_config_api_key(raw_s.encode("utf-8"), "")
    assert "api_key" not in json.loads(out_b) and eff_b is None

    # Non-str override rejected instead of silently stripping api_key
    for bad_ov in (123, True, [KEY_B], {"key": KEY_B}):
        with pytest.raises(ValueError, match="string or None"):
            hd._rewrite_config_api_key(stale_dict, bad_ov)

    # None leaves config_json untouched
    out_n, eff_n, _, _ = hd._rewrite_config_api_key(stale_dict, None)
    assert out_n is stale_dict and eff_n == KEY_A


def test_refresh_loaded_native_auth_clear_nonzero_rc_not_counted_and_logs_warning():
    class _FailClearLib(_FakeAuthLib):
        def qf_auth_configure(self, cfg_ptr):
            super().qf_auth_configure(cfg_ptr)
            return cs.QF_ERR_INTERNAL

        def qf_last_error(self):
            return b"clear_denied"

    bad_lib = _FailClearLib()
    logs = []
    with (
        mock.patch.object(au, "_snapshot_loaded_auth_libs", return_value=[bad_lib]),
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: logs.append(m)),
    ):
        count = au.refresh_loaded_native_auth(clear=True)
    assert count == 0
    assert len(bad_lib.auth_calls) == 1
    assert bad_lib.auth_calls[0]["api_key"] == ""
    assert any("clear_denied" in msg for msg in logs)


def test_materialized_lazy_dit_engine_syncs_key_and_clear_on_epoch_bump():
    """Materialized default-key QFLazyEngine consumes session_key_epoch() on key switch & clear."""
    import _source_map as _sm

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import lazy_engine as le

        class _FakeXfmHandle(hd.QFEngineHandle):
            def __init__(self):
                self.lib = object()
                self.xfm = ctypes.c_void_p(0x9001)
                self.capacity_bytes = 4096
                self.host_weight_bytes = 0
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_lora_sig = "[]"
                self.current_session = None
                self.set_key_calls = []

            def set_api_key(self, api_key):
                self.set_key_calls.append(api_key)

            def set_loras(self, _loras):
                pass

        real = _FakeXfmHandle()
        current_default = [KEY_A]

        def _factory():
            return real, ("ckey", 0)

        lazy = le.QFLazyEngine(_factory, api_key=None, read_auth=lambda: (current_default[0], "https://service.quantfunc.com"))
        # Ensure at initial epoch: adopts real and does zero redundant set_api_key calls
        assert lazy.ensure() is real
        assert real.set_key_calls == []
        assert lazy.ensure() is real
        assert real.set_key_calls == []

        # Key switch to KEY_B bumps epoch -> next ensure() pushes KEY_B in place
        current_default[0] = KEY_B
        ak.bump_session_key_epoch()
        assert lazy.ensure() is real
        assert real.set_key_calls == [KEY_B]
        # Second ensure at same epoch is a no-op
        assert lazy.ensure() is real
        assert real.set_key_calls == [KEY_B]

        # Explicit clear sets default key to "" and bumps epoch -> pushes ""
        current_default[0] = ""
        ak.bump_session_key_epoch()
        assert lazy.ensure() is real
        assert real.set_key_calls == [KEY_B, ""]

        # Switching back to KEY_A after clear -> pushes KEY_A
        current_default[0] = KEY_A
        ak.bump_session_key_epoch()
        assert lazy.ensure() is real
        assert real.set_key_calls == [KEY_B, "", KEY_A]

        # Explicit field key switched back to empty default without clear still raises clear RuntimeError
        real_exp = _FakeXfmHandle()
        real_exp.applied_api_key = KEY_A
        lazy_exp_to_def = le.QFLazyEngine(
            lambda: (real_exp, ("ckey", 1)),
            api_key=None,
            read_auth=lambda: ("", "https://service.quantfunc.com"),
        )
        with pytest.raises(RuntimeError, match="loader's API key field"):
            lazy_exp_to_def.ensure()


def test_materialized_lazy_vae_refreshes_on_epoch_and_is_clone_parity(tmp_path):
    """Materialized default-key QFLazyVaeEngine rebuilds on epoch change and keeps _engine_identity/is_clone exact."""
    wpath = tmp_path / "lazy_v_switch.safetensors"
    wpath.write_bytes(b"stub-vae")
    lib = _FakeAuthLib(include_vae=True)
    live_key = [KEY_A]

    def _read_defaults():
        return (live_key[0], "https://live.example.test", str(tmp_path / "lc"))

    with (
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(h3v.qfe, "_read_auth_config_defaults", side_effect=_read_defaults),
    ):
        ak.bump_session_key_epoch()
        lazy_mat = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wpath),
            device_id=0,
            create_cfg={"vae_arch": "auto", "api_key": KEY_A},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        lazy_unmat = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wpath),
            device_id=0,
            create_cfg={"vae_arch": "auto", "api_key": KEY_A},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        lazy_exp = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wpath),
            device_id=0,
            create_cfg={"vae_arch": "auto", "api_key": KEY_A},
            recipe_key=h3v._vae_cache_key(lib, str(wpath), 0, {"vae_arch": "auto", "api_key": KEY_A, "server_url": "https://live.example.test", "cache_dir": str(tmp_path / "lc")}),
            explicit_api_key=True,
            auth_from_defaults=False,
        )
        try:
            h0 = lazy_mat.ensure()
            assert len(lib.vae_create_cfgs) == 1
            assert lib.vae_create_cfgs[-1]["api_key"] == KEY_A
            # Before switch: materialized default and unmaterialized default share identity
            assert lazy_mat._engine_identity() == lazy_unmat._engine_identity()

            # Switch to KEY_B and bump epoch
            live_key[0] = KEY_B
            ak.bump_session_key_epoch()

            # New default-key lazy engine created after switch
            lazy_post = h3v.QFLazyVaeEngine(
                lib=lib,
                weights_path=str(wpath),
                device_id=0,
                create_cfg={"vae_arch": "auto", "api_key": KEY_B},
                explicit_api_key=False,
                auth_from_defaults=True,
            )
            try:
                # Unmaterialized pre-switch default-key engine now matches post-switch engine (no false negative)
                assert lazy_unmat._engine_identity() == lazy_post._engine_identity()
                # Unmaterialized pre-switch default-key engine no longer matches explicit KEY_A (no false positive)
                assert lazy_unmat._engine_identity() != lazy_exp._engine_identity()
                # Stale materialized pre-switch engine matches neither post-switch nor explicit KEY_A until refreshed
                assert lazy_mat._engine_identity() != lazy_post._engine_identity()
                assert lazy_mat._engine_identity() != lazy_exp._engine_identity()

                # Calling ensure() on materialized default-key engine retires stale handle & binds KEY_B
                h1 = lazy_mat.ensure()
                assert h1 is not h0
                assert len(lib.vae_create_cfgs) == 2
                assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B
                assert lib.auth_calls[-1]["api_key"] == KEY_B
                # After refresh, identities match cleanly
                assert lazy_mat._engine_identity() == lazy_post._engine_identity()

                # Epoch bump without actual key change reuses handle without rebuild
                ak.bump_session_key_epoch()
                assert lazy_mat.ensure() is h1
                assert len(lib.vae_create_cfgs) == 2

                # Explicit clear sets default key to "" and rebuilds without stale KEY_B
                live_key[0] = ""
                ak.bump_session_key_epoch()
                h2 = lazy_mat.ensure()
                assert h2 is not h1
                assert "api_key" not in lib.vae_create_cfgs[-1]
            finally:
                lazy_post.destroy()
        finally:
            lazy_mat.destroy()
            lazy_unmat.destroy()
            lazy_exp.destroy()
            ak.bump_session_key_epoch()


def test_session_begin_retries_once_on_qf_key_changed_and_bounds_retries():
    """session_mixin._open_native_session refreshes runtime key once on QF_KEY_CHANGED and never loops."""
    import _source_map as _sm

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import session_mixin as sm

        class _FakeBeginLib:
            def __init__(self, statuses, errs):
                self._statuses = list(statuses)
                self._errs = list(errs)
                self.calls = 0
                self._last = b""

            def qf_xfm_session_begin(self, _xfm, _bpx_ptr, sess_ptr):
                idx = min(self.calls, len(self._statuses) - 1)
                st = self._statuses[idx]
                self._last = self._errs[idx]
                self.calls += 1
                if st == cs.QF_OK:
                    ctypes.cast(sess_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x7777
                return st

            def qf_last_error(self):
                return self._last

        class _FakeQF:
            def __init__(self, lib):
                self.lib = lib
                self.xfm = ctypes.c_void_p(0x8888)
                self.current_session = None
                self.device_id = 0
                self.refresh_calls = []

            def end_session_if_open(self):
                self.current_session = None
                return (False, True)

            def _apply_runtime_api_key(self, *, force=False):
                self.refresh_calls.append(force)
                return True

        class _DummyModel(sm.QFSessionModelMixin):
            def __init__(self, lib):
                self._init_session_state(_FakeQF(lib))
                self._num_steps = 4
                self.device = None

        # 1. QF_KEY_CHANGED on attempt 1 -> single force refresh -> attempt 2 succeeds
        lib_ok = _FakeBeginLib([cs.QF_ERR_AUTH, cs.QF_OK], [b"QF_KEY_CHANGED: key updated", b""])
        m_ok = _DummyModel(lib_ok)
        sess = m_ok._open_native_session("test", (1, 8, 64), 1, 512, 512, {})
        assert int(sess.value) == 0x7777
        assert lib_ok.calls == 2
        assert m_ok._qf.refresh_calls == [True]

        # 2. Persistent QF_KEY_CHANGED -> retries EXACTLY ONCE then raises _AuthRuntimeError (zero loop)
        lib_loop = _FakeBeginLib(
            [cs.QF_ERR_AUTH, cs.QF_ERR_AUTH, cs.QF_OK],
            [b"QF_KEY_CHANGED: first", b"QF_KEY_CHANGED: still stale", b""],
        )
        m_loop = _DummyModel(lib_loop)
        with pytest.raises(au._AuthRuntimeError):
            m_loop._open_native_session("test", (1, 8, 64), 1, 512, 512, {})
        assert lib_loop.calls == 2
        assert m_loop._qf.refresh_calls == [True]

        # 3. Non-QF_KEY_CHANGED auth error -> ZERO retry, immediate _AuthRuntimeError
        lib_other = _FakeBeginLib([cs.QF_ERR_AUTH, cs.QF_OK], [b"[QF_GUIDANCE:INVALID_API_KEY] bad key", b""])
        m_other = _DummyModel(lib_other)
        with pytest.raises(au._AuthRuntimeError):
            m_other._open_native_session("test", (1, 8, 64), 1, 512, 512, {})
        assert lib_other.calls == 1
        assert m_other._qf.refresh_calls == []

        # 4. BUSY -> QF_KEY_CHANGED -> OK: both busy retry and single key refresh self-heal cleanly
        lib_bk = _FakeBeginLib(
            [cs.QF_ERR_BUSY, cs.QF_ERR_AUTH, cs.QF_OK],
            [b"session busy", b"QF_KEY_CHANGED: switched while busy", b""],
        )
        m_bk = _DummyModel(lib_bk)
        with mock.patch.object(sm.time, "sleep", return_value=None):
            sess_bk = m_bk._open_native_session("test", (1, 8, 64), 1, 512, 512, {}, allow_busy_retry=True)
        assert int(sess_bk.value) == 0x7777
        assert lib_bk.calls == 3
        assert m_bk._qf.refresh_calls == [True]

        # 5. QF_KEY_CHANGED -> BUSY -> OK: key refresh followed by busy retry also succeeds
        lib_kb = _FakeBeginLib(
            [cs.QF_ERR_AUTH, cs.QF_ERR_BUSY, cs.QF_OK],
            [b"QF_KEY_CHANGED: stale key", b"session busy", b""],
        )
        m_kb = _DummyModel(lib_kb)
        with mock.patch.object(sm.time, "sleep", return_value=None):
            sess_kb = m_kb._open_native_session("test", (1, 8, 64), 1, 512, 512, {}, allow_busy_retry=True)
        assert int(sess_kb.value) == 0x7777
        assert lib_kb.calls == 3
        assert m_kb._qf.refresh_calls == [True]

        # 6. BUSY -> QF_KEY_CHANGED -> QF_KEY_CHANGED: still strictly 1 refresh, no infinite loop
        lib_bk_fail = _FakeBeginLib(
            [cs.QF_ERR_BUSY, cs.QF_ERR_AUTH, cs.QF_ERR_AUTH, cs.QF_OK],
            [b"session busy", b"QF_KEY_CHANGED: 1", b"QF_KEY_CHANGED: 2", b""],
        )
        m_bk_fail = _DummyModel(lib_bk_fail)
        with (
            mock.patch.object(sm.time, "sleep", return_value=None),
            pytest.raises(au._AuthRuntimeError),
        ):
            m_bk_fail._open_native_session("test", (1, 8, 64), 1, 512, 512, {}, allow_busy_retry=True)
        assert lib_bk_fail.calls == 3
        assert m_bk_fail._qf.refresh_calls == [True]

        # 7. BUSY -> QF_KEY_CHANGED -> BUSY -> OK: MUST fail-closed on attempt 3 (strictly max 1 BUSY retry!)
        lib_bkb = _FakeBeginLib(
            [cs.QF_ERR_BUSY, cs.QF_ERR_AUTH, cs.QF_ERR_BUSY, cs.QF_OK],
            [b"session busy 1", b"QF_KEY_CHANGED: rotated", b"session busy 2", b""],
        )
        m_bkb = _DummyModel(lib_bkb)
        with (
            mock.patch.object(sm.time, "sleep", return_value=None),
            pytest.raises(RuntimeError, match="session busy 2"),
        ):
            m_bkb._open_native_session("test", (1, 8, 64), 1, 512, 512, {}, allow_busy_retry=True)
        assert lib_bkb.calls == 3
        assert m_bkb._qf.refresh_calls == [True]


def test_denoise_step_and_av_qf_key_changed_invalidates_epoch_only_on_key_changed():
    """_call_denoise_step & _call_denoise_step_av set applied_api_key_epoch=-1 only on QF_KEY_CHANGED."""
    import _source_map as _sm

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.model_patchers import session_mixin as sm

        class _FakeStepLib:
            def __init__(self, status, err):
                self.status = status
                self.err = err

            def qf_xfm_step(self, _sess, _p):
                return self.status

            def qf_xfm_step_av(self, _sess, _p):
                return self.status

            def qf_last_error(self):
                return self.err

            def qf_xfm_session_end(self, _sess):
                return cs.QF_OK

        class _StepModel(sm.QFSessionModelMixin):
            def __init__(self, qf_eng):
                self._init_session_state(qf_eng)
                self._num_steps = 4
                self.device = None

        cur_ep = ak.bump_session_key_epoch()
        for is_av in (False, True):
            # Positive: QF_ERR_AUTH + QF_KEY_CHANGED -> invalidates applied_api_key_epoch to -1 -> ensure() refreshes key!
            lib_kc = _FakeStepLib(cs.QF_ERR_AUTH, b"QF_KEY_CHANGED: key rotated mid-run")
            real_kc = hd.QFEngineHandle(lib_kc, ctypes.c_void_p(0x9999), capacity_bytes=0)
            real_kc.applied_api_key = None
            real_kc.applied_api_key_epoch = cur_ep
            pushed = []
            real_kc.set_api_key = lambda k: pushed.append(k)
            lazy_kc = le.QFLazyEngine(
                factory=lambda r=real_kc: (r, ("ck",)),
                api_key=None,
                read_auth=lambda: (KEY_B, "", ""),
            )
            lazy_kc._adopt_real(real_kc, ("ck",))
            lazy_kc.current_session = ctypes.c_void_p(0x4444)
            m_kc = _StepModel(lazy_kc)
            dummy_p = ctypes.c_int(0)
            with pytest.raises(au._AuthRuntimeError):
                if is_av:
                    m_kc._call_denoise_step_av(dummy_p, "test_av")
                else:
                    m_kc._call_denoise_step(dummy_p, "test_step")
            assert real_kc.applied_api_key_epoch == -1
            lazy_kc.ensure()
            assert pushed == [KEY_B]
            assert real_kc.applied_api_key_epoch == cur_ep

            # Negative: ordinary QF_ERR_AUTH (NOT QF_KEY_CHANGED) must NOT clobber applied_api_key_epoch
            lib_ord = _FakeStepLib(cs.QF_ERR_AUTH, b"[QF_GUIDANCE:INVALID_API_KEY] invalid")
            real_ord = hd.QFEngineHandle(lib_ord, ctypes.c_void_p(0x9998), capacity_bytes=0)
            real_ord.applied_api_key = None
            real_ord.applied_api_key_epoch = cur_ep
            real_ord.set_api_key = lambda _k: (_ for _ in ()).throw(AssertionError("unexpected set_api_key"))
            lazy_ord = le.QFLazyEngine(
                factory=lambda r=real_ord: (r, ("ck2",)),
                api_key=None,
                read_auth=lambda: (KEY_A, "", ""),
            )
            lazy_ord._adopt_real(real_ord, ("ck2",))
            lazy_ord.current_session = ctypes.c_void_p(0x4445)
            m_ord = _StepModel(lazy_ord)
            with pytest.raises(au._AuthRuntimeError):
                if is_av:
                    m_ord._call_denoise_step_av(dummy_p, "test_av_ord")
                else:
                    m_ord._call_denoise_step(dummy_p, "test_step_ord")
            assert real_ord.applied_api_key_epoch == cur_ep


def test_lazy_engine_create_concurrent_key_switch_pushes_new_key_on_ensure():
    """Key switch occurring mid-create (after reading KEY_A, before factory returns) must push KEY_B on ensure()."""
    import _source_map as _sm

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import lazy_engine as le

        live_key = [KEY_A]
        pushed = []

        def _factory():
            # Factory reads KEY_A during create...
            assert live_key[0] == KEY_A
            # ...meanwhile user saves KEY_B and bumps session_key_epoch BEFORE create returns!
            live_key[0] = KEY_B
            ak.bump_session_key_epoch()
            real = hd.QFEngineHandle(object(), ctypes.c_void_p(0xB001), capacity_bytes=0)
            real.applied_api_key = None
            real.set_api_key = lambda k: pushed.append(k)
            return real, ("ck_race",)

        lazy = le.QFLazyEngine(
            factory=_factory,
            api_key=None,
            read_auth=lambda: (live_key[0], "", ""),
        )
        h = lazy.ensure()
        assert pushed == [KEY_B]
        assert h.applied_api_key_epoch == ak.session_key_epoch()

        # Also verify utility_nodes._get_engine stamps applied_api_key_epoch from BEFORE _prepare_params/create
        from qf_internal.nodes import utility_nodes as un

        un_lib = _FakeAuthLib()
        un_key = [KEY_A]
        epoch_start = ak.bump_session_key_epoch()
        created_handles = []

        def _fake_create(lib, *, create_params=None, capacity_bytes=0):
            # Simulate concurrent key switch to KEY_B during slow native weight load
            un_key[0] = KEY_B
            ak.bump_session_key_epoch()
            rh = hd.QFEngineHandle(lib, ctypes.c_void_p(0xB002), capacity_bytes=0)
            rh.set_api_key = lambda k: created_handles.append(k)
            return rh

        ckey = ("un_race_ckey", epoch_start)
        with (
            mock.patch.object(un, "_engine_recipe", return_value=(un_lib, ckey, {})),
            mock.patch.object(un, "_prepare_params", return_value=object()),
            mock.patch.object(un, "_estimate_vram_cached", return_value=cs.ColdNeed(0, None)),
            mock.patch.object(un, "_pin_pipeline_consumer_locked", return_value=None),
            mock.patch.object(un.qfe.QFEngineHandle, "create", side_effect=_fake_create),
        ):
            try:
                eng, _ = un._get_engine("/tmp/race_model.safetensors", create_cfg={}, device_id=0, api_key=None)
                assert eng.applied_api_key_epoch == epoch_start
                assert eng.applied_api_key_epoch < ak.session_key_epoch()
                lazy2 = le.QFLazyEngine(
                    factory=lambda: (eng, ckey),
                    api_key=None,
                    read_auth=lambda: (un_key[0], "", ""),
                )
                lazy2.ensure()
                assert created_handles == [KEY_B]
            finally:
                with un._ENGINE_IDENTITY_LOCK:
                    un._PIPELINE_CACHE.pop(ckey, None)


def test_lazy_vae_direct_qf_config_path_replace_and_same_path_weight_replace(tmp_path, monkeypatch):
    """QFLazyVaeEngine detects (a) direct QF_CONFIG_PATH disk replace without epoch bump and (b) same-path weight replace."""
    from qf_internal.vae import h3_image_vae as h3v

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"api_key": KEY_A, "server_url": "https://disk.example.test"}), encoding="utf-8")
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("QF_CACHE_DIR", str(tmp_path / "cache"))
    au.clear_config_json_cache()

    wpath = tmp_path / "same_path_vae.safetensors"
    wpath.write_bytes(b"weights-version-1-aaaa")
    lib = _FakeAuthLib(include_vae=True)

    with mock.patch.object(hd._dl, "has_native_vae_api", return_value=True):
        # (a) Direct disk replacement of QF_CONFIG_PATH WITHOUT bumping session_key_epoch
        ep0 = ak.session_key_epoch()
        vae_cfg = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wpath),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        try:
            h_a = vae_cfg.ensure()
            assert lib.vae_create_cfgs[-1]["api_key"] == KEY_A

            # Atomically replace QF_CONFIG_PATH on disk with KEY_B; DO NOT bump session_key_epoch!
            cfg_tmp = tmp_path / "config.json.tmp"
            cfg_tmp.write_text(
                json.dumps({"api_key": KEY_B, "server_url": "https://disk.example.test", "rev": 2}),
                encoding="utf-8",
            )
            os.replace(cfg_tmp, cfg_path)
            assert ak.session_key_epoch() == ep0

            vae_cfg_fresh = h3v.QFLazyVaeEngine(
                lib=lib,
                weights_path=str(wpath),
                device_id=0,
                create_cfg={"vae_arch": "auto"},
                explicit_api_key=False,
                auth_from_defaults=True,
            )
            try:
                # Stale materialized handle must NOT match fresh KEY_B handle before ensure()
                assert vae_cfg._engine_identity() != vae_cfg_fresh._engine_identity()
                h_b = vae_cfg.ensure()
                assert h_b is not h_a
                assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B
                assert vae_cfg._engine_identity() == vae_cfg_fresh._engine_identity()

                # (b) Same-path atomic weight file replacement (same key/config, zero epoch bump!)
                w_tmp = tmp_path / "same_path_vae.safetensors.new"
                w_tmp.write_bytes(b"weights-version-2-bbbbbbbbbb")
                os.replace(w_tmp, wpath)
                assert ak.session_key_epoch() == ep0

                vae_w2_def = h3v.QFLazyVaeEngine(
                    lib=lib,
                    weights_path=str(wpath),
                    device_id=0,
                    create_cfg={"vae_arch": "auto"},
                    explicit_api_key=False,
                    auth_from_defaults=True,
                )
                try:
                    # Old materialized v1 handle MUST NOT claim is_clone with new v2 weight handle!
                    assert vae_cfg._engine_identity() != vae_w2_def._engine_identity()
                    assert vae_w2_def._engine_identity() != vae_cfg._engine_identity()
                    # ensure() retires v1 and loads v2 cleanly
                    h_w2 = vae_cfg.ensure()
                    assert h_w2 is not h_b
                    assert vae_cfg._engine_identity() == vae_w2_def._engine_identity()
                finally:
                    vae_w2_def.destroy()
            finally:
                vae_cfg_fresh.destroy()
        finally:
            vae_cfg.destroy()

        # Also verify explicit-key QFLazyVaeEngine on same-path atomic weight replacement
        wexp = tmp_path / "exp_same_vae.safetensors"
        wexp.write_bytes(b"exp-v1")
        rk_v1 = h3v._vae_cache_key(lib, str(wexp), 0, {"vae_arch": "auto"})
        vae_exp1 = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wexp),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            recipe_key=rk_v1,
            explicit_api_key=True,
            auth_from_defaults=False,
        )
        try:
            vae_exp1.ensure()
            wexp_tmp = tmp_path / "exp_same_vae.safetensors.new"
            wexp_tmp.write_bytes(b"exp-v2-different-size")
            os.replace(wexp_tmp, wexp)
            rk_v2 = h3v._vae_cache_key(lib, str(wexp), 0, {"vae_arch": "auto"})
            vae_exp2 = h3v.QFLazyVaeEngine(
                lib=lib,
                weights_path=str(wexp),
                device_id=0,
                create_cfg={"vae_arch": "auto"},
                recipe_key=rk_v2,
                explicit_api_key=True,
                auth_from_defaults=False,
            )
            try:
                assert vae_exp1._engine_identity() != vae_exp2._engine_identity()
            finally:
                vae_exp2.destroy()
        finally:
            vae_exp1.destroy()
            au.clear_config_json_cache()


def test_lazy_vae_full_cache_mid_create_switch_and_weight_replace(tmp_path, monkeypatch):
    """When 4-slot VAE cache is full & unevictable (ckey=None), pre-create recipe key catches mid-create key/weight swaps."""
    from qf_internal.vae import h3_image_vae as h3v

    cfg_path = tmp_path / "full_cache_cfg.json"
    cfg_path.write_text(json.dumps({"api_key": KEY_A, "server_url": "https://fc.example.test"}), encoding="utf-8")
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("QF_CACHE_DIR", str(tmp_path / "fc_cache"))
    au.clear_config_json_cache()

    on_create_hook = [None]
    lib = _FakeAuthLib(include_vae=True)
    orig_vae_create = lib.qf_vae_create

    def _hooked_vae_create(params_ptr, out_ptr):
        rc = orig_vae_create(params_ptr, out_ptr)
        fn = on_create_hook[0]
        if callable(fn):
            on_create_hook[0] = None
            fn()
        return rc

    lib.qf_vae_create = _hooked_vae_create
    pinned = []
    try:
        with mock.patch.object(hd._dl, "has_native_vae_api", return_value=True):
            # Occupy all 4 cache slots with live pinned consumers so none can be evicted
            for idx in range(h3v._h3a._VAE_CACHE_MAX_ENTRIES):
                fp = tmp_path / f"pinned_vae_{idx}.safetensors"
                fp.write_bytes(f"pinned-slot-{idx}".encode("utf-8"))
                eng = h3v.QFLazyVaeEngine(
                    lib=lib,
                    weights_path=str(fp),
                    device_id=0,
                    create_cfg={"vae_arch": "auto"},
                    explicit_api_key=True,
                    auth_from_defaults=False,
                )
                eng.ensure()
                assert eng._ckey is not None
                pinned.append(eng)

            # 5th VAE (default-key) misses full cache -> _ckey is None; mid-create config swap A -> B
            w5 = tmp_path / "vae5_uncached.safetensors"
            w5.write_bytes(b"vae5-weights-v1")

            def _swap_cfg_mid_create():
                tmp_c = tmp_path / "full_cache_cfg.json.tmp"
                tmp_c.write_text(
                    json.dumps({"api_key": KEY_B, "server_url": "https://fc.example.test", "rev": 2}),
                    encoding="utf-8",
                )
                os.replace(tmp_c, cfg_path)

            on_create_hook[0] = _swap_cfg_mid_create
            vae5 = h3v.QFLazyVaeEngine(
                lib=lib,
                weights_path=str(w5),
                device_id=0,
                create_cfg={"vae_arch": "auto"},
                explicit_api_key=False,
                auth_from_defaults=True,
            )
            try:
                h_a = vae5.ensure()
                assert on_create_hook[0] is None
                assert vae5._ckey is None
                assert lib.vae_create_cfgs[-1]["api_key"] == KEY_A

                vae5_fresh_b = h3v.QFLazyVaeEngine(
                    lib=lib,
                    weights_path=str(w5),
                    device_id=0,
                    create_cfg={"vae_arch": "auto"},
                    explicit_api_key=False,
                    auth_from_defaults=True,
                )
                try:
                    # Must NOT treat stale A handle as clone of fresh B handle!
                    assert vae5._engine_identity() != vae5_fresh_b._engine_identity()
                    assert vae5_fresh_b._engine_identity() != vae5._engine_identity()
                finally:
                    vae5_fresh_b.destroy()

                # Next ensure() destroys stale uncached A handle and rebuilds with KEY_B;
                # ALSO test mid-create atomic weight file replacement while still full-cache (ckey=None)!
                def _swap_weights_mid_create():
                    w_new = tmp_path / "vae5_uncached.safetensors.v2"
                    w_new.write_bytes(b"vae5-weights-v2-longer-payload")
                    os.replace(w_new, w5)

                on_create_hook[0] = _swap_weights_mid_create
                h_b_v1 = vae5.ensure()
                assert on_create_hook[0] is None
                assert h_b_v1 is not h_a
                assert vae5._ckey is None
                assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B

                vae5_fresh_v2 = h3v.QFLazyVaeEngine(
                    lib=lib,
                    weights_path=str(w5),
                    device_id=0,
                    create_cfg={"vae_arch": "auto"},
                    explicit_api_key=False,
                    auth_from_defaults=True,
                )
                try:
                    assert vae5._engine_identity() != vae5_fresh_v2._engine_identity()
                    assert vae5_fresh_v2._engine_identity() != vae5._engine_identity()
                    h_b_v2 = vae5.ensure()
                    assert h_b_v2 is not h_b_v1
                    assert vae5._engine_identity() == vae5_fresh_v2._engine_identity()
                finally:
                    vae5_fresh_v2.destroy()
            finally:
                vae5.destroy()
    finally:
        for eng in pinned:
            eng.destroy()
        au.clear_config_json_cache()


def test_lazy_vae_cold_vram_concurrent_retire_and_stale_reestimate(tmp_path, monkeypatch):
    """cold_vram_need_bytes() / memory_required() is TOCTOU-safe under concurrent retire_for_full_unload and re-estimates stale handles."""
    from qf_internal.vae import h3_image_vae as h3v

    cfg_path = tmp_path / "toctou_cfg.json"
    cfg_path.write_text(json.dumps({"api_key": KEY_A, "server_url": "https://t.example.test"}), encoding="utf-8")
    monkeypatch.setenv("QF_CONFIG_PATH", str(cfg_path))
    monkeypatch.delenv("QUANTFUNC_API_KEY", raising=False)
    monkeypatch.setenv("QF_CACHE_DIR", str(tmp_path / "t_cache"))
    au.clear_config_json_cache()

    wpath = tmp_path / "toctou_vae.safetensors"
    wpath.write_bytes(b"toctou-weights-v1")
    lib = _FakeAuthLib(include_vae=True)

    est_calls = []

    def _fake_est(_lib, _wp, _dev, cfg, *, is_audio=False):
        est_calls.append(cfg.get("api_key"))
        if cfg.get("api_key") == KEY_B:
            return cs.ColdNeed(2048, None, 1024, 999999, 0)
        return cs.ColdNeed(1024, None, 512, 111111, 0)

    with (
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(h3v, "_estimate_vae_vram_cached", side_effect=_fake_est),
    ):
        vae = h3v.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(wpath),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        try:
            real_h = vae.ensure()
            real_h.cold_estimate = cs.ColdNeed(1024, None, 512, 111111, 0)

            # 1. Concurrent retire_for_full_unload during _current_recipe_key() must NEVER raise AttributeError
            orig_crk = vae._current_recipe_key
            raced = [False]

            def _racy_crk():
                rk = orig_crk()
                if not raced[0]:
                    raced[0] = True
                    vae.retire_for_full_unload()
                    assert vae._real is None
                return rk

            with mock.patch.object(vae, "_current_recipe_key", side_effect=_racy_crk):
                got = vae.cold_vram_need_bytes()
            assert raced[0] is True
            assert got is not None and int(got.working_set_floor_bytes) == 111111

            # 2. Re-materialize with KEY_A, then replace QF_CONFIG_PATH to KEY_B -> stale handle MUST return fresh cold estimate (999999), not stale 111111!
            real_h2 = vae.ensure()
            real_h2.cold_estimate = cs.ColdNeed(1024, None, 512, 111111, 0)
            tmp_c = tmp_path / "toctou_cfg.json.tmp"
            tmp_c.write_text(
                json.dumps({"api_key": KEY_B, "server_url": "https://t.example.test", "rev": 2}),
                encoding="utf-8",
            )
            os.replace(tmp_c, cfg_path)
            est_calls.clear()
            got_stale = vae.cold_vram_need_bytes()
            assert est_calls == [KEY_B]
            assert int(got_stale.working_set_floor_bytes) == 999999

            # Verify _QuantFuncNativeVaeModel.memory_required surfaces the exact fresh working_set_floor_bytes
            dummy_model = h3v._QuantFuncNativeVaeModel.__new__(h3v._QuantFuncNativeVaeModel)
            dummy_model._qf = vae
            dummy_model._qf_cold_fallback_bytes = 777
            assert dummy_model.memory_required() == 999999
        finally:
            vae.destroy()
            au.clear_config_json_cache()


def test_vsr_and_audio_vae_allowlist_no_api_key_injection_or_str_bytes_leak(tmp_path):
    """VSR allowlisted VAE dict and str/bytes Audio VAE configs must never carry non-allowlisted api_key."""
    lib = _FakeAuthLib(include_vae=True, include_audio=True)
    vsr_clean_cfg = {"vae_arch": "seedvr2", "vram_budget_mb": 4096}
    with (
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(hd._dl, "has_native_audio_api", return_value=True),
    ):
        # 1. VSR allowlisted dict without api_key + explicit api_key_override=KEY_B:
        #    MUST NOT inject api_key into qf_vae_create config_json, MUST still push KEY_B to qf_auth_configure!
        vh = hd.QFVaeEngineHandle.create(
            lib,
            weights_path=str(tmp_path / "vsr_vae.safetensors"),
            device_id=0,
            config_json=vsr_clean_cfg,
            api_key_override=KEY_B,
        )
        try:
            assert "api_key" not in lib.vae_create_cfgs[-1]
            assert lib.vae_create_cfgs[-1] == vsr_clean_cfg
            assert lib.auth_calls[-1]["api_key"] == KEY_B
        finally:
            vh.destroy()

        # 2. Audio VAE with JSON str and bytes containing api_key/server_url/cache_dir + allowlisted key:
        #    make_audio_vae_create_params & QFAudioVaeEngineHandle.create filter str/bytes identically to dict!
        raw_audio_str = json.dumps({
            "vram_budget_mb": 2048,
            "api_key": KEY_A,
            "server_url": "https://audio-str.example.test",
            "cache_dir": str(tmp_path / "ac_str"),
            "unknown_extra": 99,
        })
        for payload in (raw_audio_str, raw_audio_str.encode("utf-8")):
            p = hd.make_audio_vae_create_params(weights_path=str(tmp_path / "a.st"), device_id=0, config_json=payload)
            parsed_cfg = json.loads(p.config_json.decode("utf-8"))
            assert parsed_cfg == {"vram_budget_mb": 2048}
            assert "api_key" not in parsed_cfg and "unknown_extra" not in parsed_cfg

            ah = hd.QFAudioVaeEngineHandle.create(
                lib,
                weights_path=str(tmp_path / "a.st"),
                device_id=0,
                config_json=payload,
                api_key_override=KEY_B,
            )
            try:
                assert lib.audio_create_cfgs[-1] == {"vram_budget_mb": 2048}
                assert "api_key" not in lib.audio_create_cfgs[-1]
                assert lib.auth_calls[-1]["api_key"] == KEY_B
                assert lib.auth_calls[-1]["server_url"] == "https://audio-str.example.test"
                assert lib.auth_calls[-1]["cache_dir"] == str(tmp_path / "ac_str")
            finally:
                ah.destroy()

        # Audio VAE with ONLY non-allowlisted keys in str/bytes emits config_json=None
        p_empty = hd.make_audio_vae_create_params(
            weights_path=str(tmp_path / "a.st"), device_id=0, config_json=json.dumps({"api_key": KEY_A})
        )
        assert not p_empty.config_json

        # Negative: malformed JSON str/bytes, non-dict JSON ([]), and invalid non-string types MUST raise ValueError
        for bad_cfg in ("{not-valid-json", b"{not-valid-json", "[1, 2]", b"[1, 2]", 123, 3.14):
            with pytest.raises(ValueError):
                hd.make_audio_vae_create_params(weights_path=str(tmp_path / "a.st"), device_id=0, config_json=bad_cfg)


def test_lazy_vae_preserves_inmemory_key_on_save_oserror_and_lazy_engine_neg1_epoch_selfheal(tmp_path):
    """Item #8: QFLazyVaeEngine honors in-memory Key B on save_key OSError; QFLazyEngine re-syncs explicit key on epoch==-1."""
    from qf_internal.model_patchers import lazy_engine as le  # noqa: PLC0415
    from qf_internal.vae import h3_image_vae as hv  # noqa: PLC0415

    # 1) QFLazyVaeEngine(auth_from_defaults=True) keeps in-memory KEY_B when save_key hits OSError (disk still holds KEY_A)
    keyfile = tmp_path / "config.json"
    keyfile.write_text(json.dumps({"api_key": KEY_A, "server_url": "https://service.quantfunc.com"}), encoding="utf-8")
    routes = _FakeRoutes()
    ak.register_route(routes, lambda: str(keyfile))

    lib = _FakeAuthLib(include_vae=True)
    vae_w = tmp_path / "vae.safetensors"
    vae_w.write_bytes(b"v")
    lazy_vae = hv.QFLazyVaeEngine(
        lib=lib,
        weights_path=str(vae_w),
        device_id=0,
        create_cfg={"vae_arch": "auto"},
        explicit_api_key=False,
        auth_from_defaults=True,
    )
    try:
        with mock.patch.object(ak, "save_key", side_effect=OSError("readonly fs")):
            r_os = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_B})))
        assert r_os.status == 200 and json.loads(r_os.text)["saved"] is False
        assert ak.effective_api_key() == KEY_B

        with (
            mock.patch.object(au, "_read_auth_config_defaults", return_value=(KEY_A, "https://service.quantfunc.com", str(tmp_path))),
            mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        ):
            eff_cfg = lazy_vae._effective_create_cfg()
            assert eff_cfg.get("api_key") == KEY_B, f"Must preserve in-memory KEY_B on save OSError, got {eff_cfg}"
            real_v = lazy_vae.ensure()
            assert lib.auth_calls[-1]["api_key"] == KEY_B
            assert lib.vae_create_cfgs[-1]["api_key"] == KEY_B
            assert real_v is not None

        # Successful save_key clears in-memory override so disk config.json is authoritative again
        r_ok = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_A})))
        assert r_ok.status == 200 and json.loads(r_ok.text)["saved"] is True
        assert ak.effective_api_key() is None
    finally:
        ak.set_session_key_override(None)
        lazy_vae.destroy()

    # 2) QFLazyEngine._apply_runtime_api_key(force=False) re-syncs explicit field key (want is not None) when applied_api_key_epoch == -1!
    pushed = []

    class _FakeRealXfm:
        xfm = ctypes.c_void_p(42)
        lib = None
        applied_api_key = KEY_A
        applied_api_key_epoch = -1

        def set_api_key(self, k):
            pushed.append(k)

    fake_real = _FakeRealXfm()
    lazy_eng = le.QFLazyEngine(lambda: (fake_real, "ck"), api_key=KEY_A, read_auth=lambda: (KEY_B, ""))
    lazy_eng._real = fake_real
    switched = lazy_eng._apply_runtime_api_key(force=False)
    assert switched is True
    assert pushed == [KEY_A]
    assert fake_real.applied_api_key_epoch == ak.session_key_epoch()
    # Second call with valid epoch is a no-op (zero redundant set_api_key)
    assert lazy_eng._apply_runtime_api_key(force=False) is False
    assert pushed == [KEY_A]


def test_disk_persist_failure_unifies_dit_vae_vsr_pool(tmp_path):
    """When os.replace raises PermissionError on save/clear, default DiT, VAE, and VSR pool all honor the override."""
    import _source_map as _sm  # noqa: PLC0415

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import lazy_engine as le  # noqa: PLC0415
        from qf_internal.nodes import utility_nodes as un  # noqa: PLC0415
        from qf_internal.vae import h3_image_vae as hv  # noqa: PLC0415
        from qf_internal.vsr import _upscaler_pool as up  # noqa: PLC0415

        keyfile = tmp_path / "config.json"
        keyfile.write_text(
            json.dumps({"api_key": KEY_A, "server_url": "https://service.quantfunc.com"}),
            encoding="utf-8",
        )
        routes = _FakeRoutes()
        ak.register_route(routes, lambda: str(keyfile))

        dit_pushed = []

        class _FakeRealXfm:
            xfm = ctypes.c_void_p(77)
            lib = None
            applied_api_key = None
            applied_api_key_epoch = -1

            def set_api_key(self, k):
                dit_pushed.append(k)

        fake_real = _FakeRealXfm()
        lazy_dit = le.QFLazyEngine(lambda: (fake_real, "ck"), api_key=None, read_auth=un._read_auth)
        lazy_dit._real = fake_real

        lib = _FakeAuthLib(include_vae=True)
        vae_w = tmp_path / "vae.safetensors"
        vae_w.write_bytes(b"v")
        lazy_vae = hv.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(vae_w),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        try:
            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.object(au._mu, "_engine_bin_dir", return_value=str(tmp_path)),
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(ak.os, "replace", side_effect=PermissionError("read-only")),
                mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                # 1) POST save KEY_B fails on os.replace -> DiT, VAE, VSR pool all resolve KEY_B
                r_save = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_B})))
                assert r_save.status == 200 and json.loads(r_save.text)["saved"] is False
                assert ak.effective_api_key() == KEY_B
                lazy_dit._apply_runtime_api_key(force=False)
                assert dit_pushed[-1] == KEY_B
                vae_cfg_b = lazy_vae._effective_create_cfg()
                assert vae_cfg_b.get("api_key") == KEY_B
                vsr_key_b, _vsr_sha_b, _vsr_ep_b = up.resolve_auth_snapshot(None)
                assert vsr_key_b == KEY_B
                assert au.resolve_effective_api_key(None) == KEY_B
                assert au._read_auth_config_defaults()[0] == KEY_B
                # Disk still holds stale KEY_A
                assert json.loads(keyfile.read_text(encoding="utf-8"))["api_key"] == KEY_A

                # 2) POST clear fails on os.replace -> DiT, VAE, VSR pool all resolve "" (never fall back to KEY_A)
                r_clr = asyncio.run(
                    routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": "", "clear": True}))
                )
                assert r_clr.status == 200 and json.loads(r_clr.text)["saved"] is False
                assert ak.effective_api_key() == ""
                lazy_dit._apply_runtime_api_key(force=False)
                assert dit_pushed[-1] == ""
                vae_cfg_clr = lazy_vae._effective_create_cfg()
                assert vae_cfg_clr.get("api_key", "") == ""
                vsr_key_clr, _vsr_sha_clr, _vsr_ep_clr = up.resolve_auth_snapshot(None)
                assert vsr_key_clr == ""
                assert au.resolve_effective_api_key(None) == ""
                assert au._read_auth_config_defaults()[0] == ""

                # 3) Even with QUANTFUNC_API_KEY set, explicit in-memory clear stays "" across all 3 paths
                with mock.patch.dict(os.environ, {"QUANTFUNC_API_KEY": KEY_ENV}, clear=False):
                    assert un._read_auth(None)[0] == ""
                    assert lazy_vae._effective_create_cfg().get("api_key", "") == ""
                    assert up.resolve_auth_snapshot(None)[0] == ""
                    assert au._read_auth_config_defaults()[0] == ""
        finally:
            ak.set_session_key_override(None)
            lazy_vae.destroy()


def test_read_permission_error_server_url_precedence_and_upscaler_pool_fallback(tmp_path):
    """Read PermissionError retains in-memory override; QF_SERVER_URL precedence matches across paths; resolve_fn=None fallback works."""
    import _source_map as _sm  # noqa: PLC0415

    with _sm.install_comfy_stubs():
        from qf_internal.model_patchers import lazy_engine as le  # noqa: PLC0415
        from qf_internal.nodes import utility_nodes as un  # noqa: PLC0415
        from qf_internal.vae import h3_image_vae as hv  # noqa: PLC0415
        from qf_internal.vsr import _upscaler_pool as up  # noqa: PLC0415

        keyfile = tmp_path / "config.json"
        keyfile.write_text(
            json.dumps({"api_key": KEY_A, "server_url": "https://cfg.example.invalid"}),
            encoding="utf-8",
        )
        routes = _FakeRoutes()
        ak.register_route(routes, lambda: str(keyfile))

        dit_pushed = []

        class _FakeRealXfm:
            xfm = ctypes.c_void_p(88)
            lib = None
            applied_api_key = None
            applied_api_key_epoch = -1

            def set_api_key(self, k):
                dit_pushed.append(k)

        fake_real = _FakeRealXfm()
        lazy_dit = le.QFLazyEngine(lambda: (fake_real, "ck"), api_key=None, read_auth=un._read_auth)
        lazy_dit._real = fake_real

        lib = _FakeAuthLib(include_vae=True)
        vae_w = tmp_path / "vae.safetensors"
        vae_w.write_bytes(b"v")
        lazy_vae = hv.QFLazyVaeEngine(
            lib=lib,
            weights_path=str(vae_w),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        try:
            # (a) PermissionError on reading original config during save_key / clear_key retains in-memory override
            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.object(au._mu, "_engine_bin_dir", return_value=str(tmp_path)),
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(ak, "open", side_effect=PermissionError("no read"), create=True),
                mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                r_save = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": KEY_B})))
                assert r_save.status == 200 and json.loads(r_save.text)["saved"] is False
                assert ak.effective_api_key() == KEY_B
                lazy_dit._apply_runtime_api_key(force=False)
                assert dit_pushed[-1] == KEY_B
                assert lazy_vae._effective_create_cfg().get("api_key") == KEY_B
                assert up.resolve_auth_snapshot(None)[0] == KEY_B

                r_clr = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest({"key": "", "clear": True})))
                assert r_clr.status == 200 and json.loads(r_clr.text)["saved"] is False
                assert ak.effective_api_key() == ""
                lazy_dit._apply_runtime_api_key(force=False)
                assert dit_pushed[-1] == ""
                assert lazy_vae._effective_create_cfg().get("api_key", "") == ""
                assert up.resolve_auth_snapshot(None)[0] == ""

            # (b) QF_SERVER_URL vs config.json server_url precedence matches whether disk persist succeeded or failed
            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.dict(os.environ, {"QF_SERVER_URL": "https://env.example.invalid"}, clear=False),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                ak.set_session_key_override(None)
                key_ok, url_ok = un._read_auth(None)
                ak.set_session_key_override(KEY_B)
                key_fail, url_fail = un._read_auth(None)
                assert key_ok == KEY_A and key_fail == KEY_B
                assert url_ok == url_fail == "https://env.example.invalid"

            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                os.environ.pop("QF_SERVER_URL", None)
                ak.set_session_key_override(None)
                _, url_cfg_ok = un._read_auth(None)
                ak.set_session_key_override(KEY_B)
                _, url_cfg_fail = un._read_auth(None)
                assert url_cfg_ok == url_cfg_fail == "https://cfg.example.invalid"

            # (c) _upscaler_pool.resolve_auth_snapshot fallback branch when resolve_effective_api_key is None
            with mock.patch.object(up._qfe, "resolve_effective_api_key", None):
                ak.set_session_key_override(None)
                assert up.resolve_auth_snapshot(None)[0] == ""
                ak.set_session_key_override(KEY_B)
                assert up.resolve_auth_snapshot(None)[0] == KEY_B
                ak.set_session_key_override("")
                assert up.resolve_auth_snapshot(None)[0] == ""
                assert up.resolve_auth_snapshot(KEY_ENV)[0] == KEY_ENV
        finally:
            ak.set_session_key_override(None)
            lazy_vae.destroy()


def test_unreadable_user_config_preserves_default_server_url_across_paths(tmp_path):
    """When config.json raises PermissionError or holds bad JSON, DiT/VAE/VSR all send config.default.json server_url."""
    import builtins  # noqa: PLC0415
    import _source_map as _sm  # noqa: PLC0415

    with _sm.install_comfy_stubs():
        from qf_internal.nodes import utility_nodes as un  # noqa: PLC0415
        from qf_internal.vae import h3_image_vae as hv  # noqa: PLC0415
        from qf_internal.vsr import _upscaler_pool as up  # noqa: PLC0415

        default_url = "https://default-custom.example.invalid"
        default_file = tmp_path / "config.default.json"
        default_file.write_text(json.dumps({"api_key": KEY_A, "server_url": default_url}), encoding="utf-8")
        keyfile = tmp_path / "config.json"
        keyfile.write_text(
            json.dumps({"api_key": KEY_A, "server_url": "https://user-stale.example.invalid"}),
            encoding="utf-8",
        )
        routes = _FakeRoutes()
        ak.register_route(routes, lambda: str(keyfile))

        dit_lib = _FakeAuthLib()
        vae_lib = _FakeAuthLib(include_vae=True)
        vsr_lib = _FakeAuthLib()
        vae_w = tmp_path / "vae.safetensors"
        vae_w.write_bytes(b"v")
        lazy_vae = hv.QFLazyVaeEngine(
            lib=vae_lib,
            weights_path=str(vae_w),
            device_id=0,
            create_cfg={"vae_arch": "auto"},
            explicit_api_key=False,
            auth_from_defaults=True,
        )
        real_open = builtins.open
        real_open_ro = au._mu._open_regular_ro_nonblock
        target_kf = os.path.normpath(str(keyfile))

        def _deny_user_cfg(path, *args, **kwargs):
            try:
                if os.path.normpath(os.fspath(path)) == target_kf:
                    raise PermissionError(f"denied reading {path}")
            except TypeError:
                pass
            return real_open(path, *args, **kwargs)

        def _deny_user_cfg_ro(path, *args, **kwargs):
            try:
                if os.path.normpath(os.fspath(path)) == target_kf:
                    raise PermissionError(f"denied reading {path}")
            except TypeError:
                pass
            return real_open_ro(path, *args, **kwargs)

        try:
            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.object(au._mu, "_engine_bin_dir", return_value=str(tmp_path)),
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(builtins, "open", side_effect=_deny_user_cfg),
                mock.patch.object(au._mu, "_open_regular_ro_nonblock", side_effect=_deny_user_cfg_ro),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                os.environ.pop("QF_SERVER_URL", None)
                for req_body, expect_key in (
                    ({"key": KEY_B}, KEY_B),
                    ({"key": "", "clear": True}, ""),
                ):
                    resp = asyncio.run(routes.handlers[("POST", "/quantfunc/api_key")](_FakeRequest(req_body)))
                    assert resp.status == 200 and json.loads(resp.text)["saved"] is False
                    dit_key, dit_url = un._read_auth(None)
                    assert dit_key == expect_key and dit_url == default_url
                    au._sync_native_auth_config(
                        dit_lib, device_id=0, server_url=dit_url, resolved_effective_api_key=dit_key
                    )
                    vae_cfg = lazy_vae._effective_create_cfg()
                    au._sync_native_auth_config(
                        vae_lib,
                        device_id=0,
                        server_url=vae_cfg.get("server_url"),
                        resolved_effective_api_key=vae_cfg.get("api_key", ""),
                    )
                    vsr_key, _vsr_sha, _vsr_ep = up.resolve_auth_snapshot(None)
                    up._sync_auth_with_resolved_key(
                        vsr_lib, device_id=0, api_key_override=None, resolved_key=vsr_key
                    )
                    assert (
                        dit_lib.auth_calls[-1]["server_url"]
                        == vae_lib.auth_calls[-1]["server_url"]
                        == vsr_lib.auth_calls[-1]["server_url"]
                        == default_url
                    )
                    assert (
                        dit_lib.auth_calls[-1]["api_key"]
                        == vae_lib.auth_calls[-1]["api_key"]
                        == vsr_lib.auth_calls[-1]["api_key"]
                        == expect_key
                    )

            # Malformed JSON in config.json also falls through to config.default.json server_url
            keyfile.write_text("{bad-json", encoding="utf-8")
            with (
                mock.patch.object(un, "_resolve_keyfile", return_value=str(keyfile)),
                mock.patch.object(au._mu, "_engine_bin_dir", return_value=str(tmp_path)),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("QUANTFUNC_API_KEY", None)
                os.environ.pop("QF_SERVER_URL", None)
                ak.set_session_key_override(KEY_B)
                assert un._read_auth(None) == (KEY_B, default_url)
                assert au._read_auth_config_defaults()[1] == default_url
        finally:
            ak.set_session_key_override(None)
            lazy_vae.destroy()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
