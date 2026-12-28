"""Unit and mutation tests for Track 9A ComfyUI #97 VRAM telemetry & zero-side-effect fallback."""
from __future__ import annotations

import asyncio
import collections
import ctypes
import importlib
import json
import sys
import types
import weakref
from pathlib import Path
from unittest import mock

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(PLUGIN_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT / "tests"))

from _banned_terms import term_hits  # noqa: E402
from qf_internal.capi import constants as capi_const  # noqa: E402
from qf_internal.capi import runtime_state as rs  # noqa: E402
from qf_internal.capi import structs as cs  # noqa: E402
from qf_internal.introspection import engine_query as eq  # noqa: E402
from qf_internal.introspection import telemetry as tel  # noqa: E402
from qf_internal.nodes import unload_node as unode  # noqa: E402
from qf_internal.runtime_policy import _engine_facade as qfe  # noqa: E402
from qf_internal.runtime_policy import handle as hd  # noqa: E402


class _FakeCDLL(ctypes.CDLL):
    """Simulates ctypes.CDLL: isinstance(..., CDLL) is True and missing symbols raise AttributeError."""

    def __init__(self, symbols: dict[str, object]) -> None:
        self._symbols = dict(symbols)

    def __getattr__(self, name: str) -> object:
        if name in self._symbols:
            return self._symbols[name]
        raise AttributeError(f"undefined symbol: {name}")


class _DummyHandle:
    def __init__(
        self,
        *,
        device_id: int = 0,
        arch: str = "minimax_h3",
        retiring: bool = False,
        destroying: bool = False,
        closed: bool = False,
        active_calls: int = 0,
    ) -> None:
        self.device_id = device_id
        self.arch = arch
        self._retire_when_idle = retiring
        self._destroying = destroying
        self._closed = closed
        self._active_native_calls = active_calls
        self.resident_calls = 0

    def resident_vram_bytes(self) -> int:
        self.resident_calls += 1
        raise AssertionError("telemetry fallback must never call resident_vram_bytes()")


def _c_val(v: object) -> int:
    return int(v.value) if hasattr(v, "value") else int(v)


def _write_c_json(payload: dict[str, object], buf: object, cap: object, out_len_ptr: object) -> int:
    cap_i = _c_val(cap)
    raw = json.dumps(payload).encode("utf-8") + b"\x00"
    out_len_ptr._obj.value = len(raw)
    if buf is None or cap_i < len(raw):
        if buf is not None and cap_i > 0:
            buf[0] = b"\x00"
        return capi_const.QF_ERR_BUFFER_TOO_SMALL
    ctypes.memmove(buf, raw, len(raw))
    return 0


def _make_95_96_symbols() -> dict[str, object]:
    def fn95(path_b, hint_b, buf, cap, out_len_ptr):
        return _write_c_json({"arch": "minimax_h3", "path": path_b.decode("utf-8")}, buf, cap, out_len_ptr)

    def fn96(arch_b, sm_i, buf, cap, out_len_ptr):
        return _write_c_json({"arch": arch_b.decode("utf-8"), "sm": _c_val(sm_i)}, buf, cap, out_len_ptr)

    return {
        "qf_probe_checkpoint_capabilities_json": fn95,
        "qf_query_model_runtime_policy_json": fn96,
    }


def test_optional_introspection_group_stays_isolated_from_97() -> None:
    names = [name for name, _, _ in capi_const._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES]
    assert names == [
        "qf_probe_checkpoint_capabilities_json",
        "qf_query_model_runtime_policy_json",
    ]
    tel_names = [name for name, _, _ in capi_const._OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES]
    assert tel_names == ["qf_get_vram_telemetry_json"]


def test_v030_compat_preserves_95_and_96_cdll_like(tmp_path: Path) -> None:
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"")
    lib96 = _FakeCDLL(_make_95_96_symbols())

    assert eq.bind_optional_introspection(lib96) is True
    assert eq.has_introspection_capi(lib96) is True
    assert getattr(lib96, "_qf_has_introspection_capi") is True
    assert eq.probe_checkpoint_capabilities_json(lib96, str(ckpt), use_cache=False)["arch"] == "minimax_h3"
    assert eq.query_model_runtime_policy_json(lib96, "minimax_h3", 89, use_cache=False)["sm"] == 89

    # #97 is absent on v0.0.30 96-symbol engine -> independent flag False & graceful fallback.
    assert tel.bind_optional_vram_telemetry(lib96) is False
    assert tel.has_vram_telemetry_capi(lib96) is False
    assert getattr(lib96, "_qf_has_vram_telemetry_api") is False
    snap = tel.get_vram_telemetry(lib=lib96)
    assert snap["telemetry_source"] == "python_fallback"
    assert snap["schema_version"] == 1

    # #95/#96 remain 100% functional after #97 probe fails.
    assert eq.has_introspection_capi(lib96) is True
    assert eq.query_model_runtime_policy_json(lib96, "minimax_h3", 120, use_cache=False)["sm"] == 120


def test_mutation_m9a4_putting_97_into_introspection_group_breaks_v030(tmp_path: Path) -> None:
    """M-9A-4: merging #97 into _OPTIONAL_INTROSPECTION_CAPI_SIGNATURES breaks v0.0.30 #95/#96."""
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"")
    lib96_mut = _FakeCDLL(_make_95_96_symbols())
    merged = (
        capi_const._OPTIONAL_INTROSPECTION_CAPI_SIGNATURES
        + capi_const._OPTIONAL_VRAM_TELEMETRY_CAPI_SIGNATURES
    )
    with mock.patch.object(eq, "_OPTIONAL_INTROSPECTION_CAPI_SIGNATURES", merged):
        assert eq.bind_optional_introspection(lib96_mut) is False
        assert eq.has_introspection_capi(lib96_mut) is False
        assert getattr(lib96_mut, "_qf_has_introspection_capi") is False
        assert eq.probe_checkpoint_capabilities_json(lib96_mut, str(ckpt), use_cache=False)["arch"] == "minimax_h3"


def test_capi_97_fresh_no_cache_and_bounded_resize_retries() -> None:
    seq = [111, 222]
    calls: list[tuple[int, int]] = []

    def fn_fresh(dev_i, buf, cap, out_len_ptr):
        calls.append((_c_val(dev_i), _c_val(cap)))
        val = seq[len(calls) - 1]
        return _write_c_json({"schema_version": 1, "devices": [], "components": [], "seq": val}, buf, cap, out_len_ptr)

    lib = _FakeCDLL({"qf_get_vram_telemetry_json": fn_fresh})
    r1 = tel.get_vram_telemetry(device_id=0, lib=lib)
    r2 = tel.get_vram_telemetry(device_id=0, lib=lib)
    assert r1["telemetry_source"] == "engine_capi_97"
    assert r1["seq"] == 111
    assert r2["seq"] == 222
    assert calls == [(0, 32768), (0, 32768)]

    # Retry succeeds on exact 4th retry (5 total calls); verify growth formula max(out_len+4096, cap*2).
    caps_seen: list[int] = []
    retry_needs = [40000, 80000, 150000, 300000]

    def fn_retry4(dev_i, buf, cap, out_len_ptr):
        del dev_i
        caps_seen.append(_c_val(cap))
        idx = len(caps_seen) - 1
        if idx < 4:
            out_len_ptr._obj.value = retry_needs[idx]
            return capi_const.QF_ERR_BUFFER_TOO_SMALL
        return _write_c_json({"schema_version": 1, "ok_on_retry": 4, "components": []}, buf, cap, out_len_ptr)

    lib_r4 = _FakeCDLL({"qf_get_vram_telemetry_json": fn_retry4})
    res_r4 = tel.get_vram_telemetry(lib=lib_r4)
    assert res_r4["ok_on_retry"] == 4
    assert caps_seen == [32768, 65536, 131072, 262144, 524288]

    # 5th retry still too small -> fails closed with RuntimeError(qf_status=10).
    calls_r5 = 0

    def fn_retry5(dev_i, buf, cap, out_len_ptr):
        nonlocal calls_r5
        del dev_i, buf, cap
        calls_r5 += 1
        out_len_ptr._obj.value = 40000
        return capi_const.QF_ERR_BUFFER_TOO_SMALL

    lib_r5 = _FakeCDLL({"qf_get_vram_telemetry_json": fn_retry5})
    with pytest.raises(RuntimeError, match="4 buffer resize retries") as exc_info:
        tel.get_vram_telemetry(lib=lib_r5)
    assert exc_info.value.qf_status == capi_const.QF_ERR_BUFFER_TOO_SMALL
    assert calls_r5 == 5

    # Payload > 1 MiB rejected immediately on first response without allocating > 1 MiB.
    calls_big = 0

    def fn_big(dev_i, buf, cap, out_len_ptr):
        nonlocal calls_big
        del dev_i, buf, cap
        calls_big += 1
        out_len_ptr._obj.value = (1 << 20) + 1
        return capi_const.QF_ERR_BUFFER_TOO_SMALL

    lib_big = _FakeCDLL({"qf_get_vram_telemetry_json": fn_big})
    with pytest.raises(RuntimeError, match="1 MiB"):
        tel.get_vram_telemetry(lib=lib_big)
    assert calls_big == 1

    # Non-zero non-10 status raises RuntimeError.
    def fn_err(dev_i, buf, cap, out_len_ptr):
        del dev_i, buf, cap, out_len_ptr
        return 4

    lib_err = _FakeCDLL({"qf_get_vram_telemetry_json": fn_err, "qf_last_error": lambda: b"boom"})
    with pytest.raises(RuntimeError, match="boom"):
        tel.get_vram_telemetry(lib=lib_err)


def test_fallback_zero_side_effect_no_drain_no_load_no_cuda_init() -> None:
    destroy_calls: list[int] = []
    fake_destroy_lib = types.SimpleNamespace(qf_xfm_destroy=lambda ptr: destroy_calls.append(int(ptr.value)))
    cs._DEFERRED_RAW_C_DESTROYS.clear()
    cs._DEFERRED_RAW_C_DESTROYS.append((fake_destroy_lib, "qf_xfm_destroy", 0xCAFE))

    live_xfm = _DummyHandle(device_id=1, arch="minimax_h3", active_calls=1)
    retiring_vae = _DummyHandle(device_id=1, arch="vae", retiring=True)

    # Inject uninitialized fake torch to assert CUDA init/query APIs are never touched.
    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        mem_get_info=lambda *_a: (_ for _ in ()).throw(AssertionError("mem_get_info called while uninitialized")),
        device_count=lambda: (_ for _ in ()).throw(AssertionError("device_count called while uninitialized")),
        is_available=lambda: (_ for _ in ()).throw(AssertionError("is_available called while uninitialized")),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)

    # Inject fake clip holder registry without importing qf_internal.clip.
    clip_mod = types.ModuleType("qf_internal.clip.probe_config")
    clip_mod._LIVE_CLIP_HOLDERS = weakref.WeakSet()
    clip_mod._LIVE_CLIP_HOLDERS_LOCK = hd._LIVE_XFM_HANDLES_LOCK
    live_clip = _DummyHandle(device_id=1, arch="clip", closed=False)
    clip_mod._LIVE_CLIP_HOLDERS.add(live_clip)

    # Ensure 260 handles on GPU 0 do not starve 2 handles on GPU 1.
    gpu0_handles = [_DummyHandle(device_id=0) for _ in range(260)]

    with (
        mock.patch.object(rs, "_LIB", None),
        mock.patch.dict(sys.modules, {"torch": fake_torch, "qf_internal.clip.probe_config": clip_mod}),
        mock.patch.object(hd, "_LIVE_XFM_HANDLES", weakref.WeakSet([live_xfm, *gpu0_handles])),
        mock.patch.object(hd, "_LIVE_VAE_HANDLES", weakref.WeakSet([retiring_vae])),
        mock.patch.object(qfe, "load_lib", side_effect=AssertionError("load_lib must never be called")),
    ):
        snap_gpu1 = tel.get_vram_telemetry(device_id=1)
        assert snap_gpu1["telemetry_source"] == "python_fallback"
        assert snap_gpu1["cuda_initialized"] is False
        assert snap_gpu1["devices"] == []
        assert snap_gpu1["truncated"] is False
        assert len(snap_gpu1["components"]) == 2
        assert all(c["resident_vram_bytes"] == 0 for c in snap_gpu1["components"])
        assert live_xfm.resident_calls == 0
        assert live_clip.resident_calls == 0
        assert destroy_calls == []
        assert len(cs._DEFERRED_RAW_C_DESTROYS) == 1

        snap_all = tel.get_vram_telemetry(device_id=-1)
        assert len(snap_all["components"]) == 256
        assert snap_all["truncated"] is True
        assert destroy_calls == []
        assert len(cs._DEFERRED_RAW_C_DESTROYS) == 1

    cs._DEFERRED_RAW_C_DESTROYS.clear()


def test_mutation_m9a5_non_readonly_live_handles_drains_destroys() -> None:
    """M-9A-5: calling live_xfm_handles()/live_vae_handles() drains deferred destroys; *_readonly does not."""
    destroy_calls: list[int] = []
    fake_destroy_lib = types.SimpleNamespace(qf_xfm_destroy=lambda ptr: destroy_calls.append(int(ptr.value)))
    cs._DEFERRED_RAW_C_DESTROYS.clear()
    cs._DEFERRED_RAW_C_DESTROYS.append((fake_destroy_lib, "qf_xfm_destroy", 0xBEEF))

    hd.live_xfm_handles_readonly()
    hd.live_vae_handles_readonly()
    assert destroy_calls == []
    assert len(cs._DEFERRED_RAW_C_DESTROYS) == 1

    # Mutation arm: switching to non-readonly helper drains the deferred queue immediately.
    hd.live_xfm_handles()
    assert destroy_calls == [0xBEEF]
    assert len(cs._DEFERRED_RAW_C_DESTROYS) == 0


def test_http_route_telemetry_200_400_503_and_headers() -> None:
    aiohttp_web = pytest.importorskip("aiohttp.web")
    del aiohttp_web

    class _FakeRoutes:
        def __init__(self) -> None:
            self.handlers: dict[tuple[str, str], object] = {}

        def get(self, path: str):
            def _reg(fn):
                self.handlers[("GET", path)] = fn
                return fn
            return _reg

    class _FakeReq:
        def __init__(self, query: dict[str, str]) -> None:
            self.query = query

    routes = _FakeRoutes()
    lib_state = {"lib": None}
    tel.register_telemetry_route(routes, lib_getter=lambda: lib_state["lib"])
    handler = routes.handlers[("GET", "/quantfunc/telemetry")]

    async def _run() -> None:
        for q in (
            {},
            {"device_id": "-1"},
            {"device_id": "0"},
            {"device_id": "2147483647"},
            {"format": "json"},
            {"format": "summary", "device_id": "0"},
        ):
            resp = await handler(_FakeReq(q))
            assert resp.status == 200, q
            assert resp.headers.get("Cache-Control") == "no-store"
            body = json.loads(resp.text)
            assert body["schema_version"] == 1
            if q.get("format") == "summary":
                assert "component_count" in body

        for bad_q in (
            {"device_id": "True"},
            {"device_id": "false"},
            {"device_id": "-2"},
            {"device_id": "2147483648"},
            {"device_id": "0.5"},
            {"device_id": "abc"},
            {"format": "xml"},
        ):
            resp = await handler(_FakeReq(bad_q))
            assert resp.status == 400, bad_q
            assert resp.headers.get("Cache-Control") == "no-store"

        def _always_small(dev_i, buf, cap, out_len_ptr):
            del dev_i, buf, cap
            out_len_ptr._obj.value = (1 << 20) + 10
            return capi_const.QF_ERR_BUFFER_TOO_SMALL

        lib_state["lib"] = _FakeCDLL({"qf_get_vram_telemetry_json": _always_small})
        resp = await handler(_FakeReq({}))
        assert resp.status == 503
        assert resp.headers.get("Cache-Control") == "no-store"

    asyncio.run(_run())


def test_unload_node_telemetry_isolation_and_1tuple_contract() -> None:
    assert unode.QuantFuncUnloadVRAM.RETURN_TYPES == (unode._ANY_TYPE,)
    assert unode.QuantFuncUnloadVRAM.FUNCTION == "unload"
    node = unode.QuantFuncUnloadVRAM()
    sentinel = object()
    calls: list[tuple[str, str]] = []

    def _fake_unload(*, mode, target, any_val=None, model=None, vae=None, clip=None):
        del any_val, model, vae, clip
        calls.append((mode, target))
        return 12345

    with mock.patch.object(unode, "unload_quantfunc_vram", side_effect=_fake_unload):
        for mode in unode.VALID_UNLOAD_MODES:
            for target in unode.VALID_UNLOAD_TARGETS:
                # Normal path
                out = node.unload(mode=mode, target=target, any=sentinel)
                assert isinstance(out, tuple) and len(out) == 1 and out[0] is sentinel
                rec = tel.get_last_unload_telemetry()
                assert rec is not None and rec["mode"] == mode and rec["target"] == target and rec["freed_bytes"] == 12345

                # Pre/post telemetry failures must be completely isolated
                with mock.patch.object(qfe, "get_vram_telemetry", side_effect=RuntimeError("boom")):
                    out2 = node.unload(mode=mode, target=target, any=sentinel)
                    assert isinstance(out2, tuple) and len(out2) == 1 and out2[0] is sentinel

    assert len(calls) == 2 * len(unode.VALID_UNLOAD_MODES) * len(unode.VALID_UNLOAD_TARGETS)


def test_no_opsec_terms_in_telemetry_outputs_and_source() -> None:
    snap = tel.get_vram_telemetry(lib=None)
    summary = tel.format_vram_telemetry_summary(snap)
    for obj in (snap, summary):
        blob = json.dumps(obj)
        assert "slot28" not in blob.lower()
        assert "is_sealed_envelope" not in blob.lower()
        assert term_hits(blob) == []

    src = (PLUGIN_ROOT / "qf_internal" / "introspection" / "telemetry.py").read_text(encoding="utf-8")
    assert "slot28" not in src.lower()
    assert "is_sealed_envelope" not in src.lower()
    assert term_hits(src) == []


def test_sweep_untracked_and_unload_preserve_small_cpu_caches_standalone() -> None:
    import contextlib

    scope_active = {"on": False}
    calls: list[tuple[bool | None, bool]] = []

    @contextlib.contextmanager
    def _fake_scope():
        prev = scope_active["on"]
        scope_active["on"] = True
        try:
            yield
        finally:
            scope_active["on"] = prev

    class _FakeClipHolder:
        def resident_vram_bytes(self, non_blocking: bool = True) -> int:
            del non_blocking
            return 1024

        def retire_for_full_unload(self, *, non_blocking: bool = False, preserve_caches: bool | None = None) -> bool:
            del non_blocking
            calls.append((preserve_caches, scope_active["on"]))
            return True

    holder = _FakeClipHolder()
    fake_fc = types.SimpleNamespace(
        live_clip_holders=lambda: [holder],
        soft_unload_all_preserve_scope=_fake_scope,
    )
    with (
        mock.patch.object(unode, "_loaded_submodule", side_effect=lambda name: fake_fc if name == "qf_fast_clip" else None),
        mock.patch.object(hd, "live_vae_handles_readonly", return_value=[]),
        mock.patch.object(hd, "live_xfm_handles_readonly", return_value=[]),
        mock.patch.object(qfe, "live_vae_handles", return_value=[]),
        mock.patch.object(qfe, "live_xfm_handles", return_value=[]),
    ):
        # Standalone True enters soft scope
        unode.sweep_untracked_native_for_unload_all(preserve_small_cpu_caches=True)
        # Explicit False forces preserve_caches=False even inside an outer soft scope
        with _fake_scope():
            unode.sweep_untracked_native_for_unload_all(preserve_small_cpu_caches=False)
        # None inherits caller scope
        with _fake_scope():
            unode.sweep_untracked_native_for_unload_all()

    assert calls == [(None, True), (False, True), (None, True)]

    captured_ctxs: list[object] = []
    isolated_mm = types.SimpleNamespace(
        current_loaded_models=[],
        unload_all_models=lambda: None,
        soft_empty_cache=lambda: None,
    )
    isolated_comfy = types.ModuleType("comfy")
    isolated_comfy.model_management = isolated_mm
    with (
        mock.patch.dict(sys.modules, {"comfy": isolated_comfy, "comfy.model_management": isolated_mm}),
        mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "offload_all_vram", side_effect=lambda c: captured_ctxs.append(c) or 0),
        mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "release_all_caches", side_effect=lambda c: captured_ctxs.append(c) or 0),
        mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "list_lazy_wrapper_providers", return_value=[]),
        mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "list_handle_providers", return_value=[]),
        mock.patch.object(unode, "_loaded_submodule", return_value=None),
    ):
        unode.unload_quantfunc_vram(mode="offload_to_ram", target="all")
        unode.unload_quantfunc_vram(mode="release_all", target="all")

    assert [bool(c.preserve_small_cpu_caches) for c in captured_ctxs] == [True, False]


def test_host_ram_windows_cgroup_v2_and_vsr_classification(tmp_path: Path) -> None:
    # 1. VSR & upscaler classification by arch/module (never mislabeled as "dit")
    assert tel._classify_fallback_component_kind(_DummyHandle(arch="seedvr2")) == "vsr"
    assert tel._classify_fallback_component_kind(_DummyHandle(arch="flashvsr_v1")) == "vsr"
    assert tel._classify_fallback_component_kind(_DummyHandle(arch="h3_latent_upscaler")) == "upscaler"
    vsr_mod_cls = type("_OpaqueEngine", (), {"__module__": "qf_internal.vsr.relayvsr"})
    assert tel._classify_fallback_component_kind(vsr_mod_cls()) == "vsr"
    assert tel._classify_fallback_component_kind(_DummyHandle(arch="minimax_h3")) == "dit"
    info_handle = types.SimpleNamespace(device_id=0, info=types.SimpleNamespace(arch="kandinsky_vsr"))
    assert tel._read_handle_arch_id(info_handle) == "kandinsky_vsr"
    assert tel._classify_fallback_component_kind(info_handle) == "vsr"
    # Dead attribute names are ignored
    dead_handle = types.SimpleNamespace(model_arch="seedvr2", _last_resident_vram_bytes=99999)
    assert tel._read_handle_arch_id(dead_handle) == ""

    # 2. Windows GlobalMemoryStatusEx mock
    def _fake_gmse(stat_ptr):
        st = stat_ptr._obj
        assert st.dwLength == ctypes.sizeof(type(st))
        st.ullTotalPhys = 32 << 30
        st.ullAvailPhys = 14 << 30
        st.ullAvailPageFile = 9 << 30
        return 1

    fake_windll = types.SimpleNamespace(kernel32=types.SimpleNamespace(GlobalMemoryStatusEx=_fake_gmse))
    with (
        mock.patch.object(sys, "platform", "win32"),
        mock.patch.object(ctypes, "windll", fake_windll, create=True),
    ):
        win_ram = tel._read_host_ram_readonly()
    assert win_ram["total_bytes"] == 32 << 30
    assert win_ram["available_bytes"] == 14 << 30
    assert win_ram["commit_available_bytes"] == 9 << 30
    assert win_ram["has_commit_cap"] is True
    assert win_ram["effective_available_bytes"] == 9 << 30
    assert win_ram["cgroup_capped"] is False

    # 3. Linux cgroup v2 capped & uncapped mocks
    cg_max = tmp_path / "memory.max"
    cg_cur = tmp_path / "memory.current"
    cg_max.write_text(str(8 << 30), encoding="ascii")
    cg_cur.write_text(str(6 << 30), encoding="ascii")
    capped, avail = tel._read_cgroup_v2_ram_cap_readonly(str(cg_max), str(cg_cur))
    assert capped is True and avail == 2 << 30

    with (
        mock.patch.object(sys, "platform", "linux"),
        mock.patch.object(tel, "_read_cgroup_v2_ram_cap_readonly", return_value=(True, 2 << 30)),
    ):
        lin_ram = tel._read_host_ram_readonly()
    assert lin_ram["cgroup_capped"] is True
    assert lin_ram["effective_available_bytes"] is not None
    assert lin_ram["effective_available_bytes"] <= 2 << 30

    cg_max.write_text("max\n", encoding="ascii")
    assert tel._read_cgroup_v2_ram_cap_readonly(str(cg_max), str(cg_cur)) == (False, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
