"""Track 8D-4 tests: 21/22 QuantFuncSaveVideo workflows, FastVAE uint8 color_space, shared L1 surgical yield."""
from __future__ import annotations

import ctypes
import inspect
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qf_internal.runtime_policy import handle as hd  # noqa: E402
from qf_internal.vae import fast_vae_core as fvc  # noqa: E402
from qf_internal.vsr import execute_step as es  # noqa: E402
from qf_internal.vsr import kandinsky_sr as ksr  # noqa: E402

_GIB = 1 << 30


class _FakeEng:
    def __init__(self, resident: int = 10 * _GIB):
        self.resident = resident
        self.calls: list[int] = []

    def resident_vram_bytes(self):
        return self.resident

    def unload_vram(self, req: int):
        self.calls.append(int(req))
        freed = min(int(req), self.resident)
        self.resident -= freed
        return freed


class _FakeLm:
    def __init__(self, model, dev=None):
        self.model = model
        self.device = dev if dev is not None else torch.device("cuda", 0)
        self.currently_used = False


def _fake_torch(free_box: list[int], total: int = 12 * _GIB):
    return SimpleNamespace(
        device=torch.device,
        cuda=SimpleNamespace(
            mem_get_info=lambda _d=None: (free_box[0], total),
            is_available=lambda: True,
            empty_cache=lambda: None,
        ),
    )


def test_22_of_22_video_workflows_use_quantfunc_save_video_with_matching_fps():
    wf_dir = _REPO_ROOT / "example_workflows"
    migrated = []
    stock_kept = []
    for p in sorted(wf_dir.glob("*.json")):
        raw = p.read_text(encoding="utf-8")
        assert "QuantFuncQuantFuncSaveVideo" not in raw, p.name
        doc = json.loads(raw)
        nodes = {n["id"]: n for n in doc.get("nodes", [])}
        links = {l[0]: l for l in doc.get("links", [])}
        qf_svs = [n for n in doc.get("nodes", []) if n.get("type") == "QuantFuncSaveVideo"]
        st_svs = [n for n in doc.get("nodes", []) if n.get("type") == "SaveVideo"]
        if qf_svs:
            assert not st_svs, f"{p.name} mixes SaveVideo and QuantFuncSaveVideo"
            migrated.append(p.name)
            for n in qf_svs:
                vid_in = next(i for i in n["inputs"] if i["name"] == "video")
                src = nodes[links[vid_in["link"]][1]]
                exp_fps = float(src["widgets_values"][0]) if src.get("type") == "CreateVideo" else 24.0
                assert n["widgets_values"][4] == exp_fps, (p.name, n["id"], n["widgets_values"], exp_fps)
                assert n["widgets_values_named"]["fps"] == exp_fps
                assert n["widgets_values_named"]["filename_prefix"] == n["widgets_values"][0]
                assert n["properties"]["Node name for S&R"] == "QuantFuncSaveVideo"
        elif st_svs:
            stock_kept.append(p.name)

    assert len(migrated) == 22, f"Expected 22 migrated video workflows, got {len(migrated)}: {migrated}"
    assert stock_kept == [], f"Unexpected stock SaveVideo workflows remaining: {stock_kept}"


def test_fast_vae_core_uint8_color_space_pairing_and_mutation():
    spec_c = fvc._capi_spec()
    recorded = []

    class _FakeQf:
        def decode(self, params):
            recorded.append((int(params.out_dtype), int(params.color_space)))
            if int(params.out_dtype) == int(fvc.qfe._QF_DTYPE_UINT8):
                buf = (ctypes.c_uint8 * params.pixels_out_capacity).from_address(params.pixels_out)
                buf[0] = 200
            else:
                buf = (ctypes.c_float * (params.pixels_out_capacity // 4)).from_address(params.pixels_out)
                buf[0] = 0.5

    class _StubFastVae(fvc._QuantFuncFastVaeModel):
        def __init__(self):
            fvc.nn.Module.__init__(self)
            self._qf = _FakeQf()
            self._qf_patchers = ()
            self.family = "wan_causal_3d"
            self.compute_dtype = torch.float32
            self.attention_mode = "auto"
            self.sparse_attention = "auto"

        def _pin_device_id(self, _p=None):
            return 0

        def _validate_latent(self, _z):
            return None

        def decode_output_shape(self, z_shape, layout_bthwc=False):
            b, _c, t, h, w = z_shape
            return (b, t, h * 8, w * 8, 3) if layout_bthwc else (b, 3, t, h * 8, w * 8)

        def _reclaim_vram_for_op(self, *_a, **_kw):
            return None

    vae = _StubFastVae()
    z = torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32)

    # 1. Default FP32 stays color_rgb_01
    out_f32 = vae._decode_native_impl(z, output_device=torch.device("cpu"))
    assert out_f32.dtype == torch.float32
    assert recorded[-1] == (int(fvc.qfe.QF_DTYPE_FP32), int(spec_c.color_rgb_01))

    # 2. Explicit uint8 direct write sends QF_DTYPE_UINT8 + color_rgb_u8
    out_u8 = vae._decode_native_impl(z, output_device=torch.device("cpu"), output_dtype=torch.uint8)
    assert out_u8.dtype == torch.uint8 and int(out_u8.reshape(-1)[0].item()) == 200
    assert recorded[-1] == (int(fvc.qfe._QF_DTYPE_UINT8), int(spec_c.color_rgb_u8))

    # 3. Non-direct fallback scales [0,1] -> [0,255] rounded (0.5 -> 128)
    nc_buf = torch.empty((1, 1, 16, 16, 6), dtype=torch.uint8)[..., ::2]
    out_fb = vae._decode_native_impl(z, output_buffer=nc_buf, layout_bthwc=True)
    assert out_fb.dtype == torch.uint8 and int(out_fb.reshape(-1)[0].item()) == 128
    assert recorded[-1] == (int(fvc.qfe.QF_DTYPE_FP32), int(spec_c.color_rgb_01))

    # 4. Mutation arm: reverting color_rgb_u8 back to color_rgb_01 turns uint8 check RED
    raw_fn = inspect.unwrap(fvc._QuantFuncFastVaeModel._decode_native_impl)
    src = textwrap.dedent(inspect.getsource(raw_fn))
    target = "color_space=int(spec_c.color_rgb_u8 if write_buf.dtype == torch.uint8 else spec_c.color_rgb_01),"
    assert target in src
    ns = dict(fvc.__dict__)
    exec(compile(src.replace(target, "color_space=int(spec_c.color_rgb_01),", 1), "<mut:fvc>", "exec"), ns)
    recorded.clear()
    ns["_decode_native_impl"](vae, z, output_device=torch.device("cpu"), output_dtype=torch.uint8)
    with pytest.raises(AssertionError):
        assert recorded[-1][1] == int(spec_c.color_rgb_u8)

    # 5. Mutation arm: reverting non-direct uint8 rounding/scaling branch turns 0.5 -> 128 RED
    target_fb = "src_out = (src_out.float().clamp(0.0, 1.0) * 255.0).round().to(device=output_buffer.device, dtype=torch.uint8)"
    assert target_fb in src
    ns_fb = dict(fvc.__dict__)
    exec(
        compile(
            src.replace(target_fb, "src_out = src_out.to(device=output_buffer.device, dtype=output_buffer.dtype)", 1),
            "<mut:fvc_fb>",
            "exec",
        ),
        ns_fb,
    )
    nc_mut = torch.empty((1, 1, 16, 16, 6), dtype=torch.uint8)[..., ::2]
    out_mut = ns_fb["_decode_native_impl"](vae, z, output_buffer=nc_mut, layout_bthwc=True)
    with pytest.raises(AssertionError):
        assert int(out_mut.reshape(-1)[0].item()) == 128


def test_shared_surgical_yield_auto_discovery_full_evict_and_keep_mutation():
    eng_dit = _FakeEng(10 * _GIB)
    eng_self = _FakeEng(4 * _GIB)
    p_dit = SimpleNamespace(model=SimpleNamespace(_qf=eng_dit, _qf_evicted_since_last_session=False, _qf_pending_warm_bytes=2 * _GIB))
    p_self = SimpleNamespace(model=SimpleNamespace(_qf=eng_self))
    fake_cmm = SimpleNamespace(
        current_loaded_models=[_FakeLm(p_dit), _FakeLm(p_self)],
        soft_empty_cache=mock.MagicMock(),
    )
    free_box = [1 * _GIB]

    # Auto-discovers idle DiT from current_loaded_models while keeping p_self protected
    with mock.patch.object(hd, "_get_comfy_model_management", return_value=fake_cmm):
        freed = hd.surgical_yield_native_vram(
            2 * _GIB, 0, target_patchers=None, keep_patchers=(p_self,), torch_mod=_fake_torch(free_box)
        )
    assert freed == 1 * _GIB
    assert eng_dit.calls == [1 * _GIB]
    assert eng_self.calls == []
    assert p_dit.model._qf_evicted_since_last_session is True
    assert p_dit.model._qf_pending_warm_bytes == 1 * _GIB
    assert fake_cmm.soft_empty_cache.called

    # full_evict=True bypasses max_yield_bytes & resident_frac caps and passes QF_UINT64_MAX
    eng_full = _FakeEng(6 * _GIB)
    hd.surgical_yield_native_vram(
        0, 0, target_patchers=(eng_full,), full_evict=True, torch_mod=_fake_torch([1 * _GIB])
    )
    assert eng_full.calls == [hd._cs.QF_UINT64_MAX]

    # Negative device int / CPU are safe no-ops
    assert hd.surgical_yield_native_vram(2 * _GIB, -1, target_patchers=(eng_full,), torch_mod=_fake_torch([0])) == 0
    assert hd.surgical_yield_native_vram(2 * _GIB, torch.device("cpu"), target_patchers=(eng_full,), torch_mod=_fake_torch([0])) == 0

    # Explicit smaller max_yield_bytes (100 MiB and 0) must NOT inflate to 256 MiB default min_yield_bytes
    _MIB = 1 << 20
    eng_cap = _FakeEng(4 * _GIB)
    freed_100 = hd.surgical_yield_native_vram(
        2 * _GIB, 0, target_patchers=(eng_cap,), max_yield_bytes=100 * _MIB, torch_mod=_fake_torch([1 * _GIB])
    )
    assert freed_100 == 100 * _MIB and eng_cap.calls == [100 * _MIB]
    freed_0 = hd.surgical_yield_native_vram(
        2 * _GIB, 0, target_patchers=(eng_cap,), max_yield_bytes=0, torch_mod=_fake_torch([1 * _GIB])
    )
    assert freed_0 == 0 and eng_cap.calls == [100 * _MIB]

    # resident_frac=None allows yielding up to max_yield_bytes even on small resident models
    eng_nof = _FakeEng(400 * _MIB)
    freed_nof = hd.surgical_yield_native_vram(
        2 * _GIB, 0, target_patchers=(eng_nof,), resident_frac=None, torch_mod=_fake_torch([1 * _GIB])
    )
    assert freed_nof == 400 * _MIB and eng_nof.calls == [1 * _GIB]

    # full_evict=True skips handle when end_session_if_open returns (True, False)
    eng_stuck = _FakeEng(4 * _GIB)
    eng_stuck.end_session_if_open = lambda: (True, False)
    assert hd.surgical_yield_native_vram(
        0, 0, target_patchers=(eng_stuck,), full_evict=True, torch_mod=_fake_torch([1 * _GIB])
    ) == 0
    assert eng_stuck.calls == []

    # Mutation arm: dropping keep_objs exclusion wrongly unloads p_self
    src = textwrap.dedent(inspect.getsource(hd.surgical_yield_native_vram))
    target = "        keep_objs = _normalize_keep_patchers(keep_patchers) + _snapshot_active_stage_patchers()"
    assert target in src
    ns = dict(hd.surgical_yield_native_vram.__globals__)
    exec(compile(src.replace(target, "        keep_objs = ()", 1), "<mut:hd_keep>", "exec"), ns)
    eng_s2 = _FakeEng(4 * _GIB)
    p_s2 = SimpleNamespace(model=SimpleNamespace(_qf=eng_s2))
    cmm2 = SimpleNamespace(current_loaded_models=[_FakeLm(p_s2)], soft_empty_cache=lambda: None)
    ns["_get_comfy_model_management"] = lambda: cmm2
    ns["surgical_yield_native_vram"](
        2 * _GIB, 0, target_patchers=None, keep_patchers=(p_s2,), torch_mod=_fake_torch([1 * _GIB])
    )
    with pytest.raises(AssertionError):
        assert eng_s2.calls == []


def test_kandinsky_and_execute_step_surgical_yield_wiring():
    # Kandinsky SR yields idle upstream DiT FIRST; skips offloading sibling peer_ctx once threshold met
    free_box = [1 * _GIB]
    peer_ctx = SimpleNamespace(unload_vram=mock.MagicMock(return_value=0))
    seen_keep = []

    def _fake_yield(need, _dev, *, target_patchers=None, keep_patchers=None, torch_mod=None, **_kw):
        assert target_patchers is None
        seen_keep.append(tuple(keep_patchers or ()))
        free_box[0] = need
        return need

    with mock.patch.object(ksr._qfe, "surgical_yield_native_vram", side_effect=_fake_yield):
        ok = ksr._ensure_stage_cuda_headroom(
            None, peer_ctx=peer_ctx, peer_kind="xfm", device=torch.device("cuda", 0),
            min_bytes=512 << 20, torch_mod=_fake_torch(free_box),
        )
    assert ok is True
    assert seen_keep == [(peer_ctx,)]
    assert not peer_ctx.unload_vram.called

    # Kandinsky SR fallback: when surgical yield leaves free < threshold, falls through to _offload_peer_handle_best_effort
    free_box_low = [1 * _GIB]
    peer_ctx_fb = SimpleNamespace(unload_vram=mock.MagicMock(return_value=512 << 20))
    with mock.patch.object(ksr._qfe, "surgical_yield_native_vram", return_value=0):
        ok_fb = ksr._ensure_stage_cuda_headroom(
            None, peer_ctx=peer_ctx_fb, peer_kind="xfm", device=torch.device("cuda", 0),
            min_bytes=2 * _GIB, torch_mod=_fake_torch(free_box_low),
        )
    assert ok_fb is True
    assert peer_ctx_fb.unload_vram.called

    # execute_step.create_vsr_pipe_bundle calls surgical_yield_native_vram BEFORE QFEngineHandle.create
    create_order = []
    fake_lib = SimpleNamespace()
    with (
        mock.patch.object(es, "try_resolve_native_lib", return_value=fake_lib),
        mock.patch.object(es._vabi, "assert_vsr_engine_version", return_value=None),
        mock.patch.object(es._qfe, "_sync_native_auth_config", return_value=None),
        mock.patch.object(es._qfe, "surgical_yield_native_vram", side_effect=lambda need, dev, **_kw: create_order.append(("yield", int(need), int(dev))) or 0),
        mock.patch.object(es._qfe.QFEngineHandle, "create", side_effect=lambda *_a, **_kw: create_order.append(("create_xfm",)) or SimpleNamespace(device_id=0)),
        mock.patch.object(es, "_create_vsr_vae_handle", side_effect=lambda *_a, **_kw: create_order.append(("create_vae",)) or SimpleNamespace()),
        mock.patch.object(es, "validate_vae_create_config", side_effect=lambda cfg: cfg),
    ):
        es.create_vsr_pipe_bundle(
            family="seedvr2",
            manifest={},
            dit_path="/nonexistent/dit.st",
            vae_path="/nonexistent/vae.st",
            attention_backend="auto",
            offload_mode="auto",
            vram_budget_mb=0,
            api_key="qf_test",
        )
    assert [e[0] for e in create_order] == ["yield", "create_xfm", "create_vae"]
    assert create_order[0][1] >= 2 * _GIB

    # pssr.QuantFuncPSSRLoader calls surgical_yield_native_vram BEFORE QFEngineHandle.create
    from qf_internal.vsr import pssr as pssr_mod

    pssr_order = []
    pssr_manifest = {
        "pssr_config": {
            "vae_arch": "wan21_causal3d",
            "vae_latents_mean": [0.0],
            "vae_latents_std": [1.0],
        }
    }
    with (
        mock.patch.object(pssr_mod, "load_pssr_manifest", return_value=pssr_manifest),
        mock.patch.object(pssr_mod, "_resolve_model_file", side_effect=lambda n, *_a, **_kw: f"/nonexistent/{n}"),
        mock.patch.object(pssr_mod, "_validate_pssr_base_checkpoint", return_value={}),
        mock.patch.object(pssr_mod, "sniff_safetensors_header_safe", return_value={}),
        mock.patch.object(pssr_mod, "assert_pssr_engine_version", return_value=None),
        mock.patch.object(pssr_mod, "_resolve_pssr_lib", return_value=fake_lib),
        mock.patch.object(pssr_mod._qmg, "resolve_vsr_loader_parallel_config", return_value=(None, None, None)),
        mock.patch.object(pssr_mod, "_validate_pssr_parallel_config", return_value=(0, None)),
        mock.patch.object(pssr_mod._qf_vsr, "get_qfmp_module", return_value=SimpleNamespace(LOADER_API_KEY=SimpleNamespace(get=lambda: "qf_test"))),
        mock.patch.object(pssr_mod._qfe, "validate_create_config", side_effect=lambda c: c),
        mock.patch.object(pssr_mod._qfe, "_sync_native_auth_config", return_value=None),
        mock.patch.object(pssr_mod._qfe, "surgical_yield_native_vram", side_effect=lambda need, dev, **_kw: pssr_order.append(("yield", int(need), int(dev))) or 0),
        mock.patch.object(pssr_mod._qfe.QFEngineHandle, "create", side_effect=lambda *_a, **_kw: pssr_order.append(("create_xfm",)) or SimpleNamespace(device_id=0)),
        mock.patch.object(pssr_mod._qf_vsr, "_create_vsr_vae_handle", side_effect=lambda *_a, **_kw: pssr_order.append(("create_vae",)) or SimpleNamespace()),
        mock.patch.object(pssr_mod._qf_vsr, "validate_vae_create_config", side_effect=lambda c: c),
    ):
        pssr_mod.QuantFuncPSSRLoader().load(
            base_model="pssr.safetensors",
            draft_model="none",
            vae_name="vae.safetensors",
            empty_context_file="none",
        )
    assert [e[0] for e in pssr_order] == ["yield", "create_xfm", "create_vae"]
    assert pssr_order[0][1] >= 2 * _GIB

    # execute_step.run_tiled_upscale protects active pipe_bundle _xfm_ctx and _vae_ctx
    xfm_h = object()
    vae_h = object()
    seen_es = []
    with (
        mock.patch.object(es._qfe, "surgical_yield_native_vram", side_effect=lambda *a, **kw: seen_es.append(kw.get("keep_patchers")) or 0),
        mock.patch.object(es._vabi, "_probe_total_vram_bytes", return_value=12 * _GIB),
        mock.patch.object(es._vabi, "_probe_free_vram_bytes", return_value=1 * _GIB),
        mock.patch.object(es._vtp, "plan_vsr_tiles", return_value=(64, 64, [{"in_x0": 0, "in_y0": 0, "in_x1": 64, "in_y1": 64, "out_x0": 0, "out_y0": 0, "out_x1": 64, "out_y1": 64}])),
    ):
        class _FakeCudaRgb:
            shape = (1, 64, 64, 3)
            device = torch.device("cuda", 0)

            def __getitem__(self, _idx):
                return self

        es.run_tiled_upscale(
            _FakeCudaRgb(), 64, 64, scale_factor=1, align_multiple=8, tile_size=0, tile_overlap=0,
            vram_budget_bytes=8 * _GIB, bytes_per_out_px=16,
            tile_fn=lambda x, *_a: x,
            pipe_bundle={"_xfm_ctx": xfm_h, "_vae_ctx": vae_h},
            torch_mod=torch,
        )
    assert seen_es == [(xfm_h, vae_h)]


def test_openh3_behavioral_cache_hit_no_double_count_and_sync():
    import qf_internal.vsr.openh3_regen as ohr

    # Verify raw-fallback anchor stays intact for openh3_regenerate_test.py
    src = Path(ohr.__file__).read_text(encoding="utf-8")
    assert "unload_fn(xfm_ptr, _cabi.c_uint64(_qf_capi.QF_UINT64_MAX), _cabi.byref(freed_u64))" in src

    # Behavioral test: pre-upscaler surgical_yield excludes weights on _UPSCALER_CACHE hit
    fake_lib = SimpleNamespace(
        qf_xfm_session_begin=lambda *_a: 0,
        qf_xfm_step=lambda *_a: 0,
        qf_xfm_session_end=lambda *_a: 0,
        qf_default_upscaler_run_params=lambda: SimpleNamespace(),
        qf_upscaler_run=lambda *_a: 0,
    )
    up_path = "/tmp/openh3_up_test.safetensors"
    eng_model = _FakeEng(8 * _GIB)
    patcher = SimpleNamespace(model=SimpleNamespace(_qf=eng_model, _qf_evicted_since_last_session=False, _qf_pending_warm_bytes=1 * _GIB))
    seen_needs: list[int] = []

    class _AbortAfterAcquire(RuntimeError):
        pass

    def _run_acquire_probe(is_cached: bool):
        seen_needs.clear()
        cache_key = ohr._upscaler_cache_key(fake_lib, up_path, 0, 12288)
        with ohr._UPSCALER_CACHE_LOCK:
            ohr._UPSCALER_CACHE.clear()
            if is_cached:
                ohr._UPSCALER_CACHE[cache_key] = SimpleNamespace(handle=0x1)
        class _FakeLat:
            def __init__(self, t):
                self._t = t
                self.shape = t.shape
                self.dtype = t.dtype
                self.device = torch.device("cuda", 0)

            def to(self, *_a, **_kw):
                return self

            def contiguous(self):
                return self

            def __sub__(self, other):
                return self

            def __truediv__(self, other):
                return self

        try:
            with (
                mock.patch.object(ohr, "assert_openh3_regen_engine_version", return_value=None),
                mock.patch.object(ohr._qf_vsr, "_resolve_vsr_step_device", return_value=torch.device("cuda", 0)),
                mock.patch.object(ohr, "_query_effective_vram_bytes", return_value=12288 << 20),
                mock.patch.object(ohr, "_resolve_openh3_norm_stats", return_value=(0.0, 1.0)),
                mock.patch.object(ohr, "_acquire_upscaler_entry", side_effect=_AbortAfterAcquire()),
                mock.patch.object(ohr._qfe, "surgical_yield_native_vram", side_effect=lambda need, *_a, **_kw: seen_needs.append(int(need)) or 0),
            ):
                with pytest.raises(_AbortAfterAcquire):
                    ohr._execute_native_openh3_regenerate(
                        fake_lib,
                        xfm_ptr=0xBEEF,
                        model=patcher,
                        vid_lat=_FakeLat(torch.zeros((1, 4, 1, 8, 8), dtype=torch.float32)),
                        aud_lat=None,
                        positive=None,
                        vae=None,
                        geom={"lat_h": 16, "lat_w": 16, "pad_h": 0, "pad_w": 0, "t_lat": 1},
                        sigmas=[1.0, 0.0],
                        seed=0,
                        upscale_path=up_path,
                        upscale_method="bilinear",
                        sharpness=1,
                        sharp_path=None,
                        curve_path=None,
                        sharp_strength=0.0,
                        tile_mode="tiled",
                        latent_tile_size=128,
                        latent_tile_overlap=16,
                        video_cond_noise_aug=0.0,
                        hyperflow_endpoint_mode="off",
                        freeze_clean_audio=False,
                        primary_device=0,
                        set_roi_fn=lambda _r: None,
                        torch_mod=torch,
                    )
        finally:
            with ohr._UPSCALER_CACHE_LOCK:
                ohr._UPSCALER_CACHE.clear()
        return list(seen_needs)

    cold_needs = _run_acquire_probe(is_cached=False)
    hit_needs = _run_acquire_probe(is_cached=True)
    specs = ohr._regen_specs()
    assert cold_needs == [specs.upscaler_surgical_weight_bytes_bf16 + specs.upscaler_surgical_workspace_bytes]
    assert hit_needs == [specs.upscaler_surgical_workspace_bytes]

    # Behavioral test: raw-fallback sync helper updates patcher flags after unload
    hd._sync_model_after_native_unload(patcher, 512 << 20)
    assert patcher.model._qf_evicted_since_last_session is True
    assert patcher.model._qf_pending_warm_bytes == 512 << 20


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
