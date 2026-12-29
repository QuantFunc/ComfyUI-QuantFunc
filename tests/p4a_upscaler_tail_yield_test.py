"""Unit and mutation tests for P4a 3D Upscaler surgical DiT tail-block yield and H3 VAE uint8 decode."""
from __future__ import annotations

import ctypes
import inspect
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

from qf_internal.vae import h3_image_vae as h3_img  # noqa: E402
from qf_internal.vsr import h3_upscaler as up  # noqa: E402

_GIB = 1 << 30
_MIB = 1 << 20


class _FakeDitEngine:
    def __init__(
        self,
        resident_bytes: int | None = 10 * _GIB,
        *,
        fail_exc: Exception | None = None,
        resident_exc: Exception | None = None,
        session_result: tuple[bool, bool] | None = None,
        events: list | None = None,
    ):
        self._resident = resident_bytes
        self.fail_exc = fail_exc
        self.resident_exc = resident_exc
        self.session_result = session_result
        self.events = events if events is not None else []
        self.unload_calls: list[int] = []
        self.end_session_calls = 0

    def end_session_if_open(self):
        self.end_session_calls += 1
        self.events.append("end_session")
        return (False, True) if self.session_result is None else self.session_result

    def resident_vram_bytes(self):
        if self.resident_exc is not None:
            raise self.resident_exc
        if self._resident is None:
            raise AttributeError("no resident query")
        return self._resident

    def unload_vram(self, req: int):
        self.unload_calls.append(int(req))
        self.events.append(("unload", int(req)))
        if self.fail_exc is not None:
            raise self.fail_exc
        freed = int(req) if self._resident is None else min(int(req), int(self._resident))
        if self._resident is not None:
            self._resident -= freed
        return freed


class _FakePatcher:
    def __init__(self, eng, *, style: str = "engine_method", pending_bytes: int = 2 * _GIB):
        self.cleared_schedule = 0
        self.model = SimpleNamespace(
            _qf_evicted_since_last_session=False,
            _qf_pending_warm_bytes=pending_bytes,
            _qf_needs_begin=False,
            _clear_schedule_cache=self._clear_sched,
        )
        if style == "engine_method":
            self._engine = lambda: eng
        elif style == "model_qf":
            self.model._qf = eng
        elif style == "self_qf":
            self._qf = eng
        else:
            raise ValueError(style)

    def _clear_sched(self):
        self.cleared_schedule += 1


def _fake_torch(free_bytes: int, total_bytes: int = 12 * _GIB, *, dynamic_ref: list[int] | None = None):
    def _mem_info(_dev=None):
        val = dynamic_ref[0] if dynamic_ref is not None else free_bytes
        return (val, total_bytes)

    return SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        float16=torch.float16,
        cuda=SimpleNamespace(
            mem_get_info=_mem_info,
            is_available=lambda: True,
            empty_cache=lambda: None,
        ),
    )


def test_surgical_yield_tight_8g_12g_vs_24g_bounds_and_session_order():
    dev_cuda = torch.device("cuda", 0)
    need_full = up._estimate_upscaler_surgical_need_bytes(
        (1, 32, 22, 34, 60), 68, 120, compute_dtype=torch.bfloat16, torch_mod=torch, include_weights=True
    )
    need_hit = up._estimate_upscaler_surgical_need_bytes(
        (1, 32, 22, 34, 60), 68, 120, compute_dtype=torch.bfloat16, torch_mod=torch, include_weights=False
    )
    assert int(2.0 * _GIB) <= need_full <= int(3.0 * _GIB)
    assert need_hit == need_full - up._UPSCALER_SURGICAL_WEIGHT_BYTES_BF16
    assert need_hit < int(1.8 * _GIB)

    # 1. 12G tight VRAM: end_session_if_open BEFORE unload_vram, updates flags, clears schedule cache, calls note fn
    from qf_internal.runtime_policy import handle as hd

    ev: list = []
    eng_12g = _FakeDitEngine(resident_bytes=10 * _GIB, session_result=(True, True), events=ev)
    patcher_12g = _FakePatcher(eng_12g, style="engine_method", pending_bytes=2 * _GIB)
    fake_mm = SimpleNamespace(soft_empty_cache=mock.MagicMock())
    noted: list[int] = []
    with mock.patch.object(hd, "note_free_memory_native_freed", side_effect=lambda n: noted.append(int(n))):
        freed_12g = up._surgical_yield_dit_for_upscaler(
            need_full, dev_cuda, keep_patchers=(patcher_12g,), torch_mod=_fake_torch(1 * _GIB), mm_mod=fake_mm
        )
    expected_shortfall = need_full - 1 * _GIB
    assert ev == ["end_session", ("unload", expected_shortfall)]
    assert freed_12g == expected_shortfall
    assert patcher_12g.model._qf_needs_begin is True
    assert patcher_12g.model._qf_evicted_since_last_session is True
    assert patcher_12g.model._qf_pending_warm_bytes == 2 * _GIB - expected_shortfall
    assert patcher_12g.cleared_schedule == 1
    assert noted == [expected_shortfall]
    assert fake_mm.soft_empty_cache.called

    # 2. Session refusing to close skips unload_vram cleanly (avoids QF_ERR_BUSY)
    eng_stuck = _FakeDitEngine(resident_bytes=10 * _GIB, session_result=(True, False))
    assert up._surgical_yield_dit_for_upscaler(
        need_full, dev_cuda, keep_patchers=(eng_stuck,), torch_mod=_fake_torch(1 * _GIB)
    ) == 0
    assert eng_stuck.unload_calls == []

    # 3. Extreme tight VRAM capped at _UPSCALER_SURGICAL_MAX_YIELD_BYTES (2.0 GiB)
    eng_ext = _FakeDitEngine(resident_bytes=10 * _GIB)
    up._surgical_yield_dit_for_upscaler(
        need_full, dev_cuda, keep_patchers=(eng_ext,), torch_mod=_fake_torch(50 * _MIB), mm_mod=None
    )
    assert eng_ext.unload_calls == [up._UPSCALER_SURGICAL_MAX_YIELD_BYTES]

    # 4. Tiny shortfall floored at _UPSCALER_SURGICAL_MIN_YIELD_BYTES (256 MiB)
    eng_tiny = _FakeDitEngine(resident_bytes=10 * _GIB)
    up._surgical_yield_dit_for_upscaler(
        need_full, dev_cuda, keep_patchers=(eng_tiny,), torch_mod=_fake_torch(need_full - 10 * _MIB), mm_mod=None
    )
    assert eng_tiny.unload_calls == [up._UPSCALER_SURGICAL_MIN_YIELD_BYTES]

    # 5. Small resident DiT (400 MiB) capped at resident // 2 (200 MiB)
    eng_small = _FakeDitEngine(resident_bytes=400 * _MIB)
    up._surgical_yield_dit_for_upscaler(
        need_full, dev_cuda, keep_patchers=(eng_small,), torch_mod=_fake_torch(100 * _MIB), mm_mod=None
    )
    assert eng_small.unload_calls == [200 * _MIB]

    # 6. 24G abundant VRAM: ZERO unload_vram calls
    eng_24g = _FakeDitEngine(resident_bytes=10 * _GIB)
    patcher_24g = _FakePatcher(eng_24g, style="model_qf")
    freed_24g = up._surgical_yield_dit_for_upscaler(
        need_full, dev_cuda, keep_patchers=(patcher_24g,), torch_mod=_fake_torch(12 * _GIB, 24 * _GIB), mm_mod=fake_mm
    )
    assert freed_24g == 0 and eng_24g.unload_calls == []
    assert patcher_24g.model._qf_evicted_since_last_session is False


def test_surgical_yield_dedup_multi_dit_early_break_and_resident_exc():
    dev_cuda = torch.device("cuda", 0)
    eng_a = _FakeDitEngine(resident_bytes=8 * _GIB)
    eng_b = _FakeDitEngine(resident_bytes=0)  # already evicted -> skipped
    eng_busy = _FakeDitEngine(resident_bytes=8 * _GIB, fail_exc=RuntimeError("QF_ERR_BUSY"))
    eng_exc_res = _FakeDitEngine(resident_exc=RuntimeError("stat_err"))
    eng_extra = _FakeDitEngine(resident_bytes=8 * _GIB)
    p_a1 = _FakePatcher(eng_a, style="engine_method")
    p_a2 = _FakePatcher(eng_a, style="model_qf")
    p_non_qf = SimpleNamespace(model=SimpleNamespace())
    p_b = _FakePatcher(eng_b, style="self_qf")

    resolved = up._qfe._resolve_native_unload_targets((None, p_non_qf, p_a1, p_a2, eng_a, p_b, eng_busy, eng_exc_res))
    assert [t[1] for t in resolved] == [eng_a, eng_b, eng_busy, eng_exc_res]

    # CPU device and empty keep_patchers are pure no-ops
    assert up._surgical_yield_dit_for_upscaler(2 * _GIB, torch.device("cpu"), keep_patchers=(p_a1,), torch_mod=_fake_torch(100)) == 0
    assert up._surgical_yield_dit_for_upscaler(2 * _GIB, dev_cuda, keep_patchers=(), torch_mod=_fake_torch(100)) == 0
    assert eng_a.unload_calls == []

    # Busy engine skipped, resident_exc falls back safely, early break skips eng_extra once need met
    free_box = [1 * _GIB]

    def _dyn_unload_hook(req):
        free_box[0] += req
        return req

    eng_exc_res.unload_vram = _dyn_unload_hook
    freed = up._surgical_yield_dit_for_upscaler(
        2 * _GIB,
        dev_cuda,
        keep_patchers=(eng_busy, p_b, eng_exc_res, eng_extra),
        torch_mod=_fake_torch(1 * _GIB, dynamic_ref=free_box),
    )
    assert eng_busy.unload_calls == [1 * _GIB]
    assert eng_b.unload_calls == []
    assert eng_extra.unload_calls == []  # early break after eng_exc_res satisfied free >= need
    assert freed == 1 * _GIB


def test_native_upscaler_cache_hit_no_double_count_and_oom_fallback():
    events: list[tuple] = []
    eng = _FakeDitEngine(resident_bytes=10 * _GIB)
    patcher = _FakePatcher(eng, style="engine_method")
    create_attempts = [0]

    class _FakeLib:
        _handle = 0xCAFE

        def qf_upscaler_estimate_vram(self, _params, est_ptr):
            events.append(("est",))
            est = ctypes.cast(est_ptr, ctypes.POINTER(up._qfc.QFVramEstimate)).contents
            est.resident_weight_bytes = int(0.7 * _GIB)
            est.working_set_floor_bytes = int(0.5 * _GIB)
            return 0

        def qf_upscaler_create(self, _params, out_h):
            create_attempts[0] += 1
            events.append(("create", create_attempts[0]))
            if create_attempts[0] == 1:
                return up._qfc.QF_ERR_OOM
            ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x1234
            return 0

        def qf_upscaler_destroy(self, _h):
            return None

    fake_lib = _FakeLib()
    orig_unload = eng.unload_vram

    def _spy_unload(req):
        events.append(("surgical_yield", int(req)))
        return orig_unload(req)

    eng.unload_vram = _spy_unload

    def _fake_reclaim(needed, _dev, keep_patchers=()):
        events.append(("reclaim", int(needed), tuple(keep_patchers)))
        return 1 * _GIB

    spec = up._native_upscaler_spec()
    c_params = up._qfc.QFUpscalerCreateParams()
    c_params.struct_size = ctypes.sizeof(up._qfc.QFUpscalerCreateParams)
    key = ("dso", 0xCAFE, "/tmp/up.st", (1, 1), 0, b"{}")
    from qf_internal.runtime_policy import handle as hd

    fake_qfe = SimpleNamespace(
        reclaim_comfy_vram_for_stage=_fake_reclaim,
        cuda_total_vram_bytes=lambda _d: 12 * _GIB,
        QF_UINT64_MAX=(1 << 64) - 1,
        last_err=lambda _l: "oom",
        surgical_yield_native_vram=hd.surgical_yield_native_vram,
        _resolve_native_unload_targets=hd._resolve_native_unload_targets,
    )

    entry = None
    try:
        with (
            mock.patch.object(up, "_qfe", fake_qfe),
            mock.patch.object(up, "_evict_idle_native_upscalers", return_value=0),
        ):
            # Cold create: est -> reclaim(keep) -> surgical_yield -> create(OOM) -> reclaim(()) -> create(OK)
            entry = up._borrow_native_upscaler(
                fake_lib,
                key,
                c_params,
                spec,
                run_dev=torch.device("cuda", 0),
                require_native=True,
                keep_patchers=(patcher,),
                mm_mod=SimpleNamespace(soft_empty_cache=lambda: None),
                torch_mod=_fake_torch(1 * _GIB, 12 * _GIB),
                surgical_need_bytes=int(2.2 * _GIB),
                surgical_cache_hit_need_bytes=int(1.5 * _GIB),
            )
            kinds = [e[0] for e in events]
            assert kinds == ["est", "reclaim", "surgical_yield", "create", "reclaim", "create"], events
            assert events[1][2] == (patcher,)
            assert 1 * _GIB <= events[2][1] <= 2 * _GIB
            assert events[4][2] == ()
            up._release_native_upscaler(entry, invalidate=False)
            entry = None

            # Resident cache-hit with free=1.8 GiB (> 1.5 GiB workspace+safety, < 2.2 GiB incl weights) MUST NOT evict DiT!
            eng.unload_calls.clear()
            events.clear()
            entry = up._borrow_native_upscaler(
                fake_lib,
                key,
                c_params,
                spec,
                run_dev=torch.device("cuda", 0),
                require_native=True,
                keep_patchers=(patcher,),
                mm_mod=SimpleNamespace(soft_empty_cache=lambda: None),
                torch_mod=_fake_torch(int(1.8 * _GIB), 12 * _GIB),
                surgical_need_bytes=int(2.2 * _GIB),
                surgical_cache_hit_need_bytes=int(1.5 * _GIB),
            )
            assert eng.unload_calls == []
    finally:
        if entry is not None:
            up._release_native_upscaler(entry, invalidate=True)
        up.clear_native_upscaler_cache()


def test_upscale_video_latent_pytorch_fallback_invokes_surgical_yield():
    fake_mm = SimpleNamespace(get_torch_device=lambda: torch.device("cuda", 0), soft_empty_cache=lambda: None)
    seen_yield: list[int] = []
    fake_patcher = SimpleNamespace(_engine=lambda: _FakeDitEngine())
    fake_model = SimpleNamespace(_qf_exec_lock=None)

    fake_comfy = SimpleNamespace(model_management=fake_mm)
    with (
        mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.model_management": fake_mm}),
        mock.patch.object(up, "_try_native_upscale_video_latent", return_value=None),
        mock.patch.object(up, "_resolve_upscaler_run_device", return_value=torch.device("cuda", 0)),
        mock.patch.object(up, "_resolve_compute_dtype", return_value=torch.bfloat16),
        mock.patch.object(up, "_surgical_yield_dit_for_upscaler", side_effect=lambda need, *_a, **_k: seen_yield.append(need) or 0),
        mock.patch.object(up, "_load_cached_upscaler", return_value=fake_model),
        mock.patch.object(up, "_release_cached_upscaler", return_value=None),
        mock.patch.object(up, "_run_pytorch_upscale_video_latent", return_value=torch.zeros((1, 4, 2, 8, 8))),
    ):
        out = up.upscale_video_latent(
            torch.zeros((1, 4, 2, 4, 4), dtype=torch.float32),
            8,
            8,
            "/tmp/up.st",
            keep_patchers=(fake_patcher,),
        )
    assert out.shape == (1, 4, 2, 8, 8)
    assert len(seen_yield) == 1 and seen_yield[0] >= int(2.0 * _GIB)


def test_h3_image_vae_uint8_dtype_colorspace_fallback_and_input_guards():
    assert h3_img._torch_to_qf_vae_dtype(torch.uint8) == h3_img.qfe.QF_DTYPE_UINT8
    assert h3_img._torch_to_qf_vae_dtype(torch.float32) == h3_img.qfe.QF_DTYPE_FP32
    assert h3_img._torch_to_qf_vae_dtype(torch.float16) == h3_img.qfe.QF_DTYPE_FP16
    assert h3_img._torch_to_qf_vae_dtype(torch.bfloat16) == h3_img.qfe.QF_DTYPE_BF16

    recorded_decode_params = []
    recorded_encode_params = []

    class _FakeQf:
        def decode(self, params):
            recorded_decode_params.append((int(params.out_dtype), int(params.color_space), int(params.latent_dtype)))
            if int(params.out_dtype) == int(h3_img.qfe.QF_DTYPE_UINT8):
                buf = (ctypes.c_uint8 * params.pixels_out_capacity).from_address(params.pixels_out)
                buf[0] = 128
            else:
                buf = (ctypes.c_float * (params.pixels_out_capacity // 4)).from_address(params.pixels_out)
                buf[0] = 0.5

        def query_encode_output_shape(self, params):
            recorded_encode_params.append((int(params.pixels_dtype), int(params.color_space)))
            return [1, 4, 1, 2, 2], 4 * 4 * 4

        def encode(self, _params):
            return None

    class _StubVae(h3_img._QuantFuncNativeVaeModel):
        def __init__(self):
            h3_img.nn.Module.__init__(self)
            self._qf = _FakeQf()
            self._qf_patchers = ()
            self.latent_channels = 4
            self.vae_ratio = 8
            self.vae_ratio_t = 1
            self.compute_dtype = torch.float32
            self.tile_size = 256
            self.device = torch.device("cpu")

        def _pin_device_id(self, _pin=None):
            return 0

        def _validate_latent_z(self, _z):
            return None

        def decode_output_shape(self, z_shape, layout_bthwc=False):
            b, _c, h, w = z_shape
            return (b, h * 8, w * 8, 3) if layout_bthwc else (b, 3, h * 8, w * 8)

        def _reclaim_vram_for_op(self, *_a, **_kw):
            return None

    vae = _StubVae()
    z = torch.zeros((1, 4, 2, 2), dtype=torch.float32)

    # 1. Default remains FP32 + QF_VAE_COLOR_RGB_01
    out_default = vae._decode_native(z, output_device=torch.device("cpu"))
    assert out_default.dtype == torch.float32
    assert recorded_decode_params[-1] == (
        int(h3_img.qfe.QF_DTYPE_FP32),
        int(h3_img.qfe._QF_VAE_COLOR_RGB_01),
        int(h3_img.qfe.QF_DTYPE_FP32),
    )

    # 2. Explicit torch.uint8 direct write uses QF_DTYPE_UINT8 + QF_VAE_COLOR_RGB_U8
    out_u8 = vae._decode_native(z, output_device=torch.device("cpu"), output_dtype=torch.uint8)
    assert out_u8.dtype == torch.uint8 and int(out_u8.reshape(-1)[0].item()) == 128
    assert recorded_decode_params[-1] == (
        int(h3_img.qfe.QF_DTYPE_UINT8),
        int(h3_img.qfe._QF_VAE_COLOR_RGB_U8),
        int(h3_img.qfe.QF_DTYPE_FP32),
    )

    # 3. Non-direct fallback scales [0,1] -> [0,255] rounded (0.5 -> 128, not 0)
    nc_buf = torch.empty((1, 16, 16, 6), dtype=torch.uint8)[..., ::2]
    assert not nc_buf.is_contiguous()
    out_fb = vae._decode_native(z, output_buffer=nc_buf, layout_bthwc=True)
    assert out_fb.dtype == torch.uint8 and int(out_fb.reshape(-1)[0].item()) == 128
    assert recorded_decode_params[-1] == (
        int(h3_img.qfe.QF_DTYPE_FP32),
        int(h3_img.qfe._QF_VAE_COLOR_RGB_01),
        int(h3_img.qfe.QF_DTYPE_FP32),
    )

    # 4. decode_bthwc Python fallback scales [0,1] -> [0,255] cleanly instead of truncating to 0
    vae._ensure_native_handle_or_fallback = lambda _dev: False
    vae._python_fallback = SimpleNamespace(
        decode=lambda _z: torch.full((1, 3, 16, 16), 0.5, dtype=torch.float32),
        parameters=lambda: iter(()),
        buffers=lambda: iter(()),
    )
    out_py_u8 = vae.decode_bthwc(z, output_device=torch.device("cpu"), output_dtype=torch.uint8)
    assert out_py_u8.dtype == torch.uint8 and int(out_py_u8.reshape(-1)[0].item()) == 128

    # 5. Behavioral guard: _decode_native rejects/downcasts uint8 latent z (never sends latent_dtype=UINT8)
    z_u8 = torch.zeros((1, 4, 2, 2), dtype=torch.uint8)
    vae._decode_native(z_u8, output_device=torch.device("cpu"))
    assert recorded_decode_params[-1][2] == int(h3_img.qfe.QF_DTYPE_FP32)

    # 6. Behavioral guard: _encode_native rejects uint8 pixels before touching C-API
    x_u8 = torch.zeros((1, 3, 1, 16, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="floating-point"):
        vae._encode_native(x_u8)
    assert len(recorded_encode_params) == 0


def test_mutation_arms():
    from qf_internal.runtime_policy import handle as hd

    sy_src = textwrap.dedent(inspect.getsource(hd.surgical_yield_native_vram))
    # M1: Dropping surgical yield cap turns extreme-tight cap assertion RED
    target_m1 = "remaining = min(hi, max(lo, raw_shortfall))"
    assert target_m1 in sy_src
    ns_m1 = dict(hd.surgical_yield_native_vram.__globals__)
    exec(compile(sy_src.replace(target_m1, "remaining = raw_shortfall", 1), "<mutated:sy_m1>", "exec"), ns_m1)
    eng = _FakeDitEngine(resident_bytes=10 * _GIB)
    ns_m1["surgical_yield_native_vram"](
        int(2.5 * _GIB), torch.device("cuda", 0), target_patchers=(eng,), torch_mod=_fake_torch(50 * _MIB)
    )
    with pytest.raises(AssertionError):
        assert eng.unload_calls[0] <= up._UPSCALER_SURGICAL_MAX_YIELD_BYTES

    # M2: Dropping resident_frac cap turns small-DiT protection RED
    target_m2 = "                    req = min(req, frac_cap)"
    assert target_m2 in sy_src
    ns_m2 = dict(hd.surgical_yield_native_vram.__globals__)
    exec(compile(sy_src.replace(target_m2, "                    pass", 1), "<mutated:sy_m2>", "exec"), ns_m2)
    eng_sm = _FakeDitEngine(resident_bytes=400 * _MIB)
    ns_m2["surgical_yield_native_vram"](
        int(2.2 * _GIB), torch.device("cuda", 0), target_patchers=(eng_sm,), torch_mod=_fake_torch(100 * _MIB)
    )
    with pytest.raises(AssertionError):
        assert eng_sm.unload_calls[0] <= 200 * _MIB

    # M3: Reverting color_space back to RGB_01 turns uint8 colorspace check RED
    raw_dec = inspect.unwrap(h3_img._QuantFuncNativeVaeModel._decode_native)
    dec_src = textwrap.dedent(inspect.getsource(raw_dec))
    target_m3 = "if write_buf.dtype == torch.uint8"
    assert target_m3 in dec_src
    ns_m3 = dict(h3_img.__dict__)
    exec(compile(dec_src.replace(target_m3, "if False", 1), "<mutated:dec_m3>", "exec"), ns_m3)
    seen = []

    class _SpyQf:
        def decode(self, params):
            seen.append(int(params.color_space))

    dummy = SimpleNamespace(
        _pin_device_id=lambda _p=None: 0,
        _validate_latent_z=lambda _z: None,
        decode_output_shape=lambda s, layout_bthwc=False: (s[0], 3, s[2] * 8, s[3] * 8),
        _reclaim_vram_for_op=lambda *_a, **_kw: None,
        _stage_keep_objects=lambda: (),
        _qf=_SpyQf(),
        vae_ratio_t=1,
        compute_dtype=torch.float32,
    )
    ns_m3["_decode_native"](dummy, torch.zeros((1, 4, 2, 2)), output_device=torch.device("cpu"), output_dtype=torch.uint8)
    with pytest.raises(AssertionError):
        assert seen[-1] == int(h3_img.qfe._QF_VAE_COLOR_RGB_U8)

    # M4: Skipping _sync_model_after_native_unload turns bookkeeping assertions RED
    target_m4 = "            _sync_model_after_native_unload(owner_obj, freed, surgical_partial=(not did_full))"
    assert target_m4 in sy_src
    ns_m4 = dict(hd.surgical_yield_native_vram.__globals__)
    exec(compile(sy_src.replace(target_m4, "            pass", 1), "<mutated:sy_m4>", "exec"), ns_m4)
    eng_m4 = _FakeDitEngine(resident_bytes=10 * _GIB)
    p_m4 = _FakePatcher(eng_m4, style="engine_method", pending_bytes=2 * _GIB)
    ns_m4["surgical_yield_native_vram"](
        int(2.2 * _GIB), torch.device("cuda", 0), target_patchers=(p_m4,), torch_mod=_fake_torch(1 * _GIB)
    )
    with pytest.raises(AssertionError):
        assert p_m4.model._qf_evicted_since_last_session is True
    with pytest.raises(AssertionError):
        assert p_m4.model._qf_pending_warm_bytes < 2 * _GIB


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
