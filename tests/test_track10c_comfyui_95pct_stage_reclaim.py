"""Track 10C-2 (v0.0.31 RC11) pure-Python unit & compiled-mutation tests.

Covers:
  - P0-8: `_STAGE_DIT_VRAM_CAP_PCT == 97`, `_STAGE_VAE_VRAM_CAP_PCT == 95`, reclaim behavior
    in the 90%..97% (DiT) and 85%..95% (VAE) bands, keep_patchers/active_stage_patchers
    protection, WDDM safety margin preservation, and compiled mutation (reverting caps to 90/85).
  - P0-1a: `qf_internal/vsr/execute_step.py` multi-tile and multi-chunk `(step_index, total_steps)`
    propagation, `bp.num_steps` & `reuse_key` consistency, RelayVSR two-phase hoisted session,
    FlashVSR `FINAL_STREAM_CHUNK` preservation, SeedVR2 frame-offset immunity, single-tile `(0, 1)`
    preservation, ContextVar cleanup on exception, bounds validation, and compiled mutation.
  - P0-1b: `qf_internal/vsr/kandinsky_sr.py` ImageSR Base 4B multi-tile `(step_index, total_steps)`
    + single hoisted Phase 2 DiT session, single-tile & Flash 2B `(0, 1)` preservation, shape
    mismatch session cleanup, and compiled mutation.
"""
from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any
from unittest import mock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import qf_capi  # noqa: E402
from qf_internal.runtime_policy import _engine_facade as _qfe  # noqa: E402
from qf_internal.runtime_policy import handle as _handle  # noqa: E402
from qf_internal.vsr import capi_abi as _vabi  # noqa: E402
from qf_internal.vsr import execute_step as _vsr_exec  # noqa: E402
from qf_internal.vsr import kandinsky_sr as _ksr  # noqa: E402

_GIB = 1 << 30
_VRAM_TIERS_GB = (6, 8, 12, 16, 20, 24)


class _DummyLoadedModel:
    def __init__(self, name: str, size_bytes: int, dev: Any, free_cb: Any = None, *, used: bool = False) -> None:
        self.name = name
        self._loaded = int(size_bytes)
        self._total = int(size_bytes)
        self._free_cb = free_cb
        self.device = dev
        self.currently_used = bool(used)
        self.full_unloads = 0
        self.model = types.SimpleNamespace(
            model=types.SimpleNamespace(name=name),
            load_device=dev,
            model_size=lambda: self._total,
            loaded_size=lambda: self._loaded,
            is_clone=lambda _other: False,
        )

    def is_dead(self) -> bool:
        return False

    def model_unload(self) -> bool:
        self.full_unloads += 1
        freed = self._loaded
        self._loaded = 0
        if callable(self._free_cb):
            self._free_cb(freed)
        return True


def _make_fake_cmm(loaded_models: list[Any], total_bytes: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        current_loaded_models=loaded_models,
        get_total_memory=lambda _dev=None: int(total_bytes),
        free_memory=lambda *_a, **_kw: [],
        soft_empty_cache=lambda: None,
        extra_reserved_memory=lambda: 0,
    )


def _load_mutated_module(rel_path: str, mod_name: str, replacements: list[tuple[str, str]]) -> dict[str, Any]:
    src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
    for old, new in replacements:
        assert old in src, f"mutation target not found in {rel_path}: {old!r}"
        src = src.replace(old, new, 1)
    spec = importlib.util.spec_from_file_location(mod_name, str(_REPO_ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "qf_internal.runtime_policy" if "runtime_policy" in rel_path else "qf_internal.vsr"
    code = compile(src, f"<mutated:{rel_path}>", "exec")
    exec(code, mod.__dict__)
    return mod.__dict__


def _make_fake_vsr_lib(*, fail_on_step: int | None = None) -> Any:
    class _Lib:
        def __init__(self) -> None:
            self.session_begins: list[dict[str, Any]] = []
            self.session_ends: list[int] = []
            self.step_calls: list[dict[str, Any]] = []
            self.decode_calls = 0
            self._next_sess = 100

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b"fake error"

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_default_step_vsr_params(self) -> _vabi.QFStepVsrParams:
            sp = _vabi.QFStepVsrParams()
            sp.struct_size = ctypes.sizeof(_vabi.QFStepVsrParams)
            sp.base.struct_size = ctypes.sizeof(qf_capi.QFStepParams)
            return sp

        def qf_default_vae_decode_cond_params(self) -> _vabi.QFVaeDecodeCondParams:
            dp = _vabi.QFVaeDecodeCondParams()
            dp.struct_size = ctypes.sizeof(_vabi.QFVaeDecodeCondParams)
            return dp

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            dp = qf_capi.QFVaeDecodeParams()
            dp.struct_size = ctypes.sizeof(qf_capi.QFVaeDecodeParams)
            return dp

        def qf_xfm_session_begin(self, _xfm: Any, bp_p: Any, out_sess_p: Any) -> int:
            bp = ctypes.cast(bp_p, ctypes.POINTER(qf_capi.QFSessionBeginParams)).contents
            self._next_sess += 1
            self.session_begins.append(
                {
                    "sess": self._next_sess,
                    "width": int(bp.width),
                    "height": int(bp.height),
                    "num_steps": int(bp.num_steps),
                }
            )
            ctypes.cast(out_sess_p, ctypes.POINTER(ctypes.c_void_p)).contents.value = self._next_sess
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, sess: Any) -> int:
            self.session_ends.append(int(getattr(sess, "value", sess)))
            return qf_capi.QF_OK

        def qf_xfm_step_vsr(self, sess: Any, sp_p: Any) -> int:
            sp = ctypes.cast(sp_p, ctypes.POINTER(_vabi.QFStepVsrParams)).contents
            call_idx = len(self.step_calls)
            if fail_on_step is not None and call_idx == fail_on_step:
                raise RuntimeError(f"injected step failure at {call_idx}")
            self.step_calls.append(
                {
                    "sess": int(getattr(sess, "value", sess)),
                    "step_index": int(sp.base.step_index),
                    "total_steps": int(sp.base.total_steps),
                    "vsr_flags": int(sp.vsr_flags),
                    "tile_index": int(sp.tile_index),
                    "stream_chunk_index": int(sp.stream_chunk_index),
                }
            )
            return qf_capi.QF_OK

        def qf_vae_decode_cond(self, _vae: Any, _dp_p: Any) -> int:
            self.decode_calls += 1
            return qf_capi.QF_OK

        def qf_vae_decode(self, _vae: Any, _dp_p: Any) -> int:
            self.decode_calls += 1
            return qf_capi.QF_OK

        def qf_vae_encode(self, _vae: Any, _ep_p: Any) -> int:
            return qf_capi.QF_OK

        def qf_vae_unload_vram(self, _vae: Any, _b: int) -> int:
            return qf_capi.QF_OK

        def qf_xfm_unload_vram(self, _xfm: Any, _b: int) -> int:
            return qf_capi.QF_OK

        def qf_upscale_plan_tiles(self, _p: Any) -> int:
            return qf_capi.QF_ERR_UNSUPPORTED

    return _Lib()


def _make_fake_imagesr_lib() -> Any:
    def _deref(ptr: Any) -> Any:
        return ptr._obj if hasattr(ptr, "_obj") else ptr.contents

    class _Lib:
        def __init__(self) -> None:
            self.session_begins: list[dict[str, Any]] = []
            self.session_ends: list[int] = []
            self.dit_steps: list[dict[str, Any]] = []
            self.ops: list[str] = []
            self._next_sess = 200

        def qf_version(self) -> bytes:
            return b"0.0.31"

        def qf_last_error(self) -> bytes:
            return b"fake error"

        def qf_default_session_begin_params(self) -> qf_capi.QFSessionBeginParams:
            return qf_capi.QFSessionBeginParams(struct_size=ctypes.sizeof(qf_capi.QFSessionBeginParams))

        def qf_default_step_params(self) -> qf_capi.QFStepParams:
            return qf_capi.QFStepParams(struct_size=ctypes.sizeof(qf_capi.QFStepParams))

        def qf_default_vae_encode_params(self) -> qf_capi.QFVaeEncodeParams:
            return qf_capi.QFVaeEncodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeEncodeParams))

        def qf_default_vae_decode_params(self) -> qf_capi.QFVaeDecodeParams:
            return qf_capi.QFVaeDecodeParams(struct_size=ctypes.sizeof(qf_capi.QFVaeDecodeParams))

        def qf_vae_encode(self, _vae: Any, _ep_p: Any) -> int:
            self.ops.append("encode")
            return qf_capi.QF_OK

        def qf_vae_decode(self, _vae: Any, _dp_p: Any) -> int:
            self.ops.append("decode")
            return qf_capi.QF_OK

        def qf_xfm_session_begin(self, _xfm: Any, bp_p: Any, out_sess_p: Any) -> int:
            bp = _deref(bp_p)
            self._next_sess += 1
            self.session_begins.append(
                {
                    "sess": self._next_sess,
                    "width": int(bp.width),
                    "height": int(bp.height),
                    "num_steps": int(bp.num_steps),
                }
            )
            _deref(out_sess_p).value = self._next_sess
            return qf_capi.QF_OK

        def qf_xfm_session_end(self, sess: Any) -> int:
            self.session_ends.append(int(getattr(sess, "value", sess)))
            return qf_capi.QF_OK

        def qf_xfm_step(self, sess: Any, sp_p: Any) -> int:
            sp = _deref(sp_p)
            self.ops.append("dit_step")
            self.dit_steps.append(
                {
                    "sess": int(getattr(sess, "value", sess)),
                    "step_index": int(sp.step_index),
                    "total_steps": int(sp.total_steps),
                    "dims": tuple(int(sp.dims[i]) for i in range(5)),
                }
            )
            return qf_capi.QF_OK

    return _Lib()


# ---------------------------------------------------------------------------
# P0-8: Stage VRAM cap constants & reclaim band tests
# ---------------------------------------------------------------------------


def test_p08_stage_vram_caps_across_tiers() -> None:
    assert _handle._STAGE_DIT_VRAM_CAP_PCT == 97
    assert _handle._STAGE_VAE_VRAM_CAP_PCT == 95
    for tier_gb in _VRAM_TIERS_GB:
        total = tier_gb * _GIB
        assert _handle.compute_stage_vram_target_bytes(total * 4, total, is_vae=False) == (total * 97) // 100
        assert _handle.compute_stage_vram_target_bytes(total * 4, total, is_vae=True) == (total * 95) // 100
        half = total // 2
        assert _handle.compute_stage_vram_target_bytes(half, total, is_vae=False) == half
        assert _handle.compute_stage_vram_target_bytes(half, total, is_vae=True) == half


def test_p08_reclaim_evicts_idle_model_in_90_to_97_dit_and_85_to_95_vae_bands() -> None:
    cuda0 = torch.device("cuda", 0)
    total = 6 * _GIB
    cases = [
        ("dit", False, (total * 92) // 100, (total * 97) // 100),
        ("vae", True, (total * 90) // 100, (total * 95) // 100),
    ]
    for label, is_vae, initial_free_val, raw_demand in cases:
        state = {"free": initial_free_val}
        idle = _DummyLoadedModel(
            f"idle_{label}",
            (total * 6) // 100,
            cuda0,
            free_cb=lambda freed, st=state: st.__setitem__("free", min(total, st["free"] + freed)),
        )
        loaded = [idle]
        cmm = _make_fake_cmm(loaded, total)
        needed = _handle.compute_stage_vram_target_bytes(raw_demand, total, is_vae=is_vae)
        with (
            mock.patch.object(_handle, "_get_comfy_model_management", return_value=cmm),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None, st=state: (st["free"], total)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            got = _handle.reclaim_comfy_vram_for_stage(needed, cuda0)
        assert idle.full_unloads == 1, f"{label}: expected idle model evicted in reclaimed band"
        assert got >= needed


def test_p08_reclaim_protects_kept_and_active_patchers_and_respects_early_return_and_wddm() -> None:
    cuda0 = torch.device("cuda", 0)
    total = 6 * _GIB
    # Negative 1: keep_patchers and active_stage_patchers are never evicted even when demanding 97%
    kept = _DummyLoadedModel("kept", 512 << 20, cuda0)
    active = _DummyLoadedModel("active", 512 << 20, cuda0)
    cmm = _make_fake_cmm([kept, active], total)
    needed_dit = _handle.compute_stage_vram_target_bytes(10 * _GIB, total, is_vae=False)
    with (
        mock.patch.object(_handle, "_get_comfy_model_management", return_value=cmm),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=((total * 80) // 100, total)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        _handle.active_stage_patchers(active.model),
    ):
        got = _handle.reclaim_comfy_vram_for_stage(needed_dit, cuda0, keep_patchers=(kept.model,))
    assert kept.full_unloads == 0
    assert active.full_unloads == 0
    assert got == (total * 80) // 100

    # Negative 2: when free >= 97% (no zombies), reclaim returns early without touching idle model
    idle = _DummyLoadedModel("idle_high_free", 256 << 20, cuda0)
    cmm_hi = _make_fake_cmm([idle], total)
    with (
        mock.patch.object(_handle, "_get_comfy_model_management", return_value=cmm_hi),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=((total * 97) // 100, total)),
    ):
        got_hi = _handle.reclaim_comfy_vram_for_stage(needed_dit, cuda0)
    assert idle.full_unloads == 0
    assert got_hi == (total * 97) // 100

    # Negative 3: WDDM safety margin stays intact under QF_WDDM_SIMULATE=1
    with (
        mock.patch.dict("os.environ", {"QF_WDDM_SIMULATE": "1"}, clear=False),
        mock.patch.object(_handle, "_get_comfy_model_management", return_value=cmm),
    ):
        wddm_margin = _handle.stage_vram_safety_margin_bytes(cuda0, total_vram_bytes=total)
    assert wddm_margin >= _handle._engine_wddm_safety_margin_bytes(total, total)


def test_p08_mutation_old_90_85_caps_miss_reclaim_band() -> None:
    mut_ns = _load_mutated_module(
        "qf_internal/runtime_policy/handle.py",
        "qf_handle_mut_90_85",
        [
            ("_STAGE_DIT_VRAM_CAP_PCT = 97", "_STAGE_DIT_VRAM_CAP_PCT = 90"),
            ("_STAGE_VAE_VRAM_CAP_PCT = 95", "_STAGE_VAE_VRAM_CAP_PCT = 85"),
        ],
    )
    cuda0 = torch.device("cuda", 0)
    total = 6 * _GIB
    assert mut_ns["compute_stage_vram_target_bytes"](total * 4, total, is_vae=False) == (total * 90) // 100
    assert mut_ns["compute_stage_vram_target_bytes"](total * 4, total, is_vae=True) == (total * 85) // 100
    # At 92% free, mutated DiT target (90%) triggers early return and leaves idle model un-reclaimed.
    idle = _DummyLoadedModel("idle_mut", (total * 6) // 100, cuda0)
    cmm = _make_fake_cmm([idle], total)
    mut_needed = mut_ns["compute_stage_vram_target_bytes"](total * 4, total, is_vae=False)
    with (
        mock.patch.dict(mut_ns, {"_get_comfy_model_management": lambda: cmm}),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=((total * 92) // 100, total)),
    ):
        got = mut_ns["reclaim_comfy_vram_for_stage"](mut_needed, cuda0)
    assert idle.full_unloads == 0
    assert got == (total * 92) // 100


# ---------------------------------------------------------------------------
# P0-1a: execute_step.py multi-tile / multi-chunk step_index & total_steps
# ---------------------------------------------------------------------------


def test_p01a_resolve_vsr_step_progress_matrix_and_bounds() -> None:
    assert _vsr_exec._resolve_vsr_step_progress(0, None) == (0, 1)
    assert _vsr_exec._resolve_vsr_step_progress(5, None) == (0, 1)
    assert _vsr_exec._resolve_vsr_step_progress(0, 1) == (0, 1)
    assert [_vsr_exec._resolve_vsr_step_progress(ci, 3) for ci in range(3)] == [(0, 3), (1, 3), (2, 3)]
    assert [_vsr_exec._resolve_vsr_step_progress(0, None, tile_index=ti, total_tiles=4) for ti in range(4)] == [
        (0, 4),
        (1, 4),
        (2, 4),
        (3, 4),
    ]
    tok = _vsr_exec._VSR_TILE_STEP_CTX.set((2, 3))
    try:
        assert _vsr_exec._resolve_vsr_step_progress(1, 2) == (5, 6)
        assert _vsr_exec._resolve_vsr_step_progress(0, 1) == (2, 3)
    finally:
        _vsr_exec._VSR_TILE_STEP_CTX.reset(tok)

    for bad_args in (
        (-1, 3, None, None),
        (3, 3, None, None),
        (0, -1, None, None),
        (0, None, -1, 4),
        (0, None, 4, 4),
        (0, None, 0, -2),
    ):
        ci, nc, ti, nt = bad_args
        with pytest.raises(ValueError):
            _vsr_exec._resolve_vsr_step_progress(ci, nc, tile_index=ti, total_tiles=nt)


def _run_4tile_vsr_scenario(
    exec_fn: Any,
    *,
    arch: str,
    vae_arch: str,
    two_phase: bool = False,
    stream_chunk_index: int = 0,
    total_stream_chunks: int | None = None,
    is_final_stream_chunk: bool | None = None,
    vram_budget_bytes: int = 24 * _GIB,
    single_tile: bool = False,
) -> Any:
    lib = _make_fake_vsr_lib()
    xfm_ctx = types.SimpleNamespace(xfm=ctypes.c_void_p(0x1111), device_id=0)
    vae_ctx = types.SimpleNamespace(vae=ctypes.c_void_p(0x2222), device_id=0)
    if single_tile:
        rgb = torch.zeros((5, 64, 64, 3), dtype=torch.float32)
        out_h, out_w, tile_size = 128, 128, 128
    else:
        rgb = torch.zeros((5, 128, 128, 3), dtype=torch.float32)
        out_h, out_w, tile_size = 256, 256, 128

    def _tile_fn(tile_in: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
        return exec_fn(
            lib,
            xfm_ctx=xfm_ctx,
            vae_ctx=vae_ctx,
            tile_rgb=tile_in,
            out_h=t_out_h,
            out_w=t_out_w,
            sigma=0.5,
            seed=42,
            arch=arch,
            vae_arch=vae_arch,
            reset_cache=True,
            stream_chunk_index=stream_chunk_index,
            total_stream_chunks=total_stream_chunks,
            is_final_stream_chunk=is_final_stream_chunk,
            tile_index=int(rect["tile_index"]),
            upscale_factor=2,
            torch_mod=torch,
        )

    def _phase_dit(tile_in: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
        return exec_fn(
            lib,
            xfm_ctx=xfm_ctx,
            vae_ctx=vae_ctx,
            tile_rgb=tile_in,
            out_h=t_out_h,
            out_w=t_out_w,
            sigma=0.5,
            seed=42,
            arch=arch,
            vae_arch=vae_arch,
            reset_cache=True,
            stream_chunk_index=stream_chunk_index,
            total_stream_chunks=total_stream_chunks,
            is_final_stream_chunk=is_final_stream_chunk,
            tile_index=int(rect["tile_index"]),
            upscale_factor=2,
            torch_mod=torch,
            phase="dit",
        )

    def _phase_vae(p_state: Any, t_out_h: int, t_out_w: int, rect: dict[str, int]) -> Any:
        return exec_fn(
            lib,
            xfm_ctx=xfm_ctx,
            vae_ctx=vae_ctx,
            tile_rgb=None,
            out_h=t_out_h,
            out_w=t_out_w,
            sigma=0.5,
            seed=42,
            arch=arch,
            vae_arch=vae_arch,
            reset_cache=True,
            tile_index=int(rect["tile_index"]),
            upscale_factor=2,
            torch_mod=torch,
            phase="vae",
            phase_state=p_state,
        )

    orig_plan = _vsr_exec._vtp.plan_vsr_tiles

    with (
        mock.patch.object(_vabi, "has_vsr_capi", return_value=True),
        mock.patch.object(_vabi, "assert_vsr_engine_version", return_value=None),
        mock.patch.object(_vabi, "_probe_total_vram_bytes", return_value=0),
        mock.patch.object(_vabi, "_probe_free_vram_bytes", return_value=0),
        mock.patch.object(
            _vsr_exec._vtp,
            "plan_vsr_tiles",
            side_effect=lambda *a, **kw: orig_plan(*a, **{**kw, "lib": None}),
        ),
    ):
        _vsr_exec.run_tiled_upscale(
            rgb,
            out_h,
            out_w,
            scale_factor=2,
            align_multiple=8,
            tile_size=tile_size,
            tile_overlap=0,
            vram_budget_bytes=vram_budget_bytes,
            bytes_per_out_px=64,
            tile_fn=_tile_fn,
            lib=lib,
            device_id=0,
            torch_mod=torch,
            two_phase_low_vram=two_phase,
            phase_dit_fn=_phase_dit if two_phase else None,
            phase_vae_fn=_phase_vae if two_phase else None,
        )
    return lib


def test_p01a_multitile_vsr_hoisted_step_index_and_total_steps() -> None:
    # 1. RelayVSR low-VRAM two-phase (6 GiB): 4 tiles in 1 hoisted DiT session with (0..3, 4)
    lib_relay = _run_4tile_vsr_scenario(
        _vsr_exec.execute_native_vsr_step,
        arch="relayvsr",
        vae_arch="relayvsr_flash",
        two_phase=True,
        vram_budget_bytes=6 * _GIB,
    )
    assert len(lib_relay.session_begins) == 1
    assert lib_relay.session_begins[0]["num_steps"] == 4
    assert len(lib_relay.session_ends) == 1
    assert [(c["step_index"], c["total_steps"]) for c in lib_relay.step_calls] == [(0, 4), (1, 4), (2, 4), (3, 4)]
    assert [c["step_index"] + 1 == c["total_steps"] for c in lib_relay.step_calls] == [False, False, False, True]

    # 2. FlashVSR 4-tile with total_stream_chunks=1 & is_final_stream_chunk=True keeps FINAL_STREAM_CHUNK flag
    lib_flash = _run_4tile_vsr_scenario(
        _vsr_exec.execute_native_vsr_step,
        arch="flashvsr",
        vae_arch="flashvsr_tcdecoder",
        stream_chunk_index=0,
        total_stream_chunks=1,
        is_final_stream_chunk=True,
    )
    assert len(lib_flash.session_begins) == 1
    assert lib_flash.session_begins[0]["num_steps"] == 4
    assert [(c["step_index"], c["total_steps"]) for c in lib_flash.step_calls] == [(0, 4), (1, 4), (2, 4), (3, 4)]
    assert all(c["vsr_flags"] & _qfe.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK for c in lib_flash.step_calls)

    # 3. SeedVR2-style frame offset (stream_chunk_index=5, total_stream_chunks=None) does NOT corrupt step_index
    lib_seed = _run_4tile_vsr_scenario(
        _vsr_exec.execute_native_vsr_step,
        arch="relayvsr",
        vae_arch="relayvsr_flash",
        stream_chunk_index=5,
        total_stream_chunks=None,
    )
    assert [(c["step_index"], c["total_steps"]) for c in lib_seed.step_calls] == [(0, 4), (1, 4), (2, 4), (3, 4)]

    # 4. Single-tile preserves (0, 1) and bp.num_steps=1
    lib_single = _run_4tile_vsr_scenario(
        _vsr_exec.execute_native_vsr_step,
        arch="relayvsr",
        vae_arch="relayvsr_flash",
        single_tile=True,
    )
    assert lib_single.session_begins[0]["num_steps"] == 1
    assert [(c["step_index"], c["total_steps"]) for c in lib_single.step_calls] == [(0, 1)]


def test_p01a_direct_multichunk_reuse_key_and_exception_cleanup() -> None:
    lib = _make_fake_vsr_lib()
    xfm_ctx = types.SimpleNamespace(xfm=ctypes.c_void_p(0x3333), device_id=0)
    vae_ctx = types.SimpleNamespace(vae=ctypes.c_void_p(0x4444), device_id=0)
    tile = torch.zeros((5, 64, 64, 3), dtype=torch.float32)

    with (
        mock.patch.object(_vabi, "has_vsr_capi", return_value=True),
        mock.patch.object(_vabi, "assert_vsr_engine_version", return_value=None),
        _vabi.vsr_session_scope(max_tile_w=128, max_tile_h=128, low_vram_mode=False),
    ):
        for ci in range(3):
            _vsr_exec.execute_native_vsr_step(
                lib,
                xfm_ctx=xfm_ctx,
                vae_ctx=vae_ctx,
                tile_rgb=tile,
                out_h=128,
                out_w=128,
                sigma=0.5,
                seed=7,
                arch="relayvsr",
                vae_arch="relayvsr_flash",
                reset_cache=(ci == 0),
                stream_chunk_index=ci,
                total_stream_chunks=3,
                upscale_factor=2,
                torch_mod=torch,
            )
        # Changing total_steps from 3 to 2 MUST reopen session rather than reusing stale num_steps=3 session
        _vsr_exec.execute_native_vsr_step(
            lib,
            xfm_ctx=xfm_ctx,
            vae_ctx=vae_ctx,
            tile_rgb=tile,
            out_h=128,
            out_w=128,
            sigma=0.5,
            seed=7,
            arch="relayvsr",
            vae_arch="relayvsr_flash",
            reset_cache=True,
            stream_chunk_index=0,
            total_stream_chunks=2,
            upscale_factor=2,
            torch_mod=torch,
        )
    assert [b["num_steps"] for b in lib.session_begins] == [3, 2]
    assert [(c["step_index"], c["total_steps"]) for c in lib.step_calls] == [(0, 3), (1, 3), (2, 3), (0, 2)]

    # Exception mid-tile resets _VSR_TILE_STEP_CTX to None
    def _boom(*_a: Any) -> Any:
        assert _vsr_exec._VSR_TILE_STEP_CTX.get() == (0, 4)
        raise RuntimeError("tile boom")

    with (
        mock.patch.object(_vabi, "_probe_total_vram_bytes", return_value=0),
        mock.patch.object(_vabi, "_probe_free_vram_bytes", return_value=0),
        pytest.raises(RuntimeError, match="tile boom"),
    ):
        _vsr_exec.run_tiled_upscale(
            torch.zeros((1, 128, 128, 3), dtype=torch.float32),
            256,
            256,
            scale_factor=2,
            align_multiple=8,
            tile_size=128,
            tile_overlap=0,
            vram_budget_bytes=24 * _GIB,
            bytes_per_out_px=64,
            tile_fn=_boom,
            lib=None,
            device_id=0,
            torch_mod=torch,
        )
    assert _vsr_exec._VSR_TILE_STEP_CTX.get() is None


def test_p01a_mutation_hardcoded_0_1_fails_multitile_assertion() -> None:
    mut_ns = _load_mutated_module(
        "qf_internal/vsr/execute_step.py",
        "qf_vsr_exec_mut_0_1",
        [
            (
                "    eff_step_index, eff_total_steps = _resolve_vsr_step_progress(\n"
                "        stream_chunk_index,\n"
                "        total_stream_chunks,\n"
                "        tile_index=tile_index,\n"
                "        total_tiles=total_tiles,\n"
                "    )",
                "    eff_step_index, eff_total_steps = 0, 1",
            )
        ],
    )
    lib_mut = _run_4tile_vsr_scenario(
        mut_ns["execute_native_vsr_step"],
        arch="relayvsr",
        vae_arch="relayvsr_flash",
        two_phase=True,
        vram_budget_bytes=6 * _GIB,
    )
    assert all(c["step_index"] + 1 == c["total_steps"] for c in lib_mut.step_calls)


# ---------------------------------------------------------------------------
# P0-1b: kandinsky_sr.py ImageSR multi-tile step_index & total_steps
# ---------------------------------------------------------------------------


def _imagesr_manifest(variant: str = "base_4b") -> dict[str, Any]:
    return {
        "family": "kandinsky_imagesr",
        "variant": variant,
        "vsr_config": {
            "spatial_scale": 8,
            "temporal_scale": 1,
            "align_multiple": 8,
            "latent_channels": 16,
            "pixel_channels": 3,
            "vae_scaling_factor": 1.0,
            "vae_shift_factor": 0.0,
            "weight_clamp_eps": 1e-6,
            "flash_min_padded_side": 256,
            "flash_weight_clamp_eps": 1e-6,
            "default_luminance_weight": 0.5,
            "default_fidelity_blend": 0.5,
            "default_wavelet_levels": 3,
        },
    }


def _fake_cpu_torch_mod() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=torch.device,
        float32=torch.float32,
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        zeros=torch.zeros,
        ones=torch.ones,
        nn=torch.nn,
    )


def test_p01b_imagesr_multitile_and_single_tile_step_indices() -> None:
    fake_torch = _fake_cpu_torch_mod()

    # 1. Base 4B 4-tile with runner: records (0..3, 4)
    seen_runner: list[tuple[int, int]] = []

    def _runner(op: str, tensor: Any, **kwargs: Any) -> Any:
        if op == "encode":
            return torch.zeros((1, 16, 1, int(kwargs["h_lat"]), int(kwargs["w_lat"])), dtype=torch.float32)
        if op == "dit_step":
            seen_runner.append((int(kwargs["step_index"]), int(kwargs["total_steps"])))
            return torch.zeros_like(tensor)
        if op == "decode":
            return torch.full((1, 3, 1, int(kwargs["out_h"]), int(kwargs["out_w"])), 0.5, dtype=torch.float32)
        raise AssertionError(op)

    _ksr._run_imagesr_sample(
        torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
        pipe={"family": "kandinsky_imagesr", "variant": "base_4b", "manifest": _imagesr_manifest("base_4b"), "_runner": _runner},
        factor=1,
        timestep=0.1,
        tile_size=256,
        tile_overlap=0,
        color_mode="none",
        torch_mod=fake_torch,
    )
    assert seen_runner == [(0, 4), (1, 4), (2, 4), (3, 4)]

    # 2. Base 4B 4-tile native path: 1 hoisted session (num_steps=4) & strict 4x encode -> 4x dit -> 4x decode
    lib_nat = _make_fake_imagesr_lib()
    pipe_nat = {
        "family": "kandinsky_imagesr",
        "variant": "base_4b",
        "manifest": _imagesr_manifest("base_4b"),
        "_lib": lib_nat,
        "_xfm_ctx": types.SimpleNamespace(xfm=ctypes.c_void_p(0x5555), device_id=0),
        "_vae_ctx": types.SimpleNamespace(vae=ctypes.c_void_p(0x6666), device_id=0),
    }
    _ksr._run_imagesr_sample(
        torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
        pipe=pipe_nat,
        factor=1,
        timestep=0.1,
        tile_size=256,
        tile_overlap=0,
        color_mode="none",
        torch_mod=fake_torch,
    )
    assert lib_nat.ops == ["encode"] * 4 + ["dit_step"] * 4 + ["decode"] * 4
    assert len(lib_nat.session_begins) == 1
    assert lib_nat.session_begins[0]["num_steps"] == 4
    assert len(lib_nat.session_ends) == 1
    assert [(s["step_index"], s["total_steps"]) for s in lib_nat.dit_steps] == [(0, 4), (1, 4), (2, 4), (3, 4)]

    # 3. Base 4B single-tile preserves (0, 1)
    lib_1t = _make_fake_imagesr_lib()
    pipe_1t = dict(pipe_nat, _lib=lib_1t)
    _ksr._run_imagesr_sample(
        torch.full((1, 3, 256, 256), 0.5, dtype=torch.float32),
        pipe=pipe_1t,
        factor=1,
        timestep=0.1,
        tile_size=256,
        tile_overlap=0,
        color_mode="none",
        torch_mod=fake_torch,
    )
    assert lib_1t.session_begins[0]["num_steps"] == 1
    assert [(s["step_index"], s["total_steps"]) for s in lib_1t.dit_steps] == [(0, 1)]

    # 4. Flash 2B multi-tile VAE still runs single full-image DiT step (0, 1)
    lib_fl = _make_fake_imagesr_lib()
    pipe_fl = {
        "family": "kandinsky_imagesr",
        "variant": "flash_2b",
        "manifest": _imagesr_manifest("flash_2b"),
        "_lib": lib_fl,
        "_xfm_ctx": types.SimpleNamespace(xfm=ctypes.c_void_p(0x7777), device_id=0),
        "_vae_ctx": types.SimpleNamespace(vae=ctypes.c_void_p(0x8888), device_id=0),
    }
    _ksr._run_imagesr_sample(
        torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
        pipe=pipe_fl,
        factor=1,
        timestep=0.1,
        tile_size=256,
        tile_overlap=0,
        color_mode="none",
        torch_mod=fake_torch,
    )
    assert len(lib_fl.session_begins) == 1
    assert lib_fl.session_begins[0]["num_steps"] == 1
    assert [(s["step_index"], s["total_steps"]) for s in lib_fl.dit_steps] == [(0, 1)]


def test_p01b_imagesr_shape_mismatch_closes_session_and_rejects_bad_batch() -> None:
    fake_torch = _fake_cpu_torch_mod()
    lib_bad = _make_fake_imagesr_lib()
    enc_calls = {"n": 0}

    def _mismatched_encode(_lib: Any, _vae: Any, px_5d: Any, **kwargs: Any) -> Any:
        enc_calls["n"] += 1
        h_l = int(kwargs["h_lat"])
        w_l = int(kwargs["w_lat"]) + (1 if enc_calls["n"] == 2 else 0)
        return torch.zeros((1, 16, 1, h_l, w_l), dtype=torch.float32)

    pipe_bad = {
        "family": "kandinsky_imagesr",
        "variant": "base_4b",
        "manifest": _imagesr_manifest("base_4b"),
        "_lib": lib_bad,
        "_xfm_ctx": types.SimpleNamespace(xfm=ctypes.c_void_p(0x9999), device_id=0),
        "_vae_ctx": types.SimpleNamespace(vae=ctypes.c_void_p(0xAAAA), device_id=0),
    }
    with (
        mock.patch.object(_ksr, "_native_vae_encode", side_effect=_mismatched_encode),
        pytest.raises(ValueError, match="differs from session shape"),
    ):
        _ksr._run_imagesr_sample(
            torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
            pipe=pipe_bad,
            factor=1,
            timestep=0.1,
            tile_size=256,
            tile_overlap=0,
            color_mode="none",
            torch_mod=fake_torch,
        )
    assert len(lib_bad.session_begins) == 1
    assert len(lib_bad.session_ends) == 1

    with pytest.raises(ValueError, match="requires B==1"):
        _ksr._run_imagesr_sample(
            torch.full((2, 3, 256, 256), 0.5, dtype=torch.float32),
            pipe={
                "family": "kandinsky_imagesr",
                "variant": "flash_2b",
                "manifest": _imagesr_manifest("flash_2b"),
                "_runner": lambda op, t, **_kw: torch.zeros((2, 16, 1, 32, 32)) if op == "encode" else t,
            },
            factor=1,
            timestep=0.1,
            tile_size=256,
            tile_overlap=0,
            color_mode="none",
            torch_mod=fake_torch,
        )


def test_p01b_mutation_hardcoded_0_1_in_imagesr_fails_multitile() -> None:
    mut_ns = _load_mutated_module(
        "qf_internal/vsr/kandinsky_sr.py",
        "qf_ksr_mut_0_1",
        [
            ("step_index=s_idx,\n                total_steps=t_steps,", "step_index=0,\n                total_steps=1,"),
        ],
    )
    lib_mut = _make_fake_imagesr_lib()
    mut_ns["_run_imagesr_sample"](
        torch.full((1, 3, 512, 512), 0.5, dtype=torch.float32),
        pipe={
            "family": "kandinsky_imagesr",
            "variant": "base_4b",
            "manifest": _imagesr_manifest("base_4b"),
            "_lib": lib_mut,
            "_xfm_ctx": types.SimpleNamespace(xfm=ctypes.c_void_p(0xBBBB), device_id=0),
            "_vae_ctx": types.SimpleNamespace(vae=ctypes.c_void_p(0xCCCC), device_id=0),
        },
        factor=1,
        timestep=0.1,
        tile_size=256,
        tile_overlap=0,
        color_mode="none",
        torch_mod=_fake_cpu_torch_mod(),
    )
    assert all((s["step_index"], s["total_steps"]) == (0, 1) for s in lib_mut.dit_steps)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
