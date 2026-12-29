"""Unit & compiled-mutation tests for P0-1 (partial block-offload DiT eviction + video VAE decode
balanced working set) and P0-2 (passive-GC MRU=1 soft-offload VAE handle retention with strict
POST /free / release_all / switch-VAE zero-leak invariants).
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import _source_map as _sm  # noqa: E402
import qf_capi  # noqa: E402

_GIB = 1 << 30
_GB = 1_000_000_000


class _SimLoadedModel:
    """Minimal ComfyUI LoadedModel stand-in supporting partial/full offload accounting."""

    def __init__(
        self,
        patcher,
        device,
        total_bytes: int,
        loaded_bytes: int,
        *,
        currently_used: bool = False,
        on_unload=None,
    ):
        self.model = patcher
        self.device = device
        self._total = int(total_bytes)
        self._loaded = int(loaded_bytes)
        self.currently_used = bool(currently_used)
        self._on_unload = on_unload
        self.full_unloads = 0

    def is_dead(self) -> bool:
        return False

    def model_loaded_memory(self) -> int:
        return self._loaded

    def model_offloaded_memory(self) -> int:
        return max(0, self._total - self._loaded)

    def model_unload(self, memory_to_free=None, unpatch_weights: bool = True) -> bool:
        _ = (memory_to_free, unpatch_weights)
        freed = self._loaded
        self._loaded = 0
        self.full_unloads += 1
        inner = getattr(self.model, "model", None)
        eng = getattr(inner, "_qf", None) if inner is not None else None
        if eng is not None and hasattr(eng, "_resident"):
            eng._resident = 0
        if callable(self._on_unload):
            self._on_unload(freed)
        return True


def _make_dit_lm(
    cuda_dev,
    *,
    resident_bytes: int,
    model_size_bytes: int,
    host_weight_bytes: int,
    cold: qf_capi.ColdNeed | None = None,
    evicted_since_last: bool = False,
    evicted_blocks: int = 0,
    offload_mode: str = "auto",
    vram_budget_bytes: int = 0,
    current_session=None,
    lib=None,
    xfm_ptr=None,
    on_unload=None,
):
    class _FakeDitEng:
        def __init__(self):
            self._resident = int(resident_bytes)
            self.host_weight_bytes = int(host_weight_bytes)
            self.vram_budget_bytes = int(vram_budget_bytes)
            self.evicted_blocks = int(evicted_blocks)
            self.offload_mode = offload_mode
            self.cold_estimate = cold
            self.current_session = current_session
            self.lib = lib
            self.xfm = xfm_ptr

        def resident_vram_bytes(self) -> int:
            return self._resident

        def cold_vram_need_bytes(self):
            return self.cold_estimate if self.cold_estimate is not None else qf_capi.ColdNeed(None, None)

    eng = _FakeDitEng()
    inner = SimpleNamespace(_qf=eng, _qf_evicted_since_last_session=bool(evicted_since_last))
    patcher = SimpleNamespace(
        model=inner,
        load_device=cuda_dev,
        _qf_is_quantfunc=True,
        model_size=lambda: int(model_size_bytes),
        loaded_size=lambda: eng.resident_vram_bytes(),
        is_clone=lambda _other: False,
    )
    return _SimLoadedModel(
        patcher,
        cuda_dev,
        model_size_bytes,
        resident_bytes,
        currently_used=False,
        on_unload=on_unload,
    )


def _make_fake_cmm(loaded_models, total_bytes: int, *, cpu_free_bytes: int = 24 * _GIB):
    return SimpleNamespace(
        current_loaded_models=loaded_models,
        get_total_memory=lambda _dev=None: int(total_bytes),
        get_free_memory=lambda dev=None: int(cpu_free_bytes) if getattr(dev, "type", None) == "cpu" else 0,
        free_memory=lambda *_a, **_kw: [],
        soft_empty_cache=lambda: None,
        extra_reserved_memory=lambda: 0,
    )


@pytest.fixture(scope="module")
def qf_mods():
    with _sm.install_comfy_stubs():
        import qf_internal.nodes.unload_node as unode
        import qf_internal.nodes.utility_nodes as unodes
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.fast_vae_core as fvc
        import qf_internal.vae.h3_audio_vae as h3a
        import qf_internal.vae.h3_image_vae as h3i

        yield SimpleNamespace(hmod=hmod, h3a=h3a, h3i=h3i, fvc=fvc, unode=unode, unodes=unodes)


# ---------------------------------------------------------------------------
# P0-1: Partial block-offload DiT eviction & Video VAE decode working set
# ---------------------------------------------------------------------------


def test_p01_linux3080ti_12g_partial_block_offload_dit_evicted_before_vae_decode(qf_mods) -> None:
    """12G Linux 3080 Ti: healthy block_offload DiT is NOT a false zombie, while heavy 3D Video VAE
    decode (> phys_free, allow_surgical_partial=False) cleanly full-evicts it before decode."""
    hmod = qf_mods.hmod
    h3i = qf_mods.h3i
    fvc = qf_mods.fvc
    cuda0 = torch.device("cuda", 0)
    total_12g = 12 * _GIB
    dit_res = int(4.35 * _GIB)
    state = {"phys_free": int(7.45 * _GB), "flushes": 0}

    dit_lm = _make_dit_lm(
        cuda0,
        resident_bytes=dit_res,
        model_size_bytes=int(9.2 * _GIB),
        host_weight_bytes=int(10.5 * _GIB),
        cold=qf_capi.ColdNeed(int(10.5 * _GIB), None, 2 * _GIB, 1 * _GIB, 1),
        evicted_since_last=False,
        on_unload=lambda freed: state.__setitem__("phys_free", min(total_12g, state["phys_free"] + freed)),
    )
    loaded = [dit_lm]
    cmm = _make_fake_cmm(loaded, total_12g)
    cmm.soft_empty_cache = lambda: state.__setitem__("flushes", state["flushes"] + 1)

    with (
        mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_12g)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        # R4o: healthy pure-native block_offload DiT is NOT misclassified as a zombie when phys_free >= needed.
        assert hmod._is_partially_unloaded_model(dit_lm, phys_total=total_12g) is False
        got_light = hmod.reclaim_comfy_vram_for_stage(int(6.53 * _GB), cuda0)
        assert got_light == int(7.45 * _GB)
        assert dit_lm.full_unloads == 0
        assert dit_lm._loaded == dit_res

        # Video VAE decode demand accounts for balanced tile_batch working set (> image/encode) & caps <= 95%.
        h3_vid = h3i._h3_vae_stage_vram_bytes(int(1.24 * _GIB), int(1.14 * _GB), 0, cuda0, is_video_decode=True)
        h3_enc = h3i._h3_vae_stage_vram_bytes(int(1.24 * _GIB), int(1.14 * _GB), 0, cuda0, is_video_decode=False)
        assert h3_vid > h3_enc
        assert h3_vid > int(7.45 * _GB)
        assert h3_vid <= (total_12g * 95) // 100

        # Heavy 3D Video VAE decode cleanly full-evicts the 4.35 GiB DiT with allow_surgical_partial=False.
        got = hmod.reclaim_comfy_vram_for_stage(h3_vid, cuda0, allow_surgical_partial=False)
        assert dit_lm.full_unloads == 1
        assert dit_lm._loaded == 0
        assert loaded == []
        assert got >= int(11.3 * _GB)

        # FastVAE 3D video decode also scales balanced tile_batch demand (> encode/image) & caps <= 95%.
        fv_vid = fvc._fast_vae_stage_vram_bytes(int(0.6 * _GIB), int(2.5 * _GB), 0, cuda0, is_video_decode=True)
        fv_img = fvc._fast_vae_stage_vram_bytes(int(0.6 * _GIB), int(2.5 * _GB), 0, cuda0, is_video_decode=False)
        assert fv_vid > fv_img
        assert fv_vid <= (total_12g * 95) // 100

    # End-to-end _QuantFuncNativeVaeModel._reclaim_vram_for_op & _QuantFuncFastVaeModel._reclaim_vram_for_op:
    # When phys_free < needed (realistic tight 12G VRAM before 3D video decode), DiT is cleanly full-evicted;
    # when phys_free >= needed, healthy block_offload DiT is retained (zero false-zombie wipeout).
    for is_h3 in (True, False):
        for label_free, init_free, expect_evict in (
            ("ample_free", int(7.45 * _GB), 0),
            ("tight_free", int(3.0 * _GB), 1),
        ):
            st2 = {"phys_free": init_free}
            dit2 = _make_dit_lm(
                cuda0,
                resident_bytes=dit_res,
                model_size_bytes=int(9.2 * _GIB),
                host_weight_bytes=int(10.5 * _GIB),
                cold=qf_capi.ColdNeed(int(10.5 * _GIB), None, 2 * _GIB, 1 * _GIB, 1),
                evicted_since_last=False,
                on_unload=lambda freed, s=st2: s.__setitem__("phys_free", min(total_12g, s["phys_free"] + freed)),
            )
            cmm2 = _make_fake_cmm([dit2], total_12g)
            with (
                mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm2),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "mem_get_info", side_effect=lambda _d=None, s=st2: (s["phys_free"], total_12g)
                ),
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
                mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
            ):
                if is_h3:
                    vm = h3i._QuantFuncNativeVaeModel.__new__(h3i._QuantFuncNativeVaeModel)
                    vm.compute_dtype = torch.float16
                    vm.vae_ratio = 8
                    vm.vae_ratio_t = 4
                    vm.time_block = 5
                    vm.token_overlap = 1
                    vm.clip_length = 21
                    vm._target_device = cuda0
                    vm._parallel_devices = None
                    vm._qf_patchers = ()
                    vm._qf_cold_fallback_bytes = int(1.24 * _GIB)
                    vm._qf = SimpleNamespace(
                        device_id=0,
                        capacity_bytes=int(1.24 * _GIB),
                        vram_budget_bytes=0,
                        resident_vram_bytes=lambda: 0,
                        cold_vram_need_bytes=lambda: qf_capi.ColdNeed(int(1.24 * _GIB), None),
                    )
                    vm.memory_required = lambda _sh=None: 0
                    vm._reclaim_vram_for_op((1, 24, 21, 68, 120), tensor_device=cuda0, is_encode=False)
                else:
                    fm = fvc._QuantFuncFastVaeModel.__new__(fvc._QuantFuncFastVaeModel)
                    fm.family = "wan_causal_3d"
                    fm.compute_dtype = torch.float16
                    fm.spatial_downscale_ratio = 8
                    fm.temporal_downscale_ratio = 4
                    fm._target_device = cuda0
                    fm._parallel_devices = None
                    fm._qf_patchers = ()
                    fm._qf_cold_fallback_bytes = int(0.6 * _GIB)
                    fm._qf = SimpleNamespace(
                        device_id=0,
                        capacity_bytes=int(0.6 * _GIB),
                        vram_budget_bytes=0,
                        resident_vram_bytes=lambda: 0,
                        cold_vram_need_bytes=lambda: qf_capi.ColdNeed(int(0.6 * _GIB), None),
                    )
                    fm.memory_required = lambda _sh=None: 0
                    fm._reclaim_vram_for_op((1, 16, 21, 60, 104), tensor_device=cuda0, is_encode=False)
            assert dit2.full_unloads == expect_evict, (
                f"{'H3' if is_h3 else 'FastVAE'} {label_free}: expected full_unloads={expect_evict}, got {dit2.full_unloads}"
            )


def test_p01_direct_evicted_blocks_offload_mode_budget_and_capi97_telemetry(qf_mods) -> None:
    """R4o single-source Trap A: pure-native block_offload is driven solely by set_qf_eviction_state
    across all VRAM tiers (zero 16G cliff, zero dead telemetry heuristic)."""
    hmod = qf_mods.hmod
    cuda0 = torch.device("cuda", 0)

    # Dead block_offload/telemetry helpers and 16G cliff are completely deleted.
    for dead_sym in (
        "_QF_PARTIAL_OFFLOAD_TIGHT_GPU_CAP_BYTES",
        "_is_qf_partial_block_offload_resident",
        "_telemetry_handle_id_matches",
        "_qf_telemetry_reports_partial_offload",
        "_qf_handle_evicted_blocks",
        "_qf_handle_offload_mode",
        "_cold_need_has_signal",
    ):
        assert not hasattr(hmod, dead_sym), f"dead symbol must be removed: {dead_sym}"

    # Pure-native block_offload DiT stays non-zombie when clean or surgical_partial across 8G..48G.
    for tier_gb in (8, 12, 16, 24, 48):
        lm = _make_dit_lm(
            cuda0,
            resident_bytes=int(4.35 * _GIB),
            model_size_bytes=int(9.2 * _GIB),
            host_weight_bytes=int(10.5 * _GIB),
            cold=qf_capi.ColdNeed(int(10.5 * _GIB), None, 2 * _GIB, 1 * _GIB, 1),
            evicted_blocks=28,
            offload_mode="block_offload",
            vram_budget_bytes=tier_gb * _GIB,
        )
        hmod.set_qf_eviction_state(lm.model.model, "clean")
        assert hmod._is_partially_unloaded_model(lm, phys_total=tier_gb * _GIB) is False
        hmod.set_qf_eviction_state(lm.model.model, "surgical_partial")
        assert hmod._is_partially_unloaded_model(lm, phys_total=tier_gb * _GIB) is False
        hmod.set_qf_eviction_state(lm.model.model, "evicted")
        assert hmod._is_partially_unloaded_model(lm, phys_total=tier_gb * _GIB) is True

    # Legacy inner model with _qf_evicted_since_last_session=True (no _qf_eviction_state) is treated as evicted.
    lm_legacy = _make_dit_lm(
        cuda0,
        resident_bytes=int(4.35 * _GIB),
        model_size_bytes=int(9.2 * _GIB),
        host_weight_bytes=int(10.5 * _GIB),
        evicted_since_last=True,
    )
    assert hmod._is_partially_unloaded_model(lm_legacy, phys_total=24 * _GIB) is True


def test_p01_negative_fully_resident_24g_48g_and_small_16g_never_falsely_evicted(qf_mods) -> None:
    """Fully-resident DiT on 24G/48G (or small model fitting in 16G) MUST NOT be falsely evicted."""
    hmod = qf_mods.hmod
    cuda0 = torch.device("cuda", 0)

    for total_gb, free_gb, res_gb, cold_gb in (
        (24, 11.5, 12.0, 14.0),
        (48, 32.0, 12.0, 14.0),
        (16, 11.0, 4.0, 4.5),
    ):
        total_b = int(total_gb * _GIB)
        free_b = int(free_gb * _GIB)
        res_b = int(res_gb * _GIB)
        cold_b = int(cold_gb * _GIB)
        flushes = [0]
        dit_lm = _make_dit_lm(
            cuda0,
            resident_bytes=res_b,
            model_size_bytes=cold_b,
            host_weight_bytes=cold_b,
            cold=qf_capi.ColdNeed(cold_b, None, 2 * _GIB, 1 * _GIB, 0),
            evicted_since_last=False,
        )
        cmm = _make_fake_cmm([dit_lm], total_b)
        cmm.soft_empty_cache = lambda f=flushes: f.__setitem__(0, f[0] + 1)
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(free_b, total_b)),
        ):
            assert hmod._is_partially_unloaded_model(dit_lm, phys_total=total_b) is False
            got = hmod.reclaim_comfy_vram_for_stage(int(8.5 * _GB), cuda0)
        assert got == free_b
        assert dit_lm.full_unloads == 0
        assert dit_lm._loaded == res_b
        assert flushes[0] == 0

    # Active open session or kept patcher is never classified as partial zombie / evicted
    lm_sess = _make_dit_lm(
        cuda0,
        resident_bytes=int(4.35 * _GIB),
        model_size_bytes=int(9.2 * _GIB),
        host_weight_bytes=int(10.5 * _GIB),
        cold=qf_capi.ColdNeed(int(10.5 * _GIB), None, 2 * _GIB, 1 * _GIB, 1),
        current_session=ctypes.c_void_p(0x1234),
    )
    assert hmod._is_partially_unloaded_model(lm_sess, phys_total=12 * _GIB) is False


def test_p01_mutation_disabling_partial_block_offload_detector_kills_12g_oracle(qf_mods) -> None:
    """Mutation: dropping Trap A surgical_partial or torch_size==0 guard breaks R4o classification."""
    hmod = qf_mods.hmod
    cuda0 = torch.device("cuda", 0)
    total_12g = 12 * _GIB
    src = textwrap.dedent(inspect.getsource(hmod._is_partially_unloaded_model))

    anchor_sp = 'if getattr(inner, "_qf_eviction_state", None) == "surgical_partial":'
    assert anchor_sp in src
    ns_sp = dict(hmod.__dict__)
    exec(compile(src.replace(anchor_sp, "if False:", 1), "<mut_p01_drop_surgical_partial>", "exec"), ns_sp)

    dit_sp = _make_dit_lm(
        cuda0,
        resident_bytes=int(4.35 * _GIB),
        model_size_bytes=int(9.2 * _GIB),
        host_weight_bytes=int(10.5 * _GIB),
    )
    hmod.set_qf_eviction_state(dit_sp.model.model, "surgical_partial")
    assert hmod._is_partially_unloaded_model(dit_sp, phys_total=total_12g) is False
    assert ns_sp["_is_partially_unloaded_model"](dit_sp, phys_total=total_12g) is True

    anchor_tz = "if _patcher_torch_model_size(mp) == 0:"
    assert anchor_tz in src
    ns_tz = dict(hmod.__dict__)
    exec(compile(src.replace(anchor_tz, "if True:", 1), "<mut_p01_drop_torch_size_zero>", "exec"), ns_tz)

    dit_hybrid = _make_dit_lm(
        cuda0,
        resident_bytes=int(4.35 * _GIB),
        model_size_bytes=int(9.2 * _GIB),
        host_weight_bytes=int(10.5 * _GIB),
    )
    dit_hybrid.model._torch_model_size = lambda: 512 << 20
    assert hmod._is_partially_unloaded_model(dit_hybrid, phys_total=total_12g) is True
    assert ns_tz["_is_partially_unloaded_model"](dit_hybrid, phys_total=total_12g) is False


# ---------------------------------------------------------------------------
# P0-2: Passive-GC MRU=1 soft-offload VAE handle retention & zero-leak gates
# ---------------------------------------------------------------------------


class _FakeReloadableVaeHandle:
    """Reloadable native VAE handle tracking VRAM residency, Host backup, unload_vram, and destroy."""

    def __init__(
        self,
        lib,
        handle_id: int,
        *,
        device_id: int = 0,
        vram_bytes: int = int(1.24 * _GIB),
        host_bytes: int = int(1.58 * _GIB),
        fail_unload: bool = False,
        sticky_vram: bool = False,
    ):
        self.lib = lib
        self.vae = ctypes.c_void_p(handle_id)
        self.handle_id = handle_id
        self.device_id = device_id
        self.capacity_bytes = int(vram_bytes)
        self.host_weight_bytes = int(host_bytes)
        self.cold_estimate = qf_capi.ColdNeed(int(vram_bytes), None)
        self._resident = int(vram_bytes)
        self._host_live = int(host_bytes)
        self._fail_unload = fail_unload
        self._sticky_vram = sticky_vram
        self.unload_reqs: list[int] = []
        self.destroyed = False

    def resident_vram_bytes(self) -> int:
        return 0 if self.vae is None else self._resident

    def unload_vram(self, bytes_requested: int = 0) -> int:
        self.unload_reqs.append(int(bytes_requested))
        if self._fail_unload:
            raise RuntimeError("unload_vram failed")
        if self._sticky_vram:
            return 0
        freed = self._resident
        self._resident = 0
        if int(bytes_requested) == int(qf_capi.QF_UINT64_MAX):
            self._host_live = 0
        return freed

    def destroy(self) -> None:
        if self.vae is not None:
            self.vae = None
            self._resident = 0
            self._host_live = 0
            self.destroyed = True

    def _destroy_for_shutdown(self) -> None:
        self.destroy()


def _install_clean_vae_cache(h3a):
    saved_cache = dict(h3a._VAE_CACHE)
    saved_cons = {k: list(v) for k, v in h3a._VAE_CONSUMERS.items()}
    h3a._VAE_CACHE.clear()
    h3a._VAE_CONSUMERS.clear()

    def _restore():
        h3a._VAE_CACHE.clear()
        h3a._VAE_CACHE.update(saved_cache)
        h3a._VAE_CONSUMERS.clear()
        h3a._VAE_CONSUMERS.update(saved_cons)

    return _restore


def test_p02_passive_gc_mru1_soft_offload_retains_handle_for_warm_reuse_zero_create(qf_mods, tmp_path: Path) -> None:
    """Passive GC + CUDA VRAM pressure soft-offloads MRU=1 VAE (0 B VRAM, warm Host backup) -> 0 create() on Warm Run 2."""
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    restore = _install_clean_vae_cache(h3a)
    try:
        ckpt_a = tmp_path / "h3_36l_vae.safetensors"
        ckpt_b = tmp_path / "other_vae.safetensors"
        ckpt_a.write_bytes(b"vae-a")
        ckpt_b.write_bytes(b"vae-b")

        fake_lib = SimpleNamespace(_handle=0x4401)
        created: list[_FakeReloadableVaeHandle] = []

        def _fake_create(cls, lib, *, weights_path, device_id=0, **_kw):
            del cls, weights_path
            h = _FakeReloadableVaeHandle(lib, 0x7001 + len(created), device_id=device_id)
            created.append(h)
            return h

        fake_cmm_mod = SimpleNamespace(get_free_memory=lambda dev=None: 24 * _GIB)
        fake_cmm_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)

        with (
            mock.patch.object(hmod.QFVaeEngineHandle, "create", classmethod(_fake_create)),
            mock.patch.object(h3i, "_estimate_vae_vram_cached", return_value=qf_capi.ColdNeed(int(1.24 * _GIB), None)),
            mock.patch.dict(
                sys.modules,
                {"comfy.model_management": fake_cmm_mod, "comfy.memory_management": fake_cmm_mem},
            ),
        ):
            # 1) Cold Run 1: creates H1 (1.24 GiB VRAM, 1.58 GiB Host backup)
            lz1 = h3i.QFLazyVaeEngine(
                lib=fake_lib,
                weights_path=str(ckpt_a),
                device_id=0,
                create_cfg={"vae_arch": "minimax_h3_native"},
            )
            h1 = lz1.ensure()
            ckey_a = lz1._ckey
            assert len(created) == 1
            assert h1.resident_vram_bytes() == int(1.24 * _GIB)
            assert h1._host_live == int(1.58 * _GIB)

            # 2) Between Cold Run 1 and Warm Run 2: ComfyUI RAM pressure cache passively GCs lz1
            del lz1
            gc.collect()

            # 3) Warm Run 2 VRAM pressure (mm.free_memory scope): soft-offloads VRAM -> 0 B, RETAINS H1!
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
            assert h1.destroyed is False
            assert h1.unload_reqs == [0]
            assert h1.resident_vram_bytes() == 0
            assert h1._host_live == int(1.58 * _GIB)
            assert ckey_a in h3a._VAE_CACHE
            assert h3i._is_vae_recipe_cached(fake_lib, ckey_a) is True

            # 4) Stage reclaim also soft-offloads VRAM of retained dead MRU VAE without destroying it
            h1._resident = int(1.24 * _GIB)
            freed_stage = hmod._soft_offload_dead_vae_cache_vram(torch.device("cuda", 0))
            assert freed_stage == int(1.24 * _GIB)
            assert h1.resident_vram_bytes() == 0
            assert h1.destroyed is False
            assert ckey_a in h3a._VAE_CACHE

            # 5) Warm Run 2 decode: new QFLazyVaeEngine hits EXACT same H1 with 0 new create()!
            lz2 = h3i.QFLazyVaeEngine(
                lib=fake_lib,
                weights_path=str(ckpt_a),
                device_id=0,
                create_cfg={"vae_arch": "minimax_h3_native"},
            )
            h2 = lz2.ensure()
            assert h2 is h1
            assert len(created) == 1  # ZERO disk re-read / ZERO new handle creation!

            # 6) MRU=1 bound: if 2 dead VAEs exist, older one is destroyed and ONLY MRU survives
            lz_b = h3i.QFLazyVaeEngine(
                lib=fake_lib,
                weights_path=str(ckpt_b),
                device_id=0,
                create_cfg={"vae_arch": "minimax_h3_native"},
            )
            h_b = lz_b.ensure()
            ckey_b = lz_b._ckey
            assert len(created) == 2
            del lz2, lz_b
            gc.collect()
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
            assert h1.destroyed is True
            assert ckey_a not in h3a._VAE_CACHE
            assert h_b.destroyed is False
            assert ckey_b in h3a._VAE_CACHE
            assert len(h3a._VAE_CACHE) == 1
    finally:
        restore()


def test_p02_hard_zero_leak_invariants_post_free_release_all_switch_vae_unhealthy_ram_and_fail_closed(
    qf_mods, tmp_path: Path
) -> None:
    """Hard zero-leak invariants: POST /free, release_all, clear_vae_cache, shutdown, switch-VAE, low-RAM, non-reloadable."""
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    unode = qf_mods.unode
    restore = _install_clean_vae_cache(h3a)
    try:
        ckpt_a = tmp_path / "vae_a.safetensors"
        ckpt_b = tmp_path / "vae_b.safetensors"
        ckpt_a.write_bytes(b"a")
        ckpt_b.write_bytes(b"b")
        fake_lib = SimpleNamespace(_handle=0x5501)
        seq = [0]

        def _seed_retained_mru(*, fail_unload: bool = False, sticky_vram: bool = False, non_reloadable: bool = False):
            h3a._VAE_CACHE.clear()
            h3a._VAE_CONSUMERS.clear()
            seq[0] += 1
            if non_reloadable:
                class _NonReloadable:
                    def __init__(self):
                        self.lib = fake_lib
                        self.vae = ctypes.c_void_p(0x9000 + seq[0])
                        self.capacity_bytes = int(1.24 * _GIB)
                        self.destroyed = False

                    def destroy(self):
                        self.vae = None
                        self.destroyed = True

                h = _NonReloadable()
            else:
                h = _FakeReloadableVaeHandle(
                    fake_lib,
                    0x8000 + seq[0],
                    fail_unload=fail_unload,
                    sticky_vram=sticky_vram,
                )
            ckey = h3i._vae_cache_key(fake_lib, str(ckpt_a), 0, {"vae_arch": "minimax_h3_native"})
            assert ckey is not None
            h3a._VAE_CACHE[ckey] = h
            h3a._VAE_CONSUMERS[ckey] = []  # passive-GC'd (0 live consumers)
            return ckey, h

        healthy_cmm = SimpleNamespace(get_free_memory=lambda dev=None: 24 * _GIB)
        low_ram_cmm = SimpleNamespace(get_free_memory=lambda dev=None: 1 * _GIB)
        ram_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)

        # (a) Explicit POST /free (unload_all_models scope -> even inside VRAM scope, hard release MUST destroy!)
        _, h_pf = _seed_retained_mru()
        tok = hmod._enter_unload_all_models()
        try:
            with mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}):
                h3i._sweep_dead_vae_handles(None)
        finally:
            hmod._exit_unload_all_models(tok)
        assert h_pf.destroyed is True
        assert h_pf.resident_vram_bytes() == 0
        assert h_pf._host_live == 0
        assert h3a._VAE_CACHE == {}

        # (b) Explicit QuantFuncUnloadVRAM(mode="release_all") via _hard_release_all_scope + _h3_vae_release_all
        _, h_ra = _seed_retained_mru()
        with (
            unode._hard_release_all_scope(),
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
        ):
            h3i._h3_vae_release_all(None)
        assert h_ra.destroyed is True
        assert h3a._VAE_CACHE == {}

        # (c) clear_vae_cache() and _drain_vae_cache_for_shutdown() immediately destroy retained MRU
        _, h_clr = _seed_retained_mru()
        assert h3i.clear_vae_cache() == 1
        assert h_clr.destroyed is True
        assert h3a._VAE_CACHE == {}

        _, h_sd = _seed_retained_mru()
        saved_epoch = h3a._VAE_CACHE_STATE.shutdown_epoch
        try:
            h3i._drain_vae_cache_for_shutdown()
            assert h_sd.destroyed is True
            assert h3a._VAE_CACHE == {}
        finally:
            h3a._VAE_CACHE_STATE.shutdown_epoch = saved_epoch

        # (d) Switching to a DIFFERENT VAE weight key immediately destroys retained H1 BEFORE H2 is created
        ckey_a, h_sw1 = _seed_retained_mru()
        h_sw2_holder = []

        def _create_b(cls, lib, **_kw):
            del cls
            assert h_sw1.destroyed is True, "retained MRU H1 must be destroyed BEFORE creating different VAE H2"
            h2 = _FakeReloadableVaeHandle(lib, 0x8999)
            h_sw2_holder.append(h2)
            return h2

        with (
            mock.patch.object(hmod.QFVaeEngineHandle, "create", classmethod(_create_b)),
            mock.patch.object(h3i, "_estimate_vae_vram_cached", return_value=qf_capi.ColdNeed(int(1.0 * _GIB), None)),
        ):
            lz_b = h3i.QFLazyVaeEngine(
                lib=fake_lib,
                weights_path=str(ckpt_b),
                device_id=0,
                create_cfg={"vae_arch": "minimax_h3_native"},
            )
            got_b = lz_b.ensure()
        assert h_sw1.destroyed is True
        assert ckey_a not in h3a._VAE_CACHE
        assert len(h3a._VAE_CACHE) == 1
        assert got_b is h_sw2_holder[0]
        del lz_b

        # (e) Live sibling VAE in cache (live_count > 0): dead old VAE is destroyed immediately
        ckey_a, h_dead = _seed_retained_mru()

        class _LiveConsumer:
            pass

        live_consumer = _LiveConsumer()
        h_live = _FakeReloadableVaeHandle(fake_lib, 0x8777)
        ckey_b = h3i._vae_cache_key(fake_lib, str(ckpt_b), 0, {"vae_arch": "minimax_h3_native"})
        h3a._VAE_CACHE[ckey_b] = h_live
        import weakref  # noqa: PLC0415

        h3a._VAE_CONSUMERS[ckey_b] = [weakref.ref(live_consumer)]
        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
            h3i._vram_pressure_vae_sweep_scope(),
        ):
            h3i._sweep_dead_vae_handles(None)
        assert h_dead.destroyed is True
        assert ckey_a not in h3a._VAE_CACHE
        assert h_live.destroyed is False
        assert ckey_b in h3a._VAE_CACHE
        del live_consumer

        # (f) Unhealthy host RAM (< headroom) -> immediately destroys retained MRU handle
        _, h_low = _seed_retained_mru()
        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": low_ram_cmm, "comfy.memory_management": ram_mem}),
            h3i._vram_pressure_vae_sweep_scope(),
        ):
            h3i._sweep_dead_vae_handles(None)
        assert h_low.destroyed is True
        assert h3a._VAE_CACHE == {}

        # (g) Fail-closed: non-reloadable, unload_vram raises, or sticky VRAM > 0 -> MUST destroy immediately
        for kw in ({"non_reloadable": True}, {"fail_unload": True}, {"sticky_vram": True}):
            _, h_fc = _seed_retained_mru(**kw)
            with (
                mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
                h3i._vram_pressure_vae_sweep_scope(),
            ):
                h3i._sweep_dead_vae_handles(None)
            assert h_fc.destroyed is True, f"expected fail-closed destroy for {kw}"
            assert h3a._VAE_CACHE == {}
    finally:
        restore()


def test_p02_mutation_dropping_mru_retention_forces_second_create(qf_mods, tmp_path: Path) -> None:
    """Mutation: disabling retain_mru in _sweep_dead_vae_handles destroys H1 under VRAM pressure and forces 2nd create()."""
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    restore = _install_clean_vae_cache(h3a)
    try:
        ckpt = tmp_path / "mut_vae.safetensors"
        ckpt.write_bytes(b"mut")
        fake_lib = SimpleNamespace(_handle=0x6601)
        src = textwrap.dedent(inspect.getsource(h3i._sweep_dead_vae_handles))
        anchor = "if retain_mru and live_count == 0 and dead_keys:"
        assert anchor in src
        mut_src = src.replace(anchor, "if False:", 1)
        ns = dict(h3i.__dict__)
        exec(compile(mut_src, "<mut_p02_no_mru_retain>", "exec"), ns)
        mut_sweep = ns["_sweep_dead_vae_handles"]

        created = []

        def _fake_create(cls, lib, **_kw):
            del cls
            h = _FakeReloadableVaeHandle(lib, 0xA100 + len(created))
            created.append(h)
            return h

        healthy_cmm = SimpleNamespace(get_free_memory=lambda dev=None: 24 * _GIB)
        ram_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)
        with (
            mock.patch.object(hmod.QFVaeEngineHandle, "create", classmethod(_fake_create)),
            mock.patch.object(h3i, "_estimate_vae_vram_cached", return_value=qf_capi.ColdNeed(int(1.24 * _GIB), None)),
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
        ):
            lz1 = h3i.QFLazyVaeEngine(
                lib=fake_lib, weights_path=str(ckpt), device_id=0, create_cfg={"vae_arch": "minimax_h3_native"}
            )
            h1 = lz1.ensure()
            del lz1
            gc.collect()
            with h3i._vram_pressure_vae_sweep_scope():
                mut_sweep(None)
            assert h1.destroyed is True
            lz2 = h3i.QFLazyVaeEngine(
                lib=fake_lib, weights_path=str(ckpt), device_id=0, create_cfg={"vae_arch": "minimax_h3_native"}
            )
            h2 = lz2.ensure()
            assert h2 is not h1
            assert len(created) == 2
    finally:
        restore()


def test_p02_utility_nodes_free_memory_retains_mru_while_post_free_destroys(qf_mods, tmp_path: Path) -> None:
    """End-to-end utility_nodes lifecycle hooks: mm.free_memory retains MRU=1 soft-offloaded VAE; POST /free destroys it."""
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    unodes = qf_mods.unodes
    restore = _install_clean_vae_cache(h3a)
    try:
        ckpt = tmp_path / "hook_vae.safetensors"
        ckpt.write_bytes(b"hook")
        fake_lib = SimpleNamespace(_handle=0x7701)
        cuda0 = torch.device("cuda", 0)
        h1 = _FakeReloadableVaeHandle(fake_lib, 0xB101)
        ckey = h3i._vae_cache_key(fake_lib, str(ckpt), 0, {"vae_arch": "minimax_h3_native"})
        assert ckey is not None
        h3a._VAE_CACHE[ckey] = h1
        h3a._VAE_CONSUMERS[ckey] = []

        mm_mod = types.ModuleType("comfy.model_management")
        mm_mod.current_loaded_models = []
        mm_mod.get_free_memory = lambda dev=None: 24 * _GIB if getattr(dev, "type", None) == "cpu" else 1 * _GIB
        mm_mod.free_memory = lambda *_a, **_kw: []
        mm_mod.unload_all_models = lambda *_a, **_kw: None
        mm_mod.soft_empty_cache = lambda *_a, **_kw: None
        mm_mod.cleanup_models = lambda: None
        ram_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)
        comfy_pkg = types.ModuleType("comfy")
        comfy_pkg.model_management = mm_mod
        comfy_pkg.memory_management = ram_mem

        with (
            mock.patch.dict(
                sys.modules,
                {"comfy": comfy_pkg, "comfy.model_management": mm_mod, "comfy.memory_management": ram_mem},
            ),
            mock.patch.object(unodes, "_h3_vae_mod", return_value=h3i),
            mock.patch.object(unodes, "_active_cuda_device_indices", return_value=[]),
            mock.patch.object(hmod, "live_vae_handles", return_value=[]),
            mock.patch.object(hmod, "live_xfm_handles", return_value=[]),
        ):
            unodes._install_vram_lifecycle_hooks()

            # 1) CUDA VRAM pressure during Warm Run 2 -> mm.free_memory soft-offloads VRAM & retains MRU H1!
            mm_mod.free_memory(10 * _GIB, cuda0)
            assert h1.destroyed is False
            assert h1.unload_reqs == [0]
            assert h1.resident_vram_bytes() == 0
            assert h1._host_live == int(1.58 * _GIB)
            assert ckey in h3a._VAE_CACHE

            # 2) Explicit POST /free (unload_all_models + soft_empty_cache) -> IMMEDIATELY destroys H1!
            mm_mod.unload_all_models()
            mm_mod.soft_empty_cache()
            assert h1.destroyed is True
            assert h1._host_live == 0
            assert h3a._VAE_CACHE == {}
    finally:
        restore()


# ---------------------------------------------------------------------------
# Process Code CR Regressions: telemetry exactness, false-positive guards,
# single-call #97 caching, MRU fail-closed / 1x accounting / empty_cache /
# Host RAM OOM retire / concurrency race, and multi-frame is_video_decode
# ---------------------------------------------------------------------------


class _LiveConsumer:
    """Weakrefable live consumer stand-in for VAE cache tests."""


def _make_fake_telemetry_lib(payload_dict, counter=None):
    raw = json.dumps(payload_dict).encode("utf-8")

    def _c_get_vram_telemetry_json(_dev_id, out_buf, out_cap, out_len_ref):
        if counter is not None:
            counter["calls"] = counter.get("calls", 0) + 1
        cap_val = int(getattr(out_cap, "value", out_cap))
        if hasattr(out_len_ref, "_obj"):
            out_len_ref._obj.value = len(raw)
        else:
            out_len_ref[0] = len(raw)
        if not out_buf or cap_val < len(raw) + 1:
            return 10
        out_buf[: len(raw)] = raw
        out_buf[len(raw) : len(raw) + 1] = b"\x00"
        return 0

    return SimpleNamespace(qf_get_vram_telemetry_json=_c_get_vram_telemetry_json)


def test_cr1_telemetry_handle_id_exact_match_malformed_fields_and_block_offload_guard(qf_mods) -> None:
    """CR #1 (R4o migration): dead telemetry zombie heuristic is deleted; Trap A strictly uses
    single-source eviction state + torch_size==0 with 0 C-API telemetry polling on reclaim."""
    hmod = qf_mods.hmod
    cuda0 = torch.device("cuda", 0)
    total_24g = 24 * _GIB

    assert not hasattr(hmod, "_telemetry_handle_id_matches")
    assert not hasattr(hmod, "_qf_telemetry_reports_partial_offload")
    assert not hasattr(hmod, "_is_qf_partial_block_offload_resident")

    # Even if a fake telemetry lib reports evicted_blocks>0, Trap A does NOT poll telemetry or misclassify
    # a clean / surgical_partial pure-native DiT as a zombie.
    tel_calls = {"calls": 0}
    lib_tel = _make_fake_telemetry_lib(
        {
            "components": [
                {
                    "component_kind": "dit",
                    "device_id": 0,
                    "handle_id": "xfm:100",
                    "evicted_blocks": 12,
                    "offload_mode": "block_offload",
                    "resident_vram_bytes": 4 * _GIB,
                    "host_backup_bytes": 10 * _GIB,
                }
            ]
        },
        counter=tel_calls,
    )
    lm_clean = _make_dit_lm(
        cuda0,
        resident_bytes=4 * _GIB,
        model_size_bytes=10 * _GIB,
        host_weight_bytes=10 * _GIB,
        lib=lib_tel,
        xfm_ptr=ctypes.c_void_p(0x100),
    )
    assert hmod._is_partially_unloaded_model(lm_clean, phys_total=total_24g) is False
    assert tel_calls["calls"] == 0

    hmod.set_qf_eviction_state(lm_clean.model.model, "surgical_partial")
    assert hmod._is_partially_unloaded_model(lm_clean, phys_total=total_24g) is False
    assert tel_calls["calls"] == 0

    hmod.set_qf_eviction_state(lm_clean.model.model, "evicted")
    assert hmod._is_partially_unloaded_model(lm_clean, phys_total=total_24g) is True
    assert tel_calls["calls"] == 0


def test_cr2_false_positive_guards_cold_fallback_and_single_call_telemetry_cache(qf_mods) -> None:
    """CR #2 (R4o migration): zero false-positive zombie flags across 12G/16G/24G and zero C++ telemetry
    queries inside reclaim_comfy_vram_for_stage."""
    hmod = qf_mods.hmod
    cuda0 = torch.device("cuda", 0)
    total_24g = 24 * _GIB
    total_16g = 16 * _GIB
    total_12g = 12 * _GIB

    # 2a) 24G / 16G / 12G clean pure-native block_offload DiT is NEVER falsely flagged as a zombie.
    for total_b, res_b, sz_b, rec in (
        (total_24g, 8 * _GIB, 10 * _GIB, 0),
        (total_24g, 8 * _GIB, 10 * _GIB, None),
        (total_16g, 5 * _GIB, 6 * _GIB, 0),
        (total_12g, 4 * _GIB, 9 * _GIB, 1),
    ):
        lm = _make_dit_lm(
            cuda0,
            resident_bytes=res_b,
            model_size_bytes=sz_b,
            host_weight_bytes=sz_b,
            cold=qf_capi.ColdNeed(sz_b, None, 0, 1 * _GIB, rec),
            offload_mode="block_offload",
        )
        assert hmod._is_partially_unloaded_model(lm, phys_total=total_b) is False

    # 2b) Zero #97 telemetry calls within reclaim_comfy_vram_for_stage (deleted dead telemetry zombie check).
    tel_calls = {"calls": 0}
    lib_spy = _make_fake_telemetry_lib(
        {
            "components": [
                {
                    "component_kind": "dit",
                    "device_id": 0,
                    "handle_id": "xfm:abcd",
                    "evicted_blocks": 0,
                }
            ]
        },
        counter=tel_calls,
    )
    st = {"phys_free": 4 * _GIB}
    lm_spy = _make_dit_lm(
        cuda0,
        resident_bytes=6 * _GIB,
        model_size_bytes=6 * _GIB,
        host_weight_bytes=6 * _GIB,
        lib=lib_spy,
        xfm_ptr=ctypes.c_void_p(0xABCD),
        on_unload=lambda freed: st.__setitem__("phys_free", st["phys_free"] + freed),
    )
    loaded = [lm_spy]
    cmm = _make_fake_cmm(loaded, total_24g)
    with (
        mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st["phys_free"], total_24g)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        hmod.reclaim_comfy_vram_for_stage(8 * _GIB, cuda0)
    assert tel_calls["calls"] == 0


def test_cr3_mru_fail_closed_probes_1x_accounting_empty_cache_uncacheable_and_oom_retire(
    qf_mods, tmp_path: Path
) -> None:
    """CR #3 & #4a: fail-closed RAM/resident probes, qfe is None, 1x note_free_memory_native_freed,
    free_memory -> empty_cache after MRU soft-offload, ckey is None sweeps MRU, and
    _soft_offload_dead_vae_cache_vram retires on Host RAM OOM / resident_vram_bytes error.
    """
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    unodes = qf_mods.unodes
    restore = _install_clean_vae_cache(h3a)
    try:
        import qf_internal.introspection.telemetry as tel_mod

        # 3a) _is_host_ram_healthy_for_mru_vae MUST fail closed when both probes yield None
        empty_cmm = types.ModuleType("comfy.model_management")
        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": empty_cmm}),
            mock.patch.object(tel_mod, "_read_host_ram_readonly", return_value={"effective_available_bytes": None}),
        ):
            assert h3i._is_host_ram_healthy_for_mru_vae() is False

        healthy_cmm = SimpleNamespace(get_free_memory=lambda dev=None: 24 * _GIB)
        ram_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)
        fake_lib = SimpleNamespace(_handle=0x9001)

        # 3b) _sweep_dead_vae_handles: resident_vram_bytes raises BEFORE unload -> fail-closed destroy
        class _BadBeforeVae(_FakeReloadableVaeHandle):
            def resident_vram_bytes(self):
                raise RuntimeError("cuda driver error before")

        h_bad_before = _BadBeforeVae(fake_lib, 0xD101)
        h3a._VAE_CACHE["k_bad_before"] = h_bad_before
        h3a._VAE_CONSUMERS["k_bad_before"] = []
        with mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}):
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
        assert h_bad_before.destroyed is True
        assert "k_bad_before" not in h3a._VAE_CACHE

        # 3c) _sweep_dead_vae_handles: resident_vram_bytes raises AFTER unload -> fail-closed destroy
        class _BadAfterVae(_FakeReloadableVaeHandle):
            def __init__(self, lib, ptr):
                super().__init__(lib, ptr)
                self._res_calls = 0

            def resident_vram_bytes(self):
                self._res_calls += 1
                if self._res_calls >= 3:
                    raise RuntimeError("cuda driver error after")
                return super().resident_vram_bytes()

        h_bad_after = _BadAfterVae(fake_lib, 0xD102)
        h3a._VAE_CACHE["k_bad_after"] = h_bad_after
        h3a._VAE_CONSUMERS["k_bad_after"] = []
        with mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}):
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
        assert h_bad_after.destroyed is True
        assert "k_bad_after" not in h3a._VAE_CACHE

        # 3d) _sweep_dead_vae_handles: h3i.qfe is None -> fail-closed destroy
        h_no_qfe = _FakeReloadableVaeHandle(fake_lib, 0xD103)
        h3a._VAE_CACHE["k_no_qfe"] = h_no_qfe
        h3a._VAE_CONSUMERS["k_no_qfe"] = []
        with (
            mock.patch.object(h3i, "qfe", None),
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
        ):
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
        assert h_no_qfe.destroyed is True
        assert "k_no_qfe" not in h3a._VAE_CACHE

        # 3e) Single (1x) note_free_memory_native_freed accounting during MRU soft offload (NOT 2x!)
        h_1x = _FakeReloadableVaeHandle(fake_lib, 0xD104)
        h3a._VAE_CACHE["k_1x"] = h_1x
        h3a._VAE_CONSUMERS["k_1x"] = []
        noted = []
        orig_note = hmod.note_free_memory_native_freed

        def _spy_note(n):
            noted.append(int(n))
            return orig_note(n)

        with (
            mock.patch.object(hmod, "note_free_memory_native_freed", side_effect=_spy_note),
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
        ):
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)
        assert h_1x.destroyed is False
        assert h_1x.resident_vram_bytes() == 0
        assert len(noted) == 1
        assert noted[0] == int(1.24 * _GIB)
        h3i.clear_vae_cache()

        # 3f) utility_nodes free_memory triggers _cuda_empty_cache_all_active after MRU soft-offload
        cuda0 = torch.device("cuda", 0)
        h_fm = _FakeReloadableVaeHandle(fake_lib, 0xD105)
        h3a._VAE_CACHE["k_fm"] = h_fm
        h3a._VAE_CONSUMERS["k_fm"] = []
        mm_mod = types.ModuleType("comfy.model_management")
        mm_mod.current_loaded_models = []
        mm_mod.get_free_memory = lambda dev=None: 24 * _GIB if getattr(dev, "type", None) == "cpu" else 1 * _GIB
        mm_mod.free_memory = lambda *_a, **_kw: []
        mm_mod.unload_all_models = lambda *_a, **_kw: None
        mm_mod.soft_empty_cache = lambda *_a, **_kw: None
        mm_mod.cleanup_models = lambda: None
        comfy_pkg = types.ModuleType("comfy")
        comfy_pkg.model_management = mm_mod
        comfy_pkg.memory_management = ram_mem
        empty_calls = []
        with (
            mock.patch.dict(
                sys.modules,
                {"comfy": comfy_pkg, "comfy.model_management": mm_mod, "comfy.memory_management": ram_mem},
            ),
            mock.patch.object(unodes, "_h3_vae_mod", return_value=h3i),
            mock.patch.object(unodes, "_active_cuda_device_indices", return_value=[]),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.append("empty_cache")),
            mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()),
            mock.patch.object(hmod, "live_vae_handles", return_value=[]),
            mock.patch.object(hmod, "live_xfm_handles", return_value=[]),
        ):
            unodes._install_vram_lifecycle_hooks()
            mm_mod.free_memory(10 * _GIB, cuda0)
        assert h_fm.destroyed is False
        assert h_fm.resident_vram_bytes() == 0
        assert len(empty_calls) >= 1
        h3i.clear_vae_cache()

        # 3g) _get_or_create_vae_handle with uncacheable ckey is None STILL sweeps prior dead MRU handle
        h_prior = _FakeReloadableVaeHandle(fake_lib, 0xD106)
        h3a._VAE_CACHE["k_prior"] = h_prior
        h3a._VAE_CONSUMERS["k_prior"] = []
        h_uncached = _FakeReloadableVaeHandle(fake_lib, 0xD107)
        ckpt_uc = tmp_path / "uncacheable.safetensors"
        ckpt_uc.write_bytes(b"uc")
        with (
            mock.patch.object(h3i, "_vae_cache_key", return_value=None),
            mock.patch.object(hmod.QFVaeEngineHandle, "create", classmethod(lambda cls, *a, **kw: h_uncached)),
        ):
            got_eng, got_key = h3i._get_or_create_vae_handle(
                fake_lib, str(ckpt_uc), 0, {"vae_arch": "minimax_h3_native"}, consumer=None
            )
        assert got_eng is h_uncached
        assert got_key is None
        assert h_prior.destroyed is True
        assert h3a._VAE_CACHE == {}

        # 3h) _soft_offload_dead_vae_cache_vram retires fail-closed on Host RAM OOM AND resident_vram_bytes error
        class _HostOomVae(_FakeReloadableVaeHandle):
            def unload_vram(self, _req):
                raise MemoryError("host RAM OOM during VAE soft offload")

        h_oom = _HostOomVae(fake_lib, 0xD108)
        h_res_err = _BadBeforeVae(fake_lib, 0xD109)
        h3a._VAE_CACHE["k_oom"] = h_oom
        h3a._VAE_CONSUMERS["k_oom"] = []
        h3a._VAE_CACHE["k_res_err"] = h_res_err
        h3a._VAE_CONSUMERS["k_res_err"] = []
        freed_soft = hmod._soft_offload_dead_vae_cache_vram(cuda0)
        assert freed_soft > 0
        assert h_oom.destroyed is True
        assert h_res_err.destroyed is True
        assert h3a._VAE_CACHE == {}
    finally:
        restore()


def test_cr3_concurrent_sweeping_keys_prevents_unload_while_live_race(qf_mods, tmp_path: Path) -> None:
    """CR #3 concurrency: concurrent _get_or_create_vae_handle blocks on _VAE_SWEEP_COND until
    in-flight MRU unload_vram(0) finishes (unload_while_live == False, zero deadlock, zero second create).
    """
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    restore = _install_clean_vae_cache(h3a)
    try:
        ckpt = tmp_path / "race_vae.safetensors"
        ckpt.write_bytes(b"race")
        fake_lib = SimpleNamespace(_handle=0x9101)
        cfg = {"vae_arch": "minimax_h3_native"}
        ckey = h3i._vae_cache_key(fake_lib, str(ckpt), 0, cfg)
        assert ckey is not None

        entered_unload = threading.Event()
        release_unload = threading.Event()
        got_handle = threading.Event()
        race_state = {"unload_while_live": False, "b_eng": None, "b_err": None, "creates": 0}

        class _BlockingUnloadVae(_FakeReloadableVaeHandle):
            def unload_vram(self, req):
                entered_unload.set()
                assert release_unload.wait(timeout=5.0)
                if got_handle.is_set():
                    race_state["unload_while_live"] = True
                return super().unload_vram(req)

        h1 = _BlockingUnloadVae(fake_lib, 0xE101)
        h3a._VAE_CACHE[ckey] = h1
        h3a._VAE_CONSUMERS[ckey] = []

        healthy_cmm = SimpleNamespace(get_free_memory=lambda dev=None: 24 * _GIB)
        ram_mem = SimpleNamespace(RAM_CACHE_HEADROOM=3 * _GIB)
        live_consumer = _LiveConsumer()

        def _thread_a_sweep():
            with h3i._vram_pressure_vae_sweep_scope():
                h3i._sweep_dead_vae_handles(None)

        def _thread_b_acquire():
            try:
                eng, _k = h3i._get_or_create_vae_handle(
                    fake_lib, str(ckpt), 0, cfg, consumer=live_consumer
                )
                race_state["b_eng"] = eng
                got_handle.set()
            except Exception as exc:  # noqa: BLE001
                race_state["b_err"] = exc

        def _unexpected_create(cls, *a, **kw):
            race_state["creates"] += 1
            raise AssertionError("should have reused warm MRU handle")

        with (
            mock.patch.object(hmod.QFVaeEngineHandle, "create", classmethod(_unexpected_create)),
            mock.patch.dict(sys.modules, {"comfy.model_management": healthy_cmm, "comfy.memory_management": ram_mem}),
        ):
            ta = threading.Thread(target=_thread_a_sweep, daemon=True)
            ta.start()
            assert entered_unload.wait(timeout=5.0)

            tb = threading.Thread(target=_thread_b_acquire, daemon=True)
            tb.start()
            # Thread B MUST stay blocked on _VAE_SWEEP_COND while unload_vram(0) is in-flight!
            assert got_handle.wait(timeout=0.15) is False
            assert race_state["b_eng"] is None

            release_unload.set()
            ta.join(timeout=5.0)
            tb.join(timeout=5.0)
            assert not ta.is_alive()
            assert not tb.is_alive()

        assert race_state["b_err"] is None
        assert race_state["unload_while_live"] is False
        assert race_state["b_eng"] is h1
        assert race_state["creates"] == 0
        assert h1.destroyed is False
        assert h1.resident_vram_bytes() == 0
        assert ckey not in h3a._VAE_SWEEPING_KEYS
    finally:
        restore()


def test_cr5_multiframe_is_video_decode_tightening_all_7_video_families_plus_image_audio(qf_mods) -> None:
    """CR #5: 4D and 5D T==1 single-frame decodes do NOT inflate is_video_decode; 5D T>1 DOES
    across all 7 video VAE families; 2D image & audio VAEs never do.
    """
    h3i = qf_mods.h3i
    fvc = qf_mods.fvc
    cuda0 = torch.device("cuda", 0)
    total_12g = 12 * _GIB

    shape_4d = (1, 16, 64, 64)
    shape_5d_single = (1, 16, 1, 64, 64)
    shape_5d_multi = (1, 16, 21, 64, 64)

    assert h3i._is_multiframe_latent_shape(shape_4d) is False
    assert h3i._is_multiframe_latent_shape(shape_5d_single) is False
    assert h3i._is_multiframe_latent_shape(shape_5d_multi) is True
    assert h3i._is_multiframe_latent_shape(None) is True
    assert fvc._is_multiframe_latent_shape(shape_4d) is False
    assert fvc._is_multiframe_latent_shape(shape_5d_single) is False
    assert fvc._is_multiframe_latent_shape(shape_5d_multi) is True
    assert fvc._is_multiframe_latent_shape(None) is True

    # 5a) Native H3 VAE families: 2 temporal video variants (ratio_t=4) + 2 spatial image variants (ratio_t=1)
    h3_cases = [
        ("h3_video_a", 4, True),
        ("h3_video_b", 4, True),
        ("h3_image_a", 1, False),
        ("h3_image_b", 1, False),
    ]
    for arch_name, ratio_t, expect_video_on_5d in h3_cases:
        captured = []

        def _spy_h3_stage(weights, act, floor, dev, *, vram_budget_bytes=0, is_video_decode=False):
            captured.append(bool(is_video_decode))
            return 0  # short-circuit reclaim_comfy_vram_for_stage

        h3_m = h3i._QuantFuncNativeVaeModel.__new__(h3i._QuantFuncNativeVaeModel)
        h3_m._qf_is_native_vae = True
        h3_m._target_device = cuda0
        h3_m._qf = SimpleNamespace(
            capacity_bytes=int(1.24 * _GIB),
            vram_budget_bytes=0,
            resident_vram_bytes=lambda: 0,
            cold_vram_need_bytes=lambda: qf_capi.ColdNeed(int(1.24 * _GIB), None),
        )
        h3_m._qf_patchers = ()
        h3_m._qf_cold_fallback_bytes = int(1.24 * _GIB)
        h3_m.vae_ratio = 8
        h3_m.vae_ratio_t = ratio_t
        h3_m.time_block = 4
        h3_m.token_overlap = 1
        h3_m.clip_length = 16
        h3_m.compute_dtype = torch.float16
        h3_m.memory_required = lambda _s: 0
        h3_m._stage_keep_objects = lambda: ()

        with (
            mock.patch.object(h3i, "_h3_vae_stage_vram_bytes", side_effect=_spy_h3_stage),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            h3_m._reclaim_vram_for_op(shape_4d, cuda0, is_encode=False)
            h3_m._reclaim_vram_for_op(shape_5d_single, cuda0, is_encode=False)
            h3_m._reclaim_vram_for_op(shape_5d_multi, cuda0, is_encode=False)
            h3_m._reclaim_vram_for_op(shape_5d_multi, cuda0, is_encode=True)

        assert captured == [False, False, expect_video_on_5d, False], f"H3 {arch_name}: {captured}"

    # 5b) FastVAE families: 5 video families (wan_causal_3d, wan22_ti2v, hunyuan_video, ltx25_video_na,
    # ltx25_video_conv) + 2 negative checks (autoencoder_kl_2d image, ltx25_audio audio)
    fast_cases = [
        ("wan_causal_3d", "wan_causal3d", 4, True),
        ("wan_causal_3d", "wan22_ti2v_causal3d", 4, True),
        ("wan_causal_3d", "hunyuan_video_causal3d", 4, True),
        ("ltx25_video_na", "ltx25_video", 8, True),
        ("ltx25_video_conv", "ltx25_video", 8, True),
        ("autoencoder_kl_2d", "flux2_kl2d", 1, False),
        ("ltx25_audio", "ltx25_audio", 4, False),
    ]
    for fam, arch_label, ratio_t, expect_video_on_5d in fast_cases:
        fv_m = fvc._QuantFuncFastVaeModel.__new__(fvc._QuantFuncFastVaeModel)
        fv_m._qf_is_native_vae = True
        fv_m._target_device = cuda0
        fv_m.family = fam
        fv_m.spatial_downscale_ratio = 8
        fv_m.temporal_downscale_ratio = ratio_t
        fv_m.compute_dtype = torch.float16
        fv_m._qf = SimpleNamespace(
            capacity_bytes=int(0.6 * _GIB),
            vram_budget_bytes=0,
            resident_vram_bytes=lambda: 0,
            cold_vram_need_bytes=lambda: qf_capi.ColdNeed(int(0.6 * _GIB), None),
        )
        fv_m._qf_patchers = ()
        fv_m._qf_cold_fallback_bytes = int(0.6 * _GIB)
        fv_m.memory_required = lambda _s: 0
        fv_m._stage_keep_objects = lambda: ()

        captured_fv = []

        def _spy_fv_stage(weights, act, floor, dev, *, vram_budget_bytes=0, is_video_decode=False):
            captured_fv.append(bool(is_video_decode))
            return orig_fv_stage(
                weights, act, floor, dev, vram_budget_bytes=vram_budget_bytes, is_video_decode=is_video_decode
            )

        orig_fv_stage = fvc._fast_vae_stage_vram_bytes
        cmm_12g = _make_fake_cmm([], total_12g)
        with (
            mock.patch.object(fvc, "_fast_vae_stage_vram_bytes", side_effect=_spy_fv_stage),
            mock.patch.object(qf_mods.hmod, "_get_comfy_model_management", return_value=cmm_12g),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(total_12g, total_12g)),
        ):
            n_4d = fv_m._stage_vram_needed_bytes(shape_4d, cuda0, is_encode=False)
            n_5d_1 = fv_m._stage_vram_needed_bytes(shape_5d_single, cuda0, is_encode=False)
            n_5d_m = fv_m._stage_vram_needed_bytes(shape_5d_multi, cuda0, is_encode=False)
            _n_enc = fv_m._stage_vram_needed_bytes(shape_5d_multi, cuda0, is_encode=True)

        assert captured_fv == [False, False, expect_video_on_5d, False], f"FastVAE {arch_label}: {captured_fv}"
        if expect_video_on_5d:
            assert n_5d_m > n_5d_1
            assert n_5d_m > n_4d


def test_cr_final_soft_offload_partial_retire_reclaim_e2e_comfy_decode_and_get_engine_attrs(
    qf_mods, tmp_path: Path
) -> None:
    """Seat A final closure:
    (1) _soft_offload_dead_vae_cache_vram partial unload (1024 -> 512, res_after=512 > 0 -> retire)
        accumulates freed_total >= 512 (exact 1024, never 0) AND E2E reclaim_comfy_vram_for_stage
        triggers _soft_offload_dead_vae_cache_vram before evicting live models;
    (2) direct _memory_used_decode on fast_vae_comfy & h3_image_vae checks 4D vs 5D multi-frame;
    (3) utility_nodes._get_engine populates eng.cold_estimate & eng.offload_mode.
    """
    hmod = qf_mods.hmod
    h3a = qf_mods.h3a
    h3i = qf_mods.h3i
    fvc = qf_mods.fvc
    unodes = qf_mods.unodes
    cuda0 = torch.device("cuda", 0)
    total_12g = 12 * _GIB
    restore = _install_clean_vae_cache(h3a)
    try:
        fake_lib = SimpleNamespace(_handle=0x9201)

        # (1a) Partial unload (1024 -> 512, res_after=512 > 0 -> retire): returns exact 1024 (>= 512, not 0!)
        class _PartialUnloadVae(_FakeReloadableVaeHandle):
            def __init__(self, lib, ptr):
                super().__init__(lib, ptr, vram_bytes=1024)

            def unload_vram(self, req):
                self.unload_reqs.append(int(req))
                self._resident = 512
                return 512

        h_part = _PartialUnloadVae(fake_lib, 0xF101)
        h3a._VAE_CACHE["k_partial"] = h_part
        h3a._VAE_CONSUMERS["k_partial"] = []
        noted = []
        orig_note = hmod.note_free_memory_native_freed
        with mock.patch.object(hmod, "note_free_memory_native_freed", side_effect=lambda n: (noted.append(int(n)), orig_note(n))):
            freed_part = hmod._soft_offload_dead_vae_cache_vram(cuda0)
        assert freed_part == 1024
        assert sum(noted) == 1024
        assert h_part.destroyed is True
        assert "k_partial" not in h3a._VAE_CACHE

        # (1b) E2E reclaim_comfy_vram_for_stage triggers _soft_offload_dead_vae_cache_vram (handle.py:1495)
        st = {"phys_free": 4 * _GIB, "flushes": 0}

        class _StageSoftVae(_FakeReloadableVaeHandle):
            def __init__(self, lib, ptr):
                super().__init__(lib, ptr, vram_bytes=3 * _GIB)

            def unload_vram(self, req):
                freed = super().unload_vram(req)
                st["phys_free"] += freed
                return freed

        h_stage = _StageSoftVae(fake_lib, 0xF102)
        h3a._VAE_CACHE["k_stage_mru"] = h_stage
        h3a._VAE_CONSUMERS["k_stage_mru"] = []
        live_dit = _make_dit_lm(
            cuda0,
            resident_bytes=4 * _GIB,
            model_size_bytes=4 * _GIB,
            host_weight_bytes=4 * _GIB,
            cold=qf_capi.ColdNeed(4 * _GIB, None, 0, 1 * _GIB, 0),
        )
        loaded = [live_dit]
        cmm = _make_fake_cmm(loaded, total_12g)
        cmm.soft_empty_cache = lambda: st.__setitem__("flushes", st["flushes"] + 1)
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st["phys_free"], total_12g)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            got_free = hmod.reclaim_comfy_vram_for_stage(6 * _GIB, cuda0)
        assert h_stage.unload_reqs == [0]
        assert h_stage.destroyed is False
        assert h_stage.resident_vram_bytes() == 0
        assert "k_stage_mru" in h3a._VAE_CACHE
        assert got_free >= 6 * _GIB
        assert st["flushes"] >= 1
        assert live_dit.full_unloads == 0  # live DiT spared because dead VAE soft-offload satisfied needed!
        h3i.clear_vae_cache()

        # (2) Direct _memory_used_decode on fast_vae_comfy (:380-384) and h3_image_vae (:1010)
        import qf_internal.vae.fast_vae_comfy as fv_comfy

        shape_4d = (1, 16, 64, 64)
        shape_5d_single = (1, 16, 1, 64, 64)
        shape_5d_multi = (1, 16, 21, 64, 64)

        class _StubBaseVAE:
            pass

        class _StubBaseMP:
            def __init__(self, model, load_device=None, offload_device=None, **_kw):
                self.model = model
                self.load_device = load_device
                self.offload_device = offload_device

            def model_size(self):
                return int(getattr(self.model, "_stub_size", int(1.24 * _GIB)))

            def loaded_size(self):
                return 0

        stub_mm = types.ModuleType("comfy.model_management")
        stub_mm.dtype_size = lambda dt: 2 if dt in (torch.float16, torch.bfloat16) else 4
        stub_mm.intermediate_device = lambda: torch.device("cpu")
        stub_mm.vae_offload_device = lambda: torch.device("cpu")
        stub_mm.archive_model_dtypes = lambda _m: None
        stub_mm.get_total_memory = lambda _d=None: total_12g
        stub_sd = types.ModuleType("comfy.sd")
        stub_sd.VAE = _StubBaseVAE
        stub_mp = types.ModuleType("comfy.model_patcher")
        stub_mp.CoreModelPatcher = _StubBaseMP
        stub_mp.ModelPatcher = _StubBaseMP
        stub_ldm = types.ModuleType("comfy.ldm")
        stub_ldm_mm = types.ModuleType("comfy.ldm.minimax")
        stub_ldm_vae = types.ModuleType("comfy.ldm.minimax.vae")
        stub_ldm_vae.MiniMaxH3VideoVAE = type("MiniMaxH3VideoVAE", (torch.nn.Module,), {})
        stub_comfy = types.ModuleType("comfy")
        stub_comfy.model_management = stub_mm
        stub_comfy.sd = stub_sd
        stub_comfy.model_patcher = stub_mp
        stub_comfy.ldm = stub_ldm

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "comfy": stub_comfy,
                    "comfy.model_management": stub_mm,
                    "comfy.sd": stub_sd,
                    "comfy.model_patcher": stub_mp,
                    "comfy.ldm": stub_ldm,
                    "comfy.ldm.minimax": stub_ldm_mm,
                    "comfy.ldm.minimax.vae": stub_ldm_vae,
                },
            ),
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=stub_mm),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(total_12g, total_12g)),
            mock.patch.object(fvc, "_FAST_COMFY_CLASSES_CACHE", None),
            mock.patch.object(h3a, "_COMFY_CLASSES_CACHE", None),
        ):
            # 2a) fast_vae_comfy._QuantFuncFastComfyVAE.memory_used_decode
            _, fast_vae_cls = fv_comfy._get_fast_comfy_vae_classes()
            fsm_fast = SimpleNamespace(
                eval=lambda: fsm_fast,
                spec=SimpleNamespace(
                    family="wan_causal_3d",
                    spatial_downscale_ratio=8,
                    temporal_downscale_ratio=4,
                    latent_channels=16,
                    latent_dim=3,
                    out_channels=3,
                    pad_channel_value=None,
                    not_video=False,
                    truncates_unaligned_video_frames=False,
                ),
                _qf=SimpleNamespace(vram_budget_bytes=0, resident_vram_bytes=lambda: 0),
                _qf_is_native_vae=True,
                _qf_patchers=set(),
                _stub_size=int(0.6 * _GIB),
                memory_required=lambda _s: 0,
            )
            fv_comfy_inst = fast_vae_cls(fsm_fast, device=cuda0, vae_dtype=torch.float16)
            fv_flags = []
            orig_fv_stage = fvc._fast_vae_stage_vram_bytes

            def _spy_fv_comfy(w, act, fl, dev, *, vram_budget_bytes=0, is_video_decode=False):
                fv_flags.append(bool(is_video_decode))
                return orig_fv_stage(
                    w, act, fl, dev, vram_budget_bytes=vram_budget_bytes, is_video_decode=is_video_decode
                )

            with mock.patch.object(fvc, "_fast_vae_stage_vram_bytes", side_effect=_spy_fv_comfy):
                fv_4d = fv_comfy_inst.memory_used_decode(shape_4d, torch.float16)
                fv_5d_1 = fv_comfy_inst.memory_used_decode(shape_5d_single, torch.float16)
                fv_5d_m = fv_comfy_inst.memory_used_decode(shape_5d_multi, torch.float16)
            assert fv_flags == [False, False, True]
            assert fv_5d_m > fv_5d_1
            assert fv_5d_m > fv_4d

            # 2b) h3_image_vae._QuantFuncH3ComfyVAE.memory_used_decode
            _, h3_vae_cls = h3i._get_comfy_vae_classes()
            fsm_h3 = SimpleNamespace(
                eval=lambda: fsm_h3,
                latent_channels=16,
                out_channels=3,
                vae_ratio=8,
                vae_ratio_t=4,
                time_block=4,
                token_overlap=1,
                clip_length=16,
                _qf=SimpleNamespace(vram_budget_bytes=0, resident_vram_bytes=lambda: 0),
                _qf_is_native_vae=True,
                _qf_patchers=set(),
                _stub_size=int(1.24 * _GIB),
                memory_required=lambda _s: 0,
            )
            h3_comfy_inst = h3_vae_cls(fsm_h3, device=cuda0, vae_dtype=torch.float16)
            h3_flags = []
            orig_h3_stage = h3i._h3_vae_stage_vram_bytes

            def _spy_h3_comfy(w, act, fl, dev, *, vram_budget_bytes=0, is_video_decode=False):
                h3_flags.append(bool(is_video_decode))
                return orig_h3_stage(
                    w, act, fl, dev, vram_budget_bytes=vram_budget_bytes, is_video_decode=is_video_decode
                )

            with mock.patch.object(h3i, "_h3_vae_stage_vram_bytes", side_effect=_spy_h3_comfy):
                h3_4d = h3_comfy_inst.memory_used_decode(shape_4d, torch.float16)
                h3_5d_1 = h3_comfy_inst.memory_used_decode(shape_5d_single, torch.float16)
                h3_5d_m = h3_comfy_inst.memory_used_decode(shape_5d_multi, torch.float16)
            assert h3_flags == [False, False, True]
            assert h3_5d_m > h3_5d_1
            assert h3_5d_m > h3_4d

        # (3) utility_nodes._get_engine populates eng.cold_estimate & eng.offload_mode (:1638-1641)
        ckpt_dit = tmp_path / "dummy_dit.safetensors"
        ckpt_dit.write_bytes(b"dit")
        fake_cold = qf_capi.ColdNeed(10 * _GIB, None, 2 * _GIB, 1 * _GIB, 1)
        fake_eng = SimpleNamespace(
            xfm=ctypes.c_void_p(0xCAFE),
            lib=fake_lib,
            capacity_bytes=10 * _GIB,
            resident_vram_bytes=lambda: 4 * _GIB,
            destroy=lambda: None,
        )
        saved_pc = dict(unodes._PIPELINE_CACHE)
        saved_pm = {k: list(v) for k, v in unodes._PIPELINE_MODELS.items()}
        try:
            unodes._PIPELINE_CACHE.clear()
            unodes._PIPELINE_MODELS.clear()
            with (
                mock.patch.object(
                    unodes,
                    "_engine_recipe",
                    return_value=(fake_lib, ("dit_key", str(ckpt_dit)), {"offload_mode": "block_offload"}),
                ),
                mock.patch.object(unodes, "_prepare_params", return_value=SimpleNamespace()),
                mock.patch.object(unodes, "_sweep_dead_pipelines", return_value=None),
                mock.patch.object(unodes, "_pin_pipeline_consumer_locked", return_value=None),
                mock.patch.object(unodes, "_estimate_vram_cached", return_value=fake_cold),
                mock.patch.object(hmod.QFEngineHandle, "create", classmethod(lambda cls, *a, **kw: fake_eng)),
            ):
                eng_out, ckey_out = unodes._get_engine(
                    str(ckpt_dit),
                    {"offload_mode": "block_offload"},
                    0,
                    "dummy-key",
                )
            assert eng_out is fake_eng
            assert ckey_out is not None
            assert eng_out.cold_estimate is fake_cold
            assert eng_out.offload_mode == "block_offload"
        finally:
            unodes._PIPELINE_CACHE.clear()
            unodes._PIPELINE_CACHE.update(saved_pc)
            unodes._PIPELINE_MODELS.clear()
            unodes._PIPELINE_MODELS.update(saved_pm)
    finally:
        restore()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))



