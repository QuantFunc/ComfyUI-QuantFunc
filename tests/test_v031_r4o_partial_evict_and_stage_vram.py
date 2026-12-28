#!/usr/bin/env python3
"""v0.0.31 R4o ComfyUI single-source stage admission, billing & surgical partial eviction tests (C1-C7, M-C1..M-C9).

Run:
    CUDA_VISIBLE_DEVICES="" pytest -q -p no:cacheprovider tests/test_v031_r4o_partial_evict_and_stage_vram.py
    CUDA_VISIBLE_DEVICES="" python3 tests/test_v031_r4o_partial_evict_and_stage_vram.py
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock
import weakref

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_ROOT), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _source_map as _sm  # noqa: E402
import qf_capi  # noqa: E402

_MIB = 1 << 20
_GIB = 1 << 30


class _SimLoadedModel:
    """Minimal ComfyUI LoadedModel double mirroring model_management.LoadedModel."""

    def __init__(
        self,
        patcher,
        device,
        model_size_bytes: int,
        loaded_bytes: int,
        *,
        currently_used: bool = False,
        on_full_unload=None,
    ):
        self.model = patcher
        self.device = device
        self._size = int(model_size_bytes)
        self._loaded = int(loaded_bytes)
        self.currently_used = bool(currently_used)
        self.real_model = lambda: patcher.model
        self.full_unloads = 0
        self._on_full_unload = on_full_unload

    def is_dead(self) -> bool:
        return self.model is None

    def model_memory(self) -> int:
        return int(self.model.model_size()) if callable(getattr(self.model, "model_size", None)) else self._size

    def model_loaded_memory(self) -> int:
        if callable(getattr(self.model, "loaded_size", None)):
            return int(self.model.loaded_size())
        return self._loaded

    def model_offloaded_memory(self) -> int:
        return max(0, self.model_memory() - self.model_loaded_memory())

    def model_unload(self, memory_to_free=None, unpatch_weights=True) -> bool:
        if memory_to_free is not None and memory_to_free < self.model_loaded_memory():
            freed = int(self.model.partially_unload(self.model.offload_device, memory_to_free) or 0)
            if freed >= memory_to_free:
                return False
        self.full_unloads += 1
        prev = self.model_loaded_memory()
        eng = getattr(getattr(self.model, "model", None), "_qf", None)
        if eng is not None and hasattr(eng, "_resident"):
            eng._resident = 0
        self._loaded = 0
        if callable(self._on_full_unload):
            self._on_full_unload(prev)
        self.real_model = None
        return True


def _make_fake_dit_lm(
    cuda_dev,
    *,
    resident_bytes: int,
    model_size_bytes: int,
    supports_surgical: bool = True,
    torch_size_bytes: int = 0,
    eviction_state: str | None = "clean",
    evicted_since_last: bool | None = None,
    single_block_bytes: int = 0,
    resident_blocks: int = 0,
    partial_return_zero: bool = False,
    partial_empties_all: bool = False,
    on_freed=None,
    strict_no_surgical_kw: bool = False,
    is_aimdo: bool = False,
    is_third_party: bool = False,
):
    """Build a configurable LoadedModel double for Trap A / Trap B tests."""

    class _Eng:
        def __init__(self):
            self._resident = int(resident_bytes)
            self.device_id = int(getattr(cuda_dev, "index", 0) or 0)
            self.unload_calls: list[int] = []
            if single_block_bytes > 0:
                self.single_block_bytes = int(single_block_bytes)
            if resident_blocks > 0:
                self.resident_blocks = int(resident_blocks)

        def resident_vram_bytes(self) -> int:
            return self._resident

        def end_session_if_open(self):
            return (False, True)

        def unload_vram(self, req: int) -> int:
            self.unload_calls.append(int(req))
            if int(req) >= qf_capi.QF_UINT64_MAX:
                freed = self._resident
                self._resident = 0
            else:
                freed = min(self._resident, max(0, int(req)))
                self._resident -= freed
            if freed > 0 and callable(on_freed):
                on_freed(freed)
            return freed

    eng = None if (is_third_party or is_aimdo) else _Eng()
    inner = SimpleNamespace()
    if eng is not None:
        inner._qf = eng
        inner._qf_pending_warm_bytes = 0
        if eviction_state is not None:
            inner._qf_eviction_state = eviction_state
            inner._qf_evicted_since_last_session = eviction_state != "clean"
        if evicted_since_last is not None:
            inner._qf_evicted_since_last_session = bool(evicted_since_last)
            if eviction_state is None:
                if hasattr(inner, "_qf_eviction_state"):
                    delattr(inner, "_qf_eviction_state")

    partial_calls: list[tuple] = []

    class _Patcher:
        def __init__(self):
            self.model = inner
            self.load_device = cuda_dev
            self.offload_device = torch.device("cpu")
            self.size = int(torch_size_bytes)
            self._qf_is_quantfunc = eng is not None
            if supports_surgical and eng is not None:
                self._qf_supports_surgical_partial_unload = True
            if is_aimdo:
                self.vbar = object()

        def is_dynamic(self) -> bool:
            return bool(is_aimdo)

        def is_clone(self, _other) -> bool:
            return False

        def _engine(self):
            return eng

        def _torch_model_size(self) -> int:
            return int(torch_size_bytes)

        def model_size(self) -> int:
            return int(model_size_bytes)

        def loaded_size(self) -> int:
            if eng is not None:
                return eng.resident_vram_bytes() + int(torch_size_bytes)
            return int(resident_bytes)

        def current_loaded_device(self):
            return cuda_dev

    patcher = _Patcher()
    if strict_no_surgical_kw:
        def _strict_partial_unload(dev_to, mem_to_free=0):
            partial_calls.append((dev_to, int(mem_to_free)))
            return 0

        patcher.partially_unload = _strict_partial_unload
    else:
        def _partial_unload(dev_to, mem_to_free=0, force_patch_weights=False, *, surgical_partial=False):
            partial_calls.append((dev_to, int(mem_to_free), bool(surgical_partial)))
            if partial_return_zero:
                return 0
            if eng is None:
                return 0
            if partial_empties_all:
                return eng.unload_vram(qf_capi.QF_UINT64_MAX)
            return eng.unload_vram(int(mem_to_free))

        patcher.partially_unload = _partial_unload

    lm = _SimLoadedModel(
        patcher,
        cuda_dev,
        model_size_bytes,
        resident_bytes,
        currently_used=False,
        on_full_unload=on_freed,
    )
    lm.partial_calls = partial_calls
    lm.eng = eng
    return lm


def _make_fake_cmm(loaded_models, total_bytes: int, *, min_inf_bytes: int = 0, extra_res_bytes: int = 0):
    return SimpleNamespace(
        current_loaded_models=loaded_models,
        get_total_memory=lambda _dev=None: int(total_bytes),
        get_free_memory=lambda _dev=None: 0,
        free_memory=lambda *_a, **_kw: [],
        soft_empty_cache=lambda: None,
        minimum_inference_memory=lambda: min_inf_bytes,
        extra_reserved_memory=lambda: extra_res_bytes,
    )


@pytest.fixture(scope="module")
def mods():
    with _sm.install_comfy_stubs():
        import qf_internal.model_patchers.cfg_parallel as cp
        import qf_internal.model_patchers.lazy_engine as le
        import qf_internal.model_patchers.session_mixin as smix
        import qf_internal.nodes.unload_node as unode
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.fast_vae_comfy as fvcomfy
        import qf_internal.vae.fast_vae_core as fvc
        import qf_internal.vae.h3_image_vae as h3i
        import qf_internal.vsr.openh3_regen as ohr

        yield SimpleNamespace(
            hmod=hmod,
            cp=cp,
            le=le,
            smix=smix,
            unode=unode,
            fvc=fvc,
            fvcomfy=fvcomfy,
            h3i=h3i,
            ohr=ohr,
        )


# ---------------------------------------------------------------------------
# C1: Trap A all 6 combinations + single-source set_qf_eviction_state
# ---------------------------------------------------------------------------


def test_c1_trap_a_all_6_combinations_and_state_machine(mods) -> None:
    hmod = mods.hmod
    cuda0 = torch.device("cuda", 0)

    # 1) Single-source eviction state machine atomic sync & validation
    inner = SimpleNamespace(_qf=object())
    patcher = SimpleNamespace(model=inner)
    assert hmod.get_qf_eviction_state(inner) == "clean"
    assert hmod.set_qf_eviction_state(patcher, "surgical_partial") == "surgical_partial"
    assert inner._qf_eviction_state == "surgical_partial"
    assert inner._qf_evicted_since_last_session is True
    assert hmod.get_qf_eviction_state(patcher) == "surgical_partial"

    assert hmod.set_qf_eviction_state(inner, "evicted") == "evicted"
    assert inner._qf_eviction_state == "evicted"
    assert inner._qf_evicted_since_last_session is True
    assert hmod.get_qf_eviction_state(inner) == "evicted"

    assert hmod.set_qf_eviction_state(inner, "clean") == "clean"
    assert inner._qf_eviction_state == "clean"
    assert inner._qf_evicted_since_last_session is False
    assert hmod.get_qf_eviction_state(inner) == "clean"

    for bad_state in ("partial", "", "CLEAN", None, 123, True):
        with pytest.raises(ValueError):
            hmod.set_qf_eviction_state(inner, bad_state)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            hmod.set_qf_eviction_state(None, bad_state)  # type: ignore[arg-type]

    # 2) Trap A all 6 combinations
    # (1) Pure native healthy (clean, even block_offload resident < model_size) -> False
    lm_clean = _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state="clean")
    assert hmod._is_partially_unloaded_model(lm_clean) is False

    # (2) Pure native surgical_partial -> False
    lm_sp = _make_fake_dit_lm(
        cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state="surgical_partial"
    )
    assert hmod._is_partially_unloaded_model(lm_sp) is False

    # (3a) Pure native evicted -> True
    lm_ev = _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state="evicted")
    assert hmod._is_partially_unloaded_model(lm_ev) is True

    # (3b) Legacy pure native without _qf_eviction_state but _qf_evicted_since_last_session=True -> True
    lm_legacy = _make_fake_dit_lm(
        cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state=None, evicted_since_last=True
    )
    assert not hasattr(lm_legacy.model.model, "_qf_eviction_state")
    assert hmod._is_partially_unloaded_model(lm_legacy) is True

    # (4) Hybrid patcher (torch_size > 0) half-unloaded -> True even if clean or surgical_partial!
    for st_name in ("clean", "surgical_partial", "evicted"):
        lm_hybrid = _make_fake_dit_lm(
            cuda0,
            resident_bytes=4 * _GIB,
            model_size_bytes=10 * _GIB,
            torch_size_bytes=256 * _MIB,
            eviction_state=st_name,
        )
        assert hmod._is_partially_unloaded_model(lm_hybrid) is True, f"hybrid torch_size>0 must not exempt ({st_name})"

    # Hybrid fail-closed when _torch_model_size() raises
    lm_bad_tz = _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state="clean")
    lm_bad_tz.model._torch_model_size = lambda: (_ for _ in ()).throw(RuntimeError("probe fail"))
    assert hmod._is_partially_unloaded_model(lm_bad_tz) is True

    # (5) Third-party PyTorch half-unloaded -> True, fully loaded -> False
    lm_tp_half = _make_fake_dit_lm(
        cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, is_third_party=True
    )
    lm_tp_full = _make_fake_dit_lm(
        cuda0, resident_bytes=10 * _GIB, model_size_bytes=10 * _GIB, is_third_party=True
    )
    assert hmod._is_partially_unloaded_model(lm_tp_half) is True
    assert hmod._is_partially_unloaded_model(lm_tp_full) is False

    # (6) AIMDO dynamic half-unloaded -> True, fully loaded -> False
    lm_aimdo_half = _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, is_aimdo=True)
    lm_aimdo_full = _make_fake_dit_lm(cuda0, resident_bytes=10 * _GIB, model_size_bytes=10 * _GIB, is_aimdo=True)
    assert hmod._is_partially_unloaded_model(lm_aimdo_half) is True
    assert hmod._is_partially_unloaded_model(lm_aimdo_full) is False

    # Preserve exact P1-M3b anchor required by vram_ledger_test.py
    src = textwrap.dedent(inspect.getsource(hmod._is_partially_unloaded_model))
    assert 'if not bool(getattr(inner, "_qf_evicted_since_last_session", False)):' in src


# ---------------------------------------------------------------------------
# C2: Trap B proportional 75% boundary, heavy/multi-GPU, fallbacks & non-DiT guard
# ---------------------------------------------------------------------------


def test_c2_trap_b_proportional_75pct_heavy_multigpu_and_non_dit_guard(mods) -> None:
    hmod = mods.hmod
    cuda0 = torch.device("cuda", 0)
    cuda1 = torch.device("cuda", 1)

    # 1) Exact integer threshold 4 * want >= 3 * resident with 64 MiB floor
    assert hmod.should_escalate_partial_unload_to_full(64 * _MIB - 1, 64 * _MIB - 1) is False
    assert hmod.should_escalate_partial_unload_to_full(48 * _MIB - 1, 64 * _MIB) is False
    assert hmod.should_escalate_partial_unload_to_full(48 * _MIB, 64 * _MIB) is True
    assert hmod.should_escalate_partial_unload_to_full(int(4.5 * _GIB) - 1, 6 * _GIB) is False
    assert hmod.should_escalate_partial_unload_to_full(int(4.5 * _GIB), 6 * _GIB) is True
    assert hmod.should_escalate_partial_unload_to_full(int(4.5 * _GIB) + 1, 6 * _GIB) is True
    assert hmod.should_escalate_partial_unload_to_full(0, 6 * _GIB) is False
    assert hmod.should_escalate_partial_unload_to_full(True, 6 * _GIB) is False

    # 2) 8G light 2D Image VAE stage: 6.71 GiB DiT yields bounded shortfall surgically, stays resident;
    #    second reclaim call with phys_free >= needed does ZERO eviction & ZERO flush.
    total_8g = 8 * _GIB
    dit_res = int(6.71 * _GIB)
    st = {"phys_free": int(0.8 * _GIB), "flushes": 0}
    dit_lm = _make_fake_dit_lm(
        cuda0,
        resident_bytes=dit_res,
        model_size_bytes=int(10.0 * _GIB),
        supports_surgical=True,
        on_freed=lambda fb: st.__setitem__("phys_free", min(total_8g, st["phys_free"] + fb)),
    )
    loaded = [dit_lm]
    cmm = _make_fake_cmm(loaded, total_8g)
    cmm.soft_empty_cache = lambda: st.__setitem__("flushes", st["flushes"] + 1)
    with (
        mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st["phys_free"], total_8g)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        got1 = hmod.reclaim_comfy_vram_for_stage(int(1.8 * _GIB), cuda0, allow_surgical_partial=True)
        assert got1 == int(1.8 * _GIB)
        assert dit_lm.full_unloads == 0
        assert dit_lm in loaded
        assert dit_lm.eng.resident_vram_bytes() == dit_res - int(1.0 * _GIB)
        assert dit_lm.partial_calls == [(torch.device("cpu"), int(1.0 * _GIB), True)]
        assert hmod.get_qf_eviction_state(dit_lm.model.model) == "surgical_partial"

        flushes_before = st["flushes"]
        got2 = hmod.reclaim_comfy_vram_for_stage(int(1.4 * _GIB), cuda0, allow_surgical_partial=True)
        assert got2 == int(1.8 * _GIB)
        assert dit_lm.full_unloads == 0
        assert len(dit_lm.partial_calls) == 1
        assert st["flushes"] == flushes_before

    # 3) Exact 75% boundary inside reclaim_comfy_vram_for_stage (4.5G-1 partial, 4.5G full, 4.5G+1 full)
    for delta, expect_full in ((-1, False), (0, True), (1, True)):
        want = int(4.5 * _GIB) + delta
        st_b = {"phys_free": 1 * _GIB}
        lm_b = _make_fake_dit_lm(
            cuda0,
            resident_bytes=6 * _GIB,
            model_size_bytes=8 * _GIB,
            supports_surgical=True,
            on_freed=lambda fb, s=st_b: s.__setitem__("phys_free", s["phys_free"] + fb),
        )
        lms_b = [lm_b]
        cmm_b = _make_fake_cmm(lms_b, 12 * _GIB)
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_b),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None, s=st_b: (s["phys_free"], 12 * _GIB)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            hmod.reclaim_comfy_vram_for_stage(1 * _GIB + want, cuda0, allow_surgical_partial=True)
        if expect_full:
            assert lm_b.full_unloads == 1 and lm_b not in lms_b, f"delta={delta} should full-evict"
        else:
            assert lm_b.full_unloads == 0 and lm_b in lms_b and len(lm_b.partial_calls) == 1, f"delta={delta} should partial"

    # 4) Heavy stage (allow_surgical_partial=False) + multi-GPU sequence [cuda0, cuda1] full-evicts both GPUs
    st_mg = {0: 1 * _GIB, 1: 1 * _GIB}
    lm_g0 = _make_fake_dit_lm(
        cuda0,
        resident_bytes=6 * _GIB,
        model_size_bytes=8 * _GIB,
        supports_surgical=True,
        on_freed=lambda fb: st_mg.__setitem__(0, st_mg[0] + fb),
    )
    lm_g1 = _make_fake_dit_lm(
        cuda1,
        resident_bytes=6 * _GIB,
        model_size_bytes=8 * _GIB,
        supports_surgical=True,
        on_freed=lambda fb: st_mg.__setitem__(1, st_mg[1] + fb),
    )
    lms_mg = [lm_g0, lm_g1]
    cmm_mg = _make_fake_cmm(lms_mg, 12 * _GIB)
    with (
        mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_mg),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda d=None: (st_mg[int(d.index)], 12 * _GIB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        hmod.reclaim_comfy_vram_for_stage(2 * _GIB, [cuda0, cuda1], allow_surgical_partial=False)
    assert lm_g0.full_unloads == 1 and lm_g1.full_unloads == 1
    assert lm_g0.partial_calls == [] and lm_g1.partial_calls == []

    # 5) Multi-candidate shortfall cascade: cand1 yields bounded chunk, cand2 covers remainder
    st_mc = {"phys_free": 1 * _GIB}
    # Put cand1 after cand2 in current_loaded_models so reverse-recency pops cand1 first
    lm_c2 = _make_fake_dit_lm(
        cuda0,
        resident_bytes=4 * _GIB,
        model_size_bytes=4 * _GIB,
        supports_surgical=True,
        on_freed=lambda fb: st_mc.__setitem__("phys_free", st_mc["phys_free"] + fb),
    )
    lm_c1 = _make_fake_dit_lm(
        cuda0,
        resident_bytes=4 * _GIB,
        model_size_bytes=4 * _GIB,
        supports_surgical=True,
        on_freed=lambda fb: st_mc.__setitem__("phys_free", st_mc["phys_free"] + fb),
    )
    # Simulate cand1 capping actual freed to 1 GiB when asked for 2 GiB
    orig_u1 = lm_c1.eng.unload_vram

    def _capped_u1(req):
        return orig_u1(min(int(req), 1 * _GIB)) if int(req) < qf_capi.QF_UINT64_MAX else orig_u1(req)

    lm_c1.eng.unload_vram = _capped_u1
    lms_mc = [lm_c2, lm_c1]
    cmm_mc = _make_fake_cmm(lms_mc, 12 * _GIB)
    with (
        mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_mc),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st_mc["phys_free"], 12 * _GIB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        got_mc = hmod.reclaim_comfy_vram_for_stage(3 * _GIB, cuda0, allow_surgical_partial=True)
    assert got_mc >= 3 * _GIB
    assert len(lm_c1.partial_calls) == 1 and lm_c1.partial_calls[0][1] == 2 * _GIB
    assert len(lm_c2.partial_calls) == 1 and lm_c2.partial_calls[0][1] == 1 * _GIB
    assert lm_c1.full_unloads == 0 and lm_c2.full_unloads == 0

    # 6) Degrade-to-full arms: single_block_est, freed==0, res_after==0
    for arm_name, kw in (
        ("single_block_est_bytes", {"single_block_bytes": 5 * _GIB}),
        ("single_block_est_1block", {"resident_blocks": 1}),
        ("freed_zero", {"partial_return_zero": True}),
        ("res_after_zero", {"partial_empties_all": True}),
    ):
        st_d = {"phys_free": 1 * _GIB}
        lm_d = _make_fake_dit_lm(
            cuda0,
            resident_bytes=6 * _GIB,
            model_size_bytes=8 * _GIB,
            supports_surgical=True,
            on_freed=lambda fb, s=st_d: s.__setitem__("phys_free", s["phys_free"] + fb),
            **kw,
        )
        lms_d = [lm_d]
        cmm_d = _make_fake_cmm(lms_d, 12 * _GIB)
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_d),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None, s=st_d: (s["phys_free"], 12 * _GIB)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            hmod.reclaim_comfy_vram_for_stage(2 * _GIB, cuda0, allow_surgical_partial=True)
        assert lm_d.full_unloads == 1 and lm_d not in lms_d, f"{arm_name} must degrade to clean full unload"
        if arm_name == "res_after_zero":
            assert hmod.get_qf_eviction_state(lm_d.model.model) == "evicted"

    # 7) Non-DiT guard (VAE / CLIP without _qf_supports_surgical_partial_unload, and hybrid torch_size>0):
    #    MUST NOT pass unknown surgical_partial kwarg!
    for arm_label, cfg in (
        ("vae_or_clip", {"supports_surgical": False, "torch_size_bytes": 0}),
        ("hybrid_dit", {"supports_surgical": True, "torch_size_bytes": 128 * _MIB}),
    ):
        st_n = {"phys_free": 1 * _GIB}
        lm_n = _make_fake_dit_lm(
            cuda0,
            resident_bytes=6 * _GIB,
            model_size_bytes=6 * _GIB,
            strict_no_surgical_kw=True,
            on_freed=lambda fb, s=st_n: s.__setitem__("phys_free", s["phys_free"] + fb),
            **cfg,
        )
        lms_n = [lm_n]
        cmm_n = _make_fake_cmm(lms_n, 12 * _GIB)
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_n),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None, s=st_n: (s["phys_free"], 12 * _GIB)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            hmod.reclaim_comfy_vram_for_stage(2 * _GIB, cuda0, allow_surgical_partial=True)
        assert lm_n.partial_calls == [], f"{arm_label} must never receive surgical_partial kwarg"
        assert lm_n.full_unloads == 1 and lm_n not in lms_n


# ---------------------------------------------------------------------------
# C3: Zero 4 cliffs, continuous soft-empty headroom, pending guard & dead-code check
# ---------------------------------------------------------------------------


def test_c3_zero_4_cliffs_headroom_continuity_pending_guard_and_dead_code_deleted(mods) -> None:
    hmod = mods.hmod
    cp = mods.cp

    # 1) 9 VRAM tiers (6G..96G): escalation threshold depends strictly on 4*want >= 3*res, zero capacity cliff
    for tier_gb in (6, 8, 12, 16, 20, 24, 32, 48, 96):
        res = int(tier_gb * 0.6 * _GIB)
        want_lo = (res * 3) // 4 - 1
        want_eq = (res * 3 + 3) // 4
        assert hmod.should_escalate_partial_unload_to_full(want_lo, res) is False, f"{tier_gb}G lo"
        assert hmod.should_escalate_partial_unload_to_full(want_eq, res) is True, f"{tier_gb}G eq"

    # 2) Pending warm bytes virtual-credit guard (dual_transformer_handoff compat vs free_memory/surgical_partial)
    assert hmod.can_credit_pending_warm_as_freed(surgical_partial=False) is True
    assert hmod.can_credit_pending_warm_as_freed(surgical_partial=True) is False
    tok = hmod._enter_free_memory()
    try:
        assert hmod.can_credit_pending_warm_as_freed(surgical_partial=False) is False
        assert hmod.can_credit_pending_warm_as_freed(surgical_partial=True) is False
    finally:
        hmod._exit_free_memory(tok)
    assert hmod.can_credit_pending_warm_as_freed(surgical_partial=False) is True

    # 3) _has_ample_vram_headroom_to_skip_soft_empty: zero 9G cliff (9G-1 / 9G / 9G+1) & excess_cache < 256 MiB
    def _probe_skip(free_b: int, total_b: int, needed_b: int, *, reserved_b: int = 0, alloc_b: int = 0, budget_b: int = 0, evicted: bool = False):
        with (
            mock.patch.object(cp.torch.cuda, "is_available", return_value=True),
            mock.patch.object(hmod, "_cuda_mem_get_info", return_value=(free_b, total_b)),
            mock.patch.object(cp.torch.cuda, "memory_reserved", return_value=reserved_b),
            mock.patch.object(cp.torch.cuda, "memory_allocated", return_value=alloc_b),
        ):
            return cp._has_ample_vram_headroom_to_skip_soft_empty(
                torch.device("cuda", 0),
                needed_b,
                evicted_since_last=evicted,
                vram_budget_bytes=budget_b,
            )

    # Zero step discontinuity across 9G-1, 9G, 9G+1 (extra_headroom = max(1G, eff_total // 12) = 1G)
    for tot in (9 * _GIB - 1, 9 * _GIB, 9 * _GIB + 1):
        assert _probe_skip(4 * _GIB, tot, 3 * _GIB) is True, f"tot={tot} should skip continuously"
        assert _probe_skip(4 * _GIB - 1, tot, 3 * _GIB) is False, f"tot={tot} below required should not skip"
    # Budgeted 8G/9G also continuous without 9G cliff
    assert _probe_skip(5 * _GIB, 24 * _GIB, 2 * _GIB, budget_b=8 * _GIB) is True
    # Large GPU scales proportionally: 24G -> extra = 24G // 12 = 2G; 48G -> extra = 4G
    assert _probe_skip(6 * _GIB, 24 * _GIB, 4 * _GIB) is True
    assert _probe_skip(6 * _GIB - 1, 24 * _GIB, 4 * _GIB) is False
    assert _probe_skip(8 * _GIB, 48 * _GIB, 4 * _GIB) is True
    assert _probe_skip(8 * _GIB - 1, 48 * _GIB, 4 * _GIB) is False
    # Excess PyTorch cache >= 256 MiB forces soft_empty_cache() (returns False)
    assert _probe_skip(10 * _GIB, 24 * _GIB, 4 * _GIB, reserved_b=300 * _MIB, alloc_b=44 * _MIB + 1) is True
    assert _probe_skip(10 * _GIB, 24 * _GIB, 4 * _GIB, reserved_b=300 * _MIB, alloc_b=44 * _MIB) is False
    assert _probe_skip(10 * _GIB, 24 * _GIB, 4 * _GIB, evicted=True) is False
    assert _probe_skip(10 * _GIB, 24 * _GIB, 0) is False

    # 4) Static source assertions: all 4 legacy GB cliffs + 6 dead helpers are completely deleted
    cp_src = (_REPO_ROOT / "qf_internal" / "model_patchers" / "cfg_parallel.py").read_text(encoding="utf-8")
    hd_src = (_REPO_ROOT / "qf_internal" / "runtime_policy" / "handle.py").read_text(encoding="utf-8")
    for dead_const in (
        "_PARTIAL_UNLOAD_TIGHT_GPU_CAP_BYTES",
        "_PARTIAL_UNLOAD_TIGHT_HEADROOM_BYTES",
        "_SOFT_EMPTY_TIGHT_GPU_TOTAL_BYTES",
        "_PARTIAL_UNLOAD_FULL_EVICT_FRAC",
    ):
        assert dead_const not in cp_src, f"legacy cliff/frac must be deleted from cfg_parallel.py: {dead_const}"
    assert "_QF_PARTIAL_OFFLOAD_TIGHT_GPU_CAP_BYTES" not in hd_src
    for dead_fn in (
        "def _is_qf_partial_block_offload_resident",
        "def _telemetry_handle_id_matches",
        "def _qf_telemetry_reports_partial_offload",
        "def _qf_handle_evicted_blocks",
        "def _qf_handle_offload_mode",
        "def _cold_need_has_signal",
    ):
        assert dead_fn not in hd_src, f"dead helper must be deleted from handle.py: {dead_fn}"


# ---------------------------------------------------------------------------
# C4: Trap D single-source stage budget, real ComfyUI load_models_gpu & inner zero double-count
# ---------------------------------------------------------------------------


def _load_real_comfy_load_models_gpu():
    """Load real ComfyUI/comfy/model_management.py::load_models_gpu source if checkout exists."""
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root:
        p = Path(env_root) / "comfy" / "model_management.py"
        return p if p.is_file() else None
    for cand in (
        _REPO_ROOT.parent / "ComfyUI" / "comfy" / "model_management.py",
        _REPO_ROOT.parent.parent / "comfy" / "model_management.py",
    ):
        if cand.is_file():
            return cand
    return None


class _WeakInner:
    """Weakref-capable dummy inner model for real ComfyUI `LoadedModel.model_load`."""


class _HashablePatcher:
    """Hashable ComfyUI ModelPatcher double for real ComfyUI `LoadedModel` + `load_models_gpu` parity."""

    def __init__(self, cur_dev, *, m_size=400 * _MIB, m_loaded=400 * _MIB, load_dev=None, sub_models=()):
        self.parent = None
        self.model = _WeakInner()
        self.load_device = load_dev if load_dev is not None else torch.device("cuda", 0)
        self.offload_device = torch.device("cpu")
        self._cur_dev = cur_dev
        self._m_size = int(m_size)
        self._m_loaded = int(m_loaded)
        self._sub_models = tuple(sub_models)

    def current_loaded_device(self):
        return self._cur_dev

    def model_size(self) -> int:
        return self._m_size

    def loaded_size(self) -> int:
        return self._m_loaded

    def loaded_ram_size(self) -> int:
        return 0

    def model_patches_models(self):
        return self._sub_models

    def is_dynamic(self) -> bool:
        return False

    def is_clone(self, _other) -> bool:
        return False

    def model_patches_to(self, _arg) -> None:
        pass

    def model_dtype(self):
        return torch.float16

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False) -> int:
        self._cur_dev = device_to
        self._m_loaded = self._m_size
        return self._m_size

    def detach(self, unpatch_all=True) -> None:
        pass


def _run_real_comfy_load_models_gpu_probe(patcher, memory_required, *, min_inf_bytes, extra_res_bytes):
    """Compile and execute REAL `LoadedModel` + `load_models_gpu` directly from ComfyUI `model_management.py`."""
    mm_path = _load_real_comfy_load_models_gpu()
    if mm_path is None:
        pytest.skip("ComfyUI/comfy/model_management.py absent (plugin-only CI without ComfyUI checkout)")
    src = mm_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mm_path))
    wanted_nodes = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "LoadedModel":
            wanted_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "load_models_gpu":
            wanted_nodes.append(node)
    assert len(wanted_nodes) == 2, "failed to locate LoadedModel and load_models_gpu in real ComfyUI model_management.py"

    captured_free_targets: list[tuple] = []

    class _VramState:
        DISABLED = 0
        NO_VRAM = 1
        LOW_VRAM = 2
        NORMAL_VRAM = 3
        HIGH_VRAM = 4

    ns = {
        "torch": torch,
        "weakref": weakref,
        "logging": logging,
        "ModelPatcher": object,
        "VRAMState": _VramState,
        "vram_state": _VramState.NORMAL_VRAM,
        "lowvram_available": False,
        "MIN_WEIGHT_MEMORY_RATIO": 0.4,
        "current_loaded_models": [],
        "cleanup_models": lambda: None,
        "cleanup_models_gc": lambda: None,
        "minimum_inference_memory": lambda: min_inf_bytes,
        "extra_reserved_memory": lambda: extra_res_bytes,
        "get_free_memory": lambda _dev=None: 64 * _GIB,
        "is_device_cpu": lambda d: getattr(d, "type", None) == "cpu",
        "free_memory": lambda req, dev, **_kw: captured_free_targets.append((dev, req)) or [],
        "detail": lambda *_a, **_k: None,
        "offloaded_memory": lambda *_a, **_k: 0,
        "use_more_memory": lambda *_a, **_k: None,
    }
    mod_ast = ast.Module(body=wanted_nodes, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    exec(compile(mod_ast, str(mm_path), "exec"), ns)
    ns["load_models_gpu"]([patcher], memory_required=memory_required, force_full_load=True)
    return captured_free_targets


def test_c4_trap_d_single_source_stage_budget_real_comfy_and_inner_last_reclaim(mods) -> None:
    hmod = mods.hmod
    fvc = mods.fvc
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")
    extra_res = 600 * _MIB
    min_inf = (1 << 30) * 0.8 + extra_res  # exact Windows ComfyUI minimum_inference_memory() = 1419.2 MiB
    cmm_win = _make_fake_cmm([], 8 * _GIB, min_inf_bytes=min_inf, extra_res_bytes=extra_res)

    # (a) Same device (cuda:0): loaded=400M AND loaded=0 -> ZERO double-billing against REAL ComfyUI load_models_gpu
    p_loaded = _HashablePatcher(cuda0, m_size=400 * _MIB, m_loaded=400 * _MIB, load_dev=cuda0)
    b_loaded = hmod.compute_comfy_load_models_gpu_budget(2200 * _MIB, p_loaded, cuda0, cmm=cmm_win)
    assert b_loaded.loaded_on_device == 400 * _MIB
    assert b_loaded.unloaded_on_device == 0
    assert b_loaded.memory_required == (2200 - 400 - 600) * _MIB
    assert b_loaded.effective_free_target == 1800 * _MIB
    comfy_t_loaded = _run_real_comfy_load_models_gpu_probe(
        p_loaded, b_loaded.memory_required, min_inf_bytes=min_inf, extra_res_bytes=extra_res
    )
    assert int(comfy_t_loaded[0][1]) == b_loaded.effective_free_target == 1800 * _MIB

    p_unloaded = _HashablePatcher(cuda0, m_size=400 * _MIB, m_loaded=0, load_dev=cuda0)
    b_unloaded = hmod.compute_comfy_load_models_gpu_budget(2200 * _MIB, p_unloaded, cuda0, cmm=cmm_win)
    assert b_unloaded.loaded_on_device == 0
    assert b_unloaded.unloaded_on_device == 400 * _MIB
    assert b_unloaded.memory_required == (2200 - 440 - 600) * _MIB
    assert b_unloaded.effective_free_target == 2200 * _MIB
    comfy_t_unloaded = _run_real_comfy_load_models_gpu_probe(
        p_unloaded, b_unloaded.memory_required, min_inf_bytes=min_inf, extra_res_bytes=extra_res
    )
    assert int(comfy_t_unloaded[0][1]) == b_unloaded.effective_free_target == 2200 * _MIB

    # (b) Cross-device (CPU -> CUDA): current_loaded_device() == cpu even though loaded_size() == 400M ->
    #     ComfyUI bills full 400M * 1.1, so budget deducts full 440M (loaded_on_device == 0)!
    p_cross = _HashablePatcher(cpu, m_size=400 * _MIB, m_loaded=400 * _MIB, load_dev=cuda0)
    b_cross = hmod.compute_comfy_load_models_gpu_budget(2200 * _MIB, p_cross, cuda0, cmm=cmm_win)
    assert b_cross.loaded_on_device == 0
    assert b_cross.unloaded_on_device == 400 * _MIB
    assert b_cross.memory_required == (2200 - 440 - 600) * _MIB
    comfy_t_cross = _run_real_comfy_load_models_gpu_probe(
        p_cross, b_cross.memory_required, min_inf_bytes=min_inf, extra_res_bytes=extra_res
    )
    assert int(comfy_t_cross[0][1]) == b_cross.effective_free_target == 2200 * _MIB

    # (c) Tiny stage (1200 MiB < 1419.2 MiB Windows minimum_inference_memory()):
    #     effective_free_target uses math.ceil so it is ALWAYS >= ComfyUI's fractional float target!
    import math as _math  # noqa: PLC0415

    p_tiny = _HashablePatcher(cuda0, m_size=400 * _MIB, m_loaded=400 * _MIB, load_dev=cuda0)
    b_tiny = hmod.compute_comfy_load_models_gpu_budget(1200 * _MIB, p_tiny, cuda0, cmm=cmm_win)
    comfy_t_tiny = _run_real_comfy_load_models_gpu_probe(
        p_tiny, b_tiny.memory_required, min_inf_bytes=min_inf, extra_res_bytes=extra_res
    )
    assert b_tiny.effective_free_target == _math.ceil(min_inf)
    assert b_tiny.effective_free_target >= comfy_t_tiny[0][1]

    # Free-target helper parity for multi-model + sub-models (lazy_engine.py:1229-1275 shared helper)
    p_sub = _HashablePatcher(cpu, m_size=200 * _MIB, m_loaded=0, load_dev=cuda0)
    p_parent = _HashablePatcher(cuda0, m_size=1000 * _MIB, m_loaded=400 * _MIB, load_dev=cuda0, sub_models=(p_sub,))
    ft = hmod.compute_comfy_load_models_gpu_free_target([p_parent], cuda0, memory_required=1000 * _MIB, cmm=cmm_win)
    # unloaded = (1000-400) + 200 = 800M -> 800M * 1.1 = 880M; extra_mem = max(1419.2M, 1000M+600M) = 1600M
    assert ft == (880 + 1600) * _MIB
    comfy_t_multi = _run_real_comfy_load_models_gpu_probe(
        p_parent, 1000 * _MIB, min_inf_bytes=min_inf, extra_res_bytes=extra_res
    )
    assert int(comfy_t_multi[0][1]) == ft

    # (d1) prepare_native_stage_vram: Cold Run 1 -> ensure loads 400M -> load_models_gpu -> post-load residual!
    reclaim_log: list[tuple[int, bool]] = []
    load_log: list[tuple[int, bool]] = []
    vae_res = {"bytes": 0, "cur_dev": cpu}

    class _FakeVaeEng:
        device_id = 0

        def resident_vram_bytes(self):
            return vae_res["bytes"]

    v_eng = _FakeVaeEng()
    v_patcher = SimpleNamespace(
        load_device=cuda0,
        current_loaded_device=lambda: vae_res["cur_dev"],
        model_size=lambda: 400 * _MIB,
        loaded_size=lambda: vae_res["bytes"],
        model_patches_models=lambda: (),
        _engine=lambda: v_eng,
    )

    def _ensure_ready():
        vae_res["bytes"] = 400 * _MIB
        return True

    def _fake_load_models_gpu(ms, memory_required=0, force_full_load=False):
        load_log.append((int(memory_required), bool(force_full_load)))
        vae_res["cur_dev"] = cuda0

    cmm_prep = SimpleNamespace(
        minimum_inference_memory=lambda: min_inf,
        extra_reserved_memory=lambda: extra_res,
        load_models_gpu=_fake_load_models_gpu,
    )
    with mock.patch.object(
        hmod,
        "reclaim_comfy_vram_for_stage",
        side_effect=lambda need, _dev, keep_patchers=(), allow_surgical_partial=True, **_kw: (
            reclaim_log.append((int(need), bool(allow_surgical_partial))),
            int(need),
        )[1],
    ):
        prep_res = hmod.prepare_native_stage_vram(
            v_patcher,
            2400 * _MIB,
            cuda0,
            ensure_ready_fn=_ensure_ready,
            keep_patchers=(v_eng,),
            force_full_load=True,
            register_on_gpu=True,
            is_heavy_stage=False,
            cmm=cmm_prep,
        )
    assert prep_res.ready is True
    assert prep_res.residual_needed == 2000 * _MIB
    # Pre-load requested full 2400M; post-load requested exact residual 2000M (never 2400M!).
    assert reclaim_log == [(2400 * _MIB, True), (2000 * _MIB, True)]
    assert load_log == [(960 * _MIB, True)]  # (2400 - 400 already native) - 440 (1.1x) - 600 (extra_res) = 960M!

    # Native refusal in ensure_ready_fn aborts cleanly without load_models_gpu or post-load reclaim
    reclaim_log.clear()
    load_log.clear()
    with mock.patch.object(
        hmod,
        "reclaim_comfy_vram_for_stage",
        side_effect=lambda need, _dev, keep_patchers=(), allow_surgical_partial=True, **_kw: (
            reclaim_log.append((int(need), bool(allow_surgical_partial))),
            int(need),
        )[1],
    ):
        prep_abort = hmod.prepare_native_stage_vram(
            v_patcher, 2400 * _MIB, cuda0, ensure_ready_fn=lambda: False, cmm=cmm_prep
        )
    assert prep_abort.ready is False and prep_abort.budget is None and load_log == []

    # (d2) Live end-to-end fast_vae_core.py native entrypoints (_decode_native_impl, _encode_native_impl,
    #      _decode_audio_native_impl, _encode_audio_native_impl): assert the LAST reclaim_comfy_vram_for_stage
    #      immediately before native C-API decode/encode equals exact stage_needed - 400M when loaded,
    #      and FULL stage_needed when direct-called without outer load!
    for op_label, family, ratio_t, shape, is_enc, expect_surgical in (
        ("2d_decode", "autoencoder_kl_2d", 1, (1, 16, 8, 8), False, True),
        ("3d_video_decode", "wan_causal_3d", 4, (1, 16, 5, 8, 8), False, False),
        ("2d_encode", "autoencoder_kl_2d", 1, (1, 64, 64, 3), True, True),
        ("audio_decode", "ltx25_audio", 4, (1, 8, 8, 16), False, True),
        ("audio_encode", "ltx25_audio", 4, (1, 2, 16000), True, True),
    ):
        fm = fvc._QuantFuncFastVaeModel.__new__(fvc._QuantFuncFastVaeModel)
        fm.family = family
        fm.spec = SimpleNamespace(latent_dim=2 if ratio_t == 1 else 3, latent_channels=shape[1])
        fm.latent_channels = shape[1]
        fm.in_channels = 3
        fm.out_channels = 3
        fm.compute_dtype = torch.float16
        fm.spatial_downscale_ratio = 8
        fm.temporal_downscale_ratio = ratio_t
        fm.attention_mode = "exact"
        fm.sparse_attention = "auto"
        fm.sample_rate = 16000
        fm.output_sample_rate = 16000
        fm.mel_hop_length = 160
        fm.latent_downsample_factor = 4
        fm.latent_frequency_bins = 16
        fm._target_device = cuda0
        fm._parallel_devices = None
        fm._qf_cold_fallback_bytes = 400 * _MIB
        fm.memory_required = lambda _s=None: 0
        fm._validate_latent = lambda _z: None

        timeline: list[tuple] = []
        res_box = {"v": 400 * _MIB, "cur_dev": cuda0}
        fm._qf = SimpleNamespace(
            device_id=0,
            capacity_bytes=400 * _MIB,
            vram_budget_bytes=0,
            resident_vram_bytes=lambda b=res_box: b["v"],
            cold_vram_need_bytes=lambda: qf_capi.ColdNeed(400 * _MIB, None),
            decode=lambda _p, tl=timeline: tl.append(("capi", "decode")),
            encode=lambda _p, tl=timeline: tl.append(("capi", "encode")),
            decode_audio_ex=lambda _p, tl=timeline: tl.append(("capi", "decode_audio_ex")),
            encode_audio_ex=lambda _p, tl=timeline: tl.append(("capi", "encode_audio_ex")),
            new_encode_params=lambda: SimpleNamespace(),
            new_audio_decode_ex_params=lambda: SimpleNamespace(),
            new_audio_encode_ex_params=lambda: SimpleNamespace(),
            query_audio_decode_output_shape=lambda _p: (2, 1024, 1 * 2 * 1024 * 4),
            query_encode_output_shape=lambda _p: ((1, shape[1], 1, 8, 8), 1 * shape[1] * 8 * 8 * 2),
        )
        fm._qf_patchers = (
            SimpleNamespace(
                load_device=cuda0,
                current_loaded_device=lambda b=res_box: b["cur_dev"],
                model_size=lambda: 400 * _MIB,
                loaded_size=lambda b=res_box: b["v"],
            ),
        )
        eff_dt = torch.float32 if family == "ltx25_audio" else torch.float16
        with mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB):
            full_stage_need = fm._stage_vram_needed_bytes(shape, cuda0, is_encode=is_enc, dtype=eff_dt)
        assert full_stage_need > 400 * _MIB

        def _invoke_native_op():
            if family == "ltx25_audio" and not is_enc:
                fm._decode_audio_native_impl(torch.zeros(shape, dtype=torch.float32), output_device=cpu)
            elif family == "ltx25_audio" and is_enc:
                fm._encode_audio_native_impl(torch.zeros(shape, dtype=torch.float32), output_device=cpu)
            elif is_enc:
                fm._encode_native_impl(
                    torch.zeros(shape, dtype=torch.float16), layout_bthwc=True, output_device=cpu, output_dtype=torch.float16
                )
            else:
                fm._decode_native_impl(
                    torch.zeros(shape, dtype=torch.float16), layout_bthwc=True, output_device=cpu, output_dtype=torch.float16
                )

        # Case 1: weights ALREADY loaded on cuda0 -> last reclaim immediately before C-API == full_stage_need - 400M!
        timeline.clear()
        with (
            mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
            mock.patch.object(
                hmod,
                "reclaim_comfy_vram_for_stage",
                side_effect=lambda need, _dev, keep_patchers=(), allow_surgical_partial=True, **_kw: (
                    timeline.append(("reclaim", int(need), bool(allow_surgical_partial))),
                    int(need),
                )[1],
            ),
        ):
            _invoke_native_op()
        capi_idx = next(i for i, ev in enumerate(timeline) if ev[0] == "capi")
        assert capi_idx >= 1 and timeline[capi_idx - 1][0] == "reclaim", f"{op_label}: missing reclaim before C-API"
        assert timeline[capi_idx - 1] == ("reclaim", full_stage_need - 400 * _MIB, expect_surgical), (
            f"{op_label}: last reclaim before C-API must deduct 400 MiB loaded weights "
            f"(got {timeline[capi_idx - 1]}, expected {('reclaim', full_stage_need - 400 * _MIB, expect_surgical)})"
        )

        # Case 2: direct inner call with weights NOT yet loaded (resident==0, cur_dev==cpu) -> FULL stage_needed!
        res_box["v"] = 0
        res_box["cur_dev"] = cpu
        timeline.clear()
        with (
            mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
            mock.patch.object(
                hmod,
                "reclaim_comfy_vram_for_stage",
                side_effect=lambda need, _dev, keep_patchers=(), allow_surgical_partial=True, **_kw: (
                    timeline.append(("reclaim", int(need), bool(allow_surgical_partial))),
                    int(need),
                )[1],
            ),
        ):
            _invoke_native_op()
        capi_idx2 = next(i for i, ev in enumerate(timeline) if ev[0] == "capi")
        assert timeline[capi_idx2 - 1] == ("reclaim", full_stage_need, expect_surgical), (
            f"{op_label}: direct inner call without outer load must request FULL stage_needed"
        )

    # (e) Missing / raising cmm safely falls back to (0, 0)
    assert hmod._comfy_memory_bounds(None) == (0, 0)
    broken_cmm = SimpleNamespace(
        minimum_inference_memory=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        extra_reserved_memory=lambda: (_ for _ in ()).throw(ValueError("bad")),
    )
    assert hmod._comfy_memory_bounds(broken_cmm) == (0, 0)
    with mock.patch.object(hmod, "_get_comfy_model_management", return_value=None):
        b_none = hmod.compute_comfy_load_models_gpu_budget(2000 * _MIB, p_loaded, cuda0, cmm=None)
    assert b_none.memory_required == 1600 * _MIB
    assert b_none.effective_free_target == 1600 * _MIB


# ---------------------------------------------------------------------------
# C5: Lifecycle + all Phase 1 writers (session_mixin, unload_node, handle, openh3_regen)
# ---------------------------------------------------------------------------


def test_c5_lifecycle_all_phase1_writers_and_openh3_regen(mods) -> None:
    hmod = mods.hmod
    smix = mods.smix
    unode = mods.unode
    ohr = mods.ohr
    cuda0 = torch.device("cuda", 0)

    # 1) session_mixin.py: _close_session_on_latent_out & _recover_after_error use set_qf_eviction_state
    class _DummySess(smix.QFSessionModelMixin):
        def __init__(self, eng):
            self._qf = eng
            self._qf_sess_t0 = None
            self._step_i = 1
            self._sess_denoise = 1
            self._qf_pending_warm_bytes = 512 * _MIB
            self._qf_evicted_since_last_session = True
            self._qf_eviction_state = "surgical_partial"
            self.device = cuda0

        def _release_scratch_buffers(self):
            pass

        def _reset_run_cond_state(self):
            pass

    dummy_eng = SimpleNamespace(
        current_session=None,
        end_session_if_open=lambda: (False, True),
        unload_vram=lambda _n: 0,
        reference_audio_pending=lambda: False,
    )
    ds = _DummySess(dummy_eng)
    ds._close_session_on_latent_out("H3", "step")
    assert ds._qf_eviction_state == "clean" and ds._qf_evicted_since_last_session is False

    # OOM recovery with retired=False -> "evicted"; retired=True -> "clean"
    for retired_val, expected_state in ((False, "evicted"), (True, "clean")):
        ds2 = _DummySess(dummy_eng)
        with (
            mock.patch.object(hmod, "is_oom_exception", return_value=True),
            mock.patch.object(hmod, "offload_handle_vram_with_oom_fallback", return_value=(100, retired_val)),
        ):
            ds2._recover_after_error(RuntimeError("CUDA out of memory"), session_begin_failed=True)
        assert ds2._qf_eviction_state == expected_state
        assert ds2._qf_evicted_since_last_session is (not retired_val)

        ds3 = _DummySess(dummy_eng)
        with (
            mock.patch.object(hmod, "is_oom_exception", return_value=True),
            mock.patch.object(hmod, "offload_handle_vram_with_oom_fallback", return_value=(100, retired_val)),
        ):
            ds3._recover_after_error(RuntimeError("CUDA out of memory"), session_begin_failed=False)
        assert ds3._qf_eviction_state == expected_state
        assert ds3._qf_evicted_since_last_session is (not retired_val)

    # 2) unload_node.py: _sync_live_patchers_and_loaded_models syncs both fields atomically
    u_inner = SimpleNamespace(_qf=dummy_eng, _qf_evicted_since_last_session=False, _qf_pending_warm_bytes=128 * _MIB)
    u_patcher = SimpleNamespace(model=u_inner, _engine=lambda: dummy_eng)
    fake_lm = SimpleNamespace(model=u_patcher, currently_used=True)
    fake_mm = SimpleNamespace(current_loaded_models=[fake_lm])
    unode._sync_live_patchers_and_loaded_models(u_patcher, retired=False, mm=fake_mm)
    assert u_inner._qf_eviction_state == "evicted" and u_inner._qf_evicted_since_last_session is True
    unode._sync_live_patchers_and_loaded_models(u_patcher, retired=True, mm=fake_mm)
    assert u_inner._qf_eviction_state == "clean" and u_inner._qf_evicted_since_last_session is False

    # 3) handle.py: _sync_model_after_native_unload surgical_partial kwarg + surgical_yield_native_vram
    h_inner = SimpleNamespace(_qf=dummy_eng, _qf_evicted_since_last_session=False, _qf_pending_warm_bytes=2 * _GIB)
    h_patcher = SimpleNamespace(model=h_inner)
    hmod._sync_model_after_native_unload(h_patcher, 512 * _MIB, surgical_partial=True)
    assert h_inner._qf_eviction_state == "surgical_partial" and h_inner._qf_evicted_since_last_session is True
    hmod._sync_model_after_native_unload(h_patcher, 512 * _MIB, surgical_partial=False)
    assert h_inner._qf_eviction_state == "evicted" and h_inner._qf_evicted_since_last_session is True

    # 4) openh3_regen.py: L1933-1942 escalates >=75% to full ("evicted") and <75% stays "surgical_partial";
    #    L1960-1966 direct C-API partial fallback explicitly passes surgical_partial=True -> "surgical_partial";
    #    L1894 direct C-API full fallback explicitly passes surgical_partial=False -> "evicted".
    ohr_src = (_REPO_ROOT / "qf_internal" / "vsr" / "openh3_regen.py").read_text(encoding="utf-8")
    assert "escalate_to_full=True," in ohr_src
    assert "sync_fn(model, int(freed_u64.value), surgical_partial=False)" in ohr_src
    assert "sync_fn(model, int(freed_u64.value), surgical_partial=True)" in ohr_src

    def _run_surgical_yield_like_openh3(resident_b: int, shortfall_b: int):
        state = {"res": resident_b, "calls": []}
        eng_o = SimpleNamespace(
            resident_vram_bytes=lambda: state["res"],
            end_session_if_open=lambda: (False, True),
            unload_vram=lambda req: (
                state["calls"].append(int(req)),
                (
                    (state["res"], state.__setitem__("res", 0))[0]
                    if int(req) >= qf_capi.QF_UINT64_MAX
                    else (min(state["res"], int(req)), state.__setitem__("res", max(0, state["res"] - int(req))))[0]
                ),
            )[1],
        )
        m_o = SimpleNamespace(_qf=eng_o, _qf_evicted_since_last_session=False, _qf_pending_warm_bytes=0)
        p_o = SimpleNamespace(model=m_o)
        fake_t = SimpleNamespace(
            device=torch.device,
            cuda=SimpleNamespace(mem_get_info=lambda _d=None: (1 * _GIB, 24 * _GIB), is_available=lambda: True, empty_cache=lambda: None),
        )
        freed = hmod.surgical_yield_native_vram(
            1 * _GIB + shortfall_b,
            0,
            target_patchers=(p_o,),
            max_yield_bytes=shortfall_b,
            resident_frac=None,
            escalate_to_full=True,
            torch_mod=fake_t,
            mm_mod=SimpleNamespace(soft_empty_cache=lambda: None),
        )
        return freed, state["calls"], m_o

    # < 75%: partial yield -> "surgical_partial"
    freed_lo, calls_lo, m_lo = _run_surgical_yield_like_openh3(6 * _GIB, int(4.5 * _GIB) - 1)
    assert freed_lo == int(4.5 * _GIB) - 1
    assert calls_lo == [int(4.5 * _GIB) - 1]
    assert m_lo._qf_eviction_state == "surgical_partial" and m_lo._qf_evicted_since_last_session is True

    # >= 75%: escalates cleanly to QF_UINT64_MAX -> "evicted"
    freed_hi, calls_hi, m_hi = _run_surgical_yield_like_openh3(6 * _GIB, int(4.5 * _GIB))
    assert freed_hi == 6 * _GIB
    assert calls_hi == [qf_capi.QF_UINT64_MAX]
    assert m_hi._qf_eviction_state == "evicted" and m_hi._qf_evicted_since_last_session is True


# ---------------------------------------------------------------------------
# C7: Compiled source mutation arms M-C1..M-C8 (Phase 1 files)
# ---------------------------------------------------------------------------


def test_c7_mutations_m_c1_through_m_c8_phase1(mods) -> None:
    hmod = mods.hmod
    cp = mods.cp
    fvc = mods.fvc
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    # M-C1: Trap A mutations (drop torch_size == 0 OR drop surgical_partial)
    trap_a_src = textwrap.dedent(inspect.getsource(hmod._is_partially_unloaded_model))
    for anchor, repl, check_lm, expect_real, expect_mut in (
        (
            "if _patcher_torch_model_size(mp) == 0:",
            "if True:",
            _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, torch_size_bytes=128 * _MIB, eviction_state="clean"),
            True,
            False,
        ),
        (
            'if getattr(inner, "_qf_eviction_state", None) == "surgical_partial":',
            "if False:",
            _make_fake_dit_lm(cuda0, resident_bytes=4 * _GIB, model_size_bytes=10 * _GIB, eviction_state="surgical_partial"),
            False,
            True,
        ),
    ):
        assert anchor in trap_a_src
        ns = dict(hmod.__dict__)
        exec(compile(trap_a_src.replace(anchor, repl, 1), "<mut:mc1>", "exec"), ns)
        assert hmod._is_partially_unloaded_model(check_lm) is expect_real
        assert ns["_is_partially_unloaded_model"](check_lm) is expect_mut

    # M-C2: Trap B mutations (disable surgical partial in reclaim OR change 4*want >= 3*res to >)
    esc_src = textwrap.dedent(inspect.getsource(hmod.should_escalate_partial_unload_to_full))
    esc_anchor = "_PARTIAL_UNLOAD_FULL_EVICT_DEN * want >= _PARTIAL_UNLOAD_FULL_EVICT_NUM * res"
    assert esc_anchor in esc_src
    ns_esc = dict(hmod.__dict__)
    exec(compile(esc_src.replace(esc_anchor, esc_anchor.replace(">=", ">"), 1), "<mut:mc2_gt>", "exec"), ns_esc)
    assert hmod.should_escalate_partial_unload_to_full(int(4.5 * _GIB), 6 * _GIB) is True
    assert ns_esc["should_escalate_partial_unload_to_full"](int(4.5 * _GIB), 6 * _GIB) is False

    rec_src = textwrap.dedent(inspect.getsource(hmod.reclaim_comfy_vram_for_stage))
    rec_anchor = "allow_surgical_partial\n                    and not is_zombie"
    assert rec_anchor in rec_src
    ns_rec = dict(hmod.__dict__)
    exec(compile(rec_src.replace(rec_anchor, "False\n                    and not is_zombie", 1), "<mut:mc2_nosurg>", "exec"), ns_rec)
    st_m2 = {"phys_free": 1 * _GIB}
    lm_m2 = _make_fake_dit_lm(
        cuda0, resident_bytes=6 * _GIB, model_size_bytes=8 * _GIB, supports_surgical=True,
        on_freed=lambda fb: st_m2.__setitem__("phys_free", st_m2["phys_free"] + fb),
    )
    cmm_m2 = _make_fake_cmm([lm_m2], 8 * _GIB)
    with (
        mock.patch.dict(ns_rec, {"_get_comfy_model_management": lambda: cmm_m2}),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st_m2["phys_free"], 8 * _GIB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
    ):
        ns_rec["reclaim_comfy_vram_for_stage"](2 * _GIB, cuda0, allow_surgical_partial=True)
    assert lm_m2.full_unloads == 1  # killed RED: mutant wiped DiT instead of surgical partial!

    # M-C3 (Phase 1 threshold & pending guard): reverting 3/4 -> 1/4 (0.25) or allowing pending credit in free_memory
    ns_m3 = dict(hmod.__dict__)
    ns_m3["_PARTIAL_UNLOAD_FULL_EVICT_NUM"] = 1  # 1/4 == 0.25 legacy cliff!
    exec(compile(esc_src, "<mut:mc3_025>", "exec"), ns_m3)
    assert hmod.should_escalate_partial_unload_to_full(int(2.0 * _GIB), 6 * _GIB) is False
    assert ns_m3["should_escalate_partial_unload_to_full"](int(2.0 * _GIB), 6 * _GIB) is True

    pend_src = textwrap.dedent(inspect.getsource(hmod.can_credit_pending_warm_as_freed))
    ns_pend = dict(hmod.__dict__)
    exec(compile(pend_src.replace("(not in_free_memory())", "True", 1), "<mut:mc3_pend>", "exec"), ns_pend)
    tok = hmod._enter_free_memory()
    try:
        assert hmod.can_credit_pending_warm_as_freed(surgical_partial=False) is False
        assert ns_pend["can_credit_pending_warm_as_freed"](surgical_partial=False) is True
    finally:
        hmod._exit_free_memory(tok)

    # M-C4: restoring 9G cliff in _has_ample_vram_headroom_to_skip_soft_empty turns 9G-1 continuity RED
    hd_gate_src = textwrap.dedent(inspect.getsource(cp._has_ample_vram_headroom_to_skip_soft_empty))
    anchor_m4 = "if eff_total <= 0:\n            return False"
    assert anchor_m4 in hd_gate_src
    mut_m4 = hd_gate_src.replace(anchor_m4, "if eff_total <= (9 << 30):\n            return False", 1)
    ns_m4 = dict(cp.__dict__)
    exec(compile(mut_m4, "<mut:mc4_9g>", "exec"), ns_m4)
    with (
        mock.patch.object(cp.torch.cuda, "is_available", return_value=True),
        mock.patch.object(hmod, "_cuda_mem_get_info", return_value=(4 * _GIB, 9 * _GIB - 1)),
        mock.patch.object(cp.torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(cp.torch.cuda, "memory_allocated", return_value=0),
    ):
        assert cp._has_ample_vram_headroom_to_skip_soft_empty(cuda0, 3 * _GIB) is True
        assert ns_m4["_has_ample_vram_headroom_to_skip_soft_empty"](cuda0, 3 * _GIB) is False

    # M-C5: ignoring current_loaded_device() in _comfy_patcher_device_accounting breaks cross-device billing
    acc_src = textwrap.dedent(inspect.getsource(hmod._comfy_patcher_device_accounting))
    anchor_m5 = "on_device = bool(device == cur_dev)"
    assert anchor_m5 in acc_src
    ns_m5 = dict(hmod.__dict__)
    exec(compile(acc_src.replace(anchor_m5, "on_device = True", 1), "<mut:mc5_dev>", "exec"), ns_m5)
    p_cpu = SimpleNamespace(
        load_device=cuda0,
        current_loaded_device=lambda: cpu,
        model_size=lambda: 400 * _MIB,
        loaded_size=lambda: 400 * _MIB,
    )
    assert hmod._comfy_patcher_device_accounting(p_cpu, cuda0) == (0, 400 * _MIB)
    assert ns_m5["_comfy_patcher_device_accounting"](p_cpu, cuda0) == (400 * _MIB, 0)

    # M-C6: prepare_native_stage_vram post-load passing raw stage_need instead of residual_need
    prep_src = textwrap.dedent(inspect.getsource(hmod.prepare_native_stage_vram))
    anchor_m6 = "residual_need = compute_stage_residual_vram_needed(stage_need, keep_tuple, device)"
    assert anchor_m6 in prep_src
    ns_m6 = dict(hmod.__dict__)
    exec(compile(prep_src.replace(anchor_m6, "residual_need = stage_need", 1), "<mut:mc6_postraw>", "exec"), ns_m6)
    seen_m6 = []
    v_loaded = SimpleNamespace(
        load_device=cuda0,
        current_loaded_device=lambda: cuda0,
        model_size=lambda: 400 * _MIB,
        loaded_size=lambda: 400 * _MIB,
        model_patches_models=lambda: (),
    )
    ns_m6["reclaim_comfy_vram_for_stage"] = lambda need, *_a, **_kw: (seen_m6.append(int(need)), int(need))[1]
    res_m6 = ns_m6["prepare_native_stage_vram"](v_loaded, 2400 * _MIB, cuda0, register_on_gpu=False)
    assert res_m6.residual_needed == 2400 * _MIB and seen_m6[-1] == 2400 * _MIB  # killed RED (expected 2000M)!

    # M-C7 (Phase 1 fast_vae_core.py): inner _reclaim_vram_for_op skipping compute_stage_residual_vram_needed
    fvc_src = textwrap.dedent(inspect.getsource(fvc._QuantFuncFastVaeModel._reclaim_vram_for_op))
    anchor_m7 = "residual = qfe.compute_stage_residual_vram_needed(needed, keep_objs, cuda_dev)"
    assert anchor_m7 in fvc_src
    ns_m7 = dict(fvc.__dict__)
    exec(compile(fvc_src.replace(anchor_m7, "residual = needed", 1), "<mut:mc7_fvc>", "exec"), ns_m7)
    fm7 = fvc._QuantFuncFastVaeModel.__new__(fvc._QuantFuncFastVaeModel)
    fm7.family = "autoencoder_kl_2d"
    fm7.compute_dtype = torch.float16
    fm7.spatial_downscale_ratio = 8
    fm7.temporal_downscale_ratio = 1
    fm7._target_device = cuda0
    fm7._parallel_devices = None
    fm7._qf_cold_fallback_bytes = 400 * _MIB
    fm7.memory_required = lambda _s=None: 0
    fm7._qf = SimpleNamespace(
        device_id=0, capacity_bytes=400 * _MIB, vram_budget_bytes=0,
        resident_vram_bytes=lambda: 400 * _MIB,
        cold_vram_need_bytes=lambda: qf_capi.ColdNeed(400 * _MIB, None),
    )
    fm7._qf_patchers = (
        SimpleNamespace(
            load_device=cuda0, current_loaded_device=lambda: cuda0,
            model_size=lambda: 400 * _MIB, loaded_size=lambda: 400 * _MIB,
        ),
    )
    seen_real_m7, seen_mut_m7 = [], []
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: seen_real_m7.append(int(n)) or 0),
    ):
        fm7._reclaim_vram_for_op((1, 16, 128, 128), tensor_device=cuda0, is_encode=False)
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: seen_mut_m7.append(int(n)) or 0),
    ):
        ns_m7["_reclaim_vram_for_op"](fm7, (1, 16, 128, 128), tensor_device=cuda0, is_encode=False)
    assert seen_mut_m7[-1] == seen_real_m7[-1] + 400 * _MIB  # killed RED: mutant over-reclaims by 400 MiB!

    # M-C8 (Phase 1 openh3_regen.py:1960): flipping surgical_partial=True -> False marks evicted instead of surgical_partial
    m_o8 = SimpleNamespace(_qf=object(), _qf_evicted_since_last_session=False)
    p_o8 = SimpleNamespace(model=m_o8)
    hmod._sync_model_after_native_unload(p_o8, 256 * _MIB, surgical_partial=True)
    assert m_o8._qf_eviction_state == "surgical_partial"
    hmod._sync_model_after_native_unload(p_o8, 256 * _MIB, surgical_partial=False)
    assert m_o8._qf_eviction_state == "evicted"


# ---------------------------------------------------------------------------
# Phase 2 shared-file wiring contracts (lazy_engine.py, h3_image_vae.py, fast_vae_comfy.py, no_hardcoded_values_test.py)
# ---------------------------------------------------------------------------


def test_phase2_lazy_engine_wiring_and_mc3_mc8(mods) -> None:
    """Verifies Phase 2 wiring in qf_internal/model_patchers/lazy_engine.py (M-C3, M-C8, Trap B/C/D)."""
    hmod = mods.hmod
    le = mods.le
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    # 1) QFModelPatcher declares _qf_supports_surgical_partial_unload = True
    assert getattr(le.QFModelPatcher, "_qf_supports_surgical_partial_unload", False) is True

    # 2) Source-level Phase 2 wiring checks on lazy_engine.py
    le_src = (_REPO_ROOT / "qf_internal" / "model_patchers" / "lazy_engine.py").read_text(encoding="utf-8")
    assert "compute_comfy_load_models_gpu_free_target(" in le_src
    assert "should_escalate_partial_unload_to_full(" in le_src
    assert "set_qf_eviction_state(" in le_src
    assert "surgical_partial=True" in le_src
    assert le_src.count("allow_surgical_partial=False") >= 2  # primary :1292 + secondary :1309 DiT switch!
    assert "_PARTIAL_UNLOAD_TIGHT_GPU_CAP_BYTES" not in le_src
    assert "_PARTIAL_UNLOAD_FULL_EVICT_FRAC" not in le_src

    # 3) Direct POST /free detach(True) after surgical_partial cleans up eviction state cleanly
    eng_state = {"res": 4 * _GIB, "calls": []}
    eng = SimpleNamespace(
        resident_vram_bytes=lambda: eng_state["res"],
        capacity_bytes=6 * _GIB,
        vram_budget_bytes=0,
        end_session_if_open=lambda: (False, True),
        cancel_bg_preload=lambda wait=True: None,
        reference_audio_pending=lambda: False,
        retire_for_full_unload=lambda: False,
        unload_vram=lambda req: (
            eng_state["calls"].append(int(req)),
            (
                (eng_state["res"], eng_state.__setitem__("res", 0))[0]
                if int(req) >= qf_capi.QF_UINT64_MAX
                else (min(eng_state["res"], int(req)), eng_state.__setitem__("res", max(0, eng_state["res"] - int(req))))[0]
            ),
        )[1],
    )
    mdl = torch.nn.Module()
    mdl._qf = eng
    mdl._qf_pending_warm_bytes = 0
    mdl._qf_evicted_since_last_session = False
    p = le.QFModelPatcher(mdl, load_device=cuda0, offload_device=cpu)

    # Self-trim partially_load(-delta) passes surgical_partial=True -> stays partial & never escalates
    p.partially_load(cuda0, -int(3.5 * _GIB))
    assert eng_state["calls"][-1] == int(3.5 * _GIB)
    assert mdl._qf_eviction_state == "surgical_partial"

    # Direct POST /free detach(True) transitions surgical_partial -> evicted (or clean on retire)
    p.detach(True)
    assert mdl._qf_eviction_state == "evicted" and mdl._qf_evicted_since_last_session is True

    # Virtual pending bytes are NOT credited as freed inside in_free_memory() or surgical_partial=True
    mdl._qf_pending_warm_bytes = 2 * _GIB
    eng_state["res"] = 0
    tok = hmod._enter_free_memory()
    try:
        assert p.partially_unload(cpu, 1 * _GIB) == 0
    finally:
        hmod._exit_free_memory(tok)
    mdl._qf_pending_warm_bytes = 2 * _GIB
    assert p.partially_unload(cpu, 1 * _GIB, surgical_partial=True) == 0

    # 4) Behavioral multi-GPU test for _reclaim_before_prepare_sampling: primary + secondary BOTH pass allow_surgical_partial=False!
    mdl_mgpu = torch.nn.Module()
    mdl_mgpu._qf = eng
    mdl_mgpu._qf_pending_warm_bytes = 0
    mdl_mgpu._qf_evicted_since_last_session = False
    mdl_mgpu._parallel_devices = lambda: [0, 1]
    mdl_mgpu._stage_needed_free_bytes = lambda _dev: 6 * _GIB
    p_mgpu = le.QFModelPatcher(mdl_mgpu, load_device=cuda0, offload_device=cpu)
    reclaim_rec: list[tuple[int, bool]] = []

    def _spy_reclaim(needed_b, dev, *, keep_patchers=(), force_full_evict_idle_non_kept=True, allow_surgical_partial=True):
        reclaim_rec.append((int(getattr(dev, "index", -1)), bool(allow_surgical_partial)))
        return int(needed_b)

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(le.qfe, "cuda_total_vram_bytes", return_value=24 * _GIB),
        mock.patch.object(le.qfe, "reclaim_comfy_vram_for_stage", side_effect=_spy_reclaim),
    ):
        p_mgpu._reclaim_before_prepare_sampling()
    assert reclaim_rec == [(0, False), (1, False)], f"primary & secondary DiT switch must both pass allow_surgical_partial=False, got {reclaim_rec}"


def test_phase2_h3_image_vae_and_fast_vae_comfy_wiring_and_mc7(mods) -> None:
    """Verifies Phase 2 wiring in h3_image_vae.py and fast_vae_comfy.py (Trap D + behavioral + M-C7 mutation)."""
    hmod = mods.hmod
    h3i = mods.h3i
    fvcomfy = mods.fvcomfy
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    fvc_comfy_src = (_REPO_ROOT / "qf_internal" / "vae" / "fast_vae_comfy.py").read_text(encoding="utf-8")
    h3i_src = (_REPO_ROOT / "qf_internal" / "vae" / "h3_image_vae.py").read_text(encoding="utf-8")
    assert "prepare_native_stage_vram(" in fvc_comfy_src
    assert "prepare_native_stage_vram(" in h3i_src
    assert "compute_stage_residual_vram_needed(" in h3i_src
    assert "def _reclaim_stage_vram(" not in h3i_src, "dead 0-caller _reclaim_stage_vram must be removed from h3_image_vae.py"

    # 1) Behavioral outer-stage tests: fast_vae_comfy.py (decode 2D / 3D video / audio + encode)
    #    and h3_image_vae.py (_decode_impl 2D / 3D video + native CUDA encode) call prepare_native_stage_vram
    #    with keep_patchers containing ONLY the VAE itself (never unrelated DiT) and accurate is_heavy_stage!
    _, fast_vae_cls = fvcomfy._get_fast_comfy_vae_classes()
    prep_calls: list[dict[str, object]] = []

    def _spy_prep(patcher, needed, device, *, ensure_ready_fn=None, keep_patchers=(), force_full_load=False, register_on_gpu=True, is_heavy_stage=False, cmm=None):
        prep_calls.append(
            {
                "patcher": patcher,
                "needed": int(needed),
                "device": device,
                "keep_patchers": tuple(keep_patchers),
                "register_on_gpu": bool(register_on_gpu),
                "is_heavy_stage": bool(is_heavy_stage),
            }
        )
        if callable(ensure_ready_fn):
            ready = ensure_ready_fn()
            if ready is False:
                return hmod.NativeStageVramResult(ready=False, budget=None, residual_needed=0)
        return hmod.NativeStageVramResult(ready=True, budget=None, residual_needed=0)

    def _make_fast_vae_inst(*, family: str, temporal_ratio: int, latent_dim: int):
        inst = fast_vae_cls.__new__(fast_vae_cls)
        fake_qf = SimpleNamespace(lib=SimpleNamespace(tag="lib"))
        fsm = SimpleNamespace(
            family=family,
            temporal_downscale_ratio=temporal_ratio,
            spatial_downscale_ratio=8,
            _qf=fake_qf,
            _require_native=False,
            _is_video_decode_op=lambda shp, is_encode=False: (
                (not is_encode) and family != "ltx25_audio" and temporal_ratio > 1 and len(shp) == 5 and int(shp[2]) > 1
            ),
            decode_bthwc=lambda z, **_kw: torch.zeros((1, 4, 4, 3)),
            _decode_audio_native_impl=lambda z, **_kw: torch.zeros((1, 2, 16)),
            encode_bthwc=lambda x, **_kw: torch.zeros((1, 16, 2, 2)),
            _encode_audio_native_impl=lambda x, **_kw: torch.zeros((1, 8, 2, 16)),
        )
        inst.first_stage_model = fsm
        inst.patcher = SimpleNamespace(tag=f"patcher_{family}")
        inst.device = cuda0
        inst.output_device = cpu
        inst.vae_dtype = torch.float16
        inst.latent_dim = latent_dim
        inst.not_video = temporal_ratio == 1
        inst.disable_offload = False
        inst.format_encoded = None
        inst.truncates_unaligned_video_frames = False
        inst.throw_exception_if_invalid = lambda: None
        inst.memory_used_decode = lambda _s, _dt: 1500 * _MIB
        inst.memory_used_encode = lambda _s, _dt: 1200 * _MIB
        inst.vae_output_dtype = lambda: torch.float32
        inst.vae_encode_crop_pixels = lambda x: x
        inst._ensure_native_ready = lambda: True
        return inst, fsm, fake_qf

    with (
        mock.patch.object(fvcomfy.qfe, "prepare_native_stage_vram", side_effect=_spy_prep),
        mock.patch.object(fvcomfy._fvc, "has_native_vae_encode_api", return_value=True),
    ):
        # 1a) FastVAE 2D image decode -> is_heavy_stage=False, keep_patchers == (fsm, fake_qf)
        fv_2d, fsm_2d, qf_2d = _make_fast_vae_inst(family="flux_2d", temporal_ratio=1, latent_dim=2)
        fv_2d.decode(torch.zeros((1, 16, 8, 8)))
        assert prep_calls[-1]["is_heavy_stage"] is False
        assert prep_calls[-1]["keep_patchers"] == (fsm_2d, qf_2d)

        # 1b) FastVAE multi-frame 3D video decode -> is_heavy_stage=True!
        fv_3d, fsm_3d, qf_3d = _make_fast_vae_inst(family="wan_3d", temporal_ratio=4, latent_dim=3)
        fv_3d.decode(torch.zeros((1, 16, 4, 8, 8)))
        assert prep_calls[-1]["is_heavy_stage"] is True
        assert prep_calls[-1]["keep_patchers"] == (fsm_3d, qf_3d)

        # 1c) FastVAE ltx25_audio decode -> is_heavy_stage=False
        fv_aud, fsm_aud, qf_aud = _make_fast_vae_inst(family="ltx25_audio", temporal_ratio=1, latent_dim=2)
        fv_aud.decode(torch.zeros((1, 8, 4, 16)))
        assert prep_calls[-1]["is_heavy_stage"] is False
        assert prep_calls[-1]["keep_patchers"] == (fsm_aud, qf_aud)

        # 1d) FastVAE encode -> is_heavy_stage=False
        fv_2d.encode(torch.zeros((1, 64, 64, 3)))
        assert prep_calls[-1]["is_heavy_stage"] is False
        assert prep_calls[-1]["keep_patchers"] == (fsm_2d, qf_2d)

    # 2) Behavioral outer-stage tests: h3_image_vae.py _decode_impl (2D & 3D video) + native CUDA encode
    from qf_internal.vae import h3_audio_vae as _h3a_mod

    prev_h3_cache = _h3a_mod._COMFY_CLASSES_CACHE
    _h3a_mod._COMFY_CLASSES_CACHE = None
    try:
        with mock.patch.dict(
            sys.modules,
            {"comfy.ldm.minimax.vae": SimpleNamespace(MiniMaxH3VideoVAE=type("MiniMaxH3VideoVAE", (), {}))},
        ):
            _, h3_comfy_cls = h3i._get_comfy_vae_classes()
    finally:
        _h3a_mod._COMFY_CLASSES_CACHE = prev_h3_cache
    h3_prep_calls: list[dict[str, object]] = []

    def _spy_h3_prep(patcher, needed, device, *, ensure_ready_fn=None, keep_patchers=(), force_full_load=False, register_on_gpu=True, is_heavy_stage=False, cmm=None):
        h3_prep_calls.append(
            {
                "patcher": patcher,
                "needed": int(needed),
                "device": device,
                "keep_patchers": tuple(keep_patchers),
                "is_heavy_stage": bool(is_heavy_stage),
            }
        )
        if callable(ensure_ready_fn):
            ensure_ready_fn()
        return hmod.NativeStageVramResult(ready=True, budget=None, residual_needed=0)

    def _make_h3_inst(*, not_video: bool, vae_ratio_t: int):
        inst = h3_comfy_cls.__new__(h3_comfy_cls)
        fake_qf = SimpleNamespace(lib=SimpleNamespace(tag="h3_lib"))
        fsm = SimpleNamespace(
            _qf_is_native_vae=True,
            _qf=fake_qf,
            vae_ratio_t=vae_ratio_t,
            comfy_has_chunked_io=True,
            _ensure_native_handle_or_fallback=lambda _d: True,
            decode_bthwc=lambda z, **_kw: torch.zeros((1, 1, 8, 8, 3)),
            encode=lambda px, **_kw: torch.zeros((1, 24, 1, 2, 2)),
        )
        inst.first_stage_model = fsm
        inst.patcher = SimpleNamespace(tag="h3_patcher", get_free_memory=lambda _d: 4 * _GIB)
        inst.device = cuda0
        inst.output_device = cpu
        inst.vae_dtype = torch.float16
        inst.latent_dim = 2 if not_video else 3
        inst.not_video = not_video
        inst.disable_offload = False
        inst.format_encoded = None
        inst.process_input = lambda x: x
        inst.process_output = lambda x: x
        inst.throw_exception_if_invalid = lambda: None
        inst.memory_used_decode = lambda _s, _dt: 1600 * _MIB
        inst.memory_used_encode = lambda _s, _dt: 1400 * _MIB
        inst.vae_output_dtype = lambda: torch.float32
        inst.vae_encode_crop_pixels = lambda x: x
        return inst, fsm, fake_qf

    with (
        mock.patch.object(h3i.qfe, "prepare_native_stage_vram", side_effect=_spy_h3_prep),
        mock.patch.object(h3i.qfe, "has_native_vae_encode_api", return_value=True),
    ):
        h3_2d, fsm_h2d, qf_h2d = _make_h3_inst(not_video=True, vae_ratio_t=1)
        h3_2d._decode_impl(torch.zeros((1, 24, 8, 8)))
        assert h3_prep_calls[-1]["is_heavy_stage"] is False
        assert h3_prep_calls[-1]["keep_patchers"] == (fsm_h2d, qf_h2d)

        h3_3d, fsm_h3d, qf_h3d = _make_h3_inst(not_video=False, vae_ratio_t=4)
        h3_3d._decode_impl(torch.zeros((1, 24, 4, 8, 8)))
        assert h3_prep_calls[-1]["is_heavy_stage"] is True
        assert h3_prep_calls[-1]["keep_patchers"] == (fsm_h3d, qf_h3d)

        h3_2d.encode(torch.zeros((1, 16, 16, 3)))
        assert h3_prep_calls[-1]["is_heavy_stage"] is False
        assert h3_prep_calls[-1]["keep_patchers"] == (fsm_h2d, qf_h2d)

    # 3) Verify h3_image_vae.py inner _reclaim_vram_for_op deducts loaded weights & compiled M-C7 mutation kills regression!
    vm = h3i._QuantFuncNativeVaeModel.__new__(h3i._QuantFuncNativeVaeModel)
    vm.compute_dtype = torch.float16
    vm.vae_ratio = 8
    vm.vae_ratio_t = 1
    vm.time_block = 5
    vm.token_overlap = 1
    vm.clip_length = 21
    vm._target_device = cuda0
    vm._parallel_devices = None
    vm._qf_cold_fallback_bytes = 400 * _MIB
    vm.memory_required = lambda _s=None: 0
    res_box = {"v": 400 * _MIB, "cur_dev": cuda0}
    vm._qf = SimpleNamespace(
        device_id=0,
        capacity_bytes=400 * _MIB,
        vram_budget_bytes=0,
        resident_vram_bytes=lambda: res_box["v"],
        cold_vram_need_bytes=lambda: qf_capi.ColdNeed(400 * _MIB, None),
    )
    vm._qf_patchers = (
        SimpleNamespace(
            load_device=cuda0,
            current_loaded_device=lambda: res_box["cur_dev"],
            model_size=lambda: 400 * _MIB,
            loaded_size=lambda: res_box["v"],
        ),
    )
    seen_loaded, seen_direct = [], []
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: seen_loaded.append(int(n)) or 0),
    ):
        vm._reclaim_vram_for_op((1, 24, 128, 128), tensor_device=cuda0, is_encode=False)
    res_box["v"] = 0
    res_box["cur_dev"] = cpu
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: seen_direct.append(int(n)) or 0),
    ):
        vm._reclaim_vram_for_op((1, 24, 128, 128), tensor_device=cuda0, is_encode=False)
    assert seen_direct[-1] - seen_loaded[-1] == 400 * _MIB

    # Compiled M-C7 mutation on h3_image_vae._QuantFuncNativeVaeModel._reclaim_vram_for_op:
    # dropping compute_stage_residual_vram_needed causes loaded & direct calls to request identical bytes -> RED!
    reclaim_src = textwrap.dedent(inspect.getsource(h3i._QuantFuncNativeVaeModel._reclaim_vram_for_op))
    anchor_mc7 = "residual = qfe.compute_stage_residual_vram_needed(needed, keep_objs, cuda_dev)"
    assert anchor_mc7 in reclaim_src
    ns_mc7 = dict(h3i.__dict__)
    exec(compile(reclaim_src.replace(anchor_mc7, "residual = needed", 1), "<mut_mc7_h3i>", "exec"), ns_mc7)
    mut_reclaim = ns_mc7["_reclaim_vram_for_op"]
    mut_loaded, mut_direct = [], []
    res_box["v"] = 400 * _MIB
    res_box["cur_dev"] = cuda0
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: mut_loaded.append(int(n)) or 0),
    ):
        mut_reclaim(vm, (1, 24, 128, 128), tensor_device=cuda0, is_encode=False)
    res_box["v"] = 0
    res_box["cur_dev"] = cpu
    with (
        mock.patch.object(hmod, "cuda_total_vram_bytes", return_value=8 * _GIB),
        mock.patch.object(hmod, "reclaim_comfy_vram_for_stage", side_effect=lambda n, *_a, **_kw: mut_direct.append(int(n)) or 0),
    ):
        mut_reclaim(vm, (1, 24, 128, 128), tensor_device=cuda0, is_encode=False)
    with pytest.raises(AssertionError):
        assert mut_direct[-1] - mut_loaded[-1] == 400 * _MIB


def test_phase2_no_hardcoded_values_allowed_cleanup_and_mc9() -> None:
    """Verifies Phase 2 cleanup in tests/no_hardcoded_values_test.py (M-C9)."""
    nhv_path = _REPO_ROOT / "tests" / "no_hardcoded_values_test.py"
    spec = importlib.util.spec_from_file_location("_r4o_nhv_check", nhv_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for stale_key in (
        ("qf_internal/model_patchers/cfg_parallel.py", "_PARTIAL_UNLOAD_TIGHT_GPU_CAP_BYTES"),
        ("qf_internal/model_patchers/cfg_parallel.py", "_PARTIAL_UNLOAD_TIGHT_HEADROOM_BYTES"),
        ("qf_internal/model_patchers/cfg_parallel.py", "_SOFT_EMPTY_TIGHT_GPU_TOTAL_BYTES"),
        ("qf_internal/runtime_policy/handle.py", "_QF_PARTIAL_OFFLOAD_TIGHT_GPU_CAP_BYTES"),
    ):
        assert stale_key not in mod.ALLOWED, f"M-C9: stale cliff constant must be removed from ALLOWED: {stale_key}"
    assert mod.main() == 0


def test_r2_fractional_math_ceil_budget_and_h3_comfy_vae_stage_vram_parity() -> None:
    """Part B #6 & #9b:
    - _comfy_memory_bounds & compute_comfy_load_models_gpu_budget use math.ceil so fractional
      Windows min_inf / extra_res / unloaded*1.1 never fall short of ComfyUI's float check.
    - _QuantFuncH3ComfyVAE decode_tiled, encode_tiled, and encode_rank_local all route through
      prepare_native_stage_vram() matching _QuantFuncFastComfyVAE."""
    import math as _math  # noqa: PLC0415

    with _sm.install_comfy_stubs():
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.h3_image_vae as h3i

        cuda0 = torch.device("cuda", 0)
        cpu = torch.device("cpu")

        # 1) Fractional min_inf (0.8 GiB = 858993459.2) + fractional extra_res (100.3) + non-div-10 unloaded (1001)
        frac_min_inf = (1 << 30) * 0.8 + 100.3
        frac_extra = 100.3
        cmm_frac = _make_fake_cmm([], 8 * _GIB, min_inf_bytes=frac_min_inf, extra_res_bytes=frac_extra)
        min_inf_i, extra_res_i = hmod._comfy_memory_bounds(cmm_frac)
        assert min_inf_i == _math.ceil(frac_min_inf) and min_inf_i >= frac_min_inf
        assert extra_res_i == _math.ceil(frac_extra) and extra_res_i >= frac_extra

        p_odd = _HashablePatcher(cpu, m_size=1001, m_loaded=0, load_dev=cuda0)
        b_odd = hmod.compute_comfy_load_models_gpu_budget(500, p_odd, cuda0, cmm=cmm_frac)
        comfy_float_req = 1001 * 1.1 + max(frac_min_inf, b_odd.memory_required + frac_extra)
        assert b_odd.effective_free_target >= comfy_float_req

        # 2) _QuantFuncH3ComfyVAE decode_tiled, encode_tiled, encode_rank_local route through prepare_native_stage_vram
        import types as _types  # noqa: PLC0415

        added_mods: list[str] = []
        for mname in ("comfy.ldm", "comfy.ldm.minimax", "comfy.ldm.minimax.vae"):
            if mname not in sys.modules:
                sys.modules[mname] = _types.ModuleType(mname)
                added_mods.append(mname)
        if not hasattr(sys.modules["comfy.ldm.minimax.vae"], "MiniMaxH3VideoVAE"):
            class _StubH3VideoVAE:
                pass
            sys.modules["comfy.ldm.minimax.vae"].MiniMaxH3VideoVAE = _StubH3VideoVAE  # type: ignore[attr-defined]
        if "comfy.sd" not in sys.modules:
            sd_m = _types.ModuleType("comfy.sd")
            class _StubVAE:
                pass
            sd_m.VAE = _StubVAE  # type: ignore[attr-defined]
            sys.modules["comfy.sd"] = sd_m
            added_mods.append("comfy.sd")
        elif not hasattr(sys.modules["comfy.sd"], "VAE"):
            class _StubVAE:
                pass
            sys.modules["comfy.sd"].VAE = _StubVAE  # type: ignore[attr-defined]
        try:
            _Vae36Cls, H3ComfyVaeCls = h3i._get_comfy_vae_classes()
        finally:
            for mname in reversed(added_mods):
                sys.modules.pop(mname, None)
        assert "decode_tiled" in H3ComfyVaeCls.__dict__
        assert "encode_tiled" in H3ComfyVaeCls.__dict__
        assert "encode_rank_local" in H3ComfyVaeCls.__dict__

        stage_calls: list[dict] = []

        def _fake_prepare(patcher, needed, dev, **kw):
            stage_calls.append({"patcher": patcher, "needed": int(needed), "dev": dev, "kw": dict(kw)})
            return hmod.NativeStageVramResult(ready=True, budget=None, residual_needed=0)

        fake_fsm = SimpleNamespace(
            _qf_is_native_vae=True,
            _qf=SimpleNamespace(lib=SimpleNamespace(qf_vae_encode=lambda *_a: 0)),
            vae_ratio=8,
            vae_ratio_t=4,
            _pin_device_id=lambda pin: int(pin),
            _ensure_native_handle_or_fallback=lambda _dev: True,
            decode_tiled=lambda z, **_kw: torch.zeros((1, 3, 2, 8, 8), dtype=torch.float32),
            encode_tiled=lambda x, **_kw: torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32),
            encode=lambda x, **_kw: torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32),
        )
        vae_obj = H3ComfyVaeCls.__new__(H3ComfyVaeCls)
        vae_obj.first_stage_model = fake_fsm
        vae_obj.device = cuda0
        vae_obj.output_device = cpu
        vae_obj.vae_dtype = torch.float32
        vae_obj.latent_dim = 3
        vae_obj.not_video = False
        vae_obj.disable_offload = False
        vae_obj.format_encoded = None
        vae_obj.patcher = object()
        vae_obj.throw_exception_if_invalid = lambda: None
        vae_obj.vae_output_dtype = lambda: torch.float32
        vae_obj.vae_encode_crop_pixels = lambda x: x
        vae_obj.process_input = lambda x: x
        vae_obj.process_output = lambda x: x
        vae_obj.memory_used_decode = lambda _s, _dt: 512 * _MIB
        vae_obj.memory_used_encode = lambda _s, _dt: 384 * _MIB

        _orig_tensor_to = torch.Tensor.to

        def _cpu_safe_to(self_t, *a, **kw):
            a_fixed = tuple(cpu if (isinstance(x, torch.device) and x.type == "cuda") else x for x in a)
            if isinstance(kw.get("device"), torch.device) and kw["device"].type == "cuda":
                kw = dict(kw, device=cpu)
            return _orig_tensor_to(self_t, *a_fixed, **kw)

        with (
            mock.patch.object(h3i.qfe, "prepare_native_stage_vram", side_effect=_fake_prepare),
            mock.patch.object(h3i.qfe, "has_native_vae_encode_api", return_value=True),
            mock.patch.object(torch.Tensor, "to", _cpu_safe_to),
        ):
            out_dt = vae_obj.decode_tiled(torch.zeros((1, 16, 2, 4, 4)), tile_x=2, tile_y=2)
            assert out_dt.shape == (1, 2, 8, 8, 3)
            out_et = vae_obj.encode_tiled(torch.zeros((2, 8, 8, 3)), tile_x=8, tile_y=8)
            assert out_et.shape == (1, 16, 1, 2, 2)
            out_erl = vae_obj.encode_rank_local(torch.zeros((2, 8, 8, 3)), parallel_rank_pin=1, device_id=1)
            assert out_erl.shape == (1, 16, 1, 2, 2)

        assert len(stage_calls) == 3
        assert stage_calls[0]["kw"]["register_on_gpu"] is True
        assert stage_calls[1]["kw"]["register_on_gpu"] is True
        assert stage_calls[2]["kw"]["register_on_gpu"] is False
        assert stage_calls[2]["dev"] == torch.device("cuda", 1)


def test_r3_heterogeneous_multigpu_rank_local_stage_vram_cap() -> None:
    """R3 Item 4: encode_rank_local & decode_rank_local compute stage VRAM estimate/cap against rank_dev
    (e.g., 48 GiB primary cuda:0 + 8 GiB secondary cuda:1 caps secondary reclaim to ~7.6 GiB, NOT 14.5 GiB!)."""
    with _sm.install_comfy_stubs():
        import types as _types  # noqa: PLC0415
        import comfy.model_management as cmm
        import comfy.model_patcher as cmp
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.h3_image_vae as h3i

        cuda0 = torch.device("cuda", 0)
        cuda1 = torch.device("cuda", 1)
        cpu = torch.device("cpu")

        added_mods: list[str] = []
        for mname in ("comfy.ldm", "comfy.ldm.minimax", "comfy.ldm.minimax.vae"):
            if mname not in sys.modules:
                sys.modules[mname] = _types.ModuleType(mname)
                added_mods.append(mname)
        if not hasattr(sys.modules["comfy.ldm.minimax.vae"], "MiniMaxH3VideoVAE"):
            class _StubH3VideoVAE:
                pass
            sys.modules["comfy.ldm.minimax.vae"].MiniMaxH3VideoVAE = _StubH3VideoVAE  # type: ignore[attr-defined]
        if "comfy.sd" not in sys.modules:
            sd_m = _types.ModuleType("comfy.sd")
            class _StubVAE:
                pass
            sd_m.VAE = _StubVAE  # type: ignore[attr-defined]
            sys.modules["comfy.sd"] = sd_m
            added_mods.append("comfy.sd")
        elif not hasattr(sys.modules["comfy.sd"], "VAE"):
            class _StubVAE:
                pass
            sys.modules["comfy.sd"].VAE = _StubVAE  # type: ignore[attr-defined]
        try:
            _Vae36Cls, H3ComfyVaeCls = h3i._get_comfy_vae_classes()
        finally:
            for mname in reversed(added_mods):
                sys.modules.pop(mname, None)

        class _StubNativeFsm(torch.nn.Module):
            _qf_is_native_vae = True
            vae_ratio = 8
            vae_ratio_t = 4
            latent_channels = 16
            out_channels = 3

            def __init__(self):
                super().__init__()
                self._qf = SimpleNamespace(
                    capacity_bytes=3 * _GIB,
                    vram_budget_bytes=0,
                    lib=SimpleNamespace(qf_vae_encode=lambda *_a: 0),
                    resident_vram_bytes=lambda: 0,
                )

            def memory_required(self, _shape):
                return 12 * _GIB  # huge raw demand (~15+ GiB total)

            def _pin_device_id(self, pin):
                return int(pin)

            def _ensure_native_handle_or_fallback(self, _dev):
                return True

            def encode(self, _x, **_kw):
                return torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32)

            def decode_bthwc(self, _z, **_kw):
                return torch.zeros((1, 2, 8, 8, 3), dtype=torch.float32)

        def _fake_total_vram(dev):
            idx = getattr(dev, "index", 0)
            return 8 * _GIB if int(idx or 0) == 1 else 48 * _GIB

        stage_calls: list[dict] = []

        def _fake_prepare(patcher, needed, dev, **kw):
            stage_calls.append({"needed": int(needed), "dev": dev})
            return hmod.NativeStageVramResult(ready=True, budget=None, residual_needed=0)

        _orig_to = torch.Tensor.to

        def _cpu_safe_to(self_t, *a, **kw):
            a_fixed = tuple(cpu if (isinstance(x, torch.device) and x.type == "cuda") else x for x in a)
            if isinstance(kw.get("device"), torch.device) and kw["device"].type == "cuda":
                kw = dict(kw, device=cpu)
            return _orig_to(self_t, *a_fixed, **kw)

        with (
            mock.patch.object(cmm, "get_torch_device", return_value=cuda0, create=True),
            mock.patch.object(cmm, "intermediate_device", return_value=cpu, create=True),
            mock.patch.object(cmm, "vae_offload_device", return_value=cpu, create=True),
            mock.patch.object(cmm, "archive_model_dtypes", lambda *_a, **_kw: None, create=True),
            mock.patch.object(cmm, "dtype_size", lambda dt: dt.itemsize, create=True),
            mock.patch.object(h3i.qfe, "cuda_total_vram_bytes", side_effect=_fake_total_vram),
            mock.patch.object(h3i.qfe, "prepare_native_stage_vram", side_effect=_fake_prepare),
            mock.patch.object(h3i.qfe, "has_native_vae_encode_api", return_value=True),
            mock.patch.object(torch.Tensor, "to", _cpu_safe_to),
        ):
            # Construct real _QuantFuncH3ComfyVAE so real _memory_used_encode/_memory_used_decode closures run!
            vae_obj = H3ComfyVaeCls(
                _StubNativeFsm(),
                device=cuda0,
                vae_dtype=torch.float32,
            )
            vae_obj.throw_exception_if_invalid = lambda: None
            vae_obj.vae_output_dtype = lambda: torch.float32
            vae_obj.vae_encode_crop_pixels = lambda x: x
            vae_obj.process_input = lambda x: x
            vae_obj.process_output = lambda x: x

            # Secondary 8 GiB rank (cuda:1): encode_rank_local & decode_rank_local MUST cap to ~7.6 GiB (<= 95% of 8 GiB)!
            vae_obj.encode_rank_local(torch.zeros((2, 8, 8, 3)), parallel_rank_pin=1, device_id=1)
            vae_obj.decode_rank_local(torch.zeros((1, 16, 2, 4, 4)), parallel_rank_pin=1, device_id=1)
            # Primary 48 GiB rank (cuda:0): full ~15+ GiB demand preserved (> 12 GiB)!
            vae_obj.encode_rank_local(torch.zeros((2, 8, 8, 3)), parallel_rank_pin=0, device_id=0)

        assert len(stage_calls) == 3
        cap_8g_hi = int(8 * _GIB * 0.96)
        assert stage_calls[0]["dev"] == cuda1 and (7 * _GIB) <= stage_calls[0]["needed"] <= cap_8g_hi
        assert stage_calls[1]["dev"] == cuda1 and (7 * _GIB) <= stage_calls[1]["needed"] <= cap_8g_hi
        assert stage_calls[2]["dev"] == cuda0 and stage_calls[2]["needed"] > 12 * _GIB


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", __file__]))
