#!/usr/bin/env python3
"""v0.0.31 R4o regression, end-to-end 8G ComfyUI BaseModel & QFLazyEngine.ensure() recovery tests.

Covers two 100% generic silicon-verified root causes:
  1. Pure-native ComfyUI BaseModel + 1D `model_sampling.*` schedule buffers (`sigmas`, `log_sigmas`,
     `grid`): `_patcher_non_sampling_torch_weight_bytes()` returns 0 for all pure-native models
     (enabling surgical partial unload & preventing false zombie full-eviction of BlockOffload DiTs),
     fails closed (> 0) for hybrid Torch models / non-1D buffers / parameters / stubs, preserves
     `model_sampling` device across `partially_unload(surgical_partial=True)`, avoids native VAE
     1.1x double-billing via `current_loaded_device()`, and pre-reclaims `budget.effective_free_target`
     before `load_models_gpu()` so ComfyUI `free_memory()` never triggers `LoadedModel.model_unload`
     -> `detach()` full eviction on 8G VRAM.
  2. Dual-DiT / Wan 2.2 `QFLazyEngine.ensure()` recovery after a historical `free_memory()` whose
     `cancel_all_bg_preloads(wait=True)` timed out: old cancelled flight results are never adopted
     (always retired outside locks), and `ensure()` recovers via synchronous materialization once no
     unload barrier is active or intervened during `ensure()`'s own wait, while active/concurrent
     unload barriers remain 100% fail-closed.

Run:
    CUDA_VISIBLE_DEVICES="" pytest -q -p no:cacheprovider tests/test_v031_r4o_real_basemodel_and_ensure_recovery.py
"""
from __future__ import annotations

import ast
import ctypes
import inspect
import logging
import math
import os
from pathlib import Path
import sys
import textwrap
import threading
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


def _locate_comfy_root() -> Path | None:
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root:
        root = Path(env_root)
        if (root / "comfy" / "model_management.py").is_file() and (root / "comfy" / "model_base.py").is_file():
            return root
        return None
    for root in (
        _REPO_ROOT.parent / "ComfyUI",
        _REPO_ROOT.parent.parent,
    ):
        if (root / "comfy" / "model_management.py").is_file() and (root / "comfy" / "model_base.py").is_file():
            return root
    return None


def _compile_mutated_fn(fn, target: str, replacement: str, *, count: int = 1, extra_globals: dict | None = None):
    src = textwrap.dedent(inspect.getsource(fn))
    assert target in src, f"mutation anchor not found in {fn.__qualname__}: {target!r}"
    mut_src = src.replace(target, replacement, count)
    assert mut_src != src, f"mutation was a no-op in {fn.__qualname__}"
    ns = dict(fn.__globals__)
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(mut_src, f"<mut:{fn.__qualname__}>", "exec"), ns)
    return ns[fn.__name__]


def _make_sparse_ckpt(tmp_path: Path, name: str, size_bytes: int) -> str:
    p = tmp_path / name
    with p.open("wb") as f:
        if size_bytes > 0:
            f.seek(size_bytes - 1)
            f.write(b"\x00")
    return str(p)


@pytest.fixture(scope="module")
def real_comfy_mods():
    """Import real ComfyUI modules + plugin modules (falls back to stubs only if ComfyUI absent)."""
    comfy_root = _locate_comfy_root()
    if comfy_root is not None:
        if str(comfy_root) not in sys.path:
            sys.path.insert(0, str(comfy_root))
        import comfy.cli_args as _cli_args

        _cli_args.args.cpu = True
        import comfy.model_base as mb
        import comfy.model_management as mm
        import comfy.model_patcher as mp
        import comfy.model_sampling as ms
        import qf_engine as qfe
        import qf_internal.model_patchers.cfg_parallel as cp
        import qf_internal.model_patchers.lazy_engine as le
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.fast_vae_comfy as fvcomfy
        import qf_internal.vae.h3_image_vae as h3i

        yield SimpleNamespace(
            is_real_comfy=True,
            comfy_root=comfy_root,
            mb=mb,
            mm=mm,
            mp=mp,
            ms=ms,
            qfe=qfe,
            cp=cp,
            le=le,
            hmod=hmod,
            fvcomfy=fvcomfy,
            h3i=h3i,
        )
        return

    with _sm.install_comfy_stubs():
        import comfy.model_management as mm
        import comfy.model_patcher as mp

        # Mirror real ComfyUI ModelPatcher.size / model_size() = module_size(model) in stub mode
        def _stub_module_size(mdl) -> int:
            total = 0
            if isinstance(mdl, torch.nn.Module):
                for p in mdl.parameters():
                    total += int(p.numel()) * int(p.element_size())
                for b in mdl.buffers():
                    total += int(b.numel()) * int(b.element_size())
            return total

        _orig_mp_init = mp.ModelPatcher.__init__

        def _mp_init_with_size(self, model, load_device, offload_device, size=0, *a, **kw):
            eff_sz = int(size) if int(size or 0) > 0 else _stub_module_size(model)
            _orig_mp_init(self, model, load_device, offload_device, size=eff_sz, *a, **kw)
            self.size = eff_sz
            if not hasattr(self, "object_patches"):
                self.object_patches = {}

        def _mp_model_size(self) -> int:
            if int(getattr(self, "size", 0) or 0) > 0:
                return int(self.size)
            self.size = _stub_module_size(getattr(self, "model", None))
            return int(self.size)

        def _mp_load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
            if getattr(self, "model", None) is not None:
                self.model.model_lowvram = bool(lowvram_model_memory and not full_load)
                self.model.model_loaded_weight_memory = int(self.model_size())
                if device_to is not None:
                    self.model.device = device_to
            return None

        def _mp_partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            if getattr(self, "model", None) is not None:
                self.model.model_lowvram = True
                self.model.model_loaded_weight_memory = 0
                if device_to is not None:
                    self.model.device = device_to
            return int(getattr(self, "size", 0) or 0)

        mp.ModelPatcher.__init__ = _mp_init_with_size
        mp.ModelPatcher.model_size = _mp_model_size
        mp.ModelPatcher.load = _mp_load
        mp.ModelPatcher.partially_unload = _mp_partially_unload

        import qf_engine as qfe
        import qf_internal.model_patchers.cfg_parallel as cp
        import qf_internal.model_patchers.lazy_engine as le
        import qf_internal.runtime_policy.handle as hmod
        import qf_internal.vae.fast_vae_comfy as fvcomfy
        import qf_internal.vae.h3_image_vae as h3i

        yield SimpleNamespace(
            is_real_comfy=False,
            comfy_root=None,
            mb=None,
            mm=mm,
            mp=mp,
            ms=None,
            qfe=qfe,
            cp=cp,
            le=le,
            hmod=hmod,
            fvcomfy=fvcomfy,
            h3i=h3i,
        )


def _build_base_model_with_sampling(mods, sampling_mod: torch.nn.Module, *, arm_concat_channels: int = 0):
    """Build a real ComfyUI BaseModel (or nn.Module mirror) carrying `_QFStub` + `model_sampling`."""
    if mods.is_real_comfy:
        cfg = SimpleNamespace(
            unet_config={"disable_unet_model_creation": True},
            latent_format=SimpleNamespace(scale_factor=1.0),
            manual_cast_dtype=None,
            custom_operations=None,
            optimizations={},
            sampling_settings={"shift": 1.0, "multiplier": 1000},
            memory_usage_factor=1.0,
        )
        mdl = mods.mb.BaseModel(cfg, model_type=mods.mb.ModelType.FLOW, device=torch.device("cpu"))
        mdl.model_sampling = sampling_mod
    else:
        mdl = torch.nn.Module()
        mdl.device = torch.device("cpu")
        mdl.model_sampling = sampling_mod
    stub = mods.cp._QFStub(dtype=torch.bfloat16)
    if arm_concat_channels > 0:
        stub.arm_concat_shape(arm_concat_channels)
    mdl.diffusion_model = stub
    mdl._qf_pending_warm_bytes = 0
    mdl._qf_evicted_since_last_session = False
    mdl._qf_eviction_state = "clean"
    return mdl


def _make_sampling_module(mods, kind: str) -> torch.nn.Module:
    if mods.is_real_comfy:
        if kind == "discrete_flow":
            return mods.ms.ModelSamplingDiscreteFlow()
        if kind == "flux":
            return mods.ms.ModelSamplingFlux()
        if kind == "h3_image_grid":
            class _H3GridSampling(mods.ms.ModelSamplingDiscreteFlow, mods.ms.CONST):
                def __init__(self):
                    torch.nn.Module.__init__(self)
                    self.register_buffer("grid", torch.linspace(0.0, 1.0, 100, dtype=torch.float32))
                    self.set_noise_scale(1.0)
                    self.set_parameters()

            return _H3GridSampling()
    # Portable fallback if ComfyUI checkout is not mounted
    m = torch.nn.Module()
    if kind == "discrete_flow":
        m.register_buffer("sigmas", torch.linspace(0.001, 1.0, 1000, dtype=torch.float32))
    elif kind == "flux":
        m.register_buffer("sigmas", torch.linspace(0.0001, 1.0, 10000, dtype=torch.float32))
    elif kind == "h3_image_grid":
        m.register_buffer("sigmas", torch.linspace(0.001, 1.0, 1000, dtype=torch.float32))
        m.register_buffer("grid", torch.linspace(0.0, 1.0, 100, dtype=torch.float32))
    return m


class _FakeNativeDitEng:
    """Block-granularity native DiT engine handle double for real QFModelPatcher tests."""

    def __init__(
        self,
        *,
        resident_bytes: int,
        capacity_bytes: int,
        block_bytes: int = 180 * _MIB,
        device_id: int = 0,
        short_return_delta: int = 0,
        on_vram_delta=None,
    ):
        self.device_id = int(device_id)
        self.resident = int(resident_bytes)
        self.capacity_bytes = int(capacity_bytes)
        self.vram_budget_bytes = 0
        self.block_bytes = int(block_bytes)
        self.short_return_delta = int(short_return_delta)
        self._on_vram_delta = on_vram_delta
        self.unload_calls: list[int] = []
        self.xfm = ctypes.c_void_p(0xD170)

    def resident_vram_bytes(self) -> int:
        return self.resident

    def end_session_if_open(self):
        return (False, True)

    def cancel_bg_preload(self, wait: bool = True):
        return True

    def reference_audio_pending(self) -> bool:
        return False

    def retire_for_full_unload(self) -> bool:
        return False

    def unload_vram(self, req: int) -> int:
        req_i = int(req)
        self.unload_calls.append(req_i)
        if self.resident <= 0:
            return 0
        if req_i >= qf_capi.QF_UINT64_MAX:
            freed = self.resident
        else:
            if self.short_return_delta > 0 and req_i > self.short_return_delta:
                freed = min(self.resident, req_i - self.short_return_delta)
            else:
                blocks = max(1, (req_i + self.block_bytes - 1) // self.block_bytes)
                freed = min(self.resident, blocks * self.block_bytes)
        self.resident = max(0, self.resident - freed)
        if callable(self._on_vram_delta) and freed > 0:
            self._on_vram_delta(freed)
        return freed


class _FakeLoadedModelDouble:
    """LoadedModel mirror matching ComfyUI LoadedModel.model_unload() semantics."""

    def __init__(self, patcher, device, *, currently_used: bool = False):
        self.model = patcher
        self.device = device
        self.currently_used = bool(currently_used)
        self.real_model = weakref.ref(patcher.model)
        self.detach_calls = 0

    def is_dead(self) -> bool:
        return self.model is None

    def model_memory(self) -> int:
        return int(self.model.model_size())

    def model_loaded_memory(self) -> int:
        return int(self.model.loaded_size())

    def model_offloaded_memory(self) -> int:
        return max(0, self.model_memory() - self.model_loaded_memory())

    def model_memory_required(self, device) -> int:
        if device == self.model.current_loaded_device():
            return self.model_offloaded_memory()
        return self.model_memory()

    def model_unload(self, memory_to_free=None, unpatch_weights=True) -> bool:
        if memory_to_free is not None:
            if memory_to_free < self.model.loaded_size():
                freed = int(self.model.partially_unload(self.model.offload_device, memory_to_free) or 0)
                if freed >= memory_to_free:
                    return False
        self.detach_calls += 1
        self.model.detach(unpatch_weights)
        self.real_model = None
        return True


# ---------------------------------------------------------------------------
# Problem 1A: Pure-native BaseModel + model_sampling vs Hybrid Torch Guards
# ---------------------------------------------------------------------------


def test_p1_non_sampling_torch_weight_bytes_positive_negative_and_mutations(real_comfy_mods) -> None:
    mods = real_comfy_mods
    hmod = mods.hmod
    le = mods.le
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    # 1. Positive matrix: real BaseModel + DiscreteFlow (4000 B), Flux (40000 B), H3Image grid (4400 B),
    #    and Wan-style 0-byte arm_concat_shape parameter.
    for kind, concat_ch, min_raw in (
        ("discrete_flow", 0, 4000),
        ("flux", 0, 40000),
        ("h3_image_grid", 0, 4400),
        ("discrete_flow", 36, 4000),
    ):
        ms_mod = _make_sampling_module(mods, kind)
        mdl = _build_base_model_with_sampling(mods, ms_mod, arm_concat_channels=concat_ch)
        eng = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
        mdl._qf = eng
        patcher = le.QFModelPatcher(mdl, load_device=cuda0, offload_device=cpu)

        raw_sz = int(patcher._torch_model_size())
        assert raw_sz >= min_raw, f"{kind}: raw super().model_size() must include model_sampling buffers (got {raw_sz})"
        assert hmod._raw_patcher_torch_model_size(patcher) == raw_sz
        assert hmod._patcher_non_sampling_torch_weight_bytes(patcher) == 0, f"{kind} must classify as 0 real Torch bytes"
        assert hmod._patcher_torch_model_size(patcher) == 0

        lm = _FakeLoadedModelDouble(patcher, cuda0)
        assert hmod._is_qf_surgical_partial_capable(lm) is True, f"{kind}: must enable surgical_partial"
        # Healthy BlockOffload (6G resident < 10G model_size) MUST NOT be misclassified as zombie!
        assert hmod._is_partially_unloaded_model(lm) is False, f"{kind}: clean BlockOffload must not be zombie"
        hmod.set_qf_eviction_state(mdl, "surgical_partial")
        assert hmod._is_partially_unloaded_model(lm) is False, f"{kind}: surgical_partial must not be zombie"
        hmod.set_qf_eviction_state(mdl, "evicted")
        assert hmod._is_partially_unloaded_model(lm) is True, f"{kind}: evicted must remain zombie"

    # 2. Positive: ComfyUI ModelSampling* object_patch replacing a larger model_sampling (40000 B -> 4000 B)
    #    after patcher.size cached the original 40000 B value.
    mdl_sw = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "flux"))
    mdl_sw._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_sw = le.QFModelPatcher(mdl_sw, load_device=cuda0, offload_device=cpu)
    assert p_sw._torch_model_size() == 40000
    assert p_sw.size == 40000
    p_sw.object_patches["model_sampling"] = _make_sampling_module(mods, "discrete_flow")
    mdl_sw.model_sampling = p_sw.object_patches["model_sampling"]
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_sw) == 0
    assert hmod._is_qf_surgical_partial_capable(_FakeLoadedModelDouble(p_sw, cuda0)) is True

    # 3. Negative matrix: hybrid Torch weights, non-1D buffers, parameters, and stubs MUST fail closed (> 0).
    # (N1) Real BaseModel + nn.Linear weight in diffusion_model
    mdl_hyb = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    mdl_hyb.diffusion_model.extra_proj = torch.nn.Linear(64, 64, bias=False)
    mdl_hyb._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_hyb = le.QFModelPatcher(mdl_hyb, load_device=cuda0, offload_device=cpu)
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_hyb) == 64 * 64 * 4
    lm_hyb = _FakeLoadedModelDouble(p_hyb, cuda0)
    assert hmod._is_qf_surgical_partial_capable(lm_hyb) is False
    assert hmod._is_partially_unloaded_model(lm_hyb) is True

    # (N2) Non-sampling 1D buffer outside model_sampling (e.g. diffusion_model buffer)
    mdl_buf = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    mdl_buf.diffusion_model.register_buffer("rope_freqs", torch.ones(256, dtype=torch.float32))
    mdl_buf._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_buf = le.QFModelPatcher(mdl_buf, load_device=cuda0, offload_device=cpu)
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_buf) == 256 * 4
    assert hmod._is_qf_surgical_partial_capable(_FakeLoadedModelDouble(p_buf, cuda0)) is False

    # (N3) Parameter placed inside model_sampling -> counted as real Torch weight (> 0)
    mdl_ms_param = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    mdl_ms_param.model_sampling.register_parameter("bad_w", torch.nn.Parameter(torch.ones(16, dtype=torch.float32)))
    mdl_ms_param._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_ms_param = le.QFModelPatcher(mdl_ms_param, load_device=cuda0, offload_device=cpu)
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_ms_param) == 16 * 4

    # (N4) 2D buffer placed inside model_sampling -> NOT a 1D schedule, fail closed (> 0)
    mdl_ms_2d = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    mdl_ms_2d.model_sampling.register_buffer("mat_2d", torch.ones((8, 8), dtype=torch.float32))
    mdl_ms_2d._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_ms_2d = le.QFModelPatcher(mdl_ms_2d, load_device=cuda0, offload_device=cpu)
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_ms_2d) == 64 * 4

    # (N5) Non-nn.Module stub with _torch_model_size() > 0 -> fail closed
    stub_p = SimpleNamespace(
        model=SimpleNamespace(_qf=object()),
        _torch_model_size=lambda: 64 * _MIB,
        _qf_supports_surgical_partial_unload=True,
        partially_unload=lambda *_a, **_kw: 0,
    )
    assert hmod._patcher_non_sampling_torch_weight_bytes(stub_p) == 64 * _MIB

    # (N6) Empty nn.Module with overridden _torch_model_size() > 0 -> fail closed
    empty_nn_p = SimpleNamespace(
        model=torch.nn.Module(),
        size=0,
        _torch_model_size=lambda: 32 * _MIB,
    )
    assert hmod._patcher_non_sampling_torch_weight_bytes(empty_nn_p) == 32 * _MIB

    # (N7) BaseModel + model_sampling with overridden _torch_model_size() = 64 MiB + 4000 -> fail closed
    mdl_ov = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    ov_p = SimpleNamespace(model=mdl_ov, size=0, _torch_model_size=lambda: (64 * _MIB) + 4000)
    assert hmod._patcher_non_sampling_torch_weight_bytes(ov_p) == 64 * _MIB

    # (N8) _torch_model_size() raises -> fail closed (1)
    bad_p = SimpleNamespace(model=mdl_ov, _torch_model_size=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert hmod._patcher_non_sampling_torch_weight_bytes(bad_p) >= 1

    # (N9) named_parameters() raises -> fail closed (>= raw_torch)
    class _BrokenModule(torch.nn.Module):
        def named_parameters(self, *a, **k):
            raise RuntimeError("broken reflection")

    broken_p = SimpleNamespace(model=_BrokenModule(), _torch_model_size=lambda: 4000)
    assert hmod._patcher_non_sampling_torch_weight_bytes(broken_p) == 4000

    # 4. QFModelPatcher.partially_unload(surgical_partial=True) preserves model_sampling & avoids model_lowvram=True
    mdl_sp = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "h3_image_grid"))
    eng_sp = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    mdl_sp._qf = eng_sp
    p_sp = le.QFModelPatcher(mdl_sp, load_device=cpu, offload_device=cpu)
    p_sp.load(device_to=cpu, full_load=True)
    assert mdl_sp.model_loaded_weight_memory == p_sp._torch_model_size()
    with mock.patch.object(mods.mp.ModelPatcher, "partially_unload", side_effect=AssertionError("must not call super()")):
        freed_sp = p_sp.partially_unload(cpu, 500 * _MIB, surgical_partial=True)
    assert freed_sp >= 500 * _MIB
    assert mdl_sp.model_lowvram is False
    assert mdl_sp._qf_eviction_state == "surgical_partial"
    assert mdl_sp.model_sampling.grid.shape == (100,)
    assert mdl_sp.model_sampling.sigmas.shape == (1000,)
    # Full unload zeroes model_loaded_weight_memory when native resident hits 0
    with mock.patch.object(mods.mp.ModelPatcher, "partially_unload", side_effect=AssertionError("must not call super()")):
        p_sp.partially_unload(cpu, math.inf, surgical_partial=False)
    assert eng_sp.resident == 0
    assert mdl_sp.model_loaded_weight_memory == 0
    assert p_sp.loaded_size() == 0

    # Negative: hybrid model with real nn.Linear STILL invokes super().partially_unload()
    super_pu_calls: list[int] = []
    with mock.patch.object(
        mods.mp.ModelPatcher, "partially_unload", side_effect=lambda *_a, **_kw: (super_pu_calls.append(1), 0)[1]
    ):
        p_hyb.partially_unload(cpu, 100 * _MIB, surgical_partial=True)
    assert super_pu_calls == [1], "hybrid model with real Torch layers must still call super().partially_unload"

    # 5. Mutations (M-P1a, M-P1b): reverting exclusion or dropping 1D/model_sampling guard turns RED!
    mut_raw = _compile_mutated_fn(
        hmod._patcher_torch_model_size,
        "return _patcher_non_sampling_torch_weight_bytes(mp)",
        "return _raw_patcher_torch_model_size(mp)",
    )
    mdl_mut = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "discrete_flow"))
    mdl_mut._qf = _FakeNativeDitEng(resident_bytes=6 * _GIB, capacity_bytes=10 * _GIB)
    p_mut = le.QFModelPatcher(mdl_mut, load_device=cuda0, offload_device=cpu)
    assert hmod._patcher_torch_model_size(p_mut) == 0
    assert mut_raw(p_mut) == 4000  # M-P1a killed RED!

    mut_no_1d = _compile_mutated_fn(
        hmod._patcher_non_sampling_torch_weight_bytes,
        'if in_sampling and getattr(buf, "ndim", None) == 1:',
        "if in_sampling:",
    )
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_ms_2d) == 64 * 4
    assert mut_no_1d(p_ms_2d) == 0  # M-P1b killed RED!

    mut_any_buf = _compile_mutated_fn(
        hmod._patcher_non_sampling_torch_weight_bytes,
        'if in_sampling and getattr(buf, "ndim", None) == 1:',
        'if getattr(buf, "ndim", None) == 1:',
    )
    assert hmod._patcher_non_sampling_torch_weight_bytes(p_buf) == 256 * 4
    assert mut_any_buf(p_buf) == 0  # M-P1b2 killed RED!


# ---------------------------------------------------------------------------
# Problem 1B: End-to-end 8G VRAM ComfyUI Step (a)->(b)->(c)->(d) Simulation
# ---------------------------------------------------------------------------


def _build_real_comfy_load_and_free_harness(
    comfy_root: Path,
    *,
    loaded_models: list,
    get_free_fn,
    min_inf_bytes: int,
    extra_res_bytes: int,
    soft_empty_fn,
):
    """Compile REAL `LoadedModel`, `free_memory`, and `load_models_gpu` from ComfyUI `model_management.py`."""
    mm_path = comfy_root / "comfy" / "model_management.py"
    src = mm_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mm_path))
    wanted = [
        node
        for node in tree.body
        if (isinstance(node, ast.ClassDef) and node.name == "LoadedModel")
        or (isinstance(node, ast.FunctionDef) and node.name in ("free_memory", "load_models_gpu"))
    ]
    assert len(wanted) == 3, "failed to locate LoadedModel/free_memory/load_models_gpu in ComfyUI"

    class _VramState:
        DISABLED = 0
        NO_VRAM = 1
        LOW_VRAM = 2
        NORMAL_VRAM = 3
        HIGH_VRAM = 4

    ns = {
        "sys": sys,
        "torch": torch,
        "weakref": weakref,
        "logging": logging,
        "ModelPatcher": object,
        "VRAMState": _VramState,
        "vram_state": _VramState.NORMAL_VRAM,
        "lowvram_available": False,
        "DISABLE_SMART_MEMORY": False,
        "MIN_WEIGHT_MEMORY_RATIO": 0.4,
        "current_loaded_models": loaded_models,
        "cleanup_models": lambda: None,
        "cleanup_models_gc": lambda: None,
        "minimum_inference_memory": lambda: min_inf_bytes,
        "extra_reserved_memory": lambda: extra_res_bytes,
        "get_free_memory": lambda dev=None, torch_free_too=False: (
            (get_free_fn(dev), 0) if torch_free_too else get_free_fn(dev)
        ),
        "soft_empty_cache": soft_empty_fn,
        "is_device_cpu": lambda d: getattr(d, "type", None) == "cpu",
        "ensure_pin_budget": lambda _p: None,
        "ensure_pin_registerable": lambda _p: None,
        "detail": lambda *_a, **_k: None,
    }
    mod_ast = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    exec(compile(mod_ast, str(mm_path), "exec"), ns)
    return ns


def test_p1_end_to_end_8g_prepare_native_stage_vram_real_comfy_and_mutations(real_comfy_mods) -> None:
    """End-to-end 8G VRAM test: real BaseModel + ModelSamplingDiscreteFlow + QFModelPatcher +
    real ComfyUI LoadedModel + free_memory + load_models_gpu across Step (a)->(b)->(c)->(d).
    """
    mods = real_comfy_mods
    if not (mods.is_real_comfy and mods.comfy_root is not None):
        pytest.skip("real ComfyUI checkout required for E2E harness")
    hmod = mods.hmod
    le = mods.le
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    # 1. Verify finish_zero_torch_patcher_load updates mdl.device = device_to
    zero_mdl = SimpleNamespace(device=cpu)
    zero_p = SimpleNamespace(model=zero_mdl, patches_uuid="u1", forced_hooks=None)
    hmod.finish_zero_torch_patcher_load(zero_p, device_to=cuda0)
    assert zero_mdl.device == cuda0

    # 2. Verify real _QuantFuncNativeVaePatcher & _QuantFuncFastVaePatcher report current_loaded_device()
    #    as load_device when native resident > 0 and offload_device when resident == 0!
    vae_res_box = {"bytes": 0}
    vae_eng_probe = SimpleNamespace(
        device_id=0,
        capacity_bytes=389 * _MIB,
        vram_budget_bytes=0,
        resident_vram_bytes=lambda: vae_res_box["bytes"],
        unload_vram=lambda req: (
            (vae_res_box["bytes"], vae_res_box.__setitem__("bytes", 0))[0]
            if (int(req) == 0 or int(req) >= qf_capi.QF_UINT64_MAX)
            else (
                min(vae_res_box["bytes"], int(req)),
                vae_res_box.__setitem__("bytes", max(0, vae_res_box["bytes"] - int(req))),
            )[0]
        ),
    )

    def _get_or_build_vae_patcher_cls(mod_obj, cls_name: str):
        for c in mods.mp.ModelPatcher.__subclasses__():
            if c.__name__ == cls_name:
                return c
        # Materialize the lazy ComfyUI wrapper class factory
        if cls_name == "_QuantFuncNativeVaePatcher":
            mods.h3i._get_comfy_vae_classes()
        elif cls_name == "_QuantFuncFastVaePatcher":
            mods.fvcomfy._get_fast_comfy_vae_classes()
        for c in mods.mp.ModelPatcher.__subclasses__():
            if c.__name__ == cls_name:
                return c
        raise AssertionError(f"failed to resolve {cls_name}")

    for mod_obj, cls_name in ((mods.h3i, "_QuantFuncNativeVaePatcher"), (mods.fvcomfy, "_QuantFuncFastVaePatcher")):
        cls = _get_or_build_vae_patcher_cls(mod_obj, cls_name)
        fsm = torch.nn.Module()
        fsm._qf = vae_eng_probe
        fsm._qf_patchers = weakref.WeakSet()
        fsm.encoder = None
        fsm._python_fallback = None
        fsm._fallback_vae = None
        vp = cls(fsm, load_device=cuda0, offload_device=cpu)
        vae_res_box["bytes"] = 0
        assert vp.current_loaded_device() == cpu, f"{cls_name}: resident=0 must report offload_device"
        vae_res_box["bytes"] = 389 * _MIB
        assert vp.current_loaded_device() == cuda0, f"{cls_name}: resident>0 must report load_device"
        vae_res_box["bytes"] = 0
        assert vp.current_loaded_device() == cpu, f"{cls_name}: after unload must revert to offload_device"

    # 3. Full 8G VRAM E2E Step (a)->(b)->(c)->(d) with REAL ComfyUI LoadedModel + load_models_gpu + free_memory!
    total_8g = 8 * _GIB
    extra_res = 600 * _MIB
    min_inf = int(0.8 * _GIB) + extra_res  # 1419.2 MiB (Windows floor > post-load phys_free!)
    vae_weight_bytes = 389 * _MIB
    stage_need = 1550 * _MIB  # After Step (a) -> ~1666M free; Step (b) loads 389M -> ~1277M free < 1419M min_inf!

    def _run_8g_scenario(*, prep_fn=None, vae_reports_cur_dev: bool = True, dit_short_return: int = 0):
        vram = {"free": 1126 * _MIB}
        dit_mdl = _build_base_model_with_sampling(mods, _make_sampling_module(mods, "h3_image_grid"))
        dit_eng = _FakeNativeDitEng(
            resident_bytes=6 * _GIB,
            capacity_bytes=10 * _GIB,
            block_bytes=180 * _MIB,
            short_return_delta=dit_short_return,
            on_vram_delta=lambda freed: vram.__setitem__("free", vram["free"] + freed),
        )
        dit_mdl._qf = dit_eng
        dit_patcher = le.QFModelPatcher(dit_mdl, load_device=cuda0, offload_device=cpu)
        dit_detach_calls: list[bool] = []
        orig_dit_detach = dit_patcher.detach

        def _spy_dit_detach(unpatch_all=True):
            dit_detach_calls.append(bool(unpatch_all))
            return orig_dit_detach(unpatch_all=unpatch_all)

        dit_patcher.detach = _spy_dit_detach

        loaded_models: list = []
        ns = _build_real_comfy_load_and_free_harness(
            mods.comfy_root,
            loaded_models=loaded_models,
            get_free_fn=lambda _dev=None: vram["free"],
            min_inf_bytes=min_inf,
            extra_res_bytes=extra_res,
            soft_empty_fn=lambda: None,
        )
        dit_lm = ns["LoadedModel"](dit_patcher)
        dit_lm.real_model = weakref.ref(dit_mdl)
        dit_lm.model_finalizer = weakref.finalize(dit_mdl, lambda: None)
        dit_lm.currently_used = False
        loaded_models.append(dit_lm)

        # Native Image VAE patcher double matching _QuantFuncNativeVaePatcher
        vae_state = {"res": 0, "dev": cpu}

        class _VaeEng:
            device_id = 0
            capacity_bytes = vae_weight_bytes
            vram_budget_bytes = 0

            def resident_vram_bytes(self):
                return vae_state["res"]

        v_eng = _VaeEng()

        class _VaePatcher:
            parent = None
            load_device = cuda0
            offload_device = cpu

            def __init__(self):
                m = torch.nn.Module()
                m._qf = v_eng
                m.device = cpu
                self.model = m

            def _engine(self):
                return v_eng

            def model_size(self) -> int:
                return vae_weight_bytes

            def loaded_size(self) -> int:
                return vae_state["res"]

            def loaded_ram_size(self) -> int:
                return 0

            def current_loaded_device(self):
                if vae_reports_cur_dev and vae_state["res"] > 0:
                    return self.load_device
                return vae_state["dev"]

            def model_patches_models(self):
                return ()

            def is_dynamic(self) -> bool:
                return False

            def is_clone(self, _other) -> bool:
                return False

            def model_patches_to(self, _arg) -> None:
                pass

            def model_dtype(self):
                return torch.float16

            def partially_load(self, device_to, extra_memory=0, force_patch_weights=False) -> int:
                vae_state["dev"] = device_to
                self.model.device = device_to
                return 0

            def detach(self, unpatch_all=True):
                vae_state["res"] = 0
                vae_state["dev"] = cpu

        v_patcher = _VaePatcher()

        def _ensure_vae_ready():
            if vae_state["res"] == 0:
                vae_state["res"] = vae_weight_bytes
                vram["free"] -= vae_weight_bytes
            return True

        cmm_real = SimpleNamespace(
            current_loaded_models=loaded_models,
            get_total_memory=lambda _dev=None: total_8g,
            get_free_memory=lambda _dev=None: vram["free"],
            free_memory=ns["free_memory"],
            load_models_gpu=ns["load_models_gpu"],
            soft_empty_cache=lambda: None,
            minimum_inference_memory=lambda: min_inf,
            extra_reserved_memory=lambda: extra_res,
        )

        # Spy on dit_lm.model_unload to prove ComfyUI free_memory never enters LoadedModel.model_unload!
        lm_unload_calls: list[int] = []
        orig_lm_unload = dit_lm.model_unload

        def _spy_lm_unload(memory_to_free=None, unpatch_weights=True):
            lm_unload_calls.append(-1 if memory_to_free is None else int(memory_to_free))
            return orig_lm_unload(memory_to_free=memory_to_free, unpatch_weights=unpatch_weights)

        dit_lm.model_unload = _spy_lm_unload

        run_prep = hmod.prepare_native_stage_vram if prep_fn is None else prep_fn
        with (
            mock.patch.object(hmod, "_get_comfy_model_management", return_value=cmm_real),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (vram["free"], total_8g)),
            mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        ):
            res1 = run_prep(
                v_patcher,
                stage_need,
                cuda0,
                ensure_ready_fn=_ensure_vae_ready,
                keep_patchers=(v_patcher.model, v_eng),
                force_full_load=False,
                register_on_gpu=True,
                is_heavy_stage=False,
                cmm=cmm_real,
            )
            res_after_cold = dit_eng.resident
            # Warm Run 2: VAE weights already in VRAM, DiT must NOT lose any additional bytes!
            res2 = run_prep(
                v_patcher,
                stage_need,
                cuda0,
                ensure_ready_fn=_ensure_vae_ready,
                keep_patchers=(v_patcher.model, v_eng),
                force_full_load=False,
                register_on_gpu=True,
                is_heavy_stage=False,
                cmm=cmm_real,
            )
            res_after_warm = dit_eng.resident

        return SimpleNamespace(
            res1=res1,
            res2=res2,
            dit_eng=dit_eng,
            dit_mdl=dit_mdl,
            dit_lm=dit_lm,
            loaded_models=loaded_models,
            dit_detach_calls=dit_detach_calls,
            lm_unload_calls=lm_unload_calls,
            res_after_cold=res_after_cold,
            res_after_warm=res_after_warm,
            vram_free=vram["free"],
        )

    # Positive 8G Run: DiT keeps >5 GiB warm prefix, ZERO detach, ZERO ComfyUI free_memory model_unload,
    # ZERO double-billing of 389 MiB VAE weights, and Warm Run 2 sheds 0 additional DiT bytes!
    out = _run_8g_scenario(vae_reports_cur_dev=True)
    assert out.res1.ready is True and out.res2.ready is True
    assert out.res1.budget is not None
    assert out.res1.budget.unloaded_on_device == 0, "Step (b) loaded VAE weights must NOT be double-billed as unloaded"
    assert out.res1.budget.effective_free_target == min_inf
    assert out.dit_detach_calls == [], f"DiT must NEVER be full-evicted/detached on 8G Image VAE: {out.dit_detach_calls}"
    assert out.dit_lm in out.loaded_models, "DiT must stay alive in current_loaded_models"
    assert out.lm_unload_calls == [], f"Step (c) pre-reclaim must satisfy min_inf before load_models_gpu: {out.lm_unload_calls}"
    assert out.res_after_cold > 5 * _GIB, f"DiT must retain >5 GiB warm prefix, got {out.res_after_cold / _GIB:.2f} GiB"
    assert out.res_after_warm == out.res_after_cold, "Warm Run 2 must shed 0 additional DiT bytes"
    assert out.dit_mdl._qf_eviction_state == "surgical_partial"
    assert out.vram_free >= min_inf

    # Mutation M-P1d: without VAE current_loaded_device() reporting load_device, Step (c) double-bills 389M * 1.1!
    out_no_cur_dev = _run_8g_scenario(vae_reports_cur_dev=False)
    assert out_no_cur_dev.res1.budget is not None
    assert out_no_cur_dev.res1.budget.unloaded_on_device == vae_weight_bytes
    assert out_no_cur_dev.res1.budget.effective_free_target > min_inf + (400 * _MIB)
    # Even when an external patcher doesn't report current_loaded_device(), Step (c) pre-reclaim still
    # keeps DiT alive via surgical_partial instead of detaching it!
    assert out_no_cur_dev.dit_detach_calls == []
    assert out_no_cur_dev.dit_lm in out_no_cur_dev.loaded_models

    # Mutation M-P1c: dropping Step (c) pre-reclaim when C++ partial unload returns slightly short
    # falls straight into ComfyUI LoadedModel.model_unload() -> detach() -> 100% DiT eviction,
    # whereas the real prepare_native_stage_vram preserves DiT with 0 detach!
    out_real_short = _run_8g_scenario(vae_reports_cur_dev=True, dit_short_return=16 * _MIB)
    assert out_real_short.dit_detach_calls == [], "real prepare_native_stage_vram must keep DiT alive even on short partial"
    assert out_real_short.dit_lm in out_real_short.loaded_models
    assert out_real_short.dit_eng.resident > 5 * _GIB
    mut_no_step_c_reclaim = _compile_mutated_fn(
        hmod.prepare_native_stage_vram,
        "if budget.effective_free_target > 0:",
        "if False:",
    )
    out_mut_c = _run_8g_scenario(prep_fn=mut_no_step_c_reclaim, vae_reports_cur_dev=True, dit_short_return=16 * _MIB)
    assert out_mut_c.dit_detach_calls == [True], "M-P1c must go RED: dropping Step (c) pre-reclaim detaches DiT!"
    assert out_mut_c.dit_lm not in out_mut_c.loaded_models
    assert out_mut_c.dit_eng.resident == 0


# ---------------------------------------------------------------------------
# Problem 2: Dual-DiT / Wan 2.2 QFLazyEngine.ensure() Recovery & Fail-Closed
# ---------------------------------------------------------------------------


def test_p2_lazy_engine_ensure_recovery_after_historical_free_memory_and_mutations(
    real_comfy_mods, tmp_path: Path
) -> None:
    """Verify Wan 2.2 dual-DiT ensure() recovery after a completed free_memory() cancel timeout,
    while preserving 100% fail-closed aborts when an unload barrier is active or intervenes during wait.
    """
    mods = real_comfy_mods
    qfe = mods.qfe
    le = mods.le
    wp = _make_sparse_ckpt(tmp_path, "wan22_low.safetensors", 10 << 30)

    class _FakeReal(qfe.QFEngineHandle):
        def __init__(self, tag: str):
            self.tag = tag
            self.lib = SimpleNamespace()
            self.xfm = ctypes.c_void_p(0x2200 + len(tag))
            self.capacity_bytes = 10 << 30
            self.host_weight_bytes = 10 << 30
            self.step_count = 0
            self.sampler_step_count = 0
            self.current_session = None
            self.applied_api_key = None
            self.applied_api_key_epoch = 0
            self.applied_lora_sig = "[]"
            self.destroyed = 0

        def set_api_key(self, api_key: str) -> None:
            self.applied_api_key = api_key

        def set_loras(self, _loras) -> None:
            pass

        def destroy(self) -> None:
            self.destroyed += 1
            self.xfm = None

    # --- Case A (exact Local 4090 Wan 2.2 path): bg worker blocked during free_memory cancel timeout,
    #     free_memory barrier exits, bg worker finishes & self-retires cancelled handle (result=None),
    #     foreground ensure() recovers via synchronous _factory()! ---
    started_a = threading.Event()
    release_bg_a = threading.Event()
    calls_a: list[str] = []
    retired_a: list[str] = []

    def _factory_a():
        idx = len(calls_a)
        tag = f"a_bg_{idx}" if idx == 0 else f"a_sync_{idx}"
        calls_a.append(tag)
        h = _FakeReal(tag)
        if idx == 0:
            started_a.set()
            assert release_bg_a.wait(timeout=5.0)
        return h, ("ck_a", tag)

    eng_a = le.QFLazyEngine(
        factory=_factory_a,
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "case_a"),
        retire=lambda _ck, r, _req: (retired_a.append(r.tag), r.destroy(), True)[2],
        device_id=0,
        weights_path=wp,
    )
    with mock.patch.object(qfe, "can_admit_bg_dit_preload", return_value=True):
        assert eng_a.start_bg_preload() is True
        assert started_a.wait(timeout=5.0) is True
        # Simulate load_models_gpu([dit_low]) -> free_memory(dit_high) entering barrier and timing out cancel
        with le.bg_preload_unload_barrier():
            assert eng_a.cancel_bg_preload(wait=True, timeout_s=0.01) is False
        # Barrier is now completely finished!
        assert le._BG_PRELOAD_ACTIVE_UNLOADS == 0
        # Unblock bg worker slightly after ensure() begins waiting on flight["done_ev"]
        timer_a = threading.Timer(0.03, release_bg_a.set)
        timer_a.start()
        try:
            got_a = eng_a.ensure()
        finally:
            timer_a.cancel()
        assert got_a.tag == "a_sync_1", f"ensure() must recover with fresh sync handle, got {got_a.tag}"
        assert retired_a == ["a_bg_0"], f"cancelled bg handle must be retired cleanly, got {retired_a}"
        assert eng_a._preload_flight is None

    # --- Case B (stale completed result from pre-free_memory epoch): ensure() MUST NOT adopt it,
    #     MUST retire it outside locks, and MUST recover via fresh sync _factory()! ---
    retired_b: list[tuple[str, bool, bool, bool]] = []
    calls_b: list[str] = []

    def _factory_b():
        tag = f"b_{len(calls_b)}"
        calls_b.append(tag)
        return _FakeReal(tag), ("ck_b", tag)

    eng_b = le.QFLazyEngine(
        factory=_factory_b,
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "case_b"),
        retire=lambda _ck, r, _req: (
            retired_b.append(
                (
                    r.tag,
                    bool(eng_b._ensure_lock.locked()),
                    bool(eng_b._preload_lock.locked()),
                    bool(le._BG_PRELOAD_COORD_LOCK.locked()),
                )
            ),
            r.destroy(),
            True,
        )[2],
        device_id=0,
        weights_path=wp,
    )
    stale_real_b = _FakeReal("b_stale_bg")
    done_b = threading.Event()
    cancel_b = threading.Event()
    ep_before_b = le._BG_PRELOAD_UNLOAD_EPOCH
    fake_flight_b = {
        "cancel_ev": cancel_b,
        "done_ev": done_b,
        "start_done": threading.Event(),
        "started": True,
        "thread": threading.Thread(target=lambda: None),
        "result": (stale_real_b, ("ck_b", "stale"), 0),
        "adopted": False,
        "owner": weakref.ref(eng_b),
        "error": None,
        "error_epoch": None,
        "settled": True,
        "unload_epoch": ep_before_b,
    }
    eng_b._preload_flight = fake_flight_b
    # Historical free_memory() advances epoch (ep_before_b -> ep_before_b + 1) and exits cleanly
    with le.bg_preload_unload_barrier():
        cancel_b.set()
    # Unblock done_ev right after ensure() starts waiting (simulates bg thread finishing just after barrier)
    timer_b = threading.Timer(0.03, done_b.set)
    timer_b.start()
    try:
        got_b = eng_b.ensure()
    finally:
        timer_b.cancel()
    assert got_b is not stale_real_b and got_b.tag == "b_0"
    assert stale_real_b.destroyed == 1
    assert retired_b == [("b_stale_bg", False, False, False)], f"stale bg must retire outside all locks: {retired_b}"

    # --- Negative N1: Unload barrier enters & exits DURING ensure()'s live wait -> MUST fail closed! ---
    for with_rejected_result in (False, True):
        done_n1 = threading.Event()
        sync_called_n1: list[int] = []
        retired_n1: list[str] = []
        eng_n1 = le.QFLazyEngine(
            factory=lambda: (sync_called_n1.append(1), (_FakeReal("n1_sync"), "ck_n1_sync"))[1],
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("wan22", f"neg_n1_{with_rejected_result}"),
            retire=lambda _ck, r, _req: (retired_n1.append(r.tag), r.destroy(), True)[2],
            device_id=0,
            weights_path=wp,
        )
        rej_h = _FakeReal("n1_rej") if with_rejected_result else None
        eng_n1._preload_flight = {
            "cancel_ev": threading.Event(),
            "done_ev": done_n1,
            "start_done": threading.Event(),
            "started": True,
            "thread": threading.Thread(target=lambda: None),
            "result": (rej_h, "ck_n1_rej", 0) if rej_h is not None else None,
            "adopted": False,
            "owner": weakref.ref(eng_n1),
            "error": None,
            "error_epoch": None,
            "settled": True,
            "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH,
        }

        def _intervene_barrier_then_finish(ev=done_n1):
            with le.bg_preload_unload_barrier():
                pass
            ev.set()

        t_n1 = threading.Timer(0.03, _intervene_barrier_then_finish)
        t_n1.start()
        try:
            with pytest.raises(RuntimeError, match="aborted while VRAM unload is active"):
                eng_n1.ensure()
        finally:
            t_n1.cancel()
        assert sync_called_n1 == [], "must NOT materialize synchronously when unload barrier intervened during wait"
        if rej_h is not None:
            assert retired_n1 == ["n1_rej"] and rej_h.destroyed == 1

    # --- Negative N2: Unload barrier ALREADY active when ensure() began waiting, then exits BEFORE
    #     done_ev.wait() returns -> ensure_wait_unload_active catches TOCTOU window and fails closed! ---
    done_n2 = threading.Event()
    sync_called_n2: list[int] = []
    eng_n2 = le.QFLazyEngine(
        factory=lambda: (sync_called_n2.append(1), (_FakeReal("n2_sync"), "ck_n2"))[1],
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "neg_n2_active_start"),
        device_id=0,
        weights_path=wp,
    )
    barrier_entered = threading.Event()
    release_barrier = threading.Event()

    def _barrier_holder():
        with le.bg_preload_unload_barrier():
            barrier_entered.set()
            assert release_barrier.wait(timeout=5.0)
        # Barrier exited BEFORE done_ev is set!
        done_n2.set()

    th_bar = threading.Thread(target=_barrier_holder)
    th_bar.start()
    try:
        assert barrier_entered.wait(timeout=5.0) is True
        eng_n2._preload_flight = {
            "cancel_ev": threading.Event(),
            "done_ev": done_n2,
            "start_done": threading.Event(),
            "started": True,
            "thread": threading.Thread(target=lambda: None),
            "result": None,
            "adopted": False,
            "owner": weakref.ref(eng_n2),
            "error": None,
            "error_epoch": None,
            "settled": True,
            "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH - 1,
        }
        t_rel = threading.Timer(0.03, release_barrier.set)
        t_rel.start()
        try:
            with pytest.raises(RuntimeError, match="aborted while VRAM unload is active"):
                eng_n2.ensure()
        finally:
            t_rel.cancel()
        assert sync_called_n2 == []
    finally:
        release_barrier.set()
        th_bar.join(timeout=5.0)

    # --- Mutations (M-P2a, M-P2b, M-P2c, M-P2d) ---
    class _LiveLeGlobals(dict):
        """Globals dict forwarding live module-level concurrency counters from `le`."""

        def __getitem__(self, key):
            if key in ("_BG_PRELOAD_UNLOAD_EPOCH", "_BG_PRELOAD_ACTIVE_UNLOADS"):
                return getattr(le, key)
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key in ("_BG_PRELOAD_UNLOAD_EPOCH", "_BG_PRELOAD_ACTIVE_UNLOADS"):
                return getattr(le, key)
            return super().get(key, default)

    def _compile_live_ensure(mut_src: str, tag: str):
        ns = _LiveLeGlobals(le.QFLazyEngine.ensure.__globals__)
        exec(compile(mut_src, tag, "exec"), ns)
        return ns["ensure"]

    # M-P2a: reverting ensure_wait_unload_ep back to f_unload_ep re-introduces Wan 2.2 false RuntimeError!
    ensure_src = textwrap.dedent(inspect.getsource(le.QFLazyEngine.ensure))
    assert ensure_src.count("ensure_wait_unload_ep is not None") == 2
    assert ensure_src.count("_BG_PRELOAD_UNLOAD_EPOCH != ensure_wait_unload_ep") == 2
    mut_old_fep_src = ensure_src.replace("ensure_wait_unload_ep is not None", "f_unload_ep is not None").replace(
        "_BG_PRELOAD_UNLOAD_EPOCH != ensure_wait_unload_ep", "_BG_PRELOAD_UNLOAD_EPOCH != f_unload_ep"
    )
    mut_old_fep = _compile_live_ensure(mut_old_fep_src, "<mut:p2a_old_fep>")
    done_m2a = threading.Event()
    eng_m2a = le.QFLazyEngine(
        factory=lambda: (_FakeReal("m2a_sync"), "ck_m2a"),
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "mut_p2a"),
        device_id=0,
        weights_path=wp,
    )
    ep_m2a = le._BG_PRELOAD_UNLOAD_EPOCH
    eng_m2a._preload_flight = {
        "cancel_ev": threading.Event(),
        "done_ev": done_m2a,
        "start_done": threading.Event(),
        "started": True,
        "thread": threading.Thread(target=lambda: None),
        "result": None,
        "adopted": False,
        "owner": weakref.ref(eng_m2a),
        "error": None,
        "error_epoch": None,
        "settled": True,
        "unload_epoch": ep_m2a,
    }
    with le.bg_preload_unload_barrier():
        eng_m2a._preload_flight["cancel_ev"].set()
    t_m2a = threading.Timer(0.02, done_m2a.set)
    t_m2a.start()
    try:
        with pytest.raises(RuntimeError, match="aborted while VRAM unload is active"):
            mut_old_fep(eng_m2a)  # killed RED: mutant crashes Wan 2.2 after historical free_memory!
    finally:
        t_m2a.cancel()

    # M-P2b: dropping epoch check during wait allows N1 concurrent barrier to materialize silently!
    mut_no_ep = _compile_live_ensure(
        ensure_src.replace("and _BG_PRELOAD_UNLOAD_EPOCH != ensure_wait_unload_ep", "and False", 2),
        "<mut:p2b_no_ep>",
    )
    done_m2b = threading.Event()
    eng_m2b = le.QFLazyEngine(
        factory=lambda: (_FakeReal("m2b_sync"), "ck_m2b"),
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "mut_p2b"),
        device_id=0,
        weights_path=wp,
    )
    eng_m2b._preload_flight = {
        "cancel_ev": threading.Event(),
        "done_ev": done_m2b,
        "start_done": threading.Event(),
        "started": True,
        "thread": threading.Thread(target=lambda: None),
        "result": None,
        "adopted": False,
        "owner": weakref.ref(eng_m2b),
        "error": None,
        "error_epoch": None,
        "settled": True,
        "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH,
    }

    def _m2b_fire():
        with le.bg_preload_unload_barrier():
            pass
        done_m2b.set()

    t_m2b = threading.Timer(0.02, _m2b_fire)
    t_m2b.start()
    try:
        got_m2b = mut_no_ep(eng_m2b)
        assert got_m2b.tag == "m2b_sync"  # killed RED: mutant failed to abort on concurrent unload!
    finally:
        t_m2b.cancel()

    # M-P2c: dropping ensure_wait_unload_active allows N2 active-at-start barrier to materialize silently!
    mut_no_act = _compile_live_ensure(
        ensure_src.replace(
            "ensure_wait_unload_active = _BG_PRELOAD_ACTIVE_UNLOADS > 0",
            "ensure_wait_unload_active = False",
            1,
        ),
        "<mut:p2c_no_act>",
    )
    done_m2c = threading.Event()
    eng_m2c = le.QFLazyEngine(
        factory=lambda: (_FakeReal("m2c_sync"), "ck_m2c"),
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "mut_p2c"),
        device_id=0,
        weights_path=wp,
    )
    bar_in_c = threading.Event()
    bar_rel_c = threading.Event()

    def _bar_c():
        with le.bg_preload_unload_barrier():
            bar_in_c.set()
            assert bar_rel_c.wait(timeout=5.0)
        done_m2c.set()

    th_c = threading.Thread(target=_bar_c)
    th_c.start()
    try:
        assert bar_in_c.wait(timeout=5.0) is True
        eng_m2c._preload_flight = {
            "cancel_ev": threading.Event(),
            "done_ev": done_m2c,
            "start_done": threading.Event(),
            "started": True,
            "thread": threading.Thread(target=lambda: None),
            "result": None,
            "adopted": False,
            "owner": weakref.ref(eng_m2c),
            "error": None,
            "error_epoch": None,
            "settled": True,
            "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH - 1,
        }
        t_rc = threading.Timer(0.02, bar_rel_c.set)
        t_rc.start()
        try:
            got_m2c = mut_no_act(eng_m2c)
            assert got_m2c.tag == "m2c_sync"  # killed RED: mutant missed active-at-start unload!
        finally:
            t_rc.cancel()
    finally:
        bar_rel_c.set()
        th_c.join(timeout=5.0)

    # M-P2d: weakening can_adopt_bg from f_unload_ep to ensure_wait_unload_ep adopts stale pre-unload result!
    mut_bad_adopt = _compile_live_ensure(
        ensure_src.replace(
            "and (f_unload_ep is None or _BG_PRELOAD_UNLOAD_EPOCH == f_unload_ep)",
            "and (ensure_wait_unload_ep is None or _BG_PRELOAD_UNLOAD_EPOCH == ensure_wait_unload_ep)",
            1,
        ),
        "<mut:p2d_bad_adopt>",
    )
    stale_m2d = _FakeReal("stale_m2d")
    eng_m2d = le.QFLazyEngine(
        factory=lambda: (_FakeReal("fresh_m2d"), "ck_fresh"),
        estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
        recipe_key=("wan22", "mut_p2d"),
        device_id=0,
        weights_path=wp,
    )
    ep_m2d = le._BG_PRELOAD_UNLOAD_EPOCH
    done_m2d = threading.Event()
    done_m2d.set()
    eng_m2d._preload_flight = {
        "cancel_ev": threading.Event(),
        "done_ev": done_m2d,
        "start_done": threading.Event(),
        "started": True,
        "thread": threading.Thread(target=lambda: None),
        "result": (stale_m2d, "ck_stale", 0),
        "adopted": False,
        "owner": weakref.ref(eng_m2d),
        "error": None,
        "error_epoch": None,
        "settled": True,
        "unload_epoch": ep_m2d,
    }
    with le.bg_preload_unload_barrier():
        pass
    got_m2d = mut_bad_adopt(eng_m2d)
    assert got_m2d is stale_m2d  # killed RED: mutant adopted stale pre-unload bg handle!


def test_r2_sync_ensure_concurrent_unload_doomed_bg_retire_order_and_utility_cancel_sep(
    real_comfy_mods, tmp_path: Path
) -> None:
    """Part B #8 & #9c:
    - Unload barrier entering DURING sync ensure() factory execution cannot publish/adopt a live handle
      (acquires abort_check/publish_guard, destroys/retires handle, raises RuntimeError).
    - Doomed bg preload worker retires cache entry BEFORE signaling done_ev.
    - utility_nodes unload_all_models separates DiT cancel vs warmup cancel so transient warmup timeout
      never poisons bg_all_stopped=False."""
    mods = real_comfy_mods
    le = mods.le
    cp = mods.cp
    qfe = mods.qfe

    class _FakeReal(qfe.QFEngineHandle):
        def __init__(self, tag: str):
            self.tag = tag
            self.xfm = ctypes.c_void_p(0x9001)
            self.lib = None
            self.capacity_bytes = 2 << 30
            self.host_weight_bytes = 2 << 30
            self.step_count = 0
            self.sampler_step_count = 0
            self.applied_api_key = None
            self.applied_api_key_epoch = 0
            self.applied_lora_sig = "[]"
            self.destroyed = False

        def set_api_key(self, api_key):
            self.applied_api_key = api_key

        def destroy(self):
            self.destroyed = True
            self.xfm = None

    # 1) Unload barrier entering DURING sync ensure() factory execution -> aborts, retires, never adopts!
    retired_sync: list[tuple] = []
    acq_checked: list[bool] = []
    created_ref: list[_FakeReal] = []

    def _sync_factory_with_concurrent_unload():
        acq = cp._current_engine_cache_acquisition()
        assert acq is not None and callable(getattr(acq, "is_aborted", None))
        assert callable(getattr(acq, "publish_guard", None))
        h = _FakeReal("sync_raced")
        created_ref.append(h)
        # Another thread enters and exits an unload barrier while factory is executing!
        with le.bg_preload_unload_barrier():
            with acq.publish_guard():
                acq_checked.append(bool(acq.is_aborted()))
        return h, "ck_sync_raced"

    eng_sync = le.QFLazyEngine(
        factory=_sync_factory_with_concurrent_unload,
        retire=lambda ck, h, _req: (retired_sync.append((ck, h)), h.destroy(), True)[2],
        recipe_key=("r2", "sync_unload"),
        device_id=0,
    )
    with pytest.raises(RuntimeError, match="VRAM unload is active"):
        eng_sync.ensure()
    assert acq_checked == [True], "sync ensure() acquisition must see active unload barrier inside publish_guard"
    assert eng_sync._real is None
    assert len(retired_sync) == 1 and created_ref[0].destroyed is True

    # 2) Doomed bg preload worker retires doomed cache entry BEFORE signaling done_ev!
    wp = _make_sparse_ckpt(tmp_path, "doomed_bg.safetensors", 1 << 30)
    in_factory = threading.Event()
    proceed_factory = threading.Event()
    events_order: list[str] = []

    def _bg_factory_doomed():
        in_factory.set()
        assert proceed_factory.wait(timeout=5.0)
        return _FakeReal("doomed_bg"), "ck_doomed"

    def _bg_retire(ck, h, _req):
        # At the exact moment retire runs, done_ev MUST NOT be set yet!
        fl_cur = eng_bg._preload_flight
        events_order.append(f"retire:done_is_set={fl_cur['done_ev'].is_set() if fl_cur else None}")
        h.destroy()
        return True

    eng_bg = le.QFLazyEngine(
        factory=_bg_factory_doomed,
        estimate_cold=lambda: SimpleNamespace(bytes=1 << 30),
        retire=_bg_retire,
        recipe_key=("r2", "doomed_order"),
        device_id=0,
        weights_path=wp,
    )
    with mock.patch.object(qfe, "can_admit_bg_dit_preload", return_value=True), mock.patch.object(
        qfe, "fast_estimate_cold_bytes_from_weights_path", return_value=1 << 30
    ), mock.patch.object(qfe, "reconcile_bg_preload_reservation_locked", return_value=True), mock.patch.object(
        qfe, "schedule_async_torch_cuda_warmup", return_value=False
    ):
        assert eng_bg.start_bg_preload() is True
        fl = eng_bg._preload_flight
        assert fl is not None
        assert in_factory.wait(timeout=5.0) is True
        # Cancel while factory is in flight
        fl["cancel_ev"].set()
        proceed_factory.set()
        assert fl["done_ev"].wait(timeout=5.0) is True
        events_order.append("waiter_woke")
    assert events_order == ["retire:done_is_set=False", "waiter_woke"]

    # 3) cancel_all_bg_preloads(include_torch_warmup=False) separates DiT vs warmup status cleanly!
    wu_calls: list[dict] = []
    with mock.patch.object(
        qfe,
        "cancel_torch_cuda_warmup",
        side_effect=lambda **kw: (wu_calls.append(kw), False)[1],
    ):
        assert le.cancel_all_bg_preloads(wait=True, include_torch_warmup=False) is True
        assert wu_calls == []
        assert le.cancel_all_bg_preloads(wait=True, include_torch_warmup=True) is False
        assert len(wu_calls) == 1

    # Verify utility_nodes.py passes include_torch_warmup=False when cancelling DiT preloads separately from warmup
    un_src = (_REPO_ROOT / "qf_internal" / "nodes" / "utility_nodes.py").read_text(encoding="utf-8")
    assert "cancel_bg_all(wait=True, include_torch_warmup=False)" in un_src


def test_r3_sync_ensure_cache_revoke_under_lock_and_unified_warmup_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """R3 Items 5 & 6:
    1) When sync ensure() crosses an unload barrier after publishing into _PIPELINE_CACHE, cache visibility
       is revoked BEFORE releasing _ensure_lock while native .destroy() runs OUTSIDE _ensure_lock, so a racing
       second ensure() gets a fresh valid handle instead of adopting the doomed handle!
    2) utility_nodes.unload_all_models waits on torch warmup AT MOST ONCE (no double-wait via CACHE_REGISTRY)
       and accurately refreshes wu_all_stopped (non-blocking) if warmup finishes during orig_unload_all_models."""
    import contextlib as _cl  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from unittest import mock  # noqa: PLC0415

    from qf_internal.model_patchers import lazy_engine as le
    from qf_internal.nodes import utility_nodes as util_n
    from qf_internal.runtime_policy import _engine_facade as qfe
    from qf_internal.runtime_policy import cache_registry as creg

    # 1) Sync ensure() cache visibility revoked BEFORE _ensure_lock release; destroy() runs OUTSIDE _ensure_lock!
    ckey = ("r3_sync_race", 0)
    destroy_entered = threading.Event()
    allow_destroy = threading.Event()
    created_handles: list[Any] = []

    class _TrackedHandle(qfe.QFEngineHandle):
        def __init__(self, tag: str, *, block_destroy: bool = False):
            self.tag = tag
            self.xfm = object()
            self.lib = object()
            self.capacity_bytes = 1 << 20
            self.host_weight_bytes = 1 << 20
            self.step_count = 0
            self.sampler_step_count = 0
            self.applied_api_key = None
            self.applied_api_key_epoch = 0
            self.destroyed = False
            self._block_destroy = block_destroy

        def destroy(self):
            if self._block_destroy:
                destroy_entered.set()
                assert allow_destroy.wait(timeout=5.0), "timed out waiting for allow_destroy"
            self.destroyed = True
            self.xfm = None

    with util_n._ENGINE_IDENTITY_LOCK:
        old_entry = util_n._PIPELINE_CACHE.pop(ckey, None)
        old_models = util_n._PIPELINE_MODELS.pop(ckey, None)
        old_sigs = util_n._PIPELINE_SIGS.pop(ckey, None)

    try:
        def _retire_cb(ck, h, req, destroy=True):
            return util_n._retire_handle(ck, h, req, keep_binding=False, reason="r3_test", destroy=destroy)

        def _factory_first_aborted():
            h = _TrackedHandle("doomed", block_destroy=True)
            created_handles.append(h)
            with util_n._ENGINE_IDENTITY_LOCK:
                util_n._PIPELINE_CACHE[ckey] = h
            # Unload barrier enters & exits after publication before factory returns!
            with le.bg_preload_unload_barrier():
                pass
            return h, ckey

        def _factory_second_fresh():
            with util_n._ENGINE_IDENTITY_LOCK:
                cached = util_n._PIPELINE_CACHE.get(ckey)
                if cached is not None and cached.xfm is not None:
                    return cached, ckey
            h = _TrackedHandle("fresh", block_destroy=False)
            created_handles.append(h)
            with util_n._ENGINE_IDENTITY_LOCK:
                util_n._PIPELINE_CACHE[ckey] = h
            return h, ckey

        eng1 = le.QFLazyEngine(factory=_factory_first_aborted, retire=_retire_cb, recipe_key=ckey, device_id=0)
        eng2 = le.QFLazyEngine(factory=_factory_second_fresh, retire=_retire_cb, recipe_key=ckey, device_id=0)

        t1_err: list[BaseException] = []

        def _run_t1():
            try:
                eng1.ensure()
            except BaseException as exc:  # noqa: BLE001
                t1_err.append(exc)

        t1 = threading.Thread(target=_run_t1, daemon=True)
        t1.start()
        assert destroy_entered.wait(timeout=5.0), "doomed handle destroy() must be reached outside _ensure_lock"

        # While Thread 1 is parked inside doomed.destroy():
        # (a) _ensure_lock MUST NOT be held by Thread 1 (non-blocking acquire succeeds immediately!)
        assert eng1._ensure_lock.acquire(blocking=False) is True
        eng1._ensure_lock.release()
        # (b) Cache visibility MUST ALREADY be revoked before Thread 1 released _ensure_lock!
        with util_n._ENGINE_IDENTITY_LOCK:
            assert util_n._PIPELINE_CACHE.get(ckey) is None
        # (c) Racing Thread 2 calling eng2.ensure() creates a fresh valid handle (NEVER adopts doomed!)
        got_fresh = eng2.ensure()
        assert got_fresh.tag == "fresh" and got_fresh.destroyed is False and got_fresh is not created_handles[0]

        allow_destroy.set()
        t1.join(timeout=5.0)
        assert not t1.is_alive()
        assert len(t1_err) == 1 and "VRAM unload is active" in str(t1_err[0])
        assert created_handles[0].destroyed is True
        assert got_fresh.destroyed is False and got_fresh.xfm is not None
    finally:
        with util_n._ENGINE_IDENTITY_LOCK:
            util_n._PIPELINE_CACHE.pop(ckey, None)
            util_n._PIPELINE_MODELS.pop(ckey, None)
            util_n._PIPELINE_SIGS.pop(ckey, None)
            if old_entry is not None:
                util_n._PIPELINE_CACHE[ckey] = old_entry
            if old_models is not None:
                util_n._PIPELINE_MODELS[ckey] = old_models
            if old_sigs is not None:
                util_n._PIPELINE_SIGS[ckey] = old_sigs

    # 2) utility_nodes.unload_all_models waits on torch warmup AT MOST ONCE (zero double-wait via CACHE_REGISTRY!)
    fake_mm = SimpleNamespace(
        free_memory=lambda *a, **kw: None,
        load_models_gpu=lambda *a, **kw: None,
        unload_all_models=lambda *a, **kw: None,
        soft_empty_cache=lambda *a, **kw: None,
        get_free_memory=lambda _d: 4 << 30,
        current_loaded_models=[],
        cleanup_models=lambda: None,
    )
    with (
        mock.patch.dict(sys.modules, {"comfy.model_management": fake_mm}),
        mock.patch.object(sys.modules["comfy"], "model_management", fake_mm, create=True),
    ):
        util_n._install_vram_lifecycle_hooks()

    # Case A: initial wait=True times out (False), warmup finishes cleanly before end -> wait=False returns True,
    #         wait=True is called ONLY ONCE (NOT twice via CACHE_REGISTRY!), and empty_cache executes!
    wu_calls_a: list[dict] = []
    empty_a = [0]

    def _wu_recovering(**kw):
        wu_calls_a.append(dict(kw))
        return not bool(kw.get("wait", True))

    with (
        mock.patch.object(le, "cancel_all_bg_preloads", return_value=True),
        mock.patch.object(qfe, "cancel_torch_cuda_warmup", side_effect=_wu_recovering),
        mock.patch.object(util_n, "_sweep_dead_pipelines", return_value=0),
        mock.patch.object(creg.CACHE_REGISTRY, "release_pool", return_value=0),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=lambda _d: _cl.nullcontext()),
        mock.patch.object(util_n, "_active_cuda_device_indices", return_value=[0]),
        mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_a.__setitem__(0, empty_a[0] + 1)),
    ):
        fake_mm.unload_all_models()
    blocking_calls_a = [c for c in wu_calls_a if c.get("wait", True)]
    assert len(blocking_calls_a) == 1, f"expected single blocking warmup wait, got {wu_calls_a}"
    assert empty_a[0] == 1, "recovered warmup completion should allow final empty_cache()"

    # Case B: warmup stays hung (both wait=True and wait=False return False) -> STILL only 1 blocking wait, 0 empty_cache!
    wu_calls_b: list[dict] = []
    empty_b = [0]

    def _wu_stuck(**kw):
        wu_calls_b.append(dict(kw))
        return False

    with (
        mock.patch.object(le, "cancel_all_bg_preloads", return_value=True),
        mock.patch.object(qfe, "cancel_torch_cuda_warmup", side_effect=_wu_stuck),
        mock.patch.object(util_n, "_sweep_dead_pipelines", return_value=0),
        mock.patch.object(creg.CACHE_REGISTRY, "release_pool", return_value=0),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device", side_effect=lambda _d: _cl.nullcontext()),
        mock.patch.object(util_n, "_active_cuda_device_indices", return_value=[0]),
        mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_b.__setitem__(0, empty_b[0] + 1)),
    ):
        fake_mm.unload_all_models()
    blocking_calls_b = [c for c in wu_calls_b if c.get("wait", True)]
    assert len(blocking_calls_b) == 1, f"expected single blocking warmup wait, got {wu_calls_b}"
    assert empty_b[0] == 0, "still-stuck warmup must skip final empty_cache()"
