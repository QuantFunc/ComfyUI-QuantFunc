#!/usr/bin/env python3
"""R15 universal generalization & regression tests for ComfyUI-QuantFunc:
  1. Generic `install_aux_vram_guard` (zero hardcoded attribute names, >=64 MiB discovery,
     low-VRAM unload + post-cleanup, >=16G zero-overhead skip, OOM-retry safety net,
     anti-duplicate idempotency, weakref zero-cycle GC).
  2. Universal `decode_tiled` OOM tile/temporal shrink state machine (`step_down_decode_tiled_oom`
     + `_QuantFuncFastComfyVAE.decode_tiled` across 5D causal video & 4D image VAEs, bounded
     retries, legal overlaps, LTX-2.5 full-canvas + Stages 1-4 working set estimation).
  3. SM75 `LTXVReferenceAudio` lifecycle chain + `CACHE_REGISTRY.owns_raw_handle` + lazy wrapper
     retirement in `release_all` + `_drop_dead_real()` non-poisoning (with fail-closed explicit
     `destroy()` preserved) on both `QFLazyVaeEngine` and `QFLazyEngine`.
  4. P0 #3 `refine_wire.py` universal `explicit_steps == 0` -> `{"refine_steps": 0}` on v0.0.30.
"""
from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import weakref

import torch
import torch.nn as nn

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
for _p in (str(_TESTS_DIR), str(_PLUGIN_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _source_map as _sm  # noqa: E402


class _FakeCudaTensor:
    """Lightweight CUDA-tagged tensor stand-in for CPU-only unit tests (0 real GPU alloc)."""

    def __init__(self, dev_idx: int = 0) -> None:
        self.device = torch.device("cuda", dev_idx)


class TestGenericAuxVramGuard(unittest.TestCase):
    """P0 #4A: Generic `install_aux_vram_guard` covering all >=64 MiB Python aux submodules."""

    def _build_cond_stage_and_holder(self):
        from qf_internal.clip import comfy_adapter as ca  # noqa: PLC0415

        class _SizedAux(nn.Module):
            def __init__(self, n_floats: int, *, raise_oom_times: int = 0, raise_val_err: bool = False) -> None:
                super().__init__()
                # Meta tensor reports exact storage bytes with 0 real RAM/VRAM allocation!
                self.weight = nn.Parameter(torch.empty((n_floats,), dtype=torch.float32, device="meta"), requires_grad=False)
                self.call_count = 0
                self.raise_oom_times = raise_oom_times
                self.raise_val_err = raise_val_err
                self.to_calls: list[str] = []
                self.sim_on_cuda = False

            def parameters(self, recurse: bool = True):
                if self.sim_on_cuda:
                    # Report real byte size + CUDA device to exercise post-hook offload back to CPU
                    fake_p = types.SimpleNamespace(
                        device=torch.device("cuda", 0),
                        numel=lambda: int(self.weight.numel()),
                        element_size=lambda: int(self.weight.element_size()),
                    )
                    yield fake_p
                else:
                    yield from super().parameters(recurse=recurse)

            def to(self, *args, **kwargs):
                dst = args[0] if args else kwargs.get("device")
                self.to_calls.append(str(dst))
                if str(dst).startswith("cpu"):
                    self.sim_on_cuda = False
                return self

            def forward(self, x=None, *, hidden_states=None):
                self.call_count += 1
                if self.raise_val_err:
                    raise ValueError("non-oom input error")
                if self.call_count <= self.raise_oom_times:
                    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
                    raise oom_cls("CUDA out of memory")
                return x if x is not None else hidden_states

        class _FakeBackboneProxy(nn.Module):
            def __init__(self, holder_obj) -> None:
                super().__init__()
                self._wrapped_box = (object(),)
                self._holder = holder_obj
                self._shim = nn.Module()
                # 72 MiB vision tower nested under backbone proxy
                self.vision_tower = _SizedAux(18 * 1024 * 1024)
                # 4 MiB tiny helper under proxy (below 64 MiB threshold)
                self.tiny_helper = _SizedAux(1 * 1024 * 1024)

            def forward(self, x):
                return x

        class _FakeSub(nn.Module):
            def __init__(self, holder_obj) -> None:
                super().__init__()
                self.transformer = _FakeBackboneProxy(holder_obj)

        class _FakeCondStage(nn.Module):
            def __init__(self, holder_obj) -> None:
                super().__init__()
                self.gemma4 = _FakeSub(holder_obj)
                # 736 MiB LTX-2.5 text_embedding_projection
                self.text_embedding_projection = _SizedAux(184 * 1024 * 1024)
                # 80 MiB arbitrary future aux module (proves ZERO attribute-name hardcoding!)
                self.custom_future_projector = _SizedAux(20 * 1024 * 1024)
                # 4 MiB tiny norm (must NOT be hooked)
                self.tiny_norm = _SizedAux(1 * 1024 * 1024)

        class _FakeHolder:
            def __init__(self) -> None:
                self.unload_calls = 0

            def unload_vram(self) -> int:
                self.unload_calls += 1
                return 4 * 1024**3

        class _FakePatcher:
            def __init__(self) -> None:
                self.offload_device = torch.device("cpu")
                self.sync_calls = 0

            def _sync_native_accounting(self) -> int:
                self.sync_calls += 1
                return 0

        holder = _FakeHolder()
        patcher = _FakePatcher()
        cond = _FakeCondStage(holder)
        return ca, cond, holder, patcher

    def test_discovery_idempotency_thresholds_oom_retry_and_zero_cycle_gc(self) -> None:
        ca, cond, holder, patcher = self._build_cond_stage_and_holder()
        guarded = ca.install_aux_vram_guard(cond, holder, torch, patcher=patcher)
        guarded_ids = {id(m) for m in guarded}

        # Discovers ALL >=64 MiB non-backbone aux heads generically, excluding tiny & containers/proxies
        self.assertIn(id(cond.text_embedding_projection), guarded_ids)
        self.assertIn(id(cond.custom_future_projector), guarded_ids)
        self.assertIn(id(cond.gemma4.transformer.vision_tower), guarded_ids)
        self.assertNotIn(id(cond.tiny_norm), guarded_ids)
        self.assertNotIn(id(cond.gemma4.transformer.tiny_helper), guarded_ids)
        self.assertNotIn(id(cond.gemma4.transformer), guarded_ids)
        self.assertNotIn(id(cond.gemma4), guarded_ids)
        self.assertNotIn(id(cond), guarded_ids)

        # Idempotent: second installation adds ZERO duplicate hooks or forward wrappers
        pre_n = len(cond.text_embedding_projection._forward_pre_hooks)
        post_n = len(cond.text_embedding_projection._forward_hooks)
        fwd_before = cond.text_embedding_projection.forward
        ca.install_aux_vram_guard(cond, holder, torch, patcher=patcher)
        self.assertEqual(len(cond.text_embedding_projection._forward_pre_hooks), pre_n)
        self.assertEqual(len(cond.text_embedding_projection._forward_hooks), post_n)
        self.assertIs(cond.text_embedding_projection.forward, fwd_before)

        soft_calls: list[int] = []
        fake_cmm = types.SimpleNamespace(soft_empty_cache=lambda: soft_calls.append(1))
        fake_cuda = _FakeCudaTensor(0)

        with mock.patch.dict(sys.modules, {"comfy.model_management": fake_cmm}):
            # 1) High VRAM (>=16G: 12 GiB free >> req_free ~1.6 GiB) -> ZERO unload, ZERO cache flush
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(12 * 1024**3, 24 * 1024**3)):
                cond.text_embedding_projection.sim_on_cuda = True
                res = cond.text_embedding_projection(fake_cuda)
            self.assertIs(res, fake_cuda)
            self.assertEqual(holder.unload_calls, 0)
            self.assertEqual(patcher.sync_calls, 0)
            self.assertEqual(len(soft_calls), 0)
            self.assertEqual(cond.text_embedding_projection.to_calls, [])

            # 2) Low VRAM (6G/8G/12G: 1.0 GiB free < req_free ~1.6 GiB) -> pre-hook unloads + post-hook offloads & flushes
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(1 * 1024**3, 8 * 1024**3)):
                cond.text_embedding_projection.sim_on_cuda = True
                res2 = cond.text_embedding_projection(fake_cuda)
            self.assertIs(res2, fake_cuda)
            self.assertEqual(holder.unload_calls, 1)
            self.assertEqual(patcher.sync_calls, 1)
            self.assertEqual(len(soft_calls), 2)  # pre-hook flush + post-hook flush
            self.assertEqual(cond.text_embedding_projection.to_calls, ["cpu"])

            # 3) Kwargs CUDA input on arbitrary custom_future_projector also triggers low-VRAM guard
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(512 * 1024**2, 6 * 1024**3)):
                cond.custom_future_projector.sim_on_cuda = True
                res_kw = cond.custom_future_projector(hidden_states=fake_cuda)
            self.assertIs(res_kw, fake_cuda)
            self.assertEqual(holder.unload_calls, 2)
            self.assertEqual(cond.custom_future_projector.to_calls, ["cpu"])

            # 4) OOM retry safety net: even with ample reported free VRAM, OutOfMemoryError unloads + retries once & succeeds
            holder.unload_calls = 0
            soft_calls.clear()
            cond.text_embedding_projection.call_count = 0
            cond.text_embedding_projection.raise_oom_times = 1
            cond.text_embedding_projection.sim_on_cuda = True
            cond.text_embedding_projection.to_calls.clear()
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(12 * 1024**3, 24 * 1024**3)):
                res3 = cond.text_embedding_projection(fake_cuda)
            self.assertIs(res3, fake_cuda)
            self.assertEqual(cond.text_embedding_projection.call_count, 2)
            self.assertEqual(holder.unload_calls, 1)
            self.assertEqual(len(soft_calls), 2)  # OOM handler flush + post-hook flush
            self.assertEqual(cond.text_embedding_projection.to_calls, ["cpu"])

            # 5) Persistent OOM: bounded single retry then re-raises cleanly
            holder.unload_calls = 0
            cond.text_embedding_projection.call_count = 0
            cond.text_embedding_projection.raise_oom_times = 5
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(12 * 1024**3, 24 * 1024**3)):
                oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
                with self.assertRaises(oom_cls):
                    cond.text_embedding_projection(fake_cuda)
            self.assertEqual(cond.text_embedding_projection.call_count, 2)
            self.assertEqual(holder.unload_calls, 1)

            # 6) Non-OOM exception propagates immediately without unloading holder
            holder.unload_calls = 0
            cond.text_embedding_projection.raise_oom_times = 0
            cond.text_embedding_projection.raise_val_err = True
            with mock.patch.object(torch.cuda, "mem_get_info", return_value=(12 * 1024**3, 24 * 1024**3)):
                with self.assertRaises(ValueError):
                    cond.text_embedding_projection(fake_cuda)
            self.assertEqual(holder.unload_calls, 0)

        # 7) Weakref zero-cycle GC: holder & patcher are collected even while guarded cond_stage_model lives
        h_ref = weakref.ref(holder)
        p_ref = weakref.ref(patcher)
        del cond.gemma4.transformer._holder
        del holder, patcher
        gc.collect()
        self.assertIsNone(h_ref())
        self.assertIsNone(p_ref())

    def test_defect1_non_manual_cast_cuda_aux_restores_across_consecutive_calls(self) -> None:
        """DEFECT-1 kill: non-manual_cast CUDA aux / multi-ref vision_tower restores to CUDA on call #2; manual_cast stays CPU."""
        from qf_internal.clip import comfy_adapter as ca  # noqa: PLC0415

        class _StrictDeviceLinearAux(nn.Module):
            """Enforces exact input/weight device parity (raises like F.linear on cuda vs cpu mismatch)."""

            def __init__(self, *, start_on_cuda: bool) -> None:
                super().__init__()
                self.weight_cpu = torch.eye(4, dtype=torch.float32) * 2.0
                self.weight = nn.Parameter(
                    torch.empty((18 * 1024 * 1024,), dtype=torch.float32, device="meta"), requires_grad=False
                )
                self.weight_dev = torch.device("cuda", 0) if start_on_cuda else torch.device("cpu")
                self.start_on_cuda = start_on_cuda
                self.to_log: list[str] = []

            def parameters(self, recurse: bool = True):
                yield types.SimpleNamespace(
                    device=self.weight_dev,
                    numel=lambda: int(self.weight.numel()),
                    element_size=lambda: int(self.weight.element_size()),
                )

            def to(self, *args, **kwargs):
                dst = args[0] if args else kwargs.get("device")
                dst_dev = torch.device(dst) if isinstance(dst, str) else dst
                self.to_log.append(str(dst_dev))
                self.weight_dev = dst_dev
                return self

            def forward(self, x):
                if self.start_on_cuda and str(x.device) != str(self.weight_dev):
                    raise RuntimeError(
                        f"Expected all tensors to be on the same device, got {x.device} and {self.weight_dev}"
                    )
                return torch.nn.functional.linear(x.data_cpu, self.weight_cpu)

        class _HostModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_tower = _StrictDeviceLinearAux(start_on_cuda=True)
                self.manual_cast_proj = _StrictDeviceLinearAux(start_on_cuda=False)

        class _Holder:
            def __init__(self) -> None:
                self.unload_calls = 0

            def unload_vram(self) -> int:
                self.unload_calls += 1
                return 4 * 1024**3

        class _Patcher:
            offload_device = torch.device("cpu")

            def _sync_native_accounting(self) -> int:
                return 0

        host = _HostModel()
        holder = _Holder()
        patcher = _Patcher()
        ca.install_aux_vram_guard(host, holder, torch, patcher=patcher)

        x_in = types.SimpleNamespace(
            device=torch.device("cuda", 0),
            data_cpu=torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32),
        )
        soft_calls: list[int] = []
        fake_cmm = types.SimpleNamespace(soft_empty_cache=lambda: soft_calls.append(1))

        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": fake_cmm}),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(512 * 1024**2, 6 * 1024**3)),
        ):
            # Call #1: succeeds on cuda:0, then post-hook offloads vision_tower to cpu and sets _qf_aux_guard_offloaded
            y1 = host.vision_tower(x_in)
            self.assertTrue(torch.allclose(y1, x_in.data_cpu * 2.0))
            self.assertEqual(str(host.vision_tower.weight_dev), "cpu")
            self.assertTrue(getattr(host.vision_tower, "_qf_aux_guard_offloaded", False))

            # Call #2 (second reference image): MUST auto-restore to cuda:0 before forward, succeed, and offload again!
            y2 = host.vision_tower(x_in)
            self.assertTrue(torch.allclose(y2, x_in.data_cpu * 2.0))
            self.assertEqual(host.vision_tower.to_log, ["cpu", "cuda:0", "cpu"])
            self.assertEqual(holder.unload_calls, 2)

            # Manual-cast module (weights stay on CPU): moved==False -> ZERO .to(cuda) calls across 2 consecutive calls!
            m1 = host.manual_cast_proj(x_in)
            m2 = host.manual_cast_proj(x_in)
            self.assertTrue(torch.allclose(m1, x_in.data_cpu * 2.0))
            self.assertTrue(torch.allclose(m2, x_in.data_cpu * 2.0))
            self.assertFalse(getattr(host.manual_cast_proj, "_qf_aux_guard_offloaded", False))
            self.assertEqual(host.manual_cast_proj.to_log, [])

    def test_defect2_discovers_moduledict_modulelist_and_plain_container_children(self) -> None:
        """DEFECT-2 kill: _collect() descends into ModuleDict, ModuleList, and default nn.Module containers."""
        from qf_internal.clip import comfy_adapter as ca  # noqa: PLC0415

        class _BigLeaf(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(
                    torch.empty((18 * 1024 * 1024,), dtype=torch.float32, device="meta"), requires_grad=False
                )

            def forward(self, x):
                return x

        class _ContainerHost(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.heads_dict = nn.ModuleDict({"video": _BigLeaf(), "audio": _BigLeaf()})
                self.heads_list = nn.ModuleList([_BigLeaf()])
                plain_box = nn.Module()
                plain_box.inner = _BigLeaf()
                self.plain_box = plain_box

        class _Holder:
            def __init__(self) -> None:
                self.unload_calls = 0

            def unload_vram(self) -> int:
                self.unload_calls += 1
                return 1

        host = _ContainerHost()
        holder = _Holder()
        guarded = ca.install_aux_vram_guard(host, holder, torch)
        guarded_ids = {id(m) for m in guarded}

        self.assertIn(id(host.heads_dict["video"]), guarded_ids)
        self.assertIn(id(host.heads_dict["audio"]), guarded_ids)
        self.assertIn(id(host.heads_list[0]), guarded_ids)
        self.assertIn(id(host.plain_box.inner), guarded_ids)
        self.assertNotIn(id(host.heads_dict), guarded_ids)
        self.assertNotIn(id(host.heads_list), guarded_ids)
        self.assertNotIn(id(host.plain_box), guarded_ids)

        fake_cuda = _FakeCudaTensor(0)
        fake_cmm = types.SimpleNamespace(soft_empty_cache=lambda: None)
        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": fake_cmm}),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(256 * 1024**2, 6 * 1024**3)),
        ):
            host.heads_dict["video"](fake_cuda)
            host.heads_dict["audio"](fake_cuda)
            host.heads_list[0](fake_cuda)
            host.plain_box.inner(fake_cuda)
        self.assertEqual(holder.unload_calls, 4)

    def test_defect3_baseexception_unwind_and_reentrant_direct_forward_isolation(self) -> None:
        """DEFECT-3 kill: KeyboardInterrupt clears TLS stack cleanly; re-entrant self.forward() never pops outer hook frame."""
        from qf_internal.clip import comfy_adapter as ca  # noqa: PLC0415

        class _TrickyAux(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(
                    torch.empty((18 * 1024 * 1024,), dtype=torch.float32, device="meta"), requires_grad=False
                )
                self.mode = "normal"
                self.sim_on_cuda = False
                self.to_log: list[str] = []
                self.inner_offloaded_midflight = False

            def parameters(self, recurse: bool = True):
                if self.sim_on_cuda:
                    yield types.SimpleNamespace(
                        device=torch.device("cuda", 0),
                        numel=lambda: int(self.w.numel()),
                        element_size=lambda: int(self.w.element_size()),
                    )
                else:
                    yield from super().parameters(recurse=recurse)

            def to(self, *args, **kwargs):
                dst = str(args[0] if args else kwargs.get("device"))
                self.to_log.append(dst)
                if dst.startswith("cpu"):
                    self.sim_on_cuda = False
                elif dst.startswith("cuda"):
                    self.sim_on_cuda = True
                return self

            def forward(self, x, *, _inner: bool = False):
                if _inner:
                    raise ValueError("inner direct forward failure")
                if self.mode == "kbd":
                    raise KeyboardInterrupt("user cancel")
                if self.mode == "reenter_catch":
                    try:
                        self.forward(x, _inner=True)
                    except ValueError:
                        # Outer forward is still running; inner must NOT have offloaded us mid-flight!
                        self.inner_offloaded_midflight = not self.sim_on_cuda
                    return x
                return x

        class _Host(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = _TrickyAux()

        class _Holder:
            def __init__(self) -> None:
                self.unload_calls = 0

            def unload_vram(self) -> int:
                self.unload_calls += 1
                return 1

        host = _Host()
        holder = _Holder()
        ca.install_aux_vram_guard(host, holder, torch)
        fake_cuda = _FakeCudaTensor(0)
        soft_calls: list[int] = []
        fake_cmm = types.SimpleNamespace(soft_empty_cache=lambda: soft_calls.append(1))

        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": fake_cmm}),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(256 * 1024**2, 6 * 1024**3)),
        ):
            # (c1) KeyboardInterrupt unwinds TLS stack to 0 & cleans up; subsequent direct .forward() still protected
            host.proj.mode = "kbd"
            host.proj.sim_on_cuda = True
            with self.assertRaises(KeyboardInterrupt):
                host.proj(fake_cuda)
            self.assertEqual(len(host.proj._qf_aux_vram_guard_tls.stack), 0)
            self.assertEqual(host.proj.to_log, ["cpu"])

            holder.unload_calls = 0
            host.proj.mode = "normal"
            res_dir = host.proj.forward(fake_cuda)
            self.assertIs(res_dir, fake_cuda)
            self.assertEqual(holder.unload_calls, 1)
            self.assertEqual(len(host.proj._qf_aux_vram_guard_tls.stack), 0)

            # (c2) Re-entrant direct self.forward() raising ValueError caught by outer: outer frame NOT popped early
            # and outer _post_hook still performs post-cleanup after outer forward finishes!
            host.proj.mode = "reenter_catch"
            host.proj.sim_on_cuda = True
            host.proj.to_log.clear()
            soft_calls.clear()
            res_re = host.proj(fake_cuda)
            self.assertIs(res_re, fake_cuda)
            self.assertFalse(host.proj.inner_offloaded_midflight)
            self.assertEqual(host.proj.to_log, ["cpu"])
            self.assertEqual(len(host.proj._qf_aux_vram_guard_tls.stack), 0)
            self.assertGreaterEqual(len(soft_calls), 2)


class TestFastVaeDecodeTiledOomAndLtx25WorkingSet(unittest.TestCase):
    """P0 #4B: Universal `decode_tiled` OOM shrink state machine + LTX-2.5 Video VAE working set."""

    def test_step_down_decode_tiled_oom_state_machine_5d_and_4d(self) -> None:
        from qf_internal.vae import tile_algebra as ta  # noqa: PLC0415

        # 5D causal video (t_lat=8, h_lat=24, w_lat=42): tile_t=64 -> 4 -> 2;
        # eff_ty=min(24,32)=24 -> 12 -> 8, eff_tx=min(42,32)=32 -> 16 -> 8, legal overlaps
        state = (32, 32, 4, 64, 2)
        state, shrunk1 = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=24, w_lat=42,
            tile_x=state[0], tile_y=state[1], overlap=state[2], tile_t=state[3], overlap_t=state[4],
            is_causal_t=True,
        )
        self.assertTrue(shrunk1)
        self.assertEqual(state, (16, 12, 4, 4, 2))
        self.assertLess(state[4], state[3])
        self.assertLess(state[2], min(state[0], state[1]))

        state, shrunk2 = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=24, w_lat=42,
            tile_x=state[0], tile_y=state[1], overlap=state[2], tile_t=state[3], overlap_t=state[4],
            is_causal_t=True,
        )
        self.assertTrue(shrunk2)
        self.assertEqual(state, (8, 8, 4, 2, 1))
        self.assertLess(state[4], state[3])
        self.assertLess(state[2], min(state[0], state[1]))

        # Symmetric large 5D latent (42x42): 32 -> 16 -> 8 on both spatial axes
        st_sym, sh_sym = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=42, w_lat=42,
            tile_x=32, tile_y=32, overlap=4, tile_t=64, overlap_t=2,
            is_causal_t=True,
        )
        self.assertTrue(sh_sym)
        self.assertEqual(st_sym, (16, 16, 4, 4, 2))

        # Already at floor (8, 8, 2) -> shrunk=False (prevents infinite loop!)
        state3, shrunk3 = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=24, w_lat=42,
            tile_x=state[0], tile_y=state[1], overlap=state[2], tile_t=state[3], overlap_t=state[4],
            is_causal_t=True,
        )
        self.assertFalse(shrunk3)
        self.assertEqual(state3, state)

        # Causal overlap_t=None auto-promotes to 1 so compute_causal_decode_windows splits cleanly
        st_no_ov, sh_no_ov = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=16, w_lat=16,
            tile_x=16, tile_y=16, overlap=16, tile_t=None, overlap_t=None,
            is_causal_t=True,
        )
        self.assertTrue(sh_no_ov)
        self.assertEqual(st_no_ov, (8, 8, 2, 4, 1))
        self.assertIsNotNone(ta.compute_causal_decode_windows(8, st_no_ov[3], st_no_ov[4], 8, True))

        # 5D non-causal video (is_causal_t=False): tile_t=2 -> 1, overlap_t=0, then floor shrunk=False
        st_nc, sh_nc = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=8, w_lat=8,
            tile_x=8, tile_y=8, overlap=2, tile_t=2, overlap_t=1,
            is_causal_t=False,
        )
        self.assertTrue(sh_nc)
        self.assertEqual(st_nc, (8, 8, 2, 1, 0))
        st_nc2, sh_nc2 = ta.step_down_decode_tiled_oom(
            ndim=5, t_lat=8, h_lat=8, w_lat=8,
            tile_x=st_nc[0], tile_y=st_nc[1], overlap=st_nc[2], tile_t=st_nc[3], overlap_t=st_nc[4],
            is_causal_t=False,
        )
        self.assertFalse(sh_nc2)
        self.assertEqual(st_nc2, st_nc)

        # 4D image VAE (ndim=4): shrinks 32 -> 16 -> 8 then stops
        st4, sh4a = ta.step_down_decode_tiled_oom(
            ndim=4, t_lat=1, h_lat=64, w_lat=64,
            tile_x=32, tile_y=32, overlap=16, tile_t=None, overlap_t=None,
            is_causal_t=False,
        )
        self.assertTrue(sh4a)
        self.assertEqual(st4, (16, 16, 4, None, None))
        st4b, sh4b = ta.step_down_decode_tiled_oom(
            ndim=4, t_lat=1, h_lat=64, w_lat=64,
            tile_x=st4[0], tile_y=st4[1], overlap=st4[2], tile_t=None, overlap_t=None,
            is_causal_t=False,
        )
        self.assertTrue(sh4b)
        self.assertEqual(st4b, (8, 8, 4, None, None))
        _, sh4c = ta.step_down_decode_tiled_oom(
            ndim=4, t_lat=1, h_lat=64, w_lat=64,
            tile_x=st4b[0], tile_y=st4b[1], overlap=st4b[2], tile_t=None, overlap_t=None,
            is_causal_t=False,
        )
        self.assertFalse(sh4c)

    def test_ltx25_working_set_accounts_for_full_canvas_and_stages14(self) -> None:
        from qf_internal.vae import fast_vae_core as fvc  # noqa: PLC0415

        # 121 frames, 768x1344 (t_lat=16, h_lat=24, w_lat=42, r_s=32, r_t=8)
        shp = (1, 128, 16, 24, 42)
        generic_ws = fvc._fast_vae_working_set_bytes(shp, 2, spatial_ratio=32, temporal_ratio=8, is_encode=False)
        ltx_na_ws = fvc._fast_vae_working_set_bytes(
            shp, 2, spatial_ratio=32, temporal_ratio=8, is_encode=False, family="ltx25_video_na"
        )
        ltx_conv_ws = fvc._fast_vae_working_set_bytes(
            shp, 2, spatial_ratio=32, temporal_ratio=8, is_encode=False, family="ltx25_video_conv"
        )
        expected_canvas = 1 * 121 * 768 * 1344 * 3 * 4
        expected_stages14 = 1 * 121 * 768 * 1344 * 2 * 64
        self.assertEqual(ltx_na_ws, expected_canvas + expected_stages14)
        self.assertEqual(ltx_conv_ws, ltx_na_ws)
        self.assertGreater(ltx_na_ws, generic_ws)

    def test_fast_vae_comfy_decode_tiled_oom_retry_and_bounded_abort(self) -> None:
        with _sm.install_comfy_stubs():
            import comfy.model_management as cmm  # noqa: PLC0415
            import comfy.model_patcher as cmp  # noqa: PLC0415
            import comfy.sd as csd  # noqa: PLC0415
            from qf_internal.vae import fast_vae_comfy as fvm  # noqa: PLC0415
            from qf_internal.vae import fast_vae_core as fvc  # noqa: PLC0415

            cmm.dtype_size = lambda dt: 2 if dt in (torch.float16, torch.bfloat16) else 4
            cmm.intermediate_device = lambda: torch.device("cpu")
            cmm.vae_offload_device = lambda: torch.device("cpu")
            cmm.archive_model_dtypes = lambda _m: None
            cmm.load_models_gpu = lambda *_a, **_kw: None
            soft_flushes: list[int] = []
            cmm.soft_empty_cache = lambda: soft_flushes.append(1)
            if not hasattr(cmp.ModelPatcher, "model_size"):
                cmp.ModelPatcher.model_size = lambda self: 0

            def _tile_bounded_shape(self, shape, tile_x=None, tile_y=None, tile_t=None):
                s = list(shape)
                if len(s) == 5:
                    if tile_t is not None:
                        s[2] = min(s[2], tile_t)
                    if tile_y is not None:
                        s[3] = min(s[3], tile_y)
                    if tile_x is not None:
                        s[4] = min(s[4], tile_x)
                elif len(s) == 4:
                    if tile_y is not None:
                        s[2] = min(s[2], tile_y)
                    if tile_x is not None:
                        s[3] = min(s[3], tile_x)
                return tuple(s)

            csd.VAE.throw_exception_if_invalid = lambda self: None
            csd.VAE._tile_bounded_shape = _tile_bounded_shape
            csd.VAE.vae_output_dtype = lambda self: torch.float32
            csd.VAE.spacial_compression_decode = lambda self: self.first_stage_model.spatial_downscale_ratio

            fvc._FAST_COMFY_CLASSES_CACHE = None
            _PatcherCls, VaeCls = fvm._get_fast_comfy_vae_classes()

            class _FakeFsm(nn.Module):
                def __init__(self, family: str, r_s: int, r_t: int) -> None:
                    super().__init__()
                    self.family = family
                    self.spatial_downscale_ratio = r_s
                    self.temporal_downscale_ratio = r_t
                    self.spec = types.SimpleNamespace(
                        family=family,
                        latent_channels=128 if r_t > 1 else 16,
                        latent_dim=3 if r_t > 1 else 2,
                        out_channels=3,
                        pad_channel_value=None,
                        not_video=(r_t == 1),
                        truncates_unaligned_video_frames=False,
                        spatial_downscale_ratio=r_s,
                        temporal_downscale_ratio=r_t,
                    )
                    self._qf = None
                    self._qf_patchers = weakref.WeakSet()
                    self.calls: list[dict[str, int]] = []
                    self.oom_budget = 0
                    self.raise_value_error = False

                def memory_required(self, _shape=None):
                    return 0

                def _ensure_native_or_fallback(self):
                    return True

                def _expected_out_frames(self, t_in: int) -> int:
                    return 1 if self.temporal_downscale_ratio == 1 else (t_in - 1) * self.temporal_downscale_ratio + 1

                def _normalize_decode_tile_args(self, z, tx, ty, ov, tt):
                    return fvc._QuantFuncFastVaeModel._normalize_decode_tile_args(self, z, tx, ty, ov, tt)

                def decode_bthwc(self, z, *, tile_h=0, tile_w=0, tile_overlap=0, tile_t=0, **_kw):
                    self.calls.append({
                        "t": int(z.shape[2]) if z.ndim == 5 else 1,
                        "h": int(z.shape[-2]),
                        "w": int(z.shape[-1]),
                        "tile_h": int(tile_h),
                        "tile_w": int(tile_w),
                        "tile_overlap": int(tile_overlap),
                        "tile_t": int(tile_t),
                    })
                    if self.raise_value_error:
                        raise ValueError("bad latent")
                    if self.oom_budget > 0:
                        self.oom_budget -= 1
                        raise RuntimeError("QF_ERR_OOM: CUDA out of memory (status 2)")
                    if z.ndim == 5:
                        f_out = self._expected_out_frames(int(z.shape[2]))
                        return torch.zeros((int(z.shape[0]), f_out, 4, 4, 3), dtype=torch.float32)
                    return torch.zeros((int(z.shape[0]), 4, 4, 3), dtype=torch.float32)

            # A) LTX-2.5 ltx25_video_na delegates temporal tiling natively (full t=8 + tile_t=8->4->2, zero external slicing)
            fsm5 = _FakeFsm("ltx25_video_na", r_s=32, r_t=8)
            vae5 = VaeCls(fsm5, device=torch.device("cpu"), vae_dtype=torch.bfloat16)
            reclaim_calls: list[int] = []
            est_shapes: list[tuple[int, ...]] = []
            orig_mem = vae5.memory_used_decode

            def _spy_mem(shp, dt=None):
                est_shapes.append(tuple(shp))
                return orig_mem(shp, dt)

            vae5.memory_used_decode = _spy_mem
            with (
                mock.patch.object(fvm.qfe, "reclaim_comfy_vram_for_stage", side_effect=lambda need, *_a, **_kw: reclaim_calls.append(int(need)) or 0),
                mock.patch.object(fvm.qfe, "cuda_total_vram_bytes", return_value=8 * 1024**3),
                mock.patch.object(fvm._qf_tile_alg, "compute_causal_decode_windows", wraps=fvm._qf_tile_alg.compute_causal_decode_windows) as spy_win_na,
            ):
                fsm5.oom_budget = 2
                z5 = torch.zeros((1, 128, 8, 24, 42), dtype=torch.bfloat16)
                out5 = vae5.decode_tiled(z5, tile_x=32, tile_y=32, overlap=4, tile_t=64, overlap_t=2)

            # Pre-eviction estimate for LTX-2.5 MUST preserve full spatial (24, 42), not shrink to tile_x/tile_y
            self.assertEqual(est_shapes[0], (1, 128, 8, 24, 42))
            self.assertEqual(tuple(out5.shape), (1, 57, 4, 4, 3))
            self.assertEqual(spy_win_na.call_count, 0)
            # Attempt 0: full t=8, tile_t=8, tile_w=32 -> OOM; Attempt 1: full t=8, tile_t=4, tile_w=16 -> OOM; Attempt 2: full t=8, tile_t=2, tile_w=8 -> PASS
            self.assertEqual((fsm5.calls[0]["t"], fsm5.calls[0]["tile_t"], fsm5.calls[0]["tile_w"]), (8, 8, 32))
            self.assertEqual((fsm5.calls[1]["t"], fsm5.calls[1]["tile_t"], fsm5.calls[1]["tile_w"]), (8, 4, 16))
            self.assertEqual((fsm5.calls[2]["t"], fsm5.calls[2]["tile_t"], fsm5.calls[2]["tile_w"], fsm5.calls[2]["tile_overlap"]), (8, 2, 8, 4))
            self.assertEqual(len(soft_flushes), 2)
            # Reclaim was invoked with aggressive total-VRAM target on each OOM
            self.assertTrue(any(n >= 8 * 1024**3 for n in reclaim_calls))

            # E) Non-ltx25_video_na causal 5D family (wan_causal_3d) STILL uses compute_causal_decode_windows + stitch_temporal_windows
            fsm_wan = _FakeFsm("wan_causal_3d", r_s=8, r_t=4)
            vae_wan = VaeCls(fsm_wan, device=torch.device("cpu"), vae_dtype=torch.bfloat16)
            z_wan = torch.zeros((1, 16, 8, 16, 16), dtype=torch.bfloat16)
            with (
                mock.patch.object(fvm._qf_tile_alg, "compute_causal_decode_windows", wraps=fvm._qf_tile_alg.compute_causal_decode_windows) as spy_win_wan,
                mock.patch.object(fvm._qf_tile_alg, "stitch_temporal_windows", wraps=fvm._qf_tile_alg.stitch_temporal_windows) as spy_st_wan,
            ):
                out_wan = vae_wan.decode_tiled(z_wan, tile_x=16, tile_y=16, overlap=2, tile_t=4, overlap_t=1)
            self.assertEqual(tuple(out_wan.shape), (1, 29, 4, 4, 3))
            self.assertEqual(spy_win_wan.call_count, 1)
            self.assertEqual(spy_st_wan.call_count, 1)
            self.assertGreater(len(fsm_wan.calls), 1)
            self.assertTrue(all(c["tile_t"] == 0 and c["t"] < 8 for c in fsm_wan.calls))

            # F) Core _QuantFuncFastVaeModel.decode_tiled: ltx25_video_na single full-z call vs wan_causal_3d windowed calls
            for core_fam, expect_native in (("ltx25_video_na", True), ("wan_causal_3d", False)):
                core_m = fvc._QuantFuncFastVaeModel.__new__(fvc._QuantFuncFastVaeModel)
                core_m.family = core_fam
                core_m.temporal_downscale_ratio = 8 if expect_native else 4
                core_m.spatial_downscale_ratio = 32 if expect_native else 8
                core_m._validate_latent = lambda _z: None
                core_m._ensure_native_or_fallback = lambda: True
                core_calls = []

                def _fake_dec_native(z_in, *, tile_t=0, **_kw):
                    core_calls.append((int(z_in.shape[2]), int(tile_t)))
                    f_out = (int(z_in.shape[2]) - 1) * core_m.temporal_downscale_ratio + 1
                    return torch.zeros((int(z_in.shape[0]), int(z_in.shape[1]), f_out, 2, 2), dtype=torch.float32)

                core_m._decode_native_impl = _fake_dec_native
                z_core = torch.zeros((1, 16, 8, 16, 16), dtype=torch.bfloat16)
                with mock.patch.object(fvc._qf_tile_alg, "compute_causal_decode_windows", wraps=fvc._qf_tile_alg.compute_causal_decode_windows) as spy_core_win:
                    out_core = core_m.decode_tiled(z_core, tile_x=16, tile_y=16, overlap=2, tile_t=4, overlap_t=1)
                if expect_native:
                    self.assertEqual(spy_core_win.call_count, 0)
                    self.assertEqual(core_calls, [(8, 4)])
                    self.assertEqual(tuple(out_core.shape), (1, 16, 57, 2, 2))
                else:
                    self.assertEqual(spy_core_win.call_count, 1)
                    self.assertGreater(len(core_calls), 1)
                    self.assertTrue(all(tt == 0 and t < 8 for t, tt in core_calls))
                    self.assertEqual(tuple(out_core.shape), (1, 16, 29, 2, 2))

            # B) Persistent OOM terminates cleanly (bounded retries, zero infinite loop)
            fsm5.calls.clear()
            fsm5.oom_budget = 100
            with (
                mock.patch.object(fvm.qfe, "reclaim_comfy_vram_for_stage", return_value=0),
                mock.patch.object(fvm.qfe, "cuda_total_vram_bytes", return_value=8 * 1024**3),
            ):
                with self.assertRaisesRegex(RuntimeError, "QF_ERR_OOM"):
                    vae5.decode_tiled(z5, tile_x=8, tile_y=8, overlap=2, tile_t=2, overlap_t=1)
            # At floor (8, 8, 2): attempt 0 + 1 reclaim-at-floor retry = 2 calls total (zero infinite loop!)
            self.assertEqual(len(fsm5.calls), 2)

            # C) Non-OOM error fails fast on attempt 0
            fsm5.calls.clear()
            fsm5.oom_budget = 0
            fsm5.raise_value_error = True
            with mock.patch.object(fvm.qfe, "reclaim_comfy_vram_for_stage", return_value=0):
                with self.assertRaises(ValueError):
                    vae5.decode_tiled(z5, tile_x=16, tile_y=16, overlap=2, tile_t=4, overlap_t=1)
            self.assertEqual(len(fsm5.calls), 1)

            # D) Universal coverage on 4D image VAE (autoencoder_kl_2d): 32 -> 16 -> 8 OOM retry succeeds
            fsm4 = _FakeFsm("autoencoder_kl_2d", r_s=8, r_t=1)
            vae4 = VaeCls(fsm4, device=torch.device("cpu"), vae_dtype=torch.float16)
            fsm4.oom_budget = 2
            z4 = torch.zeros((1, 16, 48, 48), dtype=torch.float16)
            with (
                mock.patch.object(fvm.qfe, "reclaim_comfy_vram_for_stage", return_value=0),
                mock.patch.object(fvm.qfe, "cuda_total_vram_bytes", return_value=6 * 1024**3),
            ):
                out4 = vae4.decode_tiled(z4, tile_x=32, tile_y=32, overlap=16)
            self.assertEqual(tuple(out4.shape), (1, 4, 4, 3))
            self.assertEqual([c["tile_w"] for c in fsm4.calls], [32, 16, 8])
            self.assertEqual([c["tile_overlap"] for c in fsm4.calls], [16, 4, 4])
            fvc._FAST_COMFY_CLASSES_CACHE = None


class TestSm75LtxReferenceAudioLifecycle(unittest.TestCase):
    """SM75 LTXVReferenceAudio double-layer lifecycle fix + CACHE_REGISTRY ownership protocol."""

    def test_exact_sm75_reference_audio_chain_and_fail_closed_explicit_destroy(self) -> None:
        from qf_internal.nodes import unload_node as un  # noqa: PLC0415
        from qf_internal.nodes import utility_nodes as util_nodes  # noqa: PLC0415
        from qf_internal.runtime_policy import cache_registry as cr  # noqa: PLC0415
        from qf_internal.runtime_policy import handle as hmod  # noqa: PLC0415
        from qf_internal.vae import h3_audio_vae as h3a  # noqa: PLC0415
        from qf_internal.vae import h3_image_vae as h3i  # noqa: PLC0415

        # Ensure top-level qf_h3_vae is NOT in sys.modules (reproduces QuantFuncFastVAE import path!)
        saved_top = {}
        for k in list(sys.modules.keys()):
            if k == "qf_h3_vae" or k.endswith(".qf_h3_vae"):
                saved_top[k] = sys.modules.pop(k)

        created_handles: list[Any] = []
        destroyed_ids: list[int] = []
        next_ptr = [0xA001]

        class _FakeRawAudioHandle:
            def __init__(self, lib_obj, ptr_val: int) -> None:
                self.lib = lib_obj
                self.vae = ctypes.c_void_p(ptr_val)
                self.device_id = 0
                self.capacity_bytes = 256 * 1024 * 1024
                self._resident = self.capacity_bytes
                with hmod._LIVE_VAE_HANDLES_LOCK:
                    hmod._LIVE_VAE_HANDLES.add(self)

            def resident_vram_bytes(self) -> int:
                return 0 if self.vae is None else self._resident

            def unload_vram(self, _req: int = 0) -> int:
                freed = self._resident
                self._resident = 0
                return freed

            def destroy(self) -> None:
                if self.vae is not None:
                    destroyed_ids.append(int(self.vae.value))
                    self.vae = None
                    self._resident = 0

        class _FakeLib:
            name = "fake_sm75_lib"

        fake_lib = _FakeLib()

        def _fake_create(cls, lib, **_kw):
            ptr = next_ptr[0]
            next_ptr[0] += 1
            obj = _FakeRawAudioHandle(lib, ptr)
            created_handles.append(obj)
            return obj

        fake_mm = types.SimpleNamespace(
            current_loaded_models=[],  # Already popped by mm.free_memory() / detach(unpatch_all=False)!
            unload_all_models=lambda: None,
            soft_empty_cache=lambda: None,
        )

        # Create a real temp file so _vae_cache_key succeeds and caches real1 in h3a._VAE_CACHE
        import tempfile  # noqa: PLC0415
        with tempfile.TemporaryDirectory() as tmpdir:
            wpath = os.path.join(tmpdir, "ltx25_audio_vae.safetensors")
            Path(wpath).write_bytes(b"stub")

            lz = h3i.QFLazyVaeEngine(
                lib=fake_lib,
                weights_path=wpath,
                device_id=0,
                create_cfg={"family": "ltx25_audio"},
                is_audio=True,
            )
            try:
                with (
                    mock.patch.object(hmod.QFAudioVaeEngineHandle, "create", classmethod(_fake_create)),
                    mock.patch.object(h3i, "_estimate_vae_vram_cached", return_value=hmod._cs.ColdNeed(256 << 20, None)),
                    mock.patch.dict(sys.modules, {"comfy.model_management": fake_mm}),
                ):
                    # 1) Simulate avae.encode() -> materializes real1
                    real1 = lz.ensure()
                    self.assertIsNotNone(real1.vae)
                    self.assertTrue(lz.materialized)
                    self.assertNotIn("qf_h3_vae", sys.modules)

                    # 2) CACHE_REGISTRY ownership protocol finds real1 WITHOUT qf_h3_vae imported!
                    self.assertTrue(cr.CACHE_REGISTRY.owns_raw_handle(real1))
                    self.assertTrue(hmod._is_raw_handle_shared_in_caches(real1))

                    # 3) Simulate QuantFuncUnloadVRAM(mode="release_all") while avae is NOT in current_loaded_models
                    un.unload_quantfunc_vram(mode="release_all", target="all")

                    # Lazy wrapper retired cleanly BEFORE raw handle scan: real1 destroyed, _destroyed stays False
                    self.assertIsNone(real1.vae)
                    self.assertEqual(destroyed_ids, [0xA001])
                    self.assertFalse(lz.materialized)
                    self.assertFalse(lz._destroyed)

                    # 4) Simulate subsequent avae.decode() -> ensure() transparently rebuilds real2!
                    real2 = lz.ensure()
                    self.assertIsNot(real2, real1)
                    self.assertIsNotNone(real2.vae)
                    self.assertEqual(int(real2.vae.value), 0xA002)

                    # 5) Defense-in-depth: even if real2 is destroyed directly behind lz's back, _drop_dead_real()
                    # unbinds without poisoning _destroyed=True -> _engine_identity() stays idempotent & ensure() rebuilds!
                    real2.destroy()
                    self.assertIsNone(real2.vae)
                    self.assertEqual(lz._engine_identity(), lz._engine_identity())
                    real3 = lz.ensure()
                    self.assertIsNot(real3, real2)
                    self.assertEqual(int(real3.vae.value), 0xA003)
                    self.assertFalse(lz._destroyed)

                    # 6) Negative fail-closed arm: explicit lz.destroy() MUST poison _destroyed=True and fail closed!
                    lz.destroy()
                    self.assertTrue(lz._destroyed)
                    self.assertIsNone(lz._engine_identity())
                    self.assertIsNone(lz._engine_identity())
                    with self.assertRaisesRegex(RuntimeError, "native VAE handle has been destroyed"):
                        lz.ensure()

                # 7) Pipeline cache owns_raw_handle parity (no top-level __init__ needed)
                fake_xfm = object()
                with util_nodes._ENGINE_IDENTITY_LOCK:
                    util_nodes._PIPELINE_CACHE["_r15_test_key"] = fake_xfm
                try:
                    self.assertTrue(cr.CACHE_REGISTRY.owns_raw_handle(fake_xfm))
                    self.assertTrue(hmod._is_raw_handle_shared_in_caches(fake_xfm))
                finally:
                    with util_nodes._ENGINE_IDENTITY_LOCK:
                        util_nodes._PIPELINE_CACHE.pop("_r15_test_key", None)
                self.assertFalse(cr.CACHE_REGISTRY.owns_raw_handle(fake_xfm))
            finally:
                lz.destroy()
                with h3a._VAE_CACHE_LOCK:
                    for k in list(h3a._VAE_CACHE.keys()):
                        if h3a._VAE_CACHE.get(k) in created_handles:
                            h3a._VAE_CACHE.pop(k, None)
                            h3a._VAE_CONSUMERS.pop(k, None)
                for k, mod in saved_top.items():
                    sys.modules[k] = mod

    def test_lazy_xfm_engine_drop_dead_real_does_not_poison_destroyed(self) -> None:
        with _sm.install_comfy_stubs():
            from qf_internal.model_patchers import lazy_engine as le  # noqa: PLC0415
            from qf_internal.runtime_policy import handle as hmod  # noqa: PLC0415

            fake_lib = types.SimpleNamespace(qf_xfm_destroy=lambda _h: None)
            h1 = hmod.QFEngineHandle(fake_lib, ctypes.c_void_p(0xB001))
            h2 = hmod.QFEngineHandle(fake_lib, ctypes.c_void_p(0xB002))
            handles = iter([(h1, "ck1"), (h2, "ck2")])

            lz = le.QFLazyEngine(factory=lambda: next(handles), api_key="k_test")
            lz._apply_runtime_api_key = lambda: False
            lz._apply_runtime_lora = lambda: False

            r1 = lz.ensure()
            self.assertIs(r1, h1)
            # Externally kill r1.xfm -> _drop_dead_real must NOT set _destroyed=True
            r1.xfm = None
            lz._drop_dead_real()
            self.assertFalse(lz._destroyed)
            self.assertIsNone(lz._real)
            self.assertIsNone(lz._ckey)
            r2 = lz.ensure()
            self.assertIs(r2, h2)


class TestRefineWireExplicitZeroContract(unittest.TestCase):
    """P0 #3: On Engine >=0.0.30, explicit refine_steps==0 unconditionally forwards {'refine_steps': 0}."""

    def test_explicit_zero_unconditional_on_v030_and_legacy_preserved(self) -> None:
        from qf_internal.runtime_policy import refine_wire as rw  # noqa: PLC0415

        base = dict(
            lib=object(),
            is_real_or_versioned_fn=lambda _l: True,
            supports_v028_fn=lambda _l: True,
            supports_v030_fn=lambda _l: True,
            assert_v028_fn=lambda _l, _f: None,
            assert_v030_fn=lambda _l, _f: None,
            steps_to_pct_fn=lambda s, t: float(s) / float(max(1, t)) * 100.0,
        )

        with mock.patch.dict(os.environ, {"QF_REFINE_STEP_PCT": "", "QF_REFINE_STEP_ANCHOR": ""}, clear=False):
            # v0.0.30: explicit_steps=0 ALWAYS emits {"refine_steps": 0} even when engine_has_default_refine=False
            for has_def in (False, True):
                out = rw.build_effective_refine_wire_opts(
                    explicit_steps=0, explicit_pct=None, explicit_anc=None,
                    total_steps=8, num_steps_attr=8, sample_sigmas=None,
                    engine_has_default_refine=has_def, **base,
                )
                self.assertEqual(out, {"refine_steps": 0})
                self.assertNotIn("refine_step_pct", out)

            # Unversioned mock lib (use_native_v030=True): also unconditionally emits {"refine_steps": 0}
            out_mock = rw.build_effective_refine_wire_opts(
                explicit_steps=0, explicit_pct=None, explicit_anc=None,
                total_steps=8, num_steps_attr=8, sample_sigmas=None,
                engine_has_default_refine=False,
                **dict(base, is_real_or_versioned_fn=lambda _l: False, supports_v030_fn=lambda _l: False),
            )
            self.assertEqual(out_mock, {"refine_steps": 0})

            # Unconfigured (explicit_steps=None) still emits {} (never injects refine_steps: 0)
            out_none = rw.build_effective_refine_wire_opts(
                explicit_steps=None, explicit_pct=None, explicit_anc=None,
                total_steps=8, num_steps_attr=8, sample_sigmas=None,
                engine_has_default_refine=False, **base,
            )
            self.assertEqual(out_none, {})

            # Legacy <0.0.30 preserves old suppression gating
            legacy = dict(base, supports_v030_fn=lambda _l: False)
            out_leg_false = rw.build_effective_refine_wire_opts(
                explicit_steps=0, explicit_pct=None, explicit_anc=None,
                total_steps=8, num_steps_attr=8, sample_sigmas=None,
                engine_has_default_refine=False, **legacy,
            )
            self.assertEqual(out_leg_false, {})
            out_leg_true = rw.build_effective_refine_wire_opts(
                explicit_steps=0, explicit_pct=None, explicit_anc=None,
                total_steps=8, num_steps_attr=8, sample_sigmas=None,
                engine_has_default_refine=True, **legacy,
            )
            self.assertEqual(out_leg_true, {"refine_step_pct": 0.0})


if __name__ == "__main__":
    unittest.main()
