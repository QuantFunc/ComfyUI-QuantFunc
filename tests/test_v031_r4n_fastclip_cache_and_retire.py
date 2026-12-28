#!/usr/bin/env python3
"""v0.0.31 RC14 R4n unit + mutation tests (C01-C11):

- Fix 2 (C01/C02/C03/C09): Lazy-tiered idle-retire hysteresis policy across 6 RAM tiers,
  no-psutil Windows _qf_tel._read_host_ram_readonly() dict fallback (incl. None & 0 headroom),
  env/non-bool/legacy guards, M09 line-adjacency anchor, and zero raw ctypes imports.
- Fix 3 (C04/C05/C06/C07/C10): Post-connector cond_stage.encode_token_weights cache ("cond_etw"),
  torch.device("cuda:0") normalization, >128 MiB sub.forward zero raw .clone() & zero double-store,
  16/17 LRU + 128/256 MiB caps, soft-retire stat4 disk replacement/unlink invalidation,
  CLIP.clone() + 9-class patch/hook/wrapper/callback/injection/orphan-UUID cross-layer bypass
  (including direct sub.forward() inner holder.encode() bypass and structural vs text vision isolation),
  standalone SDClipModel, idempotent install, GC zero-refcycle, and compiled mutations.
- Fix 4 (C08/C11): cuda_warmup matmul -> conv3d -> sdpa ordering, per-phase cancellation with
  empty_cache() before thread clear, graceful missing-op degradation, SM75 FP16, and compiled mutation.
"""
from __future__ import annotations

import ast
import contextlib
import ctypes
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import time
import types
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

import qf_capi  # noqa: E402
from qf_internal.clip import comfy_adapter as _ca  # noqa: E402
from qf_internal.clip import holder as _hl  # noqa: E402
from qf_internal.clip import node as _cn  # noqa: E402
from qf_internal.introspection import telemetry as _qf_tel  # noqa: E402
from qf_internal.runtime_policy import cuda_warmup as _cw  # noqa: E402

_MIB = 1024 * 1024
_GIB = 1024**3


def _compile_mutated_fn(fn_obj, module_globals: dict, old_snippet: str, new_snippet: str, label: str):
    src = textwrap.dedent(inspect.getsource(fn_obj))
    if old_snippet not in src:
        raise AssertionError(f"mutation {label}: anchor not found in {fn_obj.__qualname__}: {old_snippet!r}")
    mut_src = src.replace(old_snippet, new_snippet, 1)
    ns: dict = {}
    exec(compile(mut_src, f"<mut:{label}>", "exec"), module_globals, ns)
    return ns[fn_obj.__name__]


def _make_clip_info(hidden: int = 16, num_layers: int = 4, est_bytes: int = 19 * _GIB) -> qf_capi.QFClipInfo:
    info = qf_capi.QFClipInfo()
    info.hidden_size = hidden
    info.num_layers = num_layers
    info.vocab_size = 256
    info.max_seq_len = 128
    info.act_dtype = qf_capi.QF_DTYPE_FP32
    info.estimated_weight_bytes = est_bytes
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    return info


class _FalsyCallable:
    """Callable whose __bool__() returns False (guards against truthiness-only patch/hook checks)."""

    def __bool__(self) -> bool:
        return False

    def __call__(self, *args, **kwargs):
        return args[0] if args else None


class _FakeStatsAndEncodeLib:
    def __init__(
        self,
        *,
        stats_obj: dict | None = None,
        raw_stats_bytes: bytes | None = None,
        hidden: int = 16,
        est_bytes: int = 19 * _GIB,
    ) -> None:
        self.stats_obj = stats_obj
        self.raw_stats_bytes = raw_stats_bytes
        self.hidden = hidden
        self.est_bytes = est_bytes
        self.create_calls = 0
        self.destroy_calls = 0
        self.encode_calls = 0
        self.unload_vram_calls = 0
        self.encode_bias = 0.0
        self.resident_bytes = 64 * _MIB
        self.track_residency = False
        self._next_h = 0x4000

    def qf_last_error(self) -> bytes:
        return b""

    def qf_clip_create(self, _path, _cfg_p, out_h_p) -> int:
        self.create_calls += 1
        self._next_h += 1
        out_h_p._obj.value = self._next_h
        return qf_capi.QF_OK

    def qf_clip_destroy(self, _handle) -> None:
        self.destroy_calls += 1
        if self.track_residency:
            self.resident_bytes = 0

    def qf_clip_resident_vram_bytes(self, _handle, out_p) -> int:
        out_p._obj.value = int(self.resident_bytes)
        return qf_capi.QF_OK

    def qf_clip_unload_vram(self, _handle, out_p) -> int:
        self.unload_vram_calls += 1
        freed = int(self.resident_bytes)
        if self.track_residency:
            self.resident_bytes = 0
        out_p._obj.value = freed
        return qf_capi.QF_OK

    def qf_clip_set_runtime_options(self, *_a) -> int:
        return qf_capi.QF_OK

    def qf_clip_get_stats(self, _handle, buf, cap, out_len_p) -> int:
        if self.raw_stats_bytes is not None:
            raw = self.raw_stats_bytes
        elif self.stats_obj is not None:
            raw = json.dumps(self.stats_obj).encode("utf-8") + b"\x00"
        else:
            return qf_capi.QF_ERR_INTERNAL
        n = min(len(raw), int(cap.value))
        ctypes.memmove(buf, raw, n)
        out_len_p._obj.value = n
        return qf_capi.QF_OK

    def qf_clip_encode(self, _handle, ep_p) -> int:
        self.encode_calls += 1
        if self.track_residency:
            self.resident_bytes = 64 * _MIB
        ep = ep_p._obj
        bsz = int(ep.batch_size)
        seq = int(ep.seq_len)
        n_floats = bsz * seq * self.hidden
        val = float(self.encode_calls) + float(self.encode_bias)
        arr = (ctypes.c_float * n_floats)(*([val] * n_floats))
        ctypes.memmove(int(ep.out_hidden_dev), arr, ctypes.sizeof(arr))
        if ep.out_pooled_dev:
            p_arr = (ctypes.c_float * (bsz * self.hidden))(*([val * 0.5] * (bsz * self.hidden)))
            ctypes.memmove(int(ep.out_pooled_dev), p_arr, ctypes.sizeof(p_arr))
        return qf_capi.QF_OK


@contextlib.contextmanager
def _patch_comfy(**submods):
    pkg = types.ModuleType("comfy")
    added = {"comfy": pkg}
    for name, mod in submods.items():
        setattr(pkg, name, mod)
        added[f"comfy.{name}"] = mod
    saved = {k: sys.modules.get(k) for k in added}
    sys.modules.update(added)
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_comfy_mp_stub():
    class _BaseModelPatcher:
        def __init__(self, model, load_device=None, offload_device=None, size=0, weight_inplace_update=False, **kw):
            del weight_inplace_update, kw
            self.model = model
            self.load_device = load_device or torch.device("cpu")
            self.offload_device = offload_device or torch.device("cpu")
            self.size = size
            self.patches = {}
            self.patches_uuid = "uuid-base-0"
            self.object_patches = {}
            self.object_patches_backup = {}
            self.weight_wrapper_patches = {}
            self.forced_hooks = None
            self.hook_patches = {}
            self.current_hooks = None
            self.hook_backup = {}
            self.callbacks = {"on_load": {}, "on_detach": {}}
            self.wrappers = {"apply": {}}
            self.injections = {}
            self.hook_mode = None
            self.model_options = {}
            self.backup = {}
            self.backup_buffers = {}
            self.pinned = set()

        def model_size(self):
            return self.size

        def eject_model(self):
            pass

        def inject_model(self):
            pass

        def model_patches_to(self, _dev):
            pass

        def unpatch_hooks(self):
            pass

        def apply_hooks(self, *_a, **_kw):
            pass

        def get_all_callbacks(self, _k):
            return []

        def clone(self):
            c = self.__class__(
                self.model,
                load_device=self.load_device,
                offload_device=self.offload_device,
                size=self.size,
                fast_holder=getattr(self, "_qf_clip_holder", None),
            )
            c.patches_uuid = self.patches_uuid
            c.hook_backup = self.hook_backup
            return c

    return types.SimpleNamespace(
        ModelPatcher=_BaseModelPatcher,
        CallbacksMP=types.SimpleNamespace(ON_DETACH="on_detach", ON_LOAD="on_load"),
    )


def _attach_test_clip(
    cond_stage: torch.nn.Module,
    lib: _FakeStatsAndEncodeLib,
    *,
    real_path: str | None,
    stat4: tuple[int, int, int, int] | None,
    est_bytes: int = 19 * _GIB,
    unload_after_encode: bool = False,
    attach_fn=None,
    load_device: Any = None,
    offload_device: Any = None,
):
    cfg_snap = {"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto", "arch_hint": 0}
    holder = _hl._FastClipHandleHolder(  # noqa: SLF001
        lib=lib,
        clip_handle=0x1001,
        info=_make_clip_info(hidden=lib.hidden, est_bytes=est_bytes),
        device_id=0,
        unload_after_encode=unload_after_encode,
        real_path=real_path,
        cfg_snapshot=cfg_snap,
        ckpt_stat4=stat4,
    )
    clip = SimpleNamespace(
        cond_stage_model=cond_stage,
        patcher=SimpleNamespace(
            load_device=load_device or torch.device("cpu"),
            offload_device=offload_device or torch.device("cpu"),
        ),
        _qf_fast_clip_holder=holder,
    )
    mp_stub = _make_comfy_mp_stub()
    pe_stub = types.SimpleNamespace(CallbacksMP=types.SimpleNamespace(ON_DETACH="on_detach", ON_LOAD="on_load"))
    utils_stub = types.SimpleNamespace(set_attr=lambda obj, k, v: setattr(obj, k, v))
    mm_stub = types.SimpleNamespace(free_memory=lambda *_a, **_kw: 0, load_models_gpu=lambda *_a, **_kw: None)
    with _patch_comfy(model_patcher=mp_stub, patcher_extension=pe_stub, utils=utils_stub, model_management=mm_stub):
        (attach_fn or _ca._attach_fast_clip_adapters)(clip, holder, {}, torch, real_path=real_path, hdr_info=None)  # noqa: SLF001
    return clip, holder


class _DummyOrigTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_layers = 4
        self.dtype = torch.float32
        self.pre_calls = 0

    def forward(self, ids, **_kw):
        return torch.zeros((1, 4, 16), dtype=torch.float32), None

    def preprocess_embed(self, embed, device=None):
        self.pre_calls += 1
        img = embed["data"]
        val = float(img.float().sum().item()) + float(self.pre_calls) * 0.0
        return torch.full((1, 2, 16), val, dtype=torch.float32), {"pre_calls": self.pre_calls}


class _SimulatedLtxSub(torch.nn.Module):
    """Simulates a 48-layer stacked TE submodule whose raw forward output exceeds 128 MiB."""

    def __init__(self, *, oversized: bool = True, raw_clone_counter: list[int] | None = None) -> None:
        super().__init__()
        self.transformer = _DummyOrigTransformer()
        self.execution_device = torch.device("cpu")
        self.dtype = torch.float32
        self.layer = "all"
        self.layer_idx = None
        self.layer_norm_hidden_state = True
        self.enable_attention_masks = False
        self.return_attention_masks = False
        self.zero_out_masked = False
        self.return_projected_pooled = False
        self.special_tokens = {"start": 1, "end": 2}
        self.min_length = 1
        self.max_length = 1024
        self.pad_left = False
        self.padding_side = "right"
        self.template_end = -1
        self.oversized = oversized
        self.raw_clone_counter = raw_clone_counter if raw_clone_counter is not None else [0]
        self.sub_calls = 0
        self.out_bias = 0.0

    def forward(self, tokens):
        self.sub_calls += 1
        prompt = tokens["prompt"] if isinstance(tokens, dict) else str(tokens)
        imgs = tokens.get("images") if isinstance(tokens, dict) else None
        vis_sum = 0.0
        if imgs:
            for im in imgs:
                vt, _ve = self.transformer.preprocess_embed(im, device=torch.device("cpu"))
                vis_sum += float(vt.sum().item())
        ids = torch.tensor([[1, 2, len(prompt) + 3]], dtype=torch.int32)
        out_h, _ = self.transformer(ids)
        self.transformer.last_token_tags = [{"prompt": prompt, "len": len(prompt)}]
        base_val = float(out_h.mean().item()) + float(len(prompt)) + vis_sum + float(self.out_bias)
        if self.oversized:
            # 360 MiB (> 128 MiB _COND_CACHE_MAX_BYTES) mimicking LTX-2.5 48-layer stack [1, 1024, 3840, 48] fp16
            raw_big = torch.empty((1, 1024, 3840, 48), dtype=torch.float16)
            raw_big[0, 0, 0, 0] = base_val
            raw_clone_counter = self.raw_clone_counter

            class _TrackedRawTensor(torch.Tensor):
                def clone(self, *args, **kwargs):
                    raw_clone_counter[0] += 1
                    return super().clone(*args, **kwargs)

            return raw_big.as_subclass(_TrackedRawTensor), torch.full((1, 16), base_val, dtype=torch.float32)
        # 8 MiB small raw hidden output (<= 128 MiB)
        small_raw = torch.full((1, 512, 4096), base_val, dtype=torch.float32)
        return small_raw, torch.full((1, 16), base_val, dtype=torch.float32)


class _SimulatedLtxCondStage(torch.nn.Module):
    def __init__(self, sub: _SimulatedLtxSub, *, proj_shape: tuple[int, ...] = (1, 64, 64)) -> None:
        super().__init__()
        self.gemma3_12b = sub
        self.execution_device = torch.device("cuda", 0)
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.layer = "all"
        self.layer_idx = None
        self.text_projection_type = "single_linear"
        self.compat_mode = False
        self.clip_name = "gemma3_12b"
        self.text_encoder_key = "ltxav"
        self.template_end = -1
        self.proj_shape = proj_shape
        self.connector_calls = 0
        self.seen_in_cond_stage_scope: list[bool] = []
        self.raise_exc: Exception | None = None
        self.extra_bias = 0.0

    def encode_token_weights(self, tokens, **_kw):
        self.connector_calls += 1
        h = getattr(self.gemma3_12b.transformer, "_holder", None)
        if h is not None:
            self.seen_in_cond_stage_scope.append(bool(h._in_cond_stage_cache()))  # noqa: SLF001
        if self.raise_exc is not None:
            raise self.raise_exc
        raw_hidden, pooled = self.gemma3_12b.forward(tokens)
        scalar = float(raw_hidden.reshape(-1)[0].item()) + float(self.extra_bias)
        projected = torch.full(self.proj_shape, scalar, dtype=torch.float32)
        return projected, pooled, {"scalar": scalar, "exec_dev": str(self.execution_device)}


class TestR4nFastClipCacheAndRetire(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_retire_env = os.environ.pop("QF_FASTCLIP_IDLE_RETIRE", None)
        self._orig_warmup_env = os.environ.pop("QF_ASYNC_TORCH_WARMUP", None)
        _cn._CLIP_CACHE.clear()
        _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

    def tearDown(self) -> None:
        _cn._CLIP_CACHE.clear()
        _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        if self._orig_retire_env is None:
            os.environ.pop("QF_FASTCLIP_IDLE_RETIRE", None)
        else:
            os.environ["QF_FASTCLIP_IDLE_RETIRE"] = self._orig_retire_env
        if self._orig_warmup_env is None:
            os.environ.pop("QF_ASYNC_TORCH_WARMUP", None)
        else:
            os.environ["QF_ASYNC_TORCH_WARMUP"] = self._orig_warmup_env

    # ------------------------------------------------------------------
    # C01: Lazy-tiered idle-retire across all 6 RAM tiers + no-psutil Windows fallback
    # ------------------------------------------------------------------
    def test_c01_lazy_tiered_idle_retire_all_ram_tiers_boundaries_and_no_psutil_fallback(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeStatsAndEncodeLib(
                stats_obj={"direct_streaming": False, "host_weight_backup_bytes": 4 * _GIB, "lazy_tiered_mode": True}
            )
            cond = torch.nn.Module()
            _clip, holder = _attach_test_clip(cond, lib, real_path=tmp.name, stat4=stat4, est_bytes=19 * _GIB)
            try:
                crit_32g = int(32 * _GIB * _hl._IDLE_RETIRE_LAZY_CRIT_FRAC)  # noqa: SLF001
                self.assertEqual(crit_32g, int(32 * _GIB * 0.10))
                tier_cases = [
                    # 8G -> crit_floor = 2G
                    (8 * _GIB, 2 * _GIB, False, "8G_exact_floor"),
                    (8 * _GIB, 2 * _GIB - 1, True, "8G_below_floor"),
                    # 16G -> crit_floor = 2G
                    (16 * _GIB, 2 * _GIB, False, "16G_exact_floor"),
                    (16 * _GIB, 2 * _GIB - 1, True, "16G_below_floor"),
                    # 32G -> crit_floor = 3.2G
                    (32 * _GIB, 11 * _GIB, False, "32G_healthy_11G"),
                    (32 * _GIB, crit_32g, False, "32G_exact_3_2G"),
                    (32 * _GIB, crit_32g - 1, True, "32G_below_3_2G"),
                    (32 * _GIB, 0, True, "32G_zero_avail"),
                    (32 * _GIB, -1, True, "32G_negative_avail"),
                    # 64G -> crit_floor = 4G
                    (64 * _GIB, 4 * _GIB, False, "64G_exact_4G"),
                    (64 * _GIB, 4 * _GIB - 1, True, "64G_below_4G"),
                    # 128G -> crit_floor = 4G
                    (128 * _GIB, 4 * _GIB, False, "128G_exact_4G"),
                    (128 * _GIB, 4 * _GIB - 1, True, "128G_below_4G"),
                    # 256G -> crit_floor = 4G
                    (256 * _GIB, 4 * _GIB, False, "256G_exact_4G"),
                    (256 * _GIB, 4 * _GIB - 1, True, "256G_below_4G"),
                ]
                for total_b, avail_b, expected, label in tier_cases:
                    with (
                        self.subTest(label=label),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(total_b, avail_b)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertEqual(holder.should_retire_on_idle_unload(), expected)

                # Double-probe failure (0, 0) -> fail-safe est >= 8 GiB
                for est_b, expected, label in (
                    (19 * _GIB, True, "unknown_19G"),
                    (8 * _GIB, True, "unknown_exact_8G"),
                    (8 * _GIB - 1, False, "unknown_below_8G"),
                    (0, False, "unknown_zero"),
                ):
                    with (
                        self.subTest(label=label),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(0, 0)),
                        mock.patch("os.path.getsize", return_value=est_b),
                    ):
                        holder.info.estimated_weight_bytes = est_b
                        self.assertEqual(holder.should_retire_on_idle_unload(), expected)
                holder.info.estimated_weight_bytes = 19 * _GIB

                # Windows no-psutil fallback via real _qf_tel._read_host_ram_readonly() dict payloads
                with mock.patch.dict(sys.modules, {"psutil": None}), mock.patch.object(_hl.sys, "platform", "win32"):
                    win_healthy = {
                        "total_bytes": 32 * _GIB,
                        "available_bytes": 11 * _GIB,
                        "commit_available_bytes": 16 * _GIB,
                        "has_commit_cap": True,
                        "effective_available_bytes": 11 * _GIB,
                        "cgroup_capped": False,
                    }
                    with (
                        mock.patch.object(_qf_tel, "_read_host_ram_readonly", return_value=win_healthy),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 11 * _GIB))  # noqa: SLF001
                        self.assertFalse(holder.should_retire_on_idle_unload())

                    # effective_available_bytes == 0 MUST be preserved (NOT shadowed by physical 11 GiB!)
                    win_zero_commit = {
                        "total_bytes": 32 * _GIB,
                        "available_bytes": 11 * _GIB,
                        "commit_available_bytes": 0,
                        "has_commit_cap": True,
                        "effective_available_bytes": 0,
                        "cgroup_capped": False,
                    }
                    with (
                        mock.patch.object(_qf_tel, "_read_host_ram_readonly", return_value=win_zero_commit),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 0))  # noqa: SLF001
                        self.assertTrue(holder.should_retire_on_idle_unload())

                    # effective_available_bytes is None -> falls back to available_bytes
                    win_eff_none = {
                        "total_bytes": 32 * _GIB,
                        "available_bytes": 11 * _GIB,
                        "effective_available_bytes": None,
                    }
                    with mock.patch.object(_qf_tel, "_read_host_ram_readonly", return_value=win_eff_none):
                        self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 11 * _GIB))  # noqa: SLF001

                    # All-None failure dict -> (0, 0) -> fail-safe True for 19 GiB
                    win_none = {
                        "total_bytes": None,
                        "available_bytes": None,
                        "effective_available_bytes": None,
                    }
                    with (
                        mock.patch.object(_qf_tel, "_read_host_ram_readonly", return_value=win_none),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertEqual(_hl._query_host_ram_bytes(), (0, 0))  # noqa: SLF001
                        self.assertTrue(holder.should_retire_on_idle_unload())

                    # Bool spoof rejected
                    with mock.patch.object(
                        _qf_tel,
                        "_read_host_ram_readonly",
                        return_value={"total_bytes": True, "effective_available_bytes": True},
                    ):
                        self.assertEqual(_hl._query_host_ram_bytes(), (0, 0))  # noqa: SLF001

                    # Negative effective_available_bytes, zero total_bytes, non-Mapping, invalid numeric string
                    for bad_payload, bad_label in (
                        ({"total_bytes": 32 * _GIB, "effective_available_bytes": -1}, "neg_eff_avail"),
                        ({"total_bytes": 0, "effective_available_bytes": 11 * _GIB}, "zero_total"),
                        (["not-a-mapping"], "list_non_mapping"),
                        (12345, "int_non_mapping"),
                        (None, "none_non_mapping"),
                        ({"total_bytes": "not-an-int", "effective_available_bytes": "oops"}, "invalid_num_str"),
                    ):
                        with (
                            self.subTest(bad_tel=bad_label),
                            mock.patch.object(_qf_tel, "_read_host_ram_readonly", return_value=bad_payload),
                        ):
                            self.assertEqual(_hl._query_host_ram_bytes(), (0, 0))  # noqa: SLF001

                # _tls_holder_scope nested re-entrancy + vision_cache_bypass_scope exception unwind
                self.assertFalse(holder._in_cond_stage_cache())  # noqa: SLF001
                with holder.cond_stage_cache_scope():
                    self.assertTrue(holder._in_cond_stage_cache())  # noqa: SLF001
                    self.assertTrue(holder._in_sub_forward_cache())  # noqa: SLF001
                    with holder.cond_stage_cache_scope():
                        self.assertTrue(holder._in_cond_stage_cache())  # noqa: SLF001
                    self.assertTrue(holder._in_cond_stage_cache(), "nested scope must remain active until outer exits")  # noqa: SLF001
                self.assertFalse(holder._in_cond_stage_cache())  # noqa: SLF001
                self.assertFalse(holder._in_sub_forward_cache())  # noqa: SLF001

                with self.assertRaises(ValueError):
                    with holder.vision_cache_bypass_scope():
                        self.assertTrue(holder._in_vision_cache_bypass())  # noqa: SLF001
                        raise ValueError("vision bypass unwind test")
                self.assertFalse(holder._in_vision_cache_bypass())  # noqa: SLF001

                # lookup_sub_forward_cache raises RuntimeError when _retire_when_idle=True (even before _closed=True)
                holder._retire_when_idle = True  # noqa: SLF001
                try:
                    with self.assertRaises(RuntimeError):
                        holder.lookup_sub_forward_cache(b"x" * 32, torch, namespace="cond_etw")
                finally:
                    holder._retire_when_idle = False  # noqa: SLF001

                # Linux /proc/meminfo fallback remains intact when psutil and _qf_tel fail
                fake_meminfo = "MemTotal:       33554432 kB\nMemAvailable:   11534336 kB\n"
                with (
                    mock.patch.dict(sys.modules, {"psutil": None}),
                    mock.patch.object(_hl.sys, "platform", "linux"),
                    mock.patch.object(_qf_tel, "_read_host_ram_readonly", side_effect=RuntimeError("boom")),
                    mock.patch("builtins.open", mock.mock_open(read_data=fake_meminfo)),
                ):
                    self.assertEqual(_hl._query_host_ram_bytes(), (32 * _GIB, 11 * _GIB))  # noqa: SLF001
            finally:
                holder.close()

    # ------------------------------------------------------------------
    # C02: Env overrides (incl. invalid), non-bool spoofs, legacy binary, busy lock, M09 anchor
    # ------------------------------------------------------------------
    def test_c02_env_overrides_non_bool_spoof_legacy_busy_and_m09_anchor(self) -> None:
        # M09 exact adjacent line anchor must remain untouched
        dedented = textwrap.dedent(inspect.getsource(_hl._FastClipHandleHolder.should_retire_on_idle_unload))  # noqa: SLF001
        self.assertIn("            return False\n    est_weight_bytes", dedented)

        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib_lazy = _FakeStatsAndEncodeLib(
                stats_obj={"direct_streaming": False, "host_weight_backup_bytes": 4 * _GIB, "lazy_tiered_mode": True}
            )
            _c1, h_lazy = _attach_test_clip(torch.nn.Module(), lib_lazy, real_path=tmp.name, stat4=stat4)
            lib_leg = _FakeStatsAndEncodeLib(
                stats_obj={"direct_streaming": False, "host_weight_backup_bytes": 4 * _GIB}
            )
            _c2, h_leg = _attach_test_clip(torch.nn.Module(), lib_leg, real_path=tmp.name, stat4=stat4)
            try:
                # Env truthy/falsy override lazy_tiered_mode unconditionally
                for env_val in ("1", "on", "true", "yes", " YES "):
                    with (
                        mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": env_val}),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(128 * _GIB, 95 * _GIB)),
                        mock.patch("os.path.getsize", return_value=2 * _GIB),
                    ):
                        self.assertTrue(h_lazy.should_retire_on_idle_unload())
                for env_val in ("0", "off", "false", "no", " OFF "):
                    with (
                        mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": env_val}),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 1 * _GIB)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertFalse(h_lazy.should_retire_on_idle_unload())
                # Invalid env values ignored -> fall back to auto policy
                for bad_env in ("maybe", "2", "auto"):
                    with (
                        mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": bad_env}),
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertFalse(h_lazy.should_retire_on_idle_unload(), f"lazy auto failed for env={bad_env}")
                        self.assertTrue(h_leg.should_retire_on_idle_unload(), f"legacy auto failed for env={bad_env}")

                # Spoofed non-bool & False lazy_tiered_mode fall back to legacy Preload policy (True on 32G/11G)
                for bad_val in (False, 1, "true", None, [True]):
                    lib_bad = _FakeStatsAndEncodeLib(
                        stats_obj={
                            "direct_streaming": False,
                            "host_weight_backup_bytes": 0,
                            "lazy_tiered_mode": bad_val,
                        }
                    )
                    _cb, h_bad = _attach_test_clip(torch.nn.Module(), lib_bad, real_path=tmp.name, stat4=stat4)
                    try:
                        with (
                            mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                            mock.patch("os.path.getsize", return_value=19 * _GIB),
                        ):
                            self.assertTrue(
                                h_bad.should_retire_on_idle_unload(),
                                f"non-True lazy_tiered_mode={bad_val!r} must NOT disable legacy retire",
                            )
                    finally:
                        h_bad.close()

                # Bad JSON / busy lock -> _probe_stats_json_nonblocking returns None -> legacy policy
                lib_json = _FakeStatsAndEncodeLib(raw_stats_bytes=b"{not-json\x00")
                _cj, h_json = _attach_test_clip(torch.nn.Module(), lib_json, real_path=tmp.name, stat4=stat4)
                try:
                    with (
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertTrue(h_json.should_retire_on_idle_unload())
                finally:
                    h_json.close()

                h_lazy._encoding_depth = 1  # noqa: SLF001
                try:
                    with (
                        mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                        mock.patch("os.path.getsize", return_value=19 * _GIB),
                    ):
                        self.assertTrue(h_lazy.should_retire_on_idle_unload())
                finally:
                    h_lazy._encoding_depth = 0  # noqa: SLF001

                # _can_reopen() == False -> always False
                h_no_reopen = _hl._FastClipHandleHolder(  # noqa: SLF001
                    lib=lib_lazy,
                    clip_handle=0x1002,
                    info=_make_clip_info(est_bytes=19 * _GIB),
                    device_id=0,
                    unload_after_encode=False,
                    real_path=None,
                    cfg_snapshot=None,
                    ckpt_stat4=None,
                )
                try:
                    with mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 1 * _GIB)):
                        self.assertFalse(h_no_reopen.should_retire_on_idle_unload())
                finally:
                    h_no_reopen.close()
            finally:
                h_lazy.close()
                h_leg.close()

    # ------------------------------------------------------------------
    # C03: Zero raw ctypes import in qf_internal/clip/
    # ------------------------------------------------------------------
    def test_c03_no_raw_ctypes_import_in_clip_package(self) -> None:
        clip_dir = _PLUGIN_ROOT / "qf_internal" / "clip"
        for py_path in sorted(clip_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "ctypes", f"raw import ctypes in {py_path}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotEqual(node.module, "ctypes", f"raw from ctypes import in {py_path}")

    # ------------------------------------------------------------------
    # C04: LTX torch.device("cuda:0") normalization, >128 MiB 0 raw .clone(),
    #      8 MiB 0 double-store, independent non-inference clones, 16/17 LRU & 128/256 MiB caps
    # ------------------------------------------------------------------
    def test_c04_post_connector_etw_cache_ltx_device_oversized_zero_clone_and_lru_bounds(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)

            # (1) Oversized >128 MiB sub.forward (360 MiB LTX-2.5 48L shape) + torch.device("cuda:0")
            raw_clones = [0]
            lib = _FakeStatsAndEncodeLib()
            sub = _SimulatedLtxSub(oversized=True, raw_clone_counter=raw_clones)
            cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 64, 64))
            clip, holder = _attach_test_clip(cond, lib, real_path=tmp.name, stat4=stat4)
            try:
                toks = {"prompt": "a cinematic mountain sunrise"}
                with torch.inference_mode():
                    p1, pool1, ex1 = cond.encode_token_weights(toks)
                    self.assertEqual(sub.sub_calls, 1)
                    self.assertEqual(cond.connector_calls, 1)
                    self.assertEqual(lib.encode_calls, 1)
                    self.assertEqual(raw_clones[0], 0, "oversized raw sub.forward output must NEVER be cloned")
                    self.assertEqual(len(holder._cond_cache), 1)  # noqa: SLF001
                    sole_key = next(iter(holder._cond_cache.keys()))  # noqa: SLF001
                    self.assertEqual(sole_key[0], "cond_etw")

                    # Run 2: same prompt + same torch.device("cuda:0") -> HIT
                    p2, pool2, ex2 = cond.encode_token_weights(toks)
                    self.assertFalse(p2.is_inference())
                    self.assertFalse(pool2.is_inference())
                    self.assertEqual(sub.sub_calls, 1)
                    self.assertEqual(cond.connector_calls, 1)
                    self.assertEqual(lib.encode_calls, 1)
                    self.assertTrue(torch.equal(p1, p2))
                    self.assertTrue(torch.equal(pool1, pool2))

                    # In-place mutation of returned clone must NOT corrupt Run 3
                    p2.zero_()
                    pool2.fill_(-999.0)
                    ex2["mutated"] = True
                    p3, pool3, ex3 = cond.encode_token_weights(toks)
                    self.assertTrue(torch.equal(p3, p1))
                    self.assertTrue(torch.equal(pool3, pool1))
                    self.assertNotIn("mutated", ex3)

                    # Switching torch.device("cuda:0") -> torch.device("cuda:1") MUST MISS
                    cond.execution_device = torch.device("cuda", 1)
                    _p4, _pool4, ex4 = cond.encode_token_weights(toks)
                    self.assertEqual(sub.sub_calls, 2)
                    self.assertEqual(cond.connector_calls, 2)
                    self.assertEqual(ex4["exec_dev"], "cuda:1")
                    # Repeat on cuda:1 -> HIT
                    cond.encode_token_weights(toks)
                    self.assertEqual(sub.sub_calls, 2)
                    self.assertEqual(cond.connector_calls, 2)
            finally:
                holder.close()

            # (2) Small 8 MiB sub.forward under encode_token_weights -> 0 double-store
            lib_s = _FakeStatsAndEncodeLib()
            sub_s = _SimulatedLtxSub(oversized=False)
            cond_s = _SimulatedLtxCondStage(sub_s, proj_shape=(1, 64, 64))
            _clip_s, holder_s = _attach_test_clip(cond_s, lib_s, real_path=tmp.name, stat4=stat4)
            try:
                cond_s.encode_token_weights({"prompt": "small 8MiB test"})
                self.assertEqual(len(holder_s._cond_cache), 1, "must NOT double-store sub_fwd + cond_etw")  # noqa: SLF001
                self.assertEqual(next(iter(holder_s._cond_cache.keys()))[0], "cond_etw")  # noqa: SLF001

                # (3) 16/17-entry LRU eviction
                holder_s.clear_caches()
                for i in range(17):
                    cond_s.encode_token_weights({"prompt": f"p_{i:02d}"})
                self.assertEqual(len(holder_s._cond_cache), _hl._COND_CACHE_MAX_ENTRIES)  # noqa: SLF001
                # Entry 0 was evicted -> re-running p_00 misses; entry 16 is retained -> hits
                before = cond_s.connector_calls
                cond_s.encode_token_weights({"prompt": "p_16"})
                self.assertEqual(cond_s.connector_calls, before)
                cond_s.encode_token_weights({"prompt": "p_00"})
                self.assertEqual(cond_s.connector_calls, before + 1)

                # (4) 128 MiB per-holder byte cap + 256 MiB global soft_unload_all_preserve_scope()
                holder_s.clear_caches()
                # Each entry ~ 48 MiB -> 3 entries would be 144 MiB > 128 MiB -> evicts oldest to <= 128 MiB
                cond_s.proj_shape = (1, 48 * _MIB // 4)
                for i in range(3):
                    cond_s.encode_token_weights({"prompt": f"big_{i}"})
                self.assertLessEqual(holder_s.cache_ram_bytes(), _hl._COND_CACHE_MAX_BYTES)  # noqa: SLF001
                self.assertEqual(len(holder_s._cond_cache), 2)  # noqa: SLF001
            finally:
                holder_s.close()

            # Global 256 MiB soft-keep cap across 3 holders (each ~100 MiB -> total 300 MiB > 256 MiB)
            holders = []
            try:
                for idx in range(3):
                    li = _FakeStatsAndEncodeLib()
                    hi = _hl._FastClipHandleHolder(  # noqa: SLF001
                        lib=li,
                        clip_handle=0x3000 + idx,
                        info=_make_clip_info(),
                        device_id=0,
                        unload_after_encode=False,
                        real_path=tmp.name,
                        cfg_snapshot={"attn_backend": "auto"},
                        ckpt_stat4=stat4,
                    )
                    # ~100 MiB entry per holder
                    big_t = torch.empty((25 * _MIB,), dtype=torch.float32)
                    dig = hi.compute_sub_forward_cache_key(("global_cap", idx), torch)
                    hi.store_sub_forward_cache(dig, (big_t, ()), torch, namespace="cond_etw")
                    holders.append(hi)
                with _hl.soft_unload_all_preserve_scope():
                    for hi in holders:
                        hi.retire_for_full_unload()
                total_kept = sum(hi.cache_ram_bytes() for hi in holders)
                self.assertLessEqual(total_kept, _hl._CLIP_CPU_CACHE_SOFT_KEEP_MAX_BYTES)  # noqa: SLF001
                self.assertGreater(total_kept, 0)
            finally:
                for hi in holders:
                    hi.close()

    # ------------------------------------------------------------------
    # C05: Soft-retire hit + stat4 disk replace/unlink invalidation + last_token_tags +
    #      _vision_cache hit on changed prompt + standalone SDClipModel + no-etw skip + idempotent + GC
    # ------------------------------------------------------------------
    def test_c05_soft_retire_stat4_disk_change_unlink_tags_vision_standalone_idempotent_gc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "clip.safetensors"
            ckpt.write_bytes(b"v1-checkpoint-payload")
            st1 = os.stat(ckpt)
            stat4_1 = (st1.st_size, st1.st_mtime_ns, st1.st_ino, st1.st_dev)

            lib = _FakeStatsAndEncodeLib()
            sub = _SimulatedLtxSub(oversized=False)
            cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 16, 16))
            clip, holder = _attach_test_clip(cond, lib, real_path=str(ckpt), stat4=stat4_1)
            try:
                img = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                toks_a = {"prompt": "alpha", "images": [{"type": "image", "data": img}]}
                toks_b = {"prompt": "beta-long", "images": [{"type": "image", "data": img}]}
                orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001

                # Populate A and B; changed prompt + same ref-image hits _vision_cache!
                cond.encode_token_weights(toks_a)
                self.assertEqual(orig_tr.pre_calls, 1)
                self.assertEqual(sub.transformer.last_token_tags, [{"prompt": "alpha", "len": 5}])

                cond.encode_token_weights(toks_b)
                self.assertEqual(cond.connector_calls, 2)
                self.assertEqual(orig_tr.pre_calls, 1, "changed prompt + same ref-image MUST hit _vision_cache")
                self.assertEqual(sub.transformer.last_token_tags, [{"prompt": "beta-long", "len": 9}])

                # Soft-retire preserving caches
                self.assertTrue(holder.retire_for_full_unload(preserve_caches=True))
                self.assertIsNone(holder.clip_handle)
                self.assertTrue(holder._retired_for_reopen)  # noqa: SLF001

                # Soft-retired HIT on same file: lib.create_calls == 0 & last_token_tags restored!
                creates_before = lib.create_calls
                encodes_before = lib.encode_calls
                cond.encode_token_weights(toks_a)
                self.assertEqual(lib.create_calls, creates_before)
                self.assertEqual(lib.encode_calls, encodes_before)
                self.assertEqual(sub.transformer.last_token_tags, [{"prompt": "alpha", "len": 5}])
                # Mutating restored tags must not pollute cache
                sub.transformer.last_token_tags.append({"dirty": True})
                cond.encode_token_weights(toks_a)
                self.assertEqual(sub.transformer.last_token_tags, [{"prompt": "alpha", "len": 5}])

                # Real disk replacement while soft-retired -> stat4 changes -> clears caches & forces MISS + reopen!
                ckpt_new = Path(td) / "clip_new.safetensors"
                ckpt_new.write_bytes(b"v2-checkpoint-payload-replaced-longer")
                os.replace(ckpt_new, ckpt)
                cond.encode_token_weights(toks_a)
                self.assertEqual(cond.connector_calls, 3, "replaced file on disk MUST miss cache")
                self.assertEqual(lib.create_calls, creates_before + 1, "miss must reopen native handle")
                self.assertEqual(orig_tr.pre_calls, 2, "stale vision cache must also be cleared on stat4 change")
                # Next call with same replaced file -> HIT
                cond.encode_token_weights(toks_a)
                self.assertEqual(cond.connector_calls, 3)

                # Retire again, then replace file and test _ensure_handle_open() directly clears stale caches
                self.assertTrue(holder.retire_for_full_unload(preserve_caches=True))
                self.assertGreater(holder.cache_ram_bytes(), 0)
                ckpt_v3 = Path(td) / "clip_v3.safetensors"
                ckpt_v3.write_bytes(b"v3-checkpoint-payload-direct-reopen-test-123456")
                os.replace(ckpt_v3, ckpt)
                holder._ensure_handle_open()  # noqa: SLF001
                self.assertEqual(holder.cache_ram_bytes(), 0, "_ensure_handle_open must clear stale caches on stat4 mismatch")

                # Independent non-masking stat4 freshness arms (each entrypoint fires FIRST on its own retired holder)
                def _make_retired_populated(tag: str):
                    p = Path(td) / f"ind_{tag}.safetensors"
                    p.write_bytes(f"v1-{tag}".encode("utf-8"))
                    s = os.stat(p)
                    s4 = (s.st_size, s.st_mtime_ns, s.st_ino, s.st_dev)
                    li = _FakeStatsAndEncodeLib()
                    su = _SimulatedLtxSub(oversized=False)
                    co = _SimulatedLtxCondStage(su, proj_shape=(1, 8, 8))
                    cl, hi = _attach_test_clip(co, li, real_path=str(p), stat4=s4)
                    tr = su.transformer._wrapped_box[0]  # noqa: SLF001
                    vk, _ = hi.compute_vision_cache_key(tr, 0, ({"type": "image", "data": img},), {}, torch)
                    hi.store_vision_cache(vk, torch.full((1, 2, 16), 3.0), torch)
                    dk = hi.compute_sub_forward_cache_key((f"sub_{tag}",), torch)
                    hi.store_sub_forward_cache(dk, (torch.full((1, 4), 2.0), ()), torch, namespace="cond_etw")
                    ids_e = torch.tensor([[1, 2, 7]], dtype=torch.int32)
                    hi.encode(input_ids_host=ids_e, torch_mod=torch)
                    self.assertTrue(hi.retire_for_full_unload(preserve_caches=True))
                    self.assertGreater(hi.cache_ram_bytes(), 0)
                    return p, cl, hi, li, tr, vk, dk, ids_e

                # Arm A: lookup_sub_forward_cache independently detects disk replace & unlink
                for action in ("replace", "unlink"):
                    p_a, _cl_a, h_a, _li_a, _tr_a, _vk_a, dk_a, _ids_a = _make_retired_populated(f"sub_{action}")
                    try:
                        if action == "replace":
                            rep = Path(td) / f"rep_sub_{action}.safetensors"
                            rep.write_bytes(b"v2-sub-replaced-longer-payload")
                            os.replace(rep, p_a)
                            exp_s4 = _hl._pc._clip_stat4_regular(str(p_a))  # noqa: SLF001
                        else:
                            p_a.unlink()
                            exp_s4 = None
                        hit_a, _ = h_a.lookup_sub_forward_cache(dk_a, torch, namespace="cond_etw")
                        self.assertFalse(hit_a, f"lookup_sub_forward_cache must miss on {action}")
                        self.assertEqual(h_a.cache_ram_bytes(), 0)
                        self.assertEqual(h_a._ckpt_stat4, exp_s4)  # noqa: SLF001
                    finally:
                        h_a.close()

                # Arm B: lookup_vision_cache independently detects disk replace & unlink
                for action in ("replace", "unlink"):
                    p_b, _cl_b, h_b, _li_b, _tr_b, vk_b, _dk_b, _ids_b = _make_retired_populated(f"vis_{action}")
                    try:
                        if action == "replace":
                            rep = Path(td) / f"rep_vis_{action}.safetensors"
                            rep.write_bytes(b"v2-vis-replaced-longer-payload")
                            os.replace(rep, p_b)
                            exp_s4 = _hl._pc._clip_stat4_regular(str(p_b))  # noqa: SLF001
                        else:
                            p_b.unlink()
                            exp_s4 = None
                        hit_b, _ = h_b.lookup_vision_cache(vk_b, torch.device("cpu"), torch)
                        self.assertFalse(hit_b, f"lookup_vision_cache must miss on {action}")
                        self.assertEqual(h_b.cache_ram_bytes(), 0)
                        self.assertEqual(h_b._ckpt_stat4, exp_s4)  # noqa: SLF001
                    finally:
                        h_b.close()

                # Arm C: compute_vision_cache_key independently detects disk replace (updates key stat4) & unlink (None)
                p_c1, _cl_c1, h_c1, _li_c1, tr_c1, _vk_c1, _dk_c1, _ids_c1 = _make_retired_populated("vkey_replace")
                try:
                    rep = Path(td) / "rep_vkey.safetensors"
                    rep.write_bytes(b"v2-vkey-replaced-longer-payload")
                    os.replace(rep, p_c1)
                    exp_s4 = _hl._pc._clip_stat4_regular(str(p_c1))  # noqa: SLF001
                    res_k = h_c1.compute_vision_cache_key(tr_c1, 0, ({"type": "image", "data": img},), {}, torch)
                    self.assertIsNotNone(res_k)
                    self.assertEqual(h_c1.cache_ram_bytes(), 0, "compute_vision_cache_key must clear stale caches on replace")
                    self.assertEqual(h_c1._ckpt_stat4, exp_s4)  # noqa: SLF001
                    self.assertEqual(res_k[0][1], exp_s4, "new vision key must embed refreshed stat4")
                finally:
                    h_c1.close()

                p_c2, _cl_c2, h_c2, _li_c2, tr_c2, _vk_c2, _dk_c2, _ids_c2 = _make_retired_populated("vkey_unlink")
                try:
                    p_c2.unlink()
                    res_k2 = h_c2.compute_vision_cache_key(tr_c2, 0, ({"type": "image", "data": img},), {}, torch)
                    self.assertIsNone(res_k2)
                    self.assertEqual(h_c2.cache_ram_bytes(), 0)
                    self.assertIsNone(h_c2._ckpt_stat4)  # noqa: SLF001
                finally:
                    h_c2.close()

                # Arm D: holder.encode() independently detects disk replace -> misses cache, reopens & re-encodes
                p_d, _cl_d, h_d, li_d, _tr_d, _vk_d, _dk_d, ids_d = _make_retired_populated("enc_replace")
                try:
                    rep = Path(td) / "rep_enc.safetensors"
                    rep.write_bytes(b"v2-enc-replaced-longer-payload")
                    os.replace(rep, p_d)
                    exp_s4 = _hl._pc._clip_stat4_regular(str(p_d))  # noqa: SLF001
                    c_pre, e_pre = li_d.create_calls, li_d.encode_calls
                    h_d.encode(input_ids_host=ids_d, torch_mod=torch)
                    self.assertEqual(li_d.create_calls, c_pre + 1, "holder.encode must reopen after disk replace")
                    self.assertEqual(li_d.encode_calls, e_pre + 1, "holder.encode must miss stale cache after disk replace")
                    self.assertEqual(h_d._ckpt_stat4, exp_s4)  # noqa: SLF001
                finally:
                    h_d.close()
            finally:
                holder.close()

            # Standalone SDClipModel (cond_stage_model itself has .transformer and .encode_token_weights)
            ckpt2 = Path(td) / "standalone.safetensors"
            ckpt2.write_bytes(b"standalone-data")
            st2 = os.stat(ckpt2)
            stat4_2 = (st2.st_size, st2.st_mtime_ns, st2.st_ino, st2.st_dev)

            class _StandaloneSDClip(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.transformer = _DummyOrigTransformer()
                    self.execution_device = torch.device("cpu")
                    self.device = torch.device("cpu")
                    self.dtype = torch.float32
                    self.etw_calls = 0
                    self.fwd_calls = 0

                def forward(self, tokens):
                    self.fwd_calls += 1
                    ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
                    h_out, _ = self.transformer(ids)
                    return h_out, None

                def encode_token_weights(self, tokens):
                    self.etw_calls += 1
                    out, _ = self.forward(tokens)
                    return out.clone(), None

            lib_st = _FakeStatsAndEncodeLib()
            sa_mod = _StandaloneSDClip()
            clip_sa, holder_sa = _attach_test_clip(sa_mod, lib_st, real_path=str(ckpt2), stat4=stat4_2)
            try:
                self.assertTrue(getattr(sa_mod, "_qf_etw_cache_installed", False))
                sa_mod.encode_token_weights("standalone prompt")
                self.assertEqual(sa_mod.etw_calls, 1)
                self.assertEqual(sa_mod.fwd_calls, 1)
                self.assertEqual(len(holder_sa._cond_cache), 1, "standalone SDClipModel must have 0 double-store")  # noqa: SLF001
                sa_mod.encode_token_weights("standalone prompt")
                self.assertEqual(sa_mod.etw_calls, 1)
                self.assertEqual(sa_mod.fwd_calls, 1)

                # Idempotent double-install keeps exact same wrapper
                wrapped_before = sa_mod.encode_token_weights
                _ca._install_cond_stage_etw_cache(sa_mod, holder_sa, [sa_mod], torch)  # noqa: SLF001
                self.assertIs(sa_mod.encode_token_weights, wrapped_before)
            finally:
                holder_sa.close()

            # cond_stage_model without encode_token_weights skips cleanly
            lib_no_etw = _FakeStatsAndEncodeLib()
            plain_mod = torch.nn.Module()
            _clip_ne, holder_ne = _attach_test_clip(plain_mod, lib_no_etw, real_path=str(ckpt2), stat4=stat4_2)
            try:
                self.assertFalse(getattr(plain_mod, "_qf_etw_cache_installed", False))
            finally:
                holder_ne.close()

            # Zero refcycles GC check: cond_stage, sub, patcher, holder all collected
            lib_gc = _FakeStatsAndEncodeLib()
            sub_gc = _SimulatedLtxSub(oversized=False)
            cond_gc = _SimulatedLtxCondStage(sub_gc, proj_shape=(1, 8, 8))
            clip_gc, holder_gc = _attach_test_clip(cond_gc, lib_gc, real_path=str(ckpt2), stat4=stat4_2)
            cond_gc.encode_token_weights({"prompt": "gc test"})
            holder_gc.close()
            r_cond = weakref.ref(cond_gc)
            r_sub = weakref.ref(sub_gc)
            r_patcher = weakref.ref(clip_gc.patcher)
            r_holder = weakref.ref(holder_gc)
            del clip_gc, cond_gc, sub_gc, holder_gc
            gc.collect()
            self.assertIsNone(r_cond(), "cond_stage_model leaked reference cycle")
            self.assertIsNone(r_sub(), "sub leaked reference cycle")
            self.assertIsNone(r_patcher(), "patcher leaked reference cycle")
            self.assertIsNone(r_holder(), "holder leaked reference cycle")

    # ------------------------------------------------------------------
    # C06: CLIP.clone() + 9 patch classes + direct sub.forward bypass + vision isolation +
    #      orphan UUID + all attrs + CUDA/unhashable + exception unwind + >128MiB + close()
    # ------------------------------------------------------------------
    def test_c06_clone_9_patch_classes_direct_sub_bypass_vision_isolation_and_all_attrs(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeStatsAndEncodeLib()
            sub = _SimulatedLtxSub(oversized=False)
            cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 8, 8))
            clip, holder = _attach_test_clip(cond, lib, real_path=tmp.name, stat4=stat4)
            try:
                orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001
                img = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                toks = {"prompt": "base prompt", "images": [{"type": "image", "data": img}]}

                # (1) Clean nested empty dicts (CallbacksMP / WrappersMP init shape) + matching UUID stay CACHED
                clip.patcher.callbacks = {"on_load": {}, "on_detach": {"k": []}}
                clip.patcher.wrappers = {"apply": {}, "outer": {"k": []}}
                clip.patcher.injections = {"k": []}
                cond.current_weight_patches_uuid = clip.patcher.patches_uuid
                base_out, _, _ = cond.encode_token_weights(toks)
                base_scalar = float(base_out.reshape(-1)[0].item())
                self.assertEqual(cond.connector_calls, 1)
                self.assertEqual(orig_tr.pre_calls, 1)
                # Second call hits cleanly
                out2, _, _ = cond.encode_token_weights(toks)
                self.assertEqual(cond.connector_calls, 1)
                self.assertTrue(torch.equal(out2, base_out))

                # (2) CLIP.clone() registered in _attached_patchers & 9+ patch classes bypass ALL 3 cond layers
                p_clone = clip.patcher.clone()
                self.assertIn(p_clone, holder._attached_patchers)  # noqa: SLF001
                falsy_cb = _FalsyCallable()

                # Text/callback patch classes: bypass all 3 conditioning layers; pure callbacks preserve _vision_cache!
                text_patch_cases = [
                    ("patches", {"attn.q": [(1.0,)]}, False),
                    ("weight_wrapper_patches", {"attn.q": [falsy_cb]}, False),
                    ("callbacks", {"on_load": {"k": [falsy_cb]}}, True),
                ]
                for attr_name, val, expect_vis_preserved in text_patch_cases:
                    with self.subTest(patch_kind=attr_name):
                        prev_val = getattr(p_clone, attr_name)
                        # Clear cur_uuid for patches/weight_wrapper_patches to avoid weight-UUID structural trigger
                        prev_uuid = getattr(cond, "current_weight_patches_uuid", None)
                        if attr_name in ("patches", "weight_wrapper_patches"):
                            cond.current_weight_patches_uuid = None
                        else:
                            cond.current_weight_patches_uuid = p_clone.patches_uuid
                        setattr(p_clone, attr_name, val)
                        cond.extra_bias = 500.0
                        try:
                            c_before = cond.connector_calls
                            e_before = lib.encode_calls
                            v_before = orig_tr.pre_calls
                            patched_out, _, _ = cond.encode_token_weights(toks)
                            self.assertEqual(cond.connector_calls, c_before + 1, f"{attr_name} must bypass cond_etw")
                            self.assertEqual(lib.encode_calls, e_before + 1, f"{attr_name} must bypass inner holder.encode")
                            self.assertNotAlmostEqual(float(patched_out.reshape(-1)[0].item()), base_scalar)
                            if expect_vis_preserved:
                                self.assertEqual(
                                    orig_tr.pre_calls, v_before, f"pure {attr_name} must preserve _vision_cache"
                                )
                        finally:
                            setattr(p_clone, attr_name, prev_val)
                            cond.current_weight_patches_uuid = prev_uuid
                            cond.extra_bias = 0.0
                        # Base cache must NOT have been poisoned by patched output!
                        c_chk = cond.connector_calls
                        clean_out, _, _ = cond.encode_token_weights(toks)
                        self.assertEqual(cond.connector_calls, c_chk, "base cache must still hit after clone unpatch")
                        self.assertAlmostEqual(float(clean_out.reshape(-1)[0].item()), base_scalar)

                # Structural & hook patch classes: bypass ALL 3 conditioning layers AND _vision_cache (0 base poisoning)!
                vis_cache_entries_before = len(holder._vision_cache)  # noqa: SLF001
                structural_cases = [
                    ("object_patches_none", "object_patches", {"text_embedding_projection.bias": None}),
                    ("object_patches_falsy", "object_patches", {"k": falsy_cb}),
                    ("object_patches_backup_residual", "object_patches_backup", {"text_embedding_projection.bias": 1}),
                    ("forced_hooks_falsy", "forced_hooks", [falsy_cb]),
                    ("hook_patches_falsy", "hook_patches", {"h": falsy_cb}),
                    ("current_hooks_active", "current_hooks", [object()]),
                    ("hook_backup_residual", "hook_backup", {"visual.proj.weight": 1}),
                    ("wrappers_nested_falsy", "wrappers", {"apply": {"k": [falsy_cb]}}),
                    ("injections_nested_falsy", "injections", {"inj": [falsy_cb]}),
                ]
                for label, attr_name, val in structural_cases:
                    with self.subTest(structural_kind=label):
                        prev_val = getattr(p_clone, attr_name)
                        if attr_name == "hook_backup":
                            p_clone.hook_backup.update(val)
                        else:
                            setattr(p_clone, attr_name, val)
                        cond.extra_bias = 900.0
                        try:
                            c_before = cond.connector_calls
                            e_before = lib.encode_calls
                            v_before = orig_tr.pre_calls
                            patched_out, _, _ = cond.encode_token_weights(toks)
                            self.assertEqual(cond.connector_calls, c_before + 1)
                            self.assertEqual(lib.encode_calls, e_before + 1)
                            self.assertEqual(
                                orig_tr.pre_calls, v_before + 1, f"structural/hook {label} MUST bypass _vision_cache"
                            )
                            self.assertEqual(
                                len(holder._vision_cache),  # noqa: SLF001
                                vis_cache_entries_before,
                                f"structural/hook {label} must NOT write into base _vision_cache",
                            )
                            self.assertNotAlmostEqual(float(patched_out.reshape(-1)[0].item()), base_scalar)
                        finally:
                            if attr_name == "hook_backup":
                                p_clone.hook_backup.clear()
                            else:
                                setattr(p_clone, attr_name, prev_val)
                            cond.extra_bias = 0.0
                        # Base cond & vision caches still unpoisoned and hit cleanly
                        c_chk = cond.connector_calls
                        clean_out, _, _ = cond.encode_token_weights(toks)
                        self.assertEqual(cond.connector_calls, c_chk)
                        self.assertAlmostEqual(float(clean_out.reshape(-1)[0].item()), base_scalar)

                # (2b) Clone GC residual shared hook_backup -> still blocks cond + vision until cleared!
                p_hk_clone = clip.patcher.clone()
                p_hk_clone.hook_backup["visual.encoder.weight"] = 42
                del p_hk_clone
                gc.collect()
                try:
                    c_before = cond.connector_calls
                    v_before = orig_tr.pre_calls
                    cond.encode_token_weights(toks)
                    self.assertEqual(cond.connector_calls, c_before + 1, "clone-GC residual hook_backup must bypass cond_etw")
                    self.assertEqual(orig_tr.pre_calls, v_before + 1, "clone-GC residual hook_backup must bypass _vision_cache")
                finally:
                    clip.patcher.hook_backup.clear()

                # (3) Orphaned current_weight_patches_uuid after patched clone GC'd -> fail-closed (cond + vision)
                p_orphan = clip.patcher.clone()
                p_orphan.patches_uuid = "uuid-orphan-gc"
                cond.current_weight_patches_uuid = "uuid-orphan-gc"
                del p_orphan
                gc.collect()
                c_before = cond.connector_calls
                v_before = orig_tr.pre_calls
                cond.encode_token_weights(toks)
                self.assertEqual(cond.connector_calls, c_before + 1, "orphan UUID must bypass cond_etw")
                self.assertEqual(orig_tr.pre_calls, v_before + 1, "orphan UUID must bypass _vision_cache")
                cond.current_weight_patches_uuid = clip.patcher.patches_uuid

                # Empty _attached_patchers -> fail-closed (True, True)
                self.assertEqual(_ca._inspect_clip_patch_state(SimpleNamespace(_attached_patchers=weakref.WeakSet()), cond), (True, True))  # noqa: SLF001

                # (4) Pre-populated "sub_fwd" + holder.encode() direct sub.forward() bypass under forced_hooks & object_patches
                toks_sub = {"prompt": "direct sub prompt", "images": [{"type": "image", "data": img}]}
                sub_base_out, _ = sub.forward(toks_sub)  # populates "sub_fwd"
                sub_calls_after_pop = sub.sub_calls
                sub_hit_out, _ = sub.forward(toks_sub)  # verify clean "sub_fwd" hit
                self.assertEqual(sub.sub_calls, sub_calls_after_pop, "clean direct sub.forward must hit sub_fwd cache")
                self.assertTrue(torch.equal(sub_hit_out, sub_base_out))

                # Also pre-populate direct holder.encode() cache for the exact token ids sub.forward() produces
                ids_direct = torch.tensor([[1, 2, len("direct sub prompt") + 3]], dtype=torch.int32)
                holder.encode(input_ids_host=ids_direct, torch_mod=torch)
                cache_entries_before = len(holder._cond_cache)  # noqa: SLF001
                for direct_attr, direct_val in (
                    ("forced_hooks", [falsy_cb]),
                    ("object_patches", {"visual.proj.bias": None}),
                ):
                    with self.subTest(direct_sub_patch=direct_attr):
                        prev_d = getattr(clip.patcher, direct_attr)
                        setattr(clip.patcher, direct_attr, direct_val)
                        sub.out_bias = 333.0
                        try:
                            s_before = sub.sub_calls
                            e_before = lib.encode_calls
                            v_before = orig_tr.pre_calls
                            sub.forward(toks_sub)
                            sub.forward(toks_sub)
                            self.assertEqual(sub.sub_calls, s_before + 2, f"direct sub.forward ({direct_attr}) must bypass sub_fwd cache")
                            self.assertEqual(lib.encode_calls, e_before + 2, f"direct sub.forward ({direct_attr}) must bypass holder.encode cache on repeat")
                            self.assertEqual(len(holder._cond_cache), cache_entries_before, "direct patched sub.forward must NOT write cache")  # noqa: SLF001
                            self.assertEqual(orig_tr.pre_calls, v_before + 2, f"direct sub.forward ({direct_attr}) must bypass _vision_cache")
                        finally:
                            setattr(clip.patcher, direct_attr, prev_d)
                            sub.out_bias = 0.0
                # Unpatched direct sub.forward still hits unpoisoned base "sub_fwd"
                s_chk = sub.sub_calls
                sub_clean_out, _ = sub.forward(toks_sub)
                self.assertEqual(sub.sub_calls, s_chk)
                self.assertTrue(torch.equal(sub_clean_out, sub_base_out))

                # (5) Every cond_stage attribute & every sub attribute + attn/sparse causes MISS
                del p_clone
                gc.collect()
                toks_plain = {"prompt": "attr sweep"}
                cond.encode_token_weights(toks_plain)
                cond_attr_mutations = [
                    ("execution_device", torch.device("cuda", 1)),
                    ("dtype", torch.bfloat16),
                    ("layer", "hidden"),
                    ("layer_idx", -2),
                    ("text_projection_type", "dual_linear"),
                    ("compat_mode", True),
                    ("clip_name", "gemma3_other"),
                    ("text_encoder_key", "other_te"),
                    ("template_end", 42),
                ]
                for attr_name, new_val in cond_attr_mutations:
                    with self.subTest(cond_attr=attr_name):
                        old_val = getattr(cond, attr_name)
                        setattr(cond, attr_name, new_val)
                        c_before = cond.connector_calls
                        try:
                            cond.encode_token_weights(toks_plain)
                            self.assertEqual(cond.connector_calls, c_before + 1, f"cond.{attr_name} change must MISS")
                        finally:
                            setattr(cond, attr_name, old_val)

                sub_attr_mutations = [
                    ("execution_device", torch.device("cuda", 0)),
                    ("dtype", torch.float16),
                    ("layer", "penultimate"),
                    ("layer_idx", -3),
                    ("layer_norm_hidden_state", False),
                    ("enable_attention_masks", True),
                    ("return_attention_masks", True),
                    ("zero_out_masked", True),
                    ("return_projected_pooled", True),
                    ("special_tokens", {"start": 9, "end": 10}),
                    ("min_length", 16),
                    ("max_length", 512),
                    ("pad_left", True),
                    ("padding_side", "left"),
                    ("template_end", 7),
                ]
                for attr_name, new_val in sub_attr_mutations:
                    with self.subTest(sub_attr=attr_name):
                        old_val = getattr(sub, attr_name)
                        setattr(sub, attr_name, new_val)
                        c_before = cond.connector_calls
                        # Keep execution_device test 100% CPU-safe (never allocate on local GPU)
                        ctx = (
                            mock.patch.object(
                                holder,
                                "encode",
                                return_value=(torch.ones((1, 4, 16), dtype=torch.float32), None, None),
                            )
                            if attr_name == "execution_device"
                            else contextlib.nullcontext()
                        )
                        try:
                            with ctx:
                                cond.encode_token_weights(toks_plain)
                            self.assertEqual(cond.connector_calls, c_before + 1, f"sub.{attr_name} change must MISS")
                        finally:
                            setattr(sub, attr_name, old_val)

                for h_attr, new_val in (
                    ("unload_after_encode", True),
                    ("_attn_mode", qf_capi.QF_CLIP_ATTN_INT8),
                    ("_sparse_mode", qf_capi.QF_CLIP_SPARSE_BALANCED),
                ):
                    with self.subTest(holder_attr=h_attr):
                        old_val = getattr(holder, h_attr)
                        setattr(holder, h_attr, new_val)
                        c_before = cond.connector_calls
                        try:
                            cond.encode_token_weights(toks_plain)
                            self.assertEqual(cond.connector_calls, c_before + 1, f"holder.{h_attr} change must MISS")
                        finally:
                            setattr(holder, h_attr, old_val)

                # (6) CUDA tensor & unhashable arg -> etw_digest is None, 0 D2H, does NOT enter cond_stage_cache_scope
                class _NoD2HCudaTensor(torch.Tensor):
                    @property
                    def is_cuda(self):
                        return True

                    def to(self, *a, **kw):
                        raise AssertionError("forbidden D2H copy during etw cache hashing")

                fake_cuda = torch.zeros((2, 2)).as_subclass(_NoD2HCudaTensor)
                cond.seen_in_cond_stage_scope.clear()
                c_before = cond.connector_calls
                cond.encode_token_weights({"prompt": "cuda_arg", "extra": fake_cuda})
                cond.encode_token_weights({"prompt": "unhashable_arg", "extra": object()})
                self.assertEqual(cond.connector_calls, c_before + 2)
                self.assertEqual(cond.seen_in_cond_stage_scope, [False, False], "etw_digest is None must NOT enter cond_stage_cache_scope")

                # (7) Exception on miss cleanly unwinds cond_stage_cache_scope
                cond.raise_exc = ValueError("connector boom")
                try:
                    with self.assertRaises(ValueError):
                        cond.encode_token_weights({"prompt": "boom_prompt"})
                    self.assertFalse(holder._in_cond_stage_cache())  # noqa: SLF001
                    self.assertFalse(holder._in_sub_forward_cache())  # noqa: SLF001
                finally:
                    cond.raise_exc = None

                # (8) Post-connector output > 128 MiB dropped cleanly
                holder.clear_caches()
                cond.proj_shape = (1, 33 * _MIB)  # 132 MiB float32 > 128 MiB
                cond.encode_token_weights({"prompt": "oversized_post"})
                self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001
                cond.proj_shape = (1, 8, 8)

                # (9) holder.close() causes subsequent encode_token_weights to raise RuntimeError
                holder.close()
                with self.assertRaises(RuntimeError):
                    cond.encode_token_weights(toks_plain)
            finally:
                holder.close()

    # ------------------------------------------------------------------
    # C08 & C11: cuda_warmup matmul -> conv3d -> sdpa order, per-stage cancel + empty_cache(),
    #            missing-op graceful degradation, SM75 FP16, 6 guards, and M-C3 mutation
    # ------------------------------------------------------------------
    def test_c08_c11_cuda_warmup_matmul_first_cancel_degradation_and_mutation(self) -> None:
        def _run_warmup(
            *,
            cancel_after: str | None = None,
            omit_op: str | None = None,
            sm_cap: tuple[int, int] = (7, 5),
            sched_fn=_cw.schedule_async_torch_cuda_warmup,
        ) -> tuple[list[tuple], bool, bool]:
            _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
            op_log: list[tuple] = []
            empty_saw_thread_set = [False]

            class _FakeStream:
                def __init__(self, device=None):
                    op_log.append(("stream_init", device))

                def synchronize(self):
                    op_log.append(("stream_sync", True))

            @contextlib.contextmanager
            def _dev_cm(d):
                yield d

            @contextlib.contextmanager
            def _stream_cm(s):
                yield s

            def _maybe_cancel(tag: str):
                if cancel_after == tag:
                    with _cw._TORCH_WARMUP_LOCK:  # noqa: SLF001
                        st = _cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                        if st is not None:
                            st["cancel_ev"].set()

            def _matmul(a, b):
                op_log.append(("matmul", (a.shape, a.dtype)))
                _maybe_cancel("matmul")
                return a

            def _conv3d(x, w):
                op_log.append(("conv3d", (x.shape, w.shape, x.dtype)))
                _maybe_cancel("conv3d")
                return x

            def _sdpa(q, k, v):
                op_log.append(("sdpa", (q.shape, q.dtype)))
                _maybe_cancel("sdpa")
                return q

            def _empty():
                with _cw._TORCH_WARMUP_LOCK:  # noqa: SLF001
                    cur = _cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                    empty_saw_thread_set[0] = bool(cur is not None and cur.get("thread") is not None)
                op_log.append(("empty_cache", True))

            nn_f = SimpleNamespace(
                conv3d=None if omit_op == "conv3d" else _conv3d,
                scaled_dot_product_attention=None if omit_op == "sdpa" else _sdpa,
            )
            fake_torch = SimpleNamespace(
                bfloat16="bf16",
                float16="fp16",
                float32="fp32",
                device=lambda kind, idx: (kind, idx),
                zeros=lambda shape, device=None, dtype=None: SimpleNamespace(shape=shape, device=device, dtype=dtype),
                matmul=None if omit_op == "matmul" else _matmul,
                nn=SimpleNamespace(functional=nn_f),
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    is_initialized=lambda: True,
                    device=_dev_cm,
                    is_current_stream_capturing=lambda: False,
                    mem_get_info=lambda _d: (80 << 30, 96 << 30),
                    get_device_capability=lambda _d: sm_cap,
                    Stream=_FakeStream,
                    stream=_stream_cm,
                    synchronize=lambda _d: op_log.append(("default_sync", _d)),
                    empty_cache=_empty,
                ),
            )
            self.assertTrue(sched_fn(0, fake_torch))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = _cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                if st is not None and st.get("finished"):
                    break
                time.sleep(0.005)
            st_final = _cw._TORCH_WARMUP_CACHE.get(0, {})  # noqa: SLF001
            self.assertTrue(st_final.get("finished"))
            return op_log, bool(st_final.get("done")), empty_saw_thread_set[0]

        # (1) Normal order: matmul < conv3d < sdpa + SM75 FP16 + empty_cache before thread clear
        op_log, done, saw_th = _run_warmup(sm_cap=(7, 5))
        self.assertTrue(done)
        self.assertTrue(saw_th)
        names = [n for n, _ in op_log]
        self.assertLess(names.index("matmul"), names.index("conv3d"))
        self.assertLess(names.index("conv3d"), names.index("sdpa"))
        self.assertIn(("matmul", ((16, 16), "fp16")), op_log)
        self.assertIn(("conv3d", ((1, 4, 2, 4, 4), (4, 4, 1, 1, 1), "fp16")), op_log)
        self.assertIn(("sdpa", ((1, 1, 8, 16), "fp16")), op_log)

        # (2) Cancel after matmul -> skips conv3d & sdpa, STILL syncs stream BEFORE empty_cache() (GPU quiescence)!
        log_c1, done_c1, saw_c1 = _run_warmup(cancel_after="matmul")
        names_c1 = [n for n, _ in log_c1]
        self.assertFalse(done_c1)
        self.assertIn("matmul", names_c1)
        self.assertNotIn("conv3d", names_c1)
        self.assertNotIn("sdpa", names_c1)
        self.assertIn("stream_sync", names_c1)
        self.assertIn("empty_cache", names_c1)
        self.assertLess(names_c1.index("stream_sync"), names_c1.index("empty_cache"))
        self.assertTrue(saw_c1)

        # (3) Cancel after conv3d -> skips sdpa, STILL syncs stream BEFORE empty_cache()
        log_c2, done_c2, saw_c2 = _run_warmup(cancel_after="conv3d")
        names_c2 = [n for n, _ in log_c2]
        self.assertFalse(done_c2)
        self.assertIn("matmul", names_c2)
        self.assertIn("conv3d", names_c2)
        self.assertNotIn("sdpa", names_c2)
        self.assertIn("stream_sync", names_c2)
        self.assertIn("empty_cache", names_c2)
        self.assertLess(names_c2.index("stream_sync"), names_c2.index("empty_cache"))
        self.assertTrue(saw_c2)

        # (4) Cancel after sdpa (before normal ws.synchronize()) -> STILL syncs stream BEFORE empty_cache()
        log_c3, done_c3, saw_c3 = _run_warmup(cancel_after="sdpa")
        names_c3 = [n for n, _ in log_c3]
        self.assertFalse(done_c3)
        self.assertIn("sdpa", names_c3)
        self.assertIn("stream_sync", names_c3)
        self.assertIn("empty_cache", names_c3)
        self.assertLess(names_c3.index("stream_sync"), names_c3.index("empty_cache"))
        self.assertTrue(saw_c3)

        # (5) Graceful degradation when any single op is missing
        for missing, expected_present in (
            ("matmul", ("conv3d", "sdpa")),
            ("conv3d", ("matmul", "sdpa")),
            ("sdpa", ("matmul", "conv3d")),
        ):
            with self.subTest(omit_op=missing):
                log_m, done_m, _ = _run_warmup(omit_op=missing, sm_cap=(8, 9))
                names_m = [n for n, _ in log_m]
                self.assertTrue(done_m)
                self.assertNotIn(missing, names_m)
                for p in expected_present:
                    self.assertIn(p, names_m)

        # (5b) All 6 fail-closed guards remain intact after matmul-first reorder
        def _mk_guard_torch(*, avail=True, init=True, cap=False, mem=(80 << 30, 96 << 30)):
            return SimpleNamespace(
                bfloat16="bf16",
                float16="fp16",
                float32="fp32",
                device=lambda k, i: (k, i),
                zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
                matmul=lambda a, b: a,
                cuda=SimpleNamespace(
                    is_available=lambda: avail,
                    is_initialized=lambda: init,
                    is_current_stream_capturing=lambda: cap,
                    mem_get_info=lambda _d: mem,
                    empty_cache=lambda: None,
                ),
            )

        _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        with mock.patch.object(_cw.sys, "is_finalizing", return_value=True):
            self.assertFalse(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch()))
        with mock.patch.dict(os.environ, {"QF_ASYNC_TORCH_WARMUP": "0"}):
            self.assertFalse(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch()))
        self.assertFalse(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch(init=False)))
        self.assertFalse(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch(cap=True)))
        self.assertFalse(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch(mem=(10 << 30, 12 << 30))))
        self.assertTrue(_cw.schedule_async_torch_cuda_warmup(0, _mk_guard_torch(mem=(20 << 30, 24 << 30))))
        _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        # (6) C11 / M-C3 compiled mutation: swapping conv3d back before matmul MUST turn RED!
        matmul_block = (
            "                        matmul_fn = getattr(tmod, \"matmul\", None)\n"
            "                        if callable(matmul_fn):\n"
            "                            touched_cuda = True\n"
            "                            md = _TORCH_WARMUP_MATMUL_DIM\n"
            "                            a = tmod.zeros((md, md), device=dev, dtype=dt)\n"
            "                            b = tmod.zeros((md, md), device=dev, dtype=dt)\n"
            "                            c = matmul_fn(a, b)\n"
            "                            del a, b, c\n"
            "                        if my_cancel.is_set():\n"
            "                            return\n"
            "                        if nn_f is not None and callable(getattr(nn_f, \"conv3d\", None)):\n"
            "                            touched_cuda = True\n"
            "                            ch = _TORCH_WARMUP_CONV3D_CH\n"
            "                            x3 = tmod.zeros(\n"
            "                                (1, ch, _TORCH_WARMUP_CONV3D_T, _TORCH_WARMUP_CONV3D_HW, _TORCH_WARMUP_CONV3D_HW),\n"
            "                                device=dev,\n"
            "                                dtype=dt,\n"
            "                            )\n"
            "                            w3 = tmod.zeros((ch, ch, 1, 1, 1), device=dev, dtype=dt)\n"
            "                            y3 = nn_f.conv3d(x3, w3)\n"
            "                            del x3, w3, y3"
        )
        swapped_block = (
            "                        if nn_f is not None and callable(getattr(nn_f, \"conv3d\", None)):\n"
            "                            touched_cuda = True\n"
            "                            ch = _TORCH_WARMUP_CONV3D_CH\n"
            "                            x3 = tmod.zeros(\n"
            "                                (1, ch, _TORCH_WARMUP_CONV3D_T, _TORCH_WARMUP_CONV3D_HW, _TORCH_WARMUP_CONV3D_HW),\n"
            "                                device=dev,\n"
            "                                dtype=dt,\n"
            "                            )\n"
            "                            w3 = tmod.zeros((ch, ch, 1, 1, 1), device=dev, dtype=dt)\n"
            "                            y3 = nn_f.conv3d(x3, w3)\n"
            "                            del x3, w3, y3\n"
            "                        if my_cancel.is_set():\n"
            "                            return\n"
            "                        matmul_fn = getattr(tmod, \"matmul\", None)\n"
            "                        if callable(matmul_fn):\n"
            "                            touched_cuda = True\n"
            "                            md = _TORCH_WARMUP_MATMUL_DIM\n"
            "                            a = tmod.zeros((md, md), device=dev, dtype=dt)\n"
            "                            b = tmod.zeros((md, md), device=dev, dtype=dt)\n"
            "                            c = matmul_fn(a, b)\n"
            "                            del a, b, c"
        )
        mut_sched = _compile_mutated_fn(
            _cw.schedule_async_torch_cuda_warmup,
            _cw.__dict__,
            matmul_block,
            swapped_block,
            "c11_swap_conv3d_before_matmul",
        )
        # Note: _compile_mutated_fn dedents schedule_async_torch_cuda_warmup (4-space outer body)
        log_mut, _done_mut, _ = _run_warmup(sched_fn=mut_sched)
        names_mut = [n for n, _ in log_mut]
        with self.assertRaises(AssertionError):
            self.assertLess(names_mut.index("matmul"), names_mut.index("conv3d"))

    # ------------------------------------------------------------------
    # C09: Compiled mutations M-C1 (a) is True -> bool, (b) drop 4 GiB cap, (c) drop 2 GiB floor
    # ------------------------------------------------------------------
    def test_c09_mutations_lazy_retire_policy(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib_spoof = _FakeStatsAndEncodeLib(stats_obj={"lazy_tiered_mode": 1})
            _cs, h_spoof = _attach_test_clip(torch.nn.Module(), lib_spoof, real_path=tmp.name, stat4=stat4)
            lib_lazy = _FakeStatsAndEncodeLib(stats_obj={"lazy_tiered_mode": True})
            _cl, h_lazy = _attach_test_clip(torch.nn.Module(), lib_lazy, real_path=tmp.name, stat4=stat4)
            try:
                # (a) Mutating `is True` to `bool(...)` lets spoofed int 1 bypass legacy retire
                mut_bool = _compile_mutated_fn(
                    _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                    _hl.__dict__,
                    'stats_obj.get("lazy_tiered_mode") is True',
                    'bool(stats_obj.get("lazy_tiered_mode"))',
                    "c09a_lazy_bool_spoof",
                )
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * _GIB, 11 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertTrue(h_spoof.should_retire_on_idle_unload())
                    with self.assertRaises(AssertionError):
                        self.assertTrue(mut_bool(h_spoof))

                # (b) Dropping 4 GiB max cap causes (256G, 5G) to wrongly retire (25.6G > 5G)
                mut_no_max = _compile_mutated_fn(
                    _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                    _hl.__dict__,
                    "_IDLE_RETIRE_LAZY_CRIT_MAX_BYTES",
                    "total_ram",
                    "c09b_drop_max_4g_cap",
                )
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(256 * _GIB, 5 * _GIB)),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertFalse(h_lazy.should_retire_on_idle_unload())
                    with self.assertRaises(AssertionError):
                        self.assertFalse(mut_no_max(h_lazy))

                # (c) Dropping 2 GiB min floor causes (8G, 1.5G) to wrongly stay alive (0.8G < 1.5G)
                mut_no_min = _compile_mutated_fn(
                    _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                    _hl.__dict__,
                    "_IDLE_RETIRE_LAZY_CRIT_MIN_BYTES",
                    "0",
                    "c09c_drop_min_2g_floor",
                )
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(8 * _GIB, int(1.5 * _GIB))),
                    mock.patch("os.path.getsize", return_value=19 * _GIB),
                ):
                    self.assertTrue(h_lazy.should_retire_on_idle_unload())
                    with self.assertRaises(AssertionError):
                        self.assertTrue(mut_no_min(h_lazy))
            finally:
                h_spoof.close()
                h_lazy.close()

    # ------------------------------------------------------------------
    # C10 (a-e): Compiled mutations M-C2 for etw cache, clone patch, scope, stat4, execution_device
    # ------------------------------------------------------------------
    def test_c10_mutations_etw_cache_clone_scope_stat4_and_device(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "mut.safetensors"
            ckpt.write_bytes(b"mut-v1")
            st1 = os.stat(ckpt)
            stat4_1 = (st1.st_size, st1.st_mtime_ns, st1.st_ino, st1.st_dev)

            # (a) Drop sub_meta tuple in _install_cond_stage_etw_cache -> sub.layer_idx change returns stale hit
            mut_drop_sub_meta = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                "tuple(_sub_cache_meta_tuple(s, idx) for idx, s in enumerate(live_subs)),",
                "(),",
                "c10a_drop_sub_meta",
            )
            lib_a = _FakeStatsAndEncodeLib()
            sub_a = _SimulatedLtxSub(oversized=False)
            cond_a = _SimulatedLtxCondStage(sub_a, proj_shape=(1, 8, 8))
            _ca_clip, h_a = _attach_test_clip(cond_a, lib_a, real_path=str(ckpt), stat4=stat4_1)
            try:
                # Re-install mutated wrapper on fresh cond_stage
                cond_a._qf_etw_cache_installed = False  # noqa: SLF001
                cond_a.encode_token_weights = types.MethodType(_SimulatedLtxCondStage.encode_token_weights, cond_a)
                mut_drop_sub_meta(cond_a, h_a, [sub_a], torch)
                cond_a.encode_token_weights({"prompt": "m10a"})
                sub_a.layer_idx = -4
                cond_a.encode_token_weights({"prompt": "m10a"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(cond_a.connector_calls, 2)
            finally:
                h_a.close()

            # (b1) Drop _inspect_clip_patch_state bypass in _install_cond_stage_etw_cache -> patched clone hits stale base cache
            mut_drop_patch = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                "if any_patch:",
                "if False:",
                "c10b1_drop_patch_bypass",
            )
            lib_b1 = _FakeStatsAndEncodeLib()
            sub_b1 = _SimulatedLtxSub(oversized=False)
            cond_b1 = _SimulatedLtxCondStage(sub_b1, proj_shape=(1, 8, 8))
            clip_b1, h_b1 = _attach_test_clip(cond_b1, lib_b1, real_path=str(ckpt), stat4=stat4_1)
            try:
                cond_b1._qf_etw_cache_installed = False  # noqa: SLF001
                cond_b1.encode_token_weights = types.MethodType(_SimulatedLtxCondStage.encode_token_weights, cond_b1)
                mut_drop_patch(cond_b1, h_b1, [sub_b1], torch)
                cond_b1.encode_token_weights({"prompt": "m10b1"})
                p_cl = clip_b1.patcher.clone()
                p_cl.patches = {"attn.q": [(1.0,)]}
                cond_b1.encode_token_weights({"prompt": "m10b1"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(cond_b1.connector_calls, 2)
            finally:
                h_b1.close()

            # (b2) Drop attached.add(cloned) in _FastClipPatcher.clone() -> patched clone hits stale base cache
            mut_drop_clone_reg = _compile_mutated_fn(
                _ca._attach_fast_clip_adapters,  # noqa: SLF001
                _ca.__dict__,
                "attached.add(cloned)",
                "pass",
                "c10b2_drop_clone_reg",
            )
            lib_b2 = _FakeStatsAndEncodeLib()
            sub_b2 = _SimulatedLtxSub(oversized=False)
            cond_b2 = _SimulatedLtxCondStage(sub_b2, proj_shape=(1, 8, 8))
            clip_b2, h_b2 = _attach_test_clip(
                cond_b2, lib_b2, real_path=str(ckpt), stat4=stat4_1, attach_fn=mut_drop_clone_reg
            )
            try:
                cond_b2.encode_token_weights({"prompt": "m10b2"})
                p_cl2 = clip_b2.patcher.clone()
                p_cl2.patches = {"attn.q": [(1.0,)]}
                cond_b2.encode_token_weights({"prompt": "m10b2"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(cond_b2.connector_calls, 2)
            finally:
                h_b2.close()

            # (c) Drop cond_stage_cache_scope() on miss -> small sub.forward double-stores ("sub_fwd" + "cond_etw")
            #     AND oversized sub.forward performs forbidden raw .clone() (> 0)!
            mut_drop_scope = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                "with h_live.cond_stage_cache_scope():",
                "with contextlib.nullcontext():",
                "c10c_drop_etw_scope",
            )
            lib_c = _FakeStatsAndEncodeLib()
            sub_c = _SimulatedLtxSub(oversized=False)
            cond_c = _SimulatedLtxCondStage(sub_c, proj_shape=(1, 8, 8))
            _clip_c, h_c = _attach_test_clip(cond_c, lib_c, real_path=str(ckpt), stat4=stat4_1)
            try:
                cond_c._qf_etw_cache_installed = False  # noqa: SLF001
                cond_c.encode_token_weights = types.MethodType(_SimulatedLtxCondStage.encode_token_weights, cond_c)
                mut_drop_scope(cond_c, h_c, [sub_c], torch)
                cond_c.encode_token_weights({"prompt": "m10c"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(len(h_c._cond_cache), 1)  # noqa: SLF001
            finally:
                h_c.close()

            raw_clones_mut = [0]
            lib_cbig = _FakeStatsAndEncodeLib()
            sub_cbig = _SimulatedLtxSub(oversized=True, raw_clone_counter=raw_clones_mut)
            cond_cbig = _SimulatedLtxCondStage(sub_cbig, proj_shape=(1, 8, 8))
            _clip_cbig, h_cbig = _attach_test_clip(cond_cbig, lib_cbig, real_path=str(ckpt), stat4=stat4_1)
            try:
                # Production oversized encode_token_weights calls store_sub_forward_cache ONCE ("cond_etw" only)
                store_namespaces: list[str] = []
                orig_store_cbig = h_cbig.store_sub_forward_cache

                def _spy_store(*a, namespace="sub_fwd", **kw):
                    store_namespaces.append(namespace)
                    return orig_store_cbig(*a, namespace=namespace, **kw)

                h_cbig.store_sub_forward_cache = _spy_store
                cond_cbig.encode_token_weights({"prompt": "m10c_big_prod"})
                self.assertEqual(store_namespaces, ["cond_etw"])
                self.assertEqual(raw_clones_mut[0], 0)

                # Mutated wrapper drops cond_stage_cache_scope(): oversized sub.forward redundantly hits sub_fwd store!
                store_namespaces.clear()
                cond_cbig._qf_etw_cache_installed = False  # noqa: SLF001
                cond_cbig.encode_token_weights = types.MethodType(_SimulatedLtxCondStage.encode_token_weights, cond_cbig)
                mut_drop_scope(cond_cbig, h_cbig, [sub_cbig], torch)
                cond_cbig.encode_token_weights({"prompt": "m10c_big_mut"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(store_namespaces, ["cond_etw"])
            finally:
                h_cbig.close()

            # (d) Drop _verify_ckpt_stat4_fresh() in lookup_sub_forward_cache -> replaced file while retired returns stale hit
            mut_drop_stat4 = _compile_mutated_fn(
                _hl._FastClipHandleHolder.lookup_sub_forward_cache,  # noqa: SLF001
                _hl.__dict__,
                "if not self._verify_ckpt_stat4_fresh():\n        return False, None",
                "if False:\n        return False, None",
                "c10d_drop_stat4_fresh",
            )
            lib_d = _FakeStatsAndEncodeLib()
            sub_d = _SimulatedLtxSub(oversized=False)
            cond_d = _SimulatedLtxCondStage(sub_d, proj_shape=(1, 8, 8))
            _clip_d, h_d = _attach_test_clip(cond_d, lib_d, real_path=str(ckpt), stat4=stat4_1)
            try:
                dig = h_d.compute_sub_forward_cache_key(("m10d",), torch)
                h_d.store_sub_forward_cache(dig, (torch.ones((1, 4)), ()), torch, namespace="cond_etw")
                self.assertTrue(h_d.retire_for_full_unload(preserve_caches=True))
                ckpt_rep = Path(td) / "mut_rep.safetensors"
                ckpt_rep.write_bytes(b"mut-v2-replaced-different-size")
                os.replace(ckpt_rep, ckpt)
                hit_mut, _ = mut_drop_stat4(h_d, dig, torch, namespace="cond_etw")
                with self.assertRaises(AssertionError):
                    self.assertFalse(hit_mut)
            finally:
                h_d.close()

            # (e) Drop _norm_device_key on execution_device -> torch.device("cuda:0") fails to hash and misses Run 2
            mut_drop_dev_norm = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                '_norm_device_key(getattr(cs_live, "execution_device", None)),',
                'getattr(cs_live, "execution_device", None),',
                "c10e_drop_exec_dev_norm",
            )
            st_cur = os.stat(ckpt)
            stat4_cur = (st_cur.st_size, st_cur.st_mtime_ns, st_cur.st_ino, st_cur.st_dev)
            lib_e = _FakeStatsAndEncodeLib()
            sub_e = _SimulatedLtxSub(oversized=False)
            cond_e = _SimulatedLtxCondStage(sub_e, proj_shape=(1, 8, 8))
            _clip_e, h_e = _attach_test_clip(cond_e, lib_e, real_path=str(ckpt), stat4=stat4_cur)
            try:
                cond_e._qf_etw_cache_installed = False  # noqa: SLF001
                cond_e.encode_token_weights = types.MethodType(_SimulatedLtxCondStage.encode_token_weights, cond_e)
                mut_drop_dev_norm(cond_e, h_e, [sub_e], torch)
                cond_e.encode_token_weights({"prompt": "m10e"})
                cond_e.encode_token_weights({"prompt": "m10e"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(cond_e.connector_calls, 1)
            finally:
                h_e.close()

            # (d2) Drop _verify_ckpt_stat4_fresh() in lookup_vision_cache (holder.py:639) -> stale vision HIT on replaced file!
            mut_drop_vis_stat4 = _compile_mutated_fn(
                _hl._FastClipHandleHolder.lookup_vision_cache,  # noqa: SLF001
                _hl.__dict__,
                "if self._in_vision_cache_bypass() or not self._verify_ckpt_stat4_fresh():",
                "if self._in_vision_cache_bypass():",
                "c10d2_drop_vis_stat4_fresh",
            )
            ckpt_d2 = Path(td) / "mut_d2.safetensors"
            ckpt_d2.write_bytes(b"vis-v1")
            st_d2 = os.stat(ckpt_d2)
            s4_d2 = (st_d2.st_size, st_d2.st_mtime_ns, st_d2.st_ino, st_d2.st_dev)
            lib_d2 = _FakeStatsAndEncodeLib()
            sub_d2 = _SimulatedLtxSub(oversized=False)
            cond_d2 = _SimulatedLtxCondStage(sub_d2, proj_shape=(1, 8, 8))
            _clip_d2, h_d2 = _attach_test_clip(cond_d2, lib_d2, real_path=str(ckpt_d2), stat4=s4_d2)
            try:
                img_m = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                tr_d2 = sub_d2.transformer._wrapped_box[0]  # noqa: SLF001
                vk_d2, _ = h_d2.compute_vision_cache_key(tr_d2, 0, ({"type": "image", "data": img_m},), {}, torch)
                h_d2.store_vision_cache(vk_d2, torch.full((1, 2, 16), 4.0), torch)
                self.assertTrue(h_d2.retire_for_full_unload(preserve_caches=True))
                rep_d2 = Path(td) / "mut_d2_rep.safetensors"
                rep_d2.write_bytes(b"vis-v2-replaced-longer")
                os.replace(rep_d2, ckpt_d2)
                hit_v_mut, _ = mut_drop_vis_stat4(h_d2, vk_d2, torch.device("cpu"), torch)
                with self.assertRaises(AssertionError):
                    self.assertFalse(hit_v_mut)
            finally:
                h_d2.close()

            # (f) Drop `if struct_p: vis_cache_allowed = False` in preprocess_embed guard -> direct preprocess_embed hits stale cache!
            mut_drop_pre_struct = _compile_mutated_fn(
                _ca._attach_fast_clip_adapters,  # noqa: SLF001
                _ca.__dict__,
                "if struct_p:\n                                                    vis_cache_allowed = False",
                "if False:\n                                                    vis_cache_allowed = False",
                "c10f_drop_preprocess_struct_guard",
            )
            lib_f = _FakeStatsAndEncodeLib()
            sub_f = _SimulatedLtxSub(oversized=False)
            cond_f = _SimulatedLtxCondStage(sub_f, proj_shape=(1, 8, 8))
            clip_f, h_f = _attach_test_clip(
                cond_f, lib_f, real_path=str(ckpt), stat4=stat4_cur, attach_fn=mut_drop_pre_struct
            )
            try:
                img_f = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                tr_f = sub_f.transformer._wrapped_box[0]  # noqa: SLF001
                sub_f.transformer.preprocess_embed({"type": "image", "data": img_f}, device=torch.device("cpu"))
                self.assertEqual(tr_f.pre_calls, 1)
                clip_f.patcher.object_patches = {"visual.proj.bias": None}
                sub_f.transformer.preprocess_embed({"type": "image", "data": img_f}, device=torch.device("cpu"))
                with self.assertRaises(AssertionError):
                    self.assertEqual(tr_f.pre_calls, 2)
            finally:
                h_f.close()

            # (g) Drop vision_cache_bypass_scope() in _install_cond_stage_etw_cache -> inner holder.lookup_vision_cache hits!
            mut_drop_vis_scope = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                "_es.enter_context(h_live.vision_cache_bypass_scope())",
                "pass",
                "c10g_drop_vision_bypass_scope",
            )
            lib_g = _FakeStatsAndEncodeLib()
            sub_g = _SimulatedLtxSub(oversized=False)
            cond_g = _SimulatedLtxCondStage(sub_g, proj_shape=(1, 8, 8))
            clip_g, h_g = _attach_test_clip(cond_g, lib_g, real_path=str(ckpt), stat4=stat4_cur)
            try:
                img_g = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                tr_g = sub_g.transformer._wrapped_box[0]  # noqa: SLF001
                vk_g, _ = h_g.compute_vision_cache_key(tr_g, 0, ({"type": "image", "data": img_g},), {}, torch)
                h_g.store_vision_cache(vk_g, torch.full((1, 2, 16), 9.0), torch)
                observed_vis_hit = []

                def _custom_etw(_tokens):
                    hit_in, _ = h_g.lookup_vision_cache(vk_g, torch.device("cpu"), torch)
                    observed_vis_hit.append(hit_in)
                    return torch.zeros((1, 8, 8)), None, {}

                # First verify production wrapper blocks inner holder.lookup_vision_cache under structural patch
                cond_g._qf_etw_cache_installed = False  # noqa: SLF001
                cond_g.encode_token_weights = _custom_etw
                _ca._install_cond_stage_etw_cache(cond_g, h_g, [sub_g], torch)  # noqa: SLF001
                clip_g.patcher.object_patches = {"visual.proj.bias": None}
                cond_g.encode_token_weights({"prompt": "m10g"})
                self.assertEqual(observed_vis_hit, [False])

                # Mutated wrapper drops vision_cache_bypass_scope() -> wrongly hits!
                observed_vis_hit.clear()
                cond_g._qf_etw_cache_installed = False  # noqa: SLF001
                cond_g.encode_token_weights = _custom_etw
                mut_drop_vis_scope(cond_g, h_g, [sub_g], torch)
                cond_g.encode_token_weights({"prompt": "m10g"})
                with self.assertRaises(AssertionError):
                    self.assertEqual(observed_vis_hit, [False])
            finally:
                h_g.close()

            # (h) Drop orphan UUID check in _inspect_clip_patch_state -> orphaned UUID wrongly returns (False, False)!
            mut_drop_orphan = _compile_mutated_fn(
                _ca._inspect_clip_patch_state,  # noqa: SLF001
                _ca.__dict__,
                "if cur_uuid is not None and cur_uuid not in clean_weight_uuids:",
                "if False:",
                "c10h_drop_orphan_uuid",
            )
            lib_h = _FakeStatsAndEncodeLib()
            sub_h = _SimulatedLtxSub(oversized=False)
            cond_h = _SimulatedLtxCondStage(sub_h, proj_shape=(1, 8, 8))
            clip_h, h_h = _attach_test_clip(cond_h, lib_h, real_path=str(ckpt), stat4=stat4_cur)
            try:
                p_orph = clip_h.patcher.clone()
                p_orph.patches_uuid = "uuid-m10h-orphan"
                cond_h.current_weight_patches_uuid = "uuid-m10h-orphan"
                del p_orph
                gc.collect()
                self.assertEqual(_ca._inspect_clip_patch_state(h_h, cond_h), (True, True))  # noqa: SLF001
                with self.assertRaises(AssertionError):
                    self.assertEqual(mut_drop_orphan(h_h, cond_h), (True, True))
            finally:
                h_h.close()

            # (i) Drop cond_stage_cache_scope() in patched _cached_sub_forward -> repeat direct sub.forward poisons & hits holder.encode()!
            mut_drop_sub_scope = _compile_mutated_fn(
                _ca._attach_fast_clip_adapters,  # noqa: SLF001
                _ca.__dict__,
                "_es.enter_context(h_live.cond_stage_cache_scope())",
                "pass",
                "c10i_drop_direct_sub_cond_scope",
            )
            lib_i = _FakeStatsAndEncodeLib()
            sub_i = _SimulatedLtxSub(oversized=False)
            cond_i = _SimulatedLtxCondStage(sub_i, proj_shape=(1, 8, 8))
            clip_i, h_i = _attach_test_clip(
                cond_i, lib_i, real_path=str(ckpt), stat4=stat4_cur, attach_fn=mut_drop_sub_scope
            )
            try:
                clip_i.patcher.forced_hooks = [_FalsyCallable()]
                e_before = lib_i.encode_calls
                sub_i.forward({"prompt": "m10i"})
                sub_i.forward({"prompt": "m10i"})
                # Without cond_stage_cache_scope(), 1st call writes holder.encode cache and 2nd call wrongly hits it!
                with self.assertRaises(AssertionError):
                    self.assertEqual(lib_i.encode_calls, e_before + 2)
            finally:
                h_i.close()

    # ------------------------------------------------------------------
    # C12 (Fix 1 P0): Dynamic residency transitions flipping cond_stage.device
    #                 (cpu <-> cuda:0) MUST NOT invalidate "cond_etw" cache (Run 3 + CFG Neg + mutation)
    # ------------------------------------------------------------------
    def test_c12_residency_transition_device_flip_cfg_and_mutation(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)

            def _run_residency_and_cfg(install_fn=_ca._install_cond_stage_etw_cache):  # noqa: SLF001
                # Sub-arm A: Cold(0/cpu) -> Prompt A -> Offload(0/cpu) -> Run 2 Prompt B(64M/cuda:0)
                #            -> Run 3 Same Prompt B (HIT, 0 dup) -> POST /free(0/cpu) -> Run 4 Same Prompt B (HIT, 0 reopen)
                lib_a = _FakeStatsAndEncodeLib()
                lib_a.track_residency = True
                lib_a.resident_bytes = 0
                sub_a = _SimulatedLtxSub(oversized=False)
                cond_a = _SimulatedLtxCondStage(sub_a, proj_shape=(1, 8, 8))
                clip_a, h_a = _attach_test_clip(
                    cond_a,
                    lib_a,
                    real_path=tmp.name,
                    stat4=stat4,
                    load_device=torch.device("cuda", 0),
                    offload_device=torch.device("cpu"),
                )
                try:
                    if install_fn is not _ca._install_cond_stage_etw_cache:  # noqa: SLF001
                        cond_a._qf_etw_cache_installed = False  # noqa: SLF001
                        cond_a.encode_token_weights = types.MethodType(
                            _SimulatedLtxCondStage.encode_token_weights, cond_a
                        )
                        install_fn(cond_a, h_a, [sub_a], torch)
                    self.assertEqual(cond_a.device, torch.device("cpu"))

                    # Run 1 Prompt A (resident 0 -> 64M, device cpu -> cuda:0)
                    cond_a.encode_token_weights({"prompt": "prompt_A"})
                    clip_a.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_a.device, torch.device("cuda", 0))

                    # Offload/evict between runs (resident 64M -> 0, device cuda:0 -> cpu)
                    h_a.unload_vram()
                    clip_a.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_a.device, torch.device("cpu"))

                    # Run 2 Prompt B (entered with device=cpu, encodes -> resident=64M -> sync flips device=cuda:0)
                    out_b2, _, _ = cond_a.encode_token_weights({"prompt": "prompt_B"})
                    clip_a.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_a.device, torch.device("cuda", 0))
                    enc_r2 = lib_a.encode_calls
                    conn_r2 = cond_a.connector_calls
                    cache_len_r2 = len(h_a._cond_cache)  # noqa: SLF001

                    # Run 3 Same Prompt B (device is now cuda:0!) -> MUST HIT with 0 duplication!
                    out_b3, _, _ = cond_a.encode_token_weights({"prompt": "prompt_B"})
                    self.assertEqual(lib_a.encode_calls, enc_r2, "Run 3 Same Prompt B must HIT across device flip")
                    self.assertEqual(cond_a.connector_calls, conn_r2, "Run 3 Same Prompt B connector must HIT")
                    self.assertEqual(len(h_a._cond_cache), cache_len_r2, "Run 3 must NOT duplicate cache entry")  # noqa: SLF001
                    self.assertTrue(torch.equal(out_b3, out_b2))

                    # POST /free (preserve_caches=True, resident=0 -> device=cpu) -> Run 4 Same Prompt B MUST HIT (0 reopen)!
                    self.assertTrue(h_a.retire_for_full_unload(preserve_caches=True))
                    clip_a.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_a.device, torch.device("cpu"))
                    creates_before_r4 = lib_a.create_calls
                    out_b4, _, _ = cond_a.encode_token_weights({"prompt": "prompt_B"})
                    self.assertEqual(lib_a.create_calls, creates_before_r4, "Run 4 post-/free must NOT reopen")
                    self.assertEqual(lib_a.encode_calls, enc_r2)
                    self.assertEqual(cond_a.connector_calls, conn_r2)
                    self.assertTrue(torch.equal(out_b4, out_b2))
                finally:
                    h_a.close()

                # Sub-arm B: CFG Positive (at 0/cpu) -> CFG Negative (at 64M/cuda:0) -> POST /free (0/cpu)
                #            -> Re-run Positive (HIT, stays 0/cpu) -> Re-run Negative (MUST HIT at 0/cpu, 0 reopen!)
                lib_b = _FakeStatsAndEncodeLib()
                lib_b.track_residency = True
                lib_b.resident_bytes = 0
                sub_b = _SimulatedLtxSub(oversized=False)
                cond_b = _SimulatedLtxCondStage(sub_b, proj_shape=(1, 8, 8))
                clip_b, h_b = _attach_test_clip(
                    cond_b,
                    lib_b,
                    real_path=tmp.name,
                    stat4=stat4,
                    load_device=torch.device("cuda", 0),
                    offload_device=torch.device("cpu"),
                )
                try:
                    if install_fn is not _ca._install_cond_stage_etw_cache:  # noqa: SLF001
                        cond_b._qf_etw_cache_installed = False  # noqa: SLF001
                        cond_b.encode_token_weights = types.MethodType(
                            _SimulatedLtxCondStage.encode_token_weights, cond_b
                        )
                        install_fn(cond_b, h_b, [sub_b], torch)
                    self.assertEqual(cond_b.device, torch.device("cpu"))
                    pos_out1, _, _ = cond_b.encode_token_weights({"prompt": "cfg_positive"})
                    clip_b.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_b.device, torch.device("cuda", 0))

                    neg_out1, _, _ = cond_b.encode_token_weights({"prompt": "cfg_negative"})
                    clip_b.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_b.device, torch.device("cuda", 0))
                    enc_cfg1 = lib_b.encode_calls
                    conn_cfg1 = cond_b.connector_calls

                    # Offload / POST /free resets res=0, device=cpu
                    self.assertTrue(h_b.retire_for_full_unload(preserve_caches=True))
                    clip_b.patcher._sync_native_accounting()  # noqa: SLF001
                    self.assertEqual(cond_b.device, torch.device("cpu"))
                    creates_cfg = lib_b.create_calls

                    pos_out2, _, _ = cond_b.encode_token_weights({"prompt": "cfg_positive"})
                    self.assertEqual(cond_b.device, torch.device("cpu"))
                    self.assertEqual(lib_b.create_calls, creates_cfg)
                    self.assertTrue(torch.equal(pos_out2, pos_out1))

                    neg_out2, _, _ = cond_b.encode_token_weights({"prompt": "cfg_negative"})
                    self.assertEqual(lib_b.create_calls, creates_cfg, "CFG Negative post-/free must NOT reopen")
                    self.assertEqual(lib_b.encode_calls, enc_cfg1, "CFG Negative post-/free must HIT")
                    self.assertEqual(cond_b.connector_calls, conn_cfg1, "CFG Negative connector must HIT")
                    self.assertTrue(torch.equal(neg_out2, neg_out1))
                finally:
                    h_b.close()

            # Production passes both Sub-arm A and Sub-arm B
            _run_residency_and_cfg()

            # Compiled mutation: re-introducing cs_live.device into meta MUST turn RED!
            mut_readd_device = _compile_mutated_fn(
                _ca._install_cond_stage_etw_cache,  # noqa: SLF001
                _ca.__dict__,
                '_norm_device_key(getattr(cs_live, "execution_device", None)),',
                '_norm_device_key(getattr(cs_live, "execution_device", None)),\n                _norm_device_key(getattr(cs_live, "device", None)),',
                "c12_readd_cs_device_to_meta",
            )
            with self.assertRaises(AssertionError):
                _run_residency_and_cfg(install_fn=mut_readd_device)

    # ------------------------------------------------------------------
    # C13 (Fix 2 P1): Oversized zero-clone pre-check & MemoryError fail-closed across all 3 store paths
    # ------------------------------------------------------------------
    def test_c13_oversized_zero_clone_and_memoryerror_oom_safety(self) -> None:
        # Direct unit checks of _measure_tree_tensor_bytes
        t_16 = torch.empty((4,), dtype=torch.float32)  # 16 B
        self.assertEqual(_hl._measure_tree_tensor_bytes({"a": [t_16, (None, True, 1, 1.5, "s", b"b")]}, torch, 16), (16, True))  # noqa: SLF001
        self.assertEqual(_hl._measure_tree_tensor_bytes((t_16, t_16), torch, 31), (0, False))  # noqa: SLF001
        self.assertEqual(_hl._measure_tree_tensor_bytes({object(): t_16}, torch, 1024), (0, False))  # noqa: SLF001
        self.assertEqual(_hl._measure_tree_tensor_bytes([object()], torch, 1024), (0, False))  # noqa: SLF001

        clone_ops = [0]
        to_ops = [0]

        class _NoCloneTensor(torch.Tensor):
            def clone(self, *args, **kwargs):
                clone_ops[0] += 1
                return super().clone(*args, **kwargs)

            def to(self, *args, **kwargs):
                to_ops[0] += 1
                return super().to(*args, **kwargs)

        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeStatsAndEncodeLib()
            sub = _SimulatedLtxSub(oversized=False)
            cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 8, 8))
            _clip, holder = _attach_test_clip(cond, lib, real_path=tmp.name, stat4=stat4)
            try:
                # (1) store_sub_forward_cache ("cond_etw" & "sub_fwd"): (1 MiB small, 128 MiB huge) -> 0 clones, 0 .to()
                small_t = torch.empty((256 * 1024,), dtype=torch.float32).as_subclass(_NoCloneTensor)  # 1 MiB
                huge_cond = torch.empty((32 * _MIB,), dtype=torch.float32).as_subclass(_NoCloneTensor)  # 128 MiB
                for ns in ("cond_etw", "sub_fwd"):
                    clone_ops[0] = 0
                    to_ops[0] = 0
                    dig = holder.compute_sub_forward_cache_key(("oversize", ns), torch)
                    holder.store_sub_forward_cache(dig, (small_t, huge_cond), torch, namespace=ns)
                    self.assertEqual(clone_ops[0], 0, f"{ns} oversized store must perform 0 .clone()")
                    self.assertEqual(to_ops[0], 0, f"{ns} oversized store must perform 0 .to()")
                    self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001

                # Compiled mutation on Fix 2: dropping pre-measure guard causes forbidden .clone() on oversized tuple!
                mut_drop_premeasure = _compile_mutated_fn(
                    _hl._FastClipHandleHolder.store_sub_forward_cache,  # noqa: SLF001
                    _hl.__dict__,
                    "if not size_ok:\n        return",
                    "if False:\n        return",
                    "c13_drop_premeasure_guard",
                )
                clone_ops[0] = 0
                dig_m = holder.compute_sub_forward_cache_key(("oversize_mut",), torch)
                with mock.patch.object(_hl, "_COND_CACHE_MAX_BYTES", 8):
                    tiny_a = torch.empty((4,), dtype=torch.float32).as_subclass(_NoCloneTensor)  # 16 B > 8 B
                    mut_drop_premeasure(holder, dig_m, (tiny_a,), torch, namespace="cond_etw")
                with self.assertRaises(AssertionError):
                    self.assertEqual(clone_ops[0], 0)

                # (2) store_vision_cache: (1 MiB small, 64 MiB huge) > 64 MiB cap -> 0 clones, 0 .to()
                huge_vis = torch.empty((16 * _MIB,), dtype=torch.float32).as_subclass(_NoCloneTensor)  # 64 MiB
                clone_ops[0] = 0
                to_ops[0] = 0
                orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001
                vis_key, _ = holder.compute_vision_cache_key(
                    orig_tr, 0, ({"type": "image", "data": torch.ones((1, 2, 2, 3))},), {}, torch
                )
                holder.store_vision_cache(vis_key, (small_t, huge_vis), torch)
                self.assertEqual(clone_ops[0], 0, "oversized vision store must perform 0 .clone()")
                self.assertEqual(to_ops[0], 0, "oversized vision store must perform 0 .to()")
                self.assertEqual(len(holder._vision_cache), 0)  # noqa: SLF001

                # (3) holder.encode() direct write-back: input ids (12 B <= 64 B) hashes cleanly -> cond_digest != None,
                #     while output (1*3*16*4 = 192 B > 64 B) trips _measure_tree_tensor_bytes -> 0 clones!
                ids_enc = torch.tensor([[1, 2, 3]], dtype=torch.int32)
                with (
                    mock.patch.object(_hl, "_COND_CACHE_MAX_BYTES", 64),
                    mock.patch.object(_hl, "_clone_tree_to_cpu", side_effect=AssertionError("must not clone oversized encode output")),
                ):
                    out_e, _, _ = holder.encode(input_ids_host=ids_enc, torch_mod=torch)
                    self.assertEqual(tuple(out_e.shape), (1, 3, 16))
                    self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001

                # (4) MemoryError during optional cache clone NEVER fails an already-completed encode across all 3 paths!
                with mock.patch.object(_hl, "_clone_tree_to_cpu_with_devices", side_effect=MemoryError("oom")):
                    p_ok, _, _ = cond.encode_token_weights({"prompt": "oom_etw"})
                    self.assertEqual(tuple(p_ok.shape), (1, 8, 8))
                    s_ok, _ = sub.forward({"prompt": "oom_sub"})
                    self.assertEqual(s_ok.ndim, 3)
                self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001

                with mock.patch.object(_hl, "_clone_tree_to_cpu", side_effect=MemoryError("oom")):
                    vt_ok, _ = sub.transformer.preprocess_embed(
                        {"type": "image", "data": torch.ones((1, 2, 2, 3))}, device=torch.device("cpu")
                    )
                    self.assertEqual(tuple(vt_ok.shape), (1, 2, 16))
                    e_ok, _, _ = holder.encode(input_ids_host=ids_enc, torch_mod=torch)
                    self.assertEqual(tuple(e_ok.shape), (1, 3, 16))
                self.assertEqual(len(holder._vision_cache), 0)  # noqa: SLF001
                self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001
            finally:
                holder.close()

    # ------------------------------------------------------------------
    # C14 (Fix 3 P1): Deterministic thread-barrier concurrency tests across ALL 4 cache paths
    #                 (cond_etw, sub_fwd, vision, holder.encode) x 4 invalidation races (a/b/c/d)
    # ------------------------------------------------------------------
    def test_c14_concurrent_barrier_epoch_guards_all_4_paths(self) -> None:
        from qf_internal.runtime_policy import cache_registry as _creg  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as td:
            for path_kind in ("cond_etw", "sub_fwd", "vision", "direct_encode"):
                for scenario in ("a_replace_and_req_b", "b_replace_no_req_b", "c_release_all", "d_close"):
                    with self.subTest(path_kind=path_kind, scenario=scenario):
                        ckpt = Path(td) / f"race_{path_kind}_{scenario}.safetensors"
                        ckpt.write_bytes(b"v1-payload-initial")
                        st1 = os.stat(ckpt)
                        stat4_1 = (st1.st_size, st1.st_mtime_ns, st1.st_ino, st1.st_dev)

                        lib = _FakeStatsAndEncodeLib()
                        sub = _SimulatedLtxSub(oversized=False)
                        cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 8, 8))
                        clip, holder = _attach_test_clip(cond, lib, real_path=str(ckpt), stat4=stat4_1)
                        try:
                            img = torch.ones((1, 2, 2, 3), dtype=torch.float32)
                            orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001
                            entered_store = threading.Event()
                            allow_store = threading.Event()
                            pause_once = [True]

                            # Choose exact store method to pause Request A right after compute & before store
                            if path_kind in ("cond_etw", "sub_fwd"):
                                store_attr = "store_sub_forward_cache"
                            elif path_kind == "vision":
                                store_attr = "store_vision_cache"
                            else:
                                store_attr = "_store_direct_cond_cache"

                            orig_store = getattr(holder, store_attr)

                            def _paused_store(*args, _orig=orig_store, **kwargs):
                                if pause_once[0]:
                                    pause_once[0] = False
                                    entered_store.set()
                                    self.assertTrue(allow_store.wait(timeout=5.0), "barrier timed out")
                                return _orig(*args, **kwargs)

                            setattr(holder, store_attr, _paused_store)

                            req_a_exc: list[BaseException] = []
                            toks = {"prompt": "race_prompt"}
                            ids_enc = torch.tensor([[1, 2, 9]], dtype=torch.int32)
                            vis_bias = [0.0]

                            def _orig_pre_with_bias(embed, device=None):
                                orig_tr.pre_calls += 1
                                val = 10.0 + vis_bias[0]
                                return torch.full((1, 2, 16), val, dtype=torch.float32), {"v": val}

                            if path_kind == "vision":
                                # Swap wrapped preprocess_embed fn inside closure? Easier: replace orig_tr.preprocess_embed
                                # and re-attach on a fresh clip OR use mutable bias read inside orig_tr.
                                orig_tr.preprocess_embed = _orig_pre_with_bias
                                # Rebind proxy to call updated orig_tr.preprocess_embed cleanly
                                clip_v, holder_v = _attach_test_clip(
                                    _SimulatedLtxCondStage(_SimulatedLtxSub(oversized=False), proj_shape=(1, 8, 8)),
                                    _FakeStatsAndEncodeLib(),
                                    real_path=str(ckpt),
                                    stat4=stat4_1,
                                )
                                holder.close()
                                clip, holder = clip_v, holder_v
                                cond = clip.cond_stage_model
                                sub = cond.gemma3_12b
                                orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001
                                # Wrap existing preprocess_embed via img pixel scaling? No, add bias attribute directly!
                                orig_tr_pre = orig_tr.preprocess_embed

                                def _biased_pre(embed, device=None, _base=orig_tr_pre):
                                    t_o, d_o = _base(embed, device=device)
                                    return t_o + vis_bias[0], d_o

                                # Patch the cell `fn` inside proxy.preprocess_embed closure cleanly
                                for fv_name, fv_cell in zip(
                                    sub.transformer.preprocess_embed.__code__.co_freevars,
                                    sub.transformer.preprocess_embed.__closure__ or (),
                                ):
                                    if fv_name == "fn":
                                        fv_cell.cell_contents = _biased_pre
                                orig_store = getattr(holder, store_attr)

                                def _paused_store_v(*args, _orig=orig_store, **kwargs):
                                    if pause_once[0]:
                                        pause_once[0] = False
                                        entered_store.set()
                                        self.assertTrue(allow_store.wait(timeout=5.0), "barrier timed out")
                                    return _orig(*args, **kwargs)

                                setattr(holder, store_attr, _paused_store_v)

                            def _invoke():
                                if path_kind == "cond_etw":
                                    out, _, _ = cond.encode_token_weights(toks)
                                    return float(out.reshape(-1)[0].item())
                                if path_kind == "sub_fwd":
                                    out, _ = sub.forward(toks)
                                    return float(out.reshape(-1)[0].item())
                                if path_kind == "vision":
                                    out, _ = sub.transformer.preprocess_embed(
                                        {"type": "image", "data": img}, device=torch.device("cpu")
                                    )
                                    return float(out.reshape(-1)[0].item())
                                out, _, _ = holder.encode(input_ids_host=ids_enc, torch_mod=torch)
                                return float(out.reshape(-1)[0].item())

                            def _run_a():
                                try:
                                    _invoke()
                                except BaseException as exc:  # noqa: BLE001
                                    req_a_exc.append(exc)

                            th_a = threading.Thread(target=_run_a)
                            th_a.start()
                            self.assertTrue(entered_store.wait(timeout=5.0), f"Request A never reached {store_attr}")

                            if scenario == "a_replace_and_req_b":
                                self.assertTrue(holder.retire_for_full_unload(preserve_caches=True))
                                rep = Path(td) / f"rep_{path_kind}_{scenario}.safetensors"
                                rep.write_bytes(b"v2-payload-replaced-longer-version")
                                os.replace(rep, ckpt)
                                # Shift outputs to v2 signature
                                lib.encode_bias = 500.0
                                cond.extra_bias = 500.0
                                sub.out_bias = 500.0
                                vis_bias[0] = 500.0
                                v2_val = _invoke()
                                # Resume stale Request A
                                allow_store.set()
                                th_a.join(timeout=5.0)
                                self.assertEqual(req_a_exc, [])
                                # Subsequent call MUST return v2 (NOT stale v1)!
                                after_val = _invoke()
                                self.assertAlmostEqual(after_val, v2_val, places=3)
                            elif scenario == "b_replace_no_req_b":
                                self.assertTrue(holder.retire_for_full_unload(preserve_caches=True))
                                rep = Path(td) / f"rep_{path_kind}_{scenario}.safetensors"
                                rep.write_bytes(b"v2-payload-replaced-no-req-b-longer")
                                os.replace(rep, ckpt)
                                exp_s4_v2 = _hl._pc._clip_stat4_regular(str(ckpt))  # noqa: SLF001
                                allow_store.set()
                                th_a.join(timeout=5.0)
                                self.assertEqual(req_a_exc, [])
                                self.assertEqual(holder.cache_ram_bytes(), 0, "stale v1 must NEVER be written under v2 stat4")
                                self.assertEqual(holder._ckpt_stat4, exp_s4_v2)  # noqa: SLF001
                            elif scenario == "c_release_all":
                                if path_kind in ("cond_etw", "vision"):
                                    ctx = _creg.UnloadContext(
                                        mode="release_all",
                                        device_id=None,
                                        active_ids=frozenset(),
                                        active_idents=frozenset(),
                                        preserve_small_cpu_caches=False,
                                    )
                                    _cn._release_clip_caches(ctx)  # noqa: SLF001
                                else:
                                    holder.retire_for_full_unload(preserve_caches=False)
                                allow_store.set()
                                th_a.join(timeout=5.0)
                                self.assertEqual(req_a_exc, [])
                                self.assertEqual(holder.cache_ram_bytes(), 0, "stale store after release_all must be dropped")
                            else:
                                holder.close()
                                allow_store.set()
                                th_a.join(timeout=5.0)
                                self.assertEqual(req_a_exc, [])
                                self.assertEqual(holder.cache_ram_bytes(), 0, "stale store after close() must be dropped")
                        finally:
                            holder.close()

            # Direct store_vision_cache with mismatched stat4 6-tuple key (even expected_epoch=None) is rejected
            ckpt_vk = Path(td) / "vk_mismatch.safetensors"
            ckpt_vk.write_bytes(b"vk-check")
            st_vk = os.stat(ckpt_vk)
            s4_vk = (st_vk.st_size, st_vk.st_mtime_ns, st_vk.st_ino, st_vk.st_dev)
            lib_vk = _FakeStatsAndEncodeLib()
            _cl_vk, h_vk = _attach_test_clip(torch.nn.Module(), lib_vk, real_path=str(ckpt_vk), stat4=s4_vk)
            try:
                stale_s4 = (s4_vk[0] + 99, s4_vk[1], s4_vk[2], s4_vk[3])
                stale_key = (str(ckpt_vk), stale_s4, "cls", "0", "fp32", b"d" * 32)
                h_vk.store_vision_cache(stale_key, torch.ones((2, 2)), torch)
                self.assertEqual(len(h_vk._vision_cache), 0)  # noqa: SLF001
            finally:
                h_vk.close()

    # ------------------------------------------------------------------
    # C15: Targeted R4n branch-coverage closure across holder.py, comfy_adapter.py, cuda_warmup.py
    # ------------------------------------------------------------------
    def test_c15_r4n_branch_coverage_closure(self) -> None:
        # 1. _has_nonempty_nested primitive / set / tuple / empty branches
        self.assertFalse(_ca._has_nonempty_nested({"k": ""}))  # noqa: SLF001
        self.assertFalse(_ca._has_nonempty_nested({"k": 0}))  # noqa: SLF001
        self.assertFalse(_ca._has_nonempty_nested({"k": False}))  # noqa: SLF001
        self.assertTrue(_ca._has_nonempty_nested({"k": "active"}))  # noqa: SLF001
        self.assertTrue(_ca._has_nonempty_nested({"k": True}))  # noqa: SLF001
        self.assertFalse(_ca._has_nonempty_nested(set()))  # noqa: SLF001
        self.assertTrue(_ca._has_nonempty_nested({1}))  # noqa: SLF001

        # 2. _inspect_clip_patch_state: missing _attached_patchers, p.patches_uuid=None, cond_stage_model=None
        self.assertEqual(_ca._inspect_clip_patch_state(SimpleNamespace(), None), (True, True))  # noqa: SLF001
        clean_no_uuid = _make_comfy_mp_stub().ModelPatcher(torch.nn.Module())
        clean_no_uuid.patches_uuid = None
        ws_clean = weakref.WeakSet([clean_no_uuid])
        self.assertEqual(_ca._inspect_clip_patch_state(SimpleNamespace(_attached_patchers=ws_clean), None), (False, False))  # noqa: SLF001

        # 3. _query_host_ram_bytes: raw_avail is bool while raw_total is valid int
        with (
            mock.patch.dict(sys.modules, {"psutil": None}),
            mock.patch.object(_hl.sys, "platform", "win32"),
            mock.patch.object(
                _qf_tel,
                "_read_host_ram_readonly",
                return_value={"total_bytes": 32 * _GIB, "effective_available_bytes": True},
            ),
        ):
            self.assertEqual(_hl._query_host_ram_bytes(), (0, 0))  # noqa: SLF001

        # 4. _measure_tree_tensor_bytes: torch_mod=None + dict value oversized/unsupported
        self.assertEqual(_hl._measure_tree_tensor_bytes({"a": [1, "x"]}, None, 16), (0, True))  # noqa: SLF001
        self.assertEqual(_hl._measure_tree_tensor_bytes({"a": torch.empty((8,), dtype=torch.float32)}, torch, 16), (0, False))  # noqa: SLF001
        self.assertEqual(_hl._measure_tree_tensor_bytes({"a": object()}, torch, 1024), (0, False))  # noqa: SLF001

        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lib = _FakeStatsAndEncodeLib()
            sub = _SimulatedLtxSub(oversized=False)
            cond = _SimulatedLtxCondStage(sub, proj_shape=(1, 8, 8))
            clip, holder = _attach_test_clip(cond, lib, real_path=tmp.name, stat4=stat4)
            try:
                orig_tr = sub.transformer._wrapped_box[0]  # noqa: SLF001
                img = torch.ones((1, 2, 2, 3), dtype=torch.float32)

                # 5. _verify_ckpt_stat4_fresh: retired with _ckpt_stat4=None returns True
                holder._retired_for_reopen = True  # noqa: SLF001
                saved_s4 = holder._ckpt_stat4  # noqa: SLF001
                holder._ckpt_stat4 = None  # noqa: SLF001
                self.assertTrue(holder._verify_ckpt_stat4_fresh())  # noqa: SLF001
                # Also disabled-cache branches across compute/store/lookup
                self.assertIsNone(holder.compute_vision_cache_key(orig_tr, 0, ({"data": img},), {}, torch))
                self.assertIsNone(holder.compute_sub_forward_cache_key(("x",), torch))
                holder.store_vision_cache(("k",), torch.ones((2,)), torch)
                holder.store_sub_forward_cache(b"d" * 32, torch.ones((2,)), torch)
                holder._store_direct_cond_cache(  # noqa: SLF001
                    b"d" * 32, torch.ones((2,)), None, False, False, 0, 0, torch, expected_epoch=holder.cache_epoch()
                )
                self.assertEqual(holder.lookup_sub_forward_cache(b"d" * 32, torch), (False, None))
                holder._ckpt_stat4 = saved_s4  # noqa: SLF001
                holder._retired_for_reopen = False  # noqa: SLF001

                # 6. vision_cache_bypass_scope branches on compute/lookup/store + direct preprocess_embed under struct patch
                vk, _ = holder.compute_vision_cache_key(orig_tr, 0, ({"type": "image", "data": img},), {}, torch)
                holder.store_vision_cache(vk, torch.ones((1, 2, 16)), torch)
                # Direct preprocess_embed with active object_patches (hits `if struct_p: vis_cache_allowed = False`)
                clip.patcher.object_patches = {"visual.proj.bias": None}
                try:
                    pre_s = orig_tr.pre_calls
                    sub.transformer.preprocess_embed({"type": "image", "data": img}, device=torch.device("cpu"))
                    self.assertEqual(orig_tr.pre_calls, pre_s + 1)
                finally:
                    clip.patcher.object_patches = {}
                # Non-tuple key in store_vision_cache + overwrite existing key (`if old is not None:`) + byte-cap eviction
                holder.store_vision_cache("non_tuple_vis_key", torch.ones((2,)), torch)
                holder.store_vision_cache(vk, torch.full((1, 2, 16), 2.0), torch)
                with mock.patch.object(_hl, "_VISION_CACHE_MAX_BYTES", 256):
                    holder.store_vision_cache(("ev_1",), torch.ones((40,), dtype=torch.float32), torch)  # 160 B
                    holder.store_vision_cache(("ev_2",), torch.ones((40,), dtype=torch.float32), torch)  # 160 B -> evicts
                # Nested vision_cache_bypass_scope exception unwind (inner rem > 0, outer rem == 0)
                with holder.vision_cache_bypass_scope():
                    with self.assertRaises(ValueError):
                        with holder.vision_cache_bypass_scope():
                            raise ValueError("nested unwind")
                    self.assertTrue(holder._in_vision_cache_bypass())  # noqa: SLF001
                self.assertFalse(holder._in_vision_cache_bypass())  # noqa: SLF001
                with holder.vision_cache_bypass_scope():
                    self.assertIsNone(holder.compute_vision_cache_key(orig_tr, 0, ({"data": img},), {}, torch))
                    self.assertEqual(holder.lookup_vision_cache(vk, torch.device("cpu"), torch), (False, None))
                    before_v = len(holder._vision_cache)  # noqa: SLF001
                    holder.store_vision_cache(("bypass_k",), torch.ones((2,)), torch)
                    self.assertEqual(len(holder._vision_cache), before_v)  # noqa: SLF001
                    pre_before = orig_tr.pre_calls
                    sub.transformer.preprocess_embed({"type": "image", "data": img}, device=torch.device("cpu"))
                    self.assertEqual(orig_tr.pre_calls, pre_before + 1)

                # Disabled cache branch on cond.encode_token_weights (_caches_enabled() == False)
                saved_s4_etw = holder._ckpt_stat4  # noqa: SLF001
                holder._ckpt_stat4 = None  # noqa: SLF001
                try:
                    c_nc = cond.connector_calls
                    cond.encode_token_weights({"prompt": "etw_nocache"})
                    self.assertEqual(cond.connector_calls, c_nc + 1)
                finally:
                    holder._ckpt_stat4 = saved_s4_etw  # noqa: SLF001

                # 7. Overwrite existing key in store_sub_forward_cache + _store_direct_cond_cache with pooled + LRU cap
                d_ow = holder.compute_sub_forward_cache_key(("ow",), torch)
                holder.store_sub_forward_cache(d_ow, (torch.ones((2,)), ()), torch, namespace="cond_etw")
                holder.store_sub_forward_cache(d_ow, (torch.full((2,), 3.0), ()), torch, namespace="cond_etw")
                # Direct encode with return_pooled=True + overwrite + eviction loop
                ids_p = torch.tensor([[1, 2, 4]], dtype=torch.int32)
                holder.encode(input_ids_host=ids_p, return_pooled=True, torch_mod=torch)
                ep_now = holder.cache_epoch()
                holder._store_direct_cond_cache(  # noqa: SLF001
                    b"a" * 32, torch.ones((4,)), torch.ones((4,)), False, False, 0, 0, torch, expected_epoch=ep_now
                )
                holder._store_direct_cond_cache(  # noqa: SLF001
                    b"a" * 32, torch.ones((4,)), torch.ones((4,)), False, False, 0, 0, torch, expected_epoch=ep_now
                )
                with mock.patch.object(_hl, "_COND_CACHE_MAX_BYTES", 64):
                    holder._store_direct_cond_cache(  # noqa: SLF001
                        b"b" * 32, torch.ones((10,), dtype=torch.float32), None, False, False, 0, 0, torch, expected_epoch=ep_now
                    )
                    holder._store_direct_cond_cache(  # noqa: SLF001
                        b"c" * 32, torch.ones((10,), dtype=torch.float32), None, False, False, 0, 0, torch, expected_epoch=ep_now
                    )

                # 8. _retire_when_idle=True blocks store_vision_cache, store_sub_forward_cache, _store_direct_cond_cache
                holder.clear_caches()
                holder._retire_when_idle = True  # noqa: SLF001
                try:
                    ep_r = holder.cache_epoch()
                    holder.store_vision_cache(("r",), torch.ones((2,)), torch)
                    holder.store_sub_forward_cache(b"r" * 32, torch.ones((2,)), torch)
                    holder._store_direct_cond_cache(  # noqa: SLF001
                        b"r" * 32, torch.ones((2,)), None, False, False, 0, 0, torch, expected_epoch=ep_r
                    )
                    self.assertEqual(holder.cache_ram_bytes(), 0)
                finally:
                    holder._retire_when_idle = False  # noqa: SLF001

                # 9. Re-entrant encode_token_weights inside cond_stage_cache_scope() + no-tags hit + xfm_live=None
                holder.clear_caches()
                with holder.cond_stage_cache_scope():
                    c_pre = cond.connector_calls
                    cond.encode_token_weights({"prompt": "reentrant"})
                    self.assertEqual(cond.connector_calls, c_pre + 1)
                    self.assertEqual(len(holder._cond_cache), 0)  # noqa: SLF001

                # Hit when sub.transformer has NO last_token_tags (has_tags=False) and when sub.transformer=None on hit
                if hasattr(sub.transformer, "last_token_tags"):
                    delattr(sub.transformer, "last_token_tags")
                saved_fwd = sub.forward
                sub_notags_calls = [0]

                def _plain_etw(tokens):
                    sub_notags_calls[0] += 1
                    return torch.ones((1, 4)), None, {}

                # Unbound function installed on cond_stage (exercises etw_is_bound=False on hit, miss, patched, unhashable!)
                cond_ub = torch.nn.Module()
                sub_ub = torch.nn.Module()
                sub_ub.transformer = SimpleNamespace()
                sub_ub.forward = lambda t: (torch.ones((1, 4)), None)
                cond_ub.sub = sub_ub
                cond_ub.encode_token_weights = _plain_etw
                _ca._install_cond_stage_etw_cache(cond_ub, holder, [sub_ub], torch)  # noqa: SLF001
                cond_ub.encode_token_weights({"prompt": "unbound_1"})  # miss (has_tags=False)
                cond_ub.encode_token_weights({"prompt": "unbound_1"})  # hit (has_tags=False)
                self.assertEqual(sub_notags_calls[0], 1)
                # Hit when sub_ub.transformer had last_token_tags at store time, then becomes None at hit time
                sub_ub.transformer.last_token_tags = [1]
                cond_ub.encode_token_weights({"prompt": "unbound_2"})
                sub_ub.transformer = None
                cond_ub.encode_token_weights({"prompt": "unbound_2"})
                self.assertEqual(sub_notags_calls[0], 2)
                # Unbound patched & unhashable paths
                clip.patcher.forced_hooks = [_FalsyCallable()]
                cond_ub.encode_token_weights({"prompt": "unbound_1"})
                clip.patcher.forced_hooks = None
                cond_ub.encode_token_weights({"prompt": "unbound_unhash", "x": object()})
                self.assertEqual(sub_notags_calls[0], 4)

                # Sub collected while cond_ub & holder alive -> live_subs stays None -> falls through cleanly
                cond_ub2 = torch.nn.Module()
                sub_dead = torch.nn.Module()
                sub_dead_calls = [0]
                cond_ub2.encode_token_weights = lambda t: (sub_dead_calls.__setitem__(0, sub_dead_calls[0] + 1), torch.ones((1, 2)))[1]
                _ca._install_cond_stage_etw_cache(cond_ub2, holder, [sub_dead], torch)  # noqa: SLF001
                del sub_dead
                gc.collect()
                cond_ub2.encode_token_weights({"prompt": "dead_sub"})
                self.assertEqual(sub_dead_calls[0], 1)

                # cs_live is None -> RuntimeError; h_live is None -> falls through cleanly
                class _WeakDummyHolder:
                    def _caches_enabled(self):
                        return False

                cond_gc2 = torch.nn.Module()
                gc2_calls = [0]
                cond_gc2.encode_token_weights = lambda t: (gc2_calls.__setitem__(0, gc2_calls[0] + 1), torch.ones((1, 2)))[1]
                tmp_h = _WeakDummyHolder()
                _ca._install_cond_stage_etw_cache(cond_gc2, tmp_h, [], torch)  # noqa: SLF001
                del tmp_h
                gc.collect()
                cond_gc2.encode_token_weights({"prompt": "dead_holder"})
                self.assertEqual(gc2_calls[0], 1)
                wrapped_etw_ref = cond_gc2.encode_token_weights
                del cond_gc2
                gc.collect()
                with self.assertRaises(RuntimeError):
                    wrapped_etw_ref({"prompt": "dead_cs"})

                # 9b. _cached_sub_forward unbound forward, has_tags=False hit, disabled caches, dead holder, dead sub
                sub_ub_m = torch.nn.Module()
                sub_ub_m.transformer = _DummyOrigTransformer()
                sub_ub_calls = [0]
                sub_ub_m.forward = lambda t: (sub_ub_calls.__setitem__(0, sub_ub_calls[0] + 1), (torch.ones((1, 4)), None))[1]
                cond_sub_ub = torch.nn.Module()
                cond_sub_ub.sub = sub_ub_m
                lib_sub_ub = _FakeStatsAndEncodeLib()
                clip_sub_ub, h_sub_ub = _attach_test_clip(cond_sub_ub, lib_sub_ub, real_path=tmp.name, stat4=stat4)
                try:
                    sub_ub_m.forward({"prompt": "ub_sub_1"})  # miss (unbound, has_tags=False)
                    sub_ub_m.forward({"prompt": "ub_sub_1"})  # hit (unbound, has_tags=False)
                    self.assertEqual(sub_ub_calls[0], 1)
                    clip_sub_ub.patcher.forced_hooks = [_FalsyCallable()]
                    sub_ub_m.forward({"prompt": "ub_sub_1"})  # patched unbound
                    clip_sub_ub.patcher.forced_hooks = None
                    h_sub_ub._ckpt_stat4 = None  # noqa: SLF001
                    sub_ub_m.forward({"prompt": "ub_sub_nocache"})  # _caches_enabled() == False
                    self.assertEqual(sub_ub_calls[0], 3)
                finally:
                    h_sub_ub.close()
                wrapped_sub_ref = sub_ub_m.forward
                del clip_sub_ub, h_sub_ub
                gc.collect()
                wrapped_sub_ref({"prompt": "ub_sub_dead_holder"})  # h_live is None -> falls through cleanly
                self.assertEqual(sub_ub_calls[0], 4)
                del cond_sub_ub, sub_ub_m
                gc.collect()
                with self.assertRaises(RuntimeError):
                    wrapped_sub_ref({"prompt": "ub_sub_dead_sub"})  # s_live is None -> RuntimeError

                # 10. _FastClipPatcher.clone() when _qf_clip_holder is None or lacks _attached_patchers,
                #     and _attach_fast_clip_adapters with holder lacking _attached_patchers (or non-writable holder)
                p_no_h = clip.patcher.clone()
                p_no_h._qf_clip_holder = None  # noqa: SLF001
                p_no_h2 = p_no_h.clone()
                self.assertIsNone(p_no_h2._qf_clip_holder)  # noqa: SLF001
                p_no_attr = clip.patcher.clone()
                p_no_attr._qf_clip_holder = SimpleNamespace(info=_make_clip_info(), resident_vram_bytes=lambda: 0)  # noqa: SLF001
                self.assertIsNotNone(p_no_attr.clone())

                class _WritableWeakHolder:
                    def __init__(self):
                        self.info = _make_clip_info()
                        self.device_id = 0
                        self._vram_budget_mb = 0
                        self._post_unload_cb = None

                    def resident_vram_bytes(self):
                        return 0

                class _SlotHolder:
                    __slots__ = ("__weakref__", "info", "device_id", "_vram_budget_mb", "_post_unload_cb", "_patcher_ref")

                    def __init__(self):
                        self.info = _make_clip_info()
                        self.device_id = 0
                        self._vram_budget_mb = 0
                        self._post_unload_cb = None
                        self._patcher_ref = None

                    def resident_vram_bytes(self):
                        return 0

                mp_stub = _make_comfy_mp_stub()
                pe_stub = types.SimpleNamespace(CallbacksMP=types.SimpleNamespace(ON_DETACH="on_detach", ON_LOAD="on_load"))
                utils_stub = types.SimpleNamespace(set_attr=lambda o, k, v: setattr(o, k, v))
                mm_stub = types.SimpleNamespace(free_memory=lambda *_a, **_kw: 0)
                with _patch_comfy(model_patcher=mp_stub, patcher_extension=pe_stub, utils=utils_stub, model_management=mm_stub):
                    for fh in (_WritableWeakHolder(), _SlotHolder()):
                        c_fake = SimpleNamespace(
                            cond_stage_model=torch.nn.Module(),
                            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
                        )
                        _ca._attach_fast_clip_adapters(c_fake, fh, {}, torch)  # noqa: SLF001
                del saved_fwd
            finally:
                holder.close()

        # 11. cuda_warmup: cancel BEFORE matmul (0 ops, 0 empty_cache), nn_f=None, ws=None fallback sync
        def _run_edge_warmup(*, cancel_on_stream_enter=False, no_nn_f=False, no_stream_cls=False):
            _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
            log: list[tuple] = []

            @contextlib.contextmanager
            def _s_cm(s):
                if cancel_on_stream_enter:
                    with _cw._TORCH_WARMUP_LOCK:  # noqa: SLF001
                        st_e = _cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                        if st_e is not None:
                            st_e["cancel_ev"].set()
                yield s

            class _Stream:
                def __init__(self, device=None):
                    log.append(("stream_init", device))

                def synchronize(self):
                    log.append(("stream_sync", True))

            t_edge = SimpleNamespace(
                bfloat16="bf16",
                float16="fp16",
                float32="fp32",
                device=lambda k, i: (k, i),
                zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s, device=device, dtype=dtype),
                matmul=lambda a, b: log.append(("matmul", True)) or a,
                nn=None if no_nn_f else SimpleNamespace(functional=SimpleNamespace()),
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    is_initialized=lambda: True,
                    device=lambda d: contextlib.nullcontext(d),
                    is_current_stream_capturing=lambda: False,
                    mem_get_info=lambda _d: (80 << 30, 96 << 30),
                    get_device_capability=lambda _d: (8, 9),
                    Stream=None if no_stream_cls else _Stream,
                    stream=_s_cm,
                    synchronize=lambda d: log.append(("default_sync", d)),
                    empty_cache=lambda: log.append(("empty_cache", True)),
                ),
            )
            self.assertTrue(_cw.schedule_async_torch_cuda_warmup(0, t_edge))
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st_cur = _cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                if st_cur is not None and st_cur.get("finished"):
                    break
                time.sleep(0.005)
            return log, bool(_cw._TORCH_WARMUP_CACHE.get(0, {}).get("done"))  # noqa: SLF001

        log_pre, done_pre = _run_edge_warmup(cancel_on_stream_enter=True)
        self.assertFalse(done_pre)
        self.assertNotIn(("matmul", True), log_pre)
        self.assertNotIn(("empty_cache", True), log_pre, "untouched CUDA cancel must skip empty_cache()")

        log_nonn, done_nonn = _run_edge_warmup(no_nn_f=True)
        self.assertTrue(done_nonn)
        self.assertIn(("matmul", True), log_nonn)
        self.assertIn(("stream_sync", True), log_nonn)

        log_nows, done_nows = _run_edge_warmup(no_nn_f=True, no_stream_cls=True)
        self.assertTrue(done_nows)
        self.assertIn(("default_sync", 0), log_nows)
        _cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)


if __name__ == "__main__":
    unittest.main()
