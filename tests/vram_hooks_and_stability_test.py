#!/usr/bin/env python3
"""Unit, concurrency, edge-case, and compiled mutation tests for Track E v2.1 VRAM hooks & stability (U5..U24, M2..M15).

Covers:
  - E1: in_free_memory() nested ContextVar, sibling clone() guard, detach(False) across all 4 Patchers,
        tight-GPU partial-unload escalation matrix (6/12/15/16/19.99/20/24/48 GB + 7.99/8 GiB headroom),
        high-VRAM zero-eviction, 5D latent_dims precedence & cold recording, _get_engine capacity_bytes,
        zero post-ensure thrash, plus compiled mutations M2, M2b, M3, M4, M4b.
  - E2: structured exc.qf_status == QF_ERR_OOM across stripped diagnostics, full-handle retire parity
        (DiT, FastVAE, H3VAE, FastCLIP, raw QFEngineHandle._retire_on_oom, both upscalers),
        reference_audio_pending() fail-closed protection, two-tier offload_to_ram vs release_all,
        qf_unload state-sync fidelity on retired=False and failed/busy unload paths, plus compiled M12.
  - E3: all 8 native components responding to free_memory/unload_all_models, sys.modules openh3_regenerate,
        6-registry _active_cuda_device_indices + bare cuda device empty_cache(), lock-safe non-blocking
        native & PyTorch upscaler cache (in_use guard) & FastCLIP atomic close_if_idle,
        FastCLIP partially_unload bounds, 3-attempt & runtime upscaler OOM retry, plus compiled M5, M13.
  - E4: QuantFuncUnloadVRAM node (modes x targets incl. all & connected_only, bundles, _AnyType symmetry,
        IS_CHANGED NaN, LoadedModel sync), plus compiled M6, M6b.
  - E5: zero cross-run error/OOM poisoning across DiT/H3/H3Image/FastVAE(4 ops)/H3VAE(2 ops)/FastCLIP/
        VSR(live)/PSSR(live)/ProgressiveSampler(live), session-first unload order (bytes_requested=0 non-OOM
        vs QF_UINT64_MAX OOM), _resolve_stage_cuda_device, plus compiled M7, M15.
  - E6: Krea-2 geometry validation (incl. invalid _qf_patch_size) & actionable recommendations,
        Stock LoRA fail-closed, 3-way Krea-2 BFL attention-only LoRA convert roundtrip & official docs URL,
        _normalize_image_slots_rows strict integer type boundary, plus compiled M8, M9, M9b.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
from unittest import mock

root = os.environ.get("COMFY_ROOT")
if not root or not (Path(root) / "comfy/model_management.py").is_file():
    print("[SKIP] vram_hooks_and_stability: set COMFY_ROOT to the tested host")
    raise SystemExit(77)

sys.path.insert(0, root)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.model_management as mm  # noqa: E402
import comfy.sample as csample  # noqa: E402
import torch  # noqa: E402

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "qf_track_e_suite"


def _load_plugin_package():
    existing = sys.modules.get(PKG_NAME)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        str(PLUGIN_ROOT / "__init__.py"),
        submodule_search_locations=[str(PLUGIN_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_script_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compile_mutated_fn(fn_obj, module_globals, old_snippet: str, new_snippet: str, label: str, *, owner_cls=None):
    """Compile and return a genuine mutated copy of a production function/method."""
    src = textwrap.dedent(inspect.getsource(fn_obj))
    cnt = src.count(old_snippet)
    if cnt != 1:
        raise AssertionError(f"{label}: expected 1 occurrence of snippet, found {cnt}")
    mut_src = src.replace(old_snippet, new_snippet, 1)
    ns = {}
    if owner_cls is not None:
        wrapped = (
            "def _qf_mut_factory(__class__):\n"
            + textwrap.indent(mut_src, "    ")
            + f"\n    return {fn_obj.__name__}\n"
        )
        exec(compile(wrapped, f"<mut_{label}>", "exec"), module_globals, ns)  # noqa: S102
        return ns["_qf_mut_factory"](owner_cls)
    exec(compile(mut_src, f"<mut_{label}>", "exec"), module_globals, ns)  # noqa: S102
    return ns[fn_obj.__name__]


plugin = _load_plugin_package()
qfe = importlib.import_module(f"{PKG_NAME}.qf_engine")
qfc = importlib.import_module(f"{PKG_NAME}.qf_capi")
qfm = importlib.import_module(f"{PKG_NAME}.qf_modelpatcher")
qfk2 = importlib.import_module(f"{PKG_NAME}.qf_krea2_modelpatcher")
qfh3m = importlib.import_module(f"{PKG_NAME}.qf_h3_modelpatcher")
qfh3im = importlib.import_module(f"{PKG_NAME}.qf_h3_image_modelpatcher")
qfh3v = importlib.import_module(f"{PKG_NAME}.qf_h3_vae")
qffv = importlib.import_module(f"{PKG_NAME}.qf_fast_vae")
qffc = importlib.import_module(f"{PKG_NAME}.qf_fast_clip")
qfup = importlib.import_module(f"{PKG_NAME}.qf_h3_latent_upscaler")
qfreg = importlib.import_module(f"{PKG_NAME}.qf_openh3_regenerate")
qfprog = importlib.import_module(f"{PKG_NAME}.qf_h3_progressive_sampler")
qfvsr = importlib.import_module(f"{PKG_NAME}.qf_vsr_common")
qfpssr = importlib.import_module(f"{PKG_NAME}.qf_pssr")
qfu = importlib.import_module(f"{PKG_NAME}.qf_unload")
lora_conv = _load_script_module("qf_lora_convert_track_e", PLUGIN_ROOT / "scripts" / "qf_lora_convert.py")

GIB = 1 << 30
MIB = 1 << 20
LORA_DOC_URL = "https://www.quantfunc.com/docs/lora-convert"


def _write_minimal_st(path: Path, keys: list[str]) -> Path:
    header = {}
    blob = bytearray()
    for k in keys:
        lo = len(blob)
        blob.extend(b"\x00\x00\x00\x00")
        header[k] = {"dtype": "F32", "shape": [1], "data_offsets": [lo, len(blob)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blob))
    return path


class _MockLazyEngine:
    """Minimal lazy engine stub supporting resident/unload/retire/session/ref-audio contracts."""

    def __init__(
        self,
        *,
        resident: int = 2 * GIB,
        device_id: int | None = 0,
        vram_budget_bytes: int = 0,
        unload_exc: Exception | None = None,
        ref_pending: bool = False,
        ref_pending_raises: bool = False,
        retire_ok: bool = True,
        has_open_session: bool = False,
        end_session_ok: bool = True,
        ident: tuple | None = None,
    ):
        self._resident = resident
        self.device_id = device_id
        self.vram_budget_bytes = vram_budget_bytes
        self.capacity_bytes = resident
        self.unload_exc = unload_exc
        self._ref_pending = ref_pending
        self._ref_pending_raises = ref_pending_raises
        self._retire_ok = retire_ok
        self._end_session_ok = end_session_ok
        self.current_session = ctypes.c_void_p(0x5555) if has_open_session else None
        self.xfm = ctypes.c_void_p(id(self))
        self._real = self
        self._ident = ident or ("xfm", ("mock", id(self)), id(self))
        self.calls: list[tuple] = []
        self.retired = False

    @property
    def materialized(self):
        return not self.retired

    def _engine_identity(self):
        return self._ident

    def resident_vram_bytes(self):
        return 0 if self.retired else self._resident

    def reference_audio_pending(self):
        if self._ref_pending_raises:
            raise RuntimeError("ref_pending query boom")
        return self._ref_pending

    def end_session_if_open(self):
        was = self.current_session is not None
        self.calls.append(("end_session", was))
        if not self._end_session_ok:
            return was, False
        self.current_session = None
        return was, True

    def unload_vram(self, req=qfe.QF_UINT64_MAX):
        self.calls.append(("unload_vram", int(req)))
        if self.unload_exc is not None:
            raise self.unload_exc
        if int(req) == 0:
            freed = self._resident
            self._resident = 0
            return freed
        freed = min(self._resident, int(req))
        self._resident = max(0, self._resident - freed)
        return freed

    def retire_for_full_unload(self):
        self.calls.append(("retire",))
        if not self._retire_ok:
            return False
        self.retired = True
        self._resident = 0
        self._real = None
        return True

    def ensure(self):
        self.calls.append(("ensure",))
        return self

    def ensure_if_cached(self):
        return None if self.retired else self


class _DummyPatcherModel(torch.nn.Module):
    def __init__(self, eng):
        super().__init__()
        self._qf = eng
        self._qf_needs_begin = False
        self._qf_pending_warm_bytes = 0
        self._qf_evicted_since_last_session = False
        self._scratch_cleared = 0
        self._sched_cleared = 0
        self._qf_patchers = set()

    def _release_scratch_buffers(self):
        self._scratch_cleared += 1

    def _clear_schedule_cache(self):
        self._sched_cleared += 1


class _MockFastClipLib:
    def __init__(self, *, resident: int = 512 * MIB, unload_st: int = qfc.QF_OK, encode_st: int = qfc.QF_OK):
        self.resident = resident
        self.unload_st = unload_st
        self.encode_st = encode_st
        self.last_error = b"QF:FC_99"
        self.calls: list[tuple] = []

    def qf_last_error(self):
        return self.last_error

    def qf_clip_resident_vram_bytes(self, _h, out_ptr):
        out_ptr._obj.value = self.resident
        return qfc.QF_OK

    def qf_clip_unload_vram(self, _h, freed_ptr):
        self.calls.append(("unload", self.unload_st))
        if self.unload_st != qfc.QF_OK:
            return self.unload_st
        freed = self.resident
        self.resident = 0
        freed_ptr._obj.value = freed
        return qfc.QF_OK

    def qf_clip_encode(self, _h, _ep):
        self.calls.append(("encode", self.encode_st))
        return self.encode_st

    def qf_clip_destroy(self, _h):
        self.calls.append(("destroy",))
        self.resident = 0


def _make_fast_clip_patcher(
    lib: _MockFastClipLib,
    *,
    device_id: int = 0,
    unload_after_encode: bool = False,
    attach_fn=None,
):
    info = qfc.QFClipInfo()
    info.hidden_size = 16
    info.num_layers = 2
    info.max_seq_len = 32
    info.act_dtype = qfc.QF_DTYPE_FP32
    holder = qffc._FastClipHandleHolder(
        lib=lib,
        clip_handle=ctypes.c_void_p(0xC100 + (id(lib) & 0xFFF)),
        info=info,
        device_id=device_id,
        unload_after_encode=unload_after_encode,
    )
    cond_model = torch.nn.Module()
    cond_model.transformer = torch.nn.Module()
    base_patcher = types.SimpleNamespace(
        load_device=torch.device("cuda", device_id),
        offload_device=torch.device("cpu"),
        hook_mode=None,
    )
    fake_clip = types.SimpleNamespace(cond_stage_model=cond_model, patcher=base_patcher)
    (attach_fn or qffc._attach_fast_clip_adapters)(fake_clip, holder, {}, torch)
    return fake_clip, fake_clip.patcher, holder


def _make_h3_vae_patcher(eng):
    _, h3_comfy_cls = qfh3v._get_comfy_vae_classes()
    mdl = _DummyPatcherModel(eng)
    mdl.spec = types.SimpleNamespace(
        arch="sol", latent_channels=24, out_channels=3, vae_ratio=16, vae_ratio_t=4,
        latents_mean=[0.0] * 24, latents_std=[1.0] * 24,
    )
    mdl.latent_channels = 24
    mdl.out_channels = 3
    mdl.vae_ratio = 16
    mdl.vae_ratio_t = 4
    mdl._qf_is_native_vae = True
    mdl.compute_dtype = torch.float32
    vae = h3_comfy_cls(mdl, device=torch.device("cpu"), vae_dtype=torch.float32)
    return vae, vae.patcher


class TestTrackE1DetachContextVarAndTightGpu(unittest.TestCase):
    """U5, U5b, U6 (M2/M2b), U7, U7b, U8, U9 (M3), U10, U10b, U10c, U11 (M4/M4b)."""

    def test_e1_detach_false_inside_vs_outside_free_memory_all_patchers(self):
        """U5: detach(False) offloads native VRAM inside in_free_memory() across all 4 Patcher classes, no-op outside."""
        # 1) QFModelPatcher
        eng_dit = _MockLazyEngine(resident=4 * GIB, has_open_session=True)
        mdl_dit = _DummyPatcherModel(eng_dit)
        p_dit = qfm.QFModelPatcher(mdl_dit, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_dit.detach(unpatch_all=False)
        self.assertEqual(eng_dit.calls, [])
        self.assertEqual(mdl_dit._scratch_cleared, 0)

        tok = qfe._enter_free_memory()
        try:
            p_dit.detach(unpatch_all=False)
        finally:
            qfe._exit_free_memory(tok)
        self.assertIn(("end_session", True), eng_dit.calls)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_dit.calls)
        self.assertNotIn(("retire",), eng_dit.calls)
        self.assertEqual(eng_dit.resident_vram_bytes(), 0)
        self.assertEqual(mdl_dit._scratch_cleared, 1)

        # 2) _QuantFuncFastVaePatcher (soft free_memory -> 0 FullEvict keeps Host backup warm; hard unload_all -> QF_UINT64_MAX ReleaseAll)
        fv_patcher_cls, _ = qffv._get_fast_comfy_vae_classes()
        eng_fv = _MockLazyEngine(resident=1 * GIB)
        mdl_fv = _DummyPatcherModel(eng_fv)
        p_fv = fv_patcher_cls(mdl_fv, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_fv.detach(unpatch_all=False)
        self.assertEqual(eng_fv.calls, [])
        tok = qfe._enter_free_memory()
        try:
            p_fv.detach(unpatch_all=False)
        finally:
            qfe._exit_free_memory(tok)
        self.assertEqual(eng_fv.calls, [("unload_vram", 0)])
        self.assertEqual(eng_fv.resident_vram_bytes(), 0)

        eng_fv_hard = _MockLazyEngine(resident=1 * GIB, retire_ok=False)
        mdl_fv_hard = _DummyPatcherModel(eng_fv_hard)
        p_fv_hard = fv_patcher_cls(mdl_fv_hard, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        tok_fv_u = qfe._enter_unload_all_models()
        try:
            p_fv_hard.detach(unpatch_all=True)
        finally:
            qfe._exit_unload_all_models(tok_fv_u)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_fv_hard.calls)
        self.assertEqual(eng_fv_hard.resident_vram_bytes(), 0)

        # 3) _QuantFuncH3VaePatcher (soft free_memory -> 0 FullEvict keeps Host backup warm; hard unload_all -> QF_UINT64_MAX ReleaseAll)
        eng_h3v = _MockLazyEngine(resident=1 * GIB)
        _vae_h3, p_h3v = _make_h3_vae_patcher(eng_h3v)
        p_h3v.detach(unpatch_all=False)
        self.assertEqual(eng_h3v.calls, [])
        tok = qfe._enter_free_memory()
        try:
            p_h3v.detach(unpatch_all=False)
        finally:
            qfe._exit_free_memory(tok)
        self.assertEqual(eng_h3v.calls, [("unload_vram", 0)])
        self.assertEqual(eng_h3v.resident_vram_bytes(), 0)

        eng_h3v_hard = _MockLazyEngine(resident=1 * GIB, retire_ok=False)
        _vae_h3_hard, p_h3v_hard = _make_h3_vae_patcher(eng_h3v_hard)
        tok_u = qfe._enter_unload_all_models()
        try:
            p_h3v_hard.detach(unpatch_all=True)
        finally:
            qfe._exit_unload_all_models(tok_u)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_h3v_hard.calls)
        self.assertEqual(eng_h3v_hard.resident_vram_bytes(), 0)

        # 4) _FastClipPatcher
        lib_fc = _MockFastClipLib(resident=768 * MIB)
        _clip, p_fc, hld_fc = _make_fast_clip_patcher(lib_fc)
        try:
            p_fc.detach(unpatch_all=False)
            self.assertEqual(lib_fc.calls, [])
            tok = qfe._enter_free_memory()
            try:
                p_fc.detach(unpatch_all=False)
            finally:
                qfe._exit_free_memory(tok)
            self.assertEqual(lib_fc.calls, [("unload", qfc.QF_OK)])
            self.assertEqual(hld_fc.resident_vram_bytes(), 0)
        finally:
            hld_fc.close()

    def test_e1_nested_free_memory_contextvar_and_sibling_clone_guard(self):
        """U5b: nested ContextVar restore + exception safety + sibling clone() protection."""
        eng0 = _MockLazyEngine(resident=3 * GIB)
        mdl0 = _DummyPatcherModel(eng0)
        p0 = qfm.QFModelPatcher(mdl0, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p0_clone = p0.clone()

        eng1 = _MockLazyEngine(resident=2 * GIB)
        mdl1 = _DummyPatcherModel(eng1)
        p1 = qfm.QFModelPatcher(mdl1, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

        self.assertFalse(qfe.in_free_memory())
        tok_outer = qfe._enter_free_memory(keep_loaded=(p0_clone,))
        try:
            self.assertTrue(qfe.in_free_memory())
            p0.detach(unpatch_all=False)
            self.assertEqual(eng0.calls, [])
            with self.assertRaisesRegex(RuntimeError, "inner boom"):
                tok_inner = qfe._enter_free_memory(keep_loaded=(p1,))
                try:
                    self.assertTrue(qfe.is_handle_protected_in_free_memory(p0, mdl0, eng0))
                    self.assertTrue(qfe.is_handle_protected_in_free_memory(p1, mdl1, eng1))
                    qfe.note_free_memory_native_freed(128 * MIB)
                    raise RuntimeError("inner boom")
                finally:
                    qfe._exit_free_memory(tok_inner)
            self.assertTrue(qfe.in_free_memory())
            self.assertEqual(tok_outer[3][0], 128 * MIB)
            self.assertTrue(qfe.is_handle_protected_in_free_memory(p0, mdl0, eng0))
            self.assertFalse(qfe.is_handle_protected_in_free_memory(p1, mdl1, eng1))
        finally:
            qfe._exit_free_memory(tok_outer)
        self.assertFalse(qfe.in_free_memory())

        tok2 = qfe._enter_free_memory()
        try:
            with qfe.active_stage_patchers(p0_clone):
                p0.detach(unpatch_all=False)
                self.assertEqual(eng0.calls, [])
        finally:
            qfe._exit_free_memory(tok2)

    def test_mutation_m2_and_m2b_compiled_detach_and_contextvar_guards(self):
        """U6 (compiled M2 & M2b): real compiled mutations of detach() & _exit_free_memory() kill U5/U5b oracles."""
        # M2: compile QFModelPatcher.detach with qfe.in_free_memory() -> False
        mut_detach_m2 = _compile_mutated_fn(
            qfm.QFModelPatcher.detach,
            qfm.__dict__,
            "and qfe.in_free_memory()",
            "and False",
            "m2_detach",
            owner_cls=qfm.QFModelPatcher,
        )
        eng_m2 = _MockLazyEngine(resident=2 * GIB)
        p_m2 = qfm.QFModelPatcher(_DummyPatcherModel(eng_m2), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        tok = qfe._enter_free_memory()
        try:
            mut_detach_m2(p_m2, unpatch_all=False)
        finally:
            qfe._exit_free_memory(tok)
        with self.assertRaises(AssertionError):
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_m2.calls)

        # M2b-1: compile _exit_free_memory with _IN_FREE_MEMORY.reset(tok_flag) -> _IN_FREE_MEMORY.set(False)
        mut_exit_m2b = _compile_mutated_fn(
            qfe._exit_free_memory,
            qfe.__dict__,
            "_IN_FREE_MEMORY.reset(tok_flag)",
            "_IN_FREE_MEMORY.set(False)",
            "m2b_exit_ctxvar",
        )
        tok_out = qfe._enter_free_memory()
        try:
            tok_in = qfe._enter_free_memory()
            mut_exit_m2b(tok_in)
            with self.assertRaises(AssertionError):
                self.assertTrue(qfe.in_free_memory())
        finally:
            qfe._exit_free_memory(tok_out)
        self.assertFalse(qfe.in_free_memory())

        # M2b-2: compile QFModelPatcher.detach disabling sibling clone protection
        mut_detach_sib = _compile_mutated_fn(
            qfm.QFModelPatcher.detach,
            qfm.__dict__,
            "if do_free_mem_soft_offload and qfe.is_handle_protected_in_free_memory(",
            "if False and qfe.is_handle_protected_in_free_memory(",
            "m2b_sibling_guard",
            owner_cls=qfm.QFModelPatcher,
        )
        eng_sib = _MockLazyEngine(resident=2 * GIB)
        p_sib = qfm.QFModelPatcher(_DummyPatcherModel(eng_sib), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_sib_clone = p_sib.clone()
        tok_sib = qfe._enter_free_memory(keep_loaded=(p_sib_clone,))
        try:
            mut_detach_sib(p_sib, unpatch_all=False)
        finally:
            qfe._exit_free_memory(tok_sib)
        with self.assertRaises(AssertionError):
            self.assertEqual(eng_sib.calls, [])

    def test_e1_tight_gpu_free_memory_partial_escalates_and_flushes_cache(self):
        """U7: Continuous 75% escalation in free_memory: <75% stays surgical_partial, >=75% escalates to QF_UINT64_MAX & flushes empty_cache."""
        cuda0 = torch.device("cuda", 0)
        # (a) Small request (<75%): stays bounded surgical partial unload and still flushes torch empty_cache
        eng_part = _MockLazyEngine(resident=int(13.49 * GIB), device_id=0)
        mdl_part = _DummyPatcherModel(eng_part)
        mdl_part._qf_pending_warm_bytes = 512 * MIB
        p_part = qfm.QFModelPatcher(mdl_part, load_device=cuda0, offload_device=torch.device("cpu"))
        empty_calls_part = [0]

        def _fake_orig_free_part(mem_req, dev, *a, **kw):
            p_part.partially_unload(torch.device("cpu"), int(1.8 * GIB))

        orig_hook = mm.free_memory
        try:
            with (
                mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=15 * GIB),
                mock.patch.object(mm, "get_free_memory", side_effect=[1 * GIB, 3 * GIB]),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls_part.__setitem__(0, empty_calls_part[0] + 1)),
            ):
                mm.free_memory = _fake_orig_free_part
                plugin._install_vram_lifecycle_hooks()
                mm.free_memory(int(2.8 * GIB), cuda0)
        finally:
            mm.free_memory = orig_hook

        self.assertEqual(
            [c for c in eng_part.calls if c[0] == "unload_vram"],
            [("unload_vram", int(1.8 * GIB))],
        )
        self.assertEqual(getattr(mdl_part, "_qf_eviction_state", None), "surgical_partial")
        self.assertTrue(mdl_part._qf_evicted_since_last_session)
        self.assertGreaterEqual(empty_calls_part[0], 1)

        # (b) Large request (>=75%): escalates cleanly to QF_UINT64_MAX, clears pending bytes & flushes empty_cache
        eng = _MockLazyEngine(resident=int(13.49 * GIB), device_id=0)
        mdl = _DummyPatcherModel(eng)
        mdl._qf_pending_warm_bytes = 512 * MIB
        p = qfm.QFModelPatcher(mdl, load_device=cuda0, offload_device=torch.device("cpu"))
        empty_calls = [0]

        def _fake_orig_free(mem_req, dev, *a, **kw):
            p.partially_unload(torch.device("cpu"), int(10.5 * GIB))

        try:
            with (
                mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=15 * GIB),
                mock.patch.object(mm, "get_free_memory", side_effect=[1 * GIB, 14 * GIB]),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.__setitem__(0, empty_calls[0] + 1)),
            ):
                mm.free_memory = _fake_orig_free
                plugin._install_vram_lifecycle_hooks()
                mm.free_memory(int(10.5 * GIB), cuda0)
        finally:
            mm.free_memory = orig_hook

        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng.calls)
        self.assertEqual(mdl._qf_pending_warm_bytes, 0)
        self.assertEqual(getattr(mdl, "_qf_eviction_state", None), "evicted")
        self.assertTrue(mdl._qf_evicted_since_last_session)
        self.assertGreaterEqual(empty_calls[0], 1)

    def test_e1_tight_gpu_evict_full_vram_tier_matrix(self):
        """U7b: Verify zero 20G/8G cliffs across all VRAM tiers (6G..96G); escalation follows continuous 4*want>=3*resident."""
        cuda0 = torch.device("cuda", 0)
        cases = (
            # (label, total_vram, budget, resident, want, surgical_partial, expect_full)
            ("96G_small_req_partial", 96 * GIB, 0, int(13.49 * GIB), int(1.8 * GIB), False, False),
            ("48G_L40S_H3_partial", 48 * GIB, 0, int(13.49 * GIB), int(0.8 * GIB), False, False),
            ("24G_4090_H3_partial", 24 * GIB, 0, int(13.49 * GIB), int(1.8 * GIB), False, False),
            ("20G_exact_no_cliff_partial", 20 * GIB, 0, int(14.0 * GIB), int(1.0 * GIB), False, False),
            ("19.99G_no_cliff_partial", 20 * GIB - 1, 0, int(14.0 * GIB), int(1.0 * GIB), False, False),
            ("16G_no_8g_cliff_partial", 16 * GIB, 0, int(13.49 * GIB), int(1.8 * GIB), False, False),
            ("15G_T4_H3_partial", 15 * GIB, 0, int(13.49 * GIB), int(1.8 * GIB), False, False),
            ("12G_H3_partial", 12 * GIB, 0, int(8.0 * GIB), int(1.8 * GIB), False, False),
            ("8G_H3_image_vae_partial", 8 * GIB, 0, int(6.71 * GIB), int(1.8 * GIB), False, False),
            ("6G_budget_5600M_partial", 16 * GIB, 5600 * MIB, int(4.0 * GIB), int(1.0 * GIB), False, False),
            ("8G_exact_75pct_minus_1_partial", 8 * GIB, 0, 6 * GIB, int(4.5 * GIB) - 1, False, False),
            ("8G_exact_75pct_escalates", 8 * GIB, 0, 6 * GIB, int(4.5 * GIB), False, True),
            ("48G_exact_75pct_escalates", 48 * GIB, 0, 16 * GIB, 12 * GIB, False, True),
            ("6G_small_candidate_75pct_escalates", 6 * GIB, 0, 2 * GIB, int(1.5 * GIB), False, True),
            ("surgical_partial_true_blocks_escalation", 8 * GIB, 0, 6 * GIB, int(5.0 * GIB), True, False),
        )
        for label, tot, bud, res, want, surgical, expect_full in cases:
            eng = _MockLazyEngine(resident=res, device_id=0, vram_budget_bytes=bud)
            mdl = _DummyPatcherModel(eng)
            p = qfm.QFModelPatcher(mdl, load_device=cuda0, offload_device=torch.device("cpu"))
            tok = qfe._enter_free_memory()
            try:
                with mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=tot):
                    p.partially_unload(torch.device("cpu"), want, surgical_partial=surgical)
            finally:
                qfe._exit_free_memory(tok)
            unload_args = [c[1] for c in eng.calls if c[0] == "unload_vram"]
            self.assertEqual(len(unload_args), 1, label)
            if expect_full:
                self.assertEqual(unload_args[0], qfe.QF_UINT64_MAX, label)
            else:
                self.assertEqual(unload_args[0], want, label)

    def test_e1_high_vram_gpu_zero_eviction_and_m3_compiled_mutation(self):
        """U8 & U9 (compiled M3): High-VRAM GPU executes 0 untracked evictions; compiled M3 mutant triggers reclaim."""
        cuda0 = torch.device("cuda", 0)
        lib_fc = _MockFastClipLib(resident=512 * MIB)
        _clip, _p_fc, hld_fc = _make_fast_clip_patcher(lib_fc, device_id=0)
        orig_hook = mm.free_memory
        try:
            # Positive U8: ample VRAM -> reclaim_untracked_native_vram NOT called, 0 unloads
            reclaim_calls = [0]
            with (
                mock.patch.object(mm, "get_free_memory", return_value=20 * GIB),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    qfu,
                    "reclaim_untracked_native_vram",
                    side_effect=lambda *a, **k: reclaim_calls.__setitem__(0, reclaim_calls[0] + 1) or 0,
                ),
            ):
                mm.free_memory = lambda *a, **kw: None
                plugin._install_vram_lifecycle_hooks()
                mm.free_memory(int(2.8 * GIB), cuda0)
            self.assertEqual(reclaim_calls[0], 0)
            self.assertEqual(lib_fc.calls, [])

            # Compiled M3: mutate __init__._install_vram_lifecycle_hooks (still_short = True)
            # AND mutate qfu.reclaim_untracked_native_vram (drop early _enough() short-circuit)
            mut_install_m3 = _compile_mutated_fn(
                plugin._install_vram_lifecycle_hooks,
                plugin.__dict__,
                "still_short = mm.get_free_memory(device) < memory_required",
                "still_short = True",
                "m3_still_short",
            )
            mut_reclaim_m3 = _compile_mutated_fn(
                qfu.reclaim_untracked_native_vram,
                qfu.__dict__,
                "if _enough():\n        return 0",
                "if False:\n        return 0",
                "m3_reclaim_guard",
            )
            with (
                mock.patch.object(mm, "get_free_memory", return_value=20 * GIB),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()),
                mock.patch.object(torch.cuda, "empty_cache", return_value=None),
                mock.patch.object(qfu, "reclaim_untracked_native_vram", side_effect=mut_reclaim_m3),
            ):
                mm.free_memory = lambda *a, **kw: None
                mut_install_m3()
                mm.free_memory(int(2.8 * GIB), cuda0)
            with self.assertRaises(AssertionError):
                self.assertEqual(lib_fc.calls, [])
        finally:
            mm.free_memory = orig_hook
            hld_fc.close()

    def test_e1_5d_latent_dims_get_engine_capacity_zero_thrash_and_m4_m4b(self):
        """U10, U10b, U10c, U11 (compiled M4/M4b): cold 5D recording, explicit override, live _get_engine capacity, 0 thrash."""
        class _ColdModel(qfm.QFSessionModelMixin):
            def __init__(self, eng):
                self._qf = eng
                self._qf_last_latent_dims = None
                self._qf_last_vram_need_bytes = 0
                self.device = torch.device("cpu")
                self.current_patcher = None
                self._qf_load_device = torch.device("cuda", 0)
                self.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16, latent_channels=16)

            def memory_required(self, input_shape, cond_shapes=None):
                return qfm.QFSessionModelMixin.memory_required(self, input_shape, cond_shapes=cond_shapes)

        cold_obj = types.SimpleNamespace(
            bytes=13 * GIB, working_set_floor_bytes=2 * GIB, note=None,
            effective_model_bytes=lambda *_a, **_k: 13 * GIB,
        )
        seen_dims = []
        cold_eng = types.SimpleNamespace(
            ensure_if_cached=lambda: None,
            cold_vram_need_bytes=lambda: cold_obj,
            vram_budget_bytes=0,
            vram_need_bytes=lambda d: (seen_dims.append(list(d)) or 3 * GIB),
            resident_vram_bytes=lambda: 0,
            capacity_bytes=0,
            device_id=0,
        )
        m = _ColdModel(cold_eng)
        with mock.patch.object(qfe, "wddm_safety_margin_delta_bytes", return_value=0):
            m.memory_required((1, 16, 31, 60, 104))
        self.assertEqual(m._qf_last_latent_dims, [1, 16, 31, 60, 104])

        # U10b: explicit latent_dims in _stage_needed_free_bytes overrides stale T=31 with T=61
        with mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=16 * GIB):
            m._stage_needed_free_bytes(torch.device("cuda", 0), width=1664, height=960, latent_dims=(1, 16, 61, 60, 104))
        self.assertEqual(seen_dims[-1], [1, 16, 61, 60, 104])
        self.assertEqual(m._qf_last_latent_dims, [1, 16, 61, 60, 104])

        # Compiled M4: dropping cold _qf_last_latent_dims assignment fails U10 oracle
        mut_mem_req = _compile_mutated_fn(
            qfm.QFSessionModelMixin.memory_required,
            qfm.__dict__,
            "self._qf_last_latent_dims = list(self._qf_engine_latent_dims(input_shape, strict=False))",
            "pass",
            "m4_cold_5d",
            owner_cls=qfm.QFSessionModelMixin,
        )
        m_m4 = _ColdModel(cold_eng)
        with mock.patch.object(qfe, "wddm_safety_margin_delta_bytes", return_value=0):
            mut_mem_req(m_m4, (1, 16, 31, 60, 104))
        with self.assertRaises(AssertionError):
            self.assertEqual(m_m4._qf_last_latent_dims, [1, 16, 31, 60, 104])

        # Compiled M4b: prioritizing stale _qf_last_latent_dims over explicit latent_dims fails U10b oracle
        mut_stage_need = _compile_mutated_fn(
            qfm.QFSessionModelMixin._stage_needed_free_bytes,
            qfm.__dict__,
            "if latent_dims is not None:",
            "if latent_dims is not None and getattr(self, '_qf_last_latent_dims', None) is None:",
            "m4b_explicit_precedence",
            owner_cls=qfm.QFSessionModelMixin,
        )
        m_m4b = _ColdModel(cold_eng)
        m_m4b._qf_last_latent_dims = [1, 16, 31, 60, 104]
        seen_dims.clear()
        with mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=16 * GIB):
            mut_stage_need(m_m4b, torch.device("cuda", 0), width=1664, height=960, latent_dims=(1, 16, 61, 60, 104))
        with self.assertRaises(AssertionError):
            self.assertEqual(seen_dims[-1], [1, 16, 61, 60, 104])

        # U10c: partially_load executes 0 speculative unload_vram after eng.ensure()
        eng_load = _MockLazyEngine(resident=0, device_id=0)
        eng_load.cold_vram_need_bytes = lambda: cold_obj
        mdl_load = _DummyPatcherModel(eng_load)
        p_load = qfm.QFModelPatcher(mdl_load, load_device=torch.device("cuda", 0), offload_device=torch.device("cpu"))
        with (
            mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=16 * GIB),
            mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", return_value=0),
            mock.patch.object(qfm, "_maybe_soft_empty_torch_cache", return_value=None),
            mock.patch.object(mm, "get_total_memory", return_value=16 * GIB),
        ):
            p_load.partially_load(torch.device("cuda", 0), extra_memory=0)
        self.assertEqual([c for c in eng_load.calls if c[0] == "unload_vram"], [])
        self.assertIn(("ensure",), eng_load.calls)

        # U10 live _get_engine behavioral check:
        #   - rec_mode == 1 (15/16 GB H3 under Track E E1-c work_floor) narrows capacity_bytes truthfully to max(actual_res, min_off)
        #   - rec_mode == 0 preserves cold_bytes per W1 (b346ce17 / host_ram_release_test.py P01+P02)
        saved_cache = dict(plugin._PIPELINE_CACHE)
        try:
            for rec_mode, cold_b, min_off, actual_res, want_cap in (
                (1, int(13.49 * GIB), 3 * GIB, 10 * GIB, 10 * GIB),
                (1, int(13.49 * GIB), 3 * GIB, 2 * GIB, 3 * GIB),
                (0, int(12.9 * GIB), 3 * GIB, int(9.8 * GIB), int(12.9 * GIB)),
            ):
                plugin._PIPELINE_CACHE.clear()
                fake_lib = object()

                class _FakeCreatedEng:
                    def __init__(self, res=actual_res, cap=cold_b):
                        self.xfm = object()
                        self.lib = fake_lib
                        self.capacity_bytes = cap
                        self.host_weight_bytes = cap
                        self._res = res

                    def resident_vram_bytes(self):
                        return self._res

                cold_need = qfe.ColdNeed(cold_b, None, min_off, 2 * GIB, rec_mode)
                with (
                    mock.patch.object(qfe, "_LIB", fake_lib),
                    mock.patch.object(qfe, "library_identity", return_value=("id", 1)),
                    mock.patch.object(plugin, "_prepare_params", return_value=object()),
                    mock.patch.object(plugin, "_estimate_vram_cached", return_value=cold_need),
                    mock.patch.object(qfe.QFEngineHandle, "create", return_value=_FakeCreatedEng()),
                ):
                    eng_got, _ = plugin._get_engine(f"/u10_{rec_mode}_{actual_res}.safetensors", {"model_arch": "minimax_h3"}, device_id=0)
                self.assertEqual(eng_got.capacity_bytes, want_cap, (rec_mode, actual_res))
                self.assertEqual(eng_got.host_weight_bytes, cold_b)
        finally:
            plugin._PIPELINE_CACHE.clear()
            plugin._PIPELINE_CACHE.update(saved_cache)


class TestTrackE2OomStatusAndTwoTier(unittest.TestCase):
    """U12a, U12b (compiled M12), U13, and qf_unload state-sync fidelity."""

    def test_e2_structured_qf_status_oom_retire_parity_all_handles(self):
        """U12a: stripped qf_status==QF_ERR_OOM retires all handle types; non-OOM & ref_audio (incl. raising & concurrent) safe."""
        oom_exc = qfe.make_status_runtime_error("qf_xfm_unload_vram failed (status 3): QF:VM_99", qfe.QF_ERR_OOM)
        self.assertTrue(qfe.is_oom_exception(oom_exc))
        non_oom_exc = qfe.make_status_runtime_error("qf_xfm_unload_vram failed (status 5): QF:VM_55", qfe.QF_ERR_BUSY)
        self.assertFalse(qfe.is_oom_exception(non_oom_exc))

        # 1) QFModelPatcher.partially_unload retires on qf_status=3
        eng_oom = _MockLazyEngine(resident=3 * GIB, unload_exc=oom_exc)
        mdl_oom = _DummyPatcherModel(eng_oom)
        p_oom = qfm.QFModelPatcher(mdl_oom, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        freed = p_oom.partially_unload(torch.device("cpu"), 1 * GIB)
        self.assertEqual(freed, 3 * GIB)
        self.assertTrue(eng_oom.retired)
        self.assertFalse(mdl_oom._qf_evicted_since_last_session)

        # 2) FastVAE & H3VAE patchers retire on Host RAM OOM during partially_unload & detach
        fv_patcher_cls, _ = qffv._get_fast_comfy_vae_classes()
        eng_fv_oom = _MockLazyEngine(resident=1 * GIB, unload_exc=oom_exc)
        p_fv_oom = fv_patcher_cls(_DummyPatcherModel(eng_fv_oom), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        self.assertEqual(p_fv_oom.partially_unload(torch.device("cpu"), 1 * GIB), 1 * GIB)
        self.assertTrue(eng_fv_oom.retired)

        eng_h3_oom = _MockLazyEngine(resident=1 * GIB, unload_exc=oom_exc)
        _vh3, p_h3_oom = _make_h3_vae_patcher(eng_h3_oom)
        self.assertEqual(p_h3_oom.partially_unload(torch.device("cpu"), 1 * GIB), 1 * GIB)
        self.assertTrue(eng_h3_oom.retired)

        # 3) Non-OOM (status=5) NEVER retires
        eng_busy = _MockLazyEngine(resident=3 * GIB, unload_exc=non_oom_exc)
        freed_b, ret_b = qfe.offload_handle_vram_with_oom_fallback(eng_busy, qfe.QF_UINT64_MAX, allow_retire=True)
        self.assertEqual((freed_b, ret_b), (0, False))
        self.assertFalse(eng_busy.retired)

        # 4) reference_audio_pending() == True AND raising exception BOTH fail-closed (0 retire)
        for eng_guard in (
            _MockLazyEngine(resident=3 * GIB, unload_exc=oom_exc, ref_pending=True),
            _MockLazyEngine(resident=3 * GIB, unload_exc=oom_exc, ref_pending_raises=True),
        ):
            freed_r, ret_r = qfe.offload_handle_vram_with_oom_fallback(eng_guard, qfe.QF_UINT64_MAX, allow_retire=True)
            self.assertEqual((freed_r, ret_r), (0, False))
            self.assertFalse(eng_guard.retired)

        # 5) FastCLIP holder closes atomically on qf_status=3 when idle, refuses when _encoding_depth > 0
        lib_fc = _MockFastClipLib(resident=512 * MIB, unload_st=qfc.QF_ERR_OOM)
        _c, _p, hld_fc = _make_fast_clip_patcher(lib_fc)
        freed_fc, ret_fc = qfe.offload_handle_vram_with_oom_fallback(hld_fc, allow_retire=True)
        self.assertEqual((freed_fc, ret_fc), (512 * MIB, True))
        self.assertTrue(hld_fc._closed)
        self.assertIn(("destroy",), lib_fc.calls)

        # 6) Raw unshared QFEngineHandle retires via _retire_on_oom (respects concurrent retain_reference_audio!)
        destroyed = [0]
        raw_lib = types.SimpleNamespace(
            qf_xfm_unload_vram=lambda _x, _r, _f: qfc.QF_ERR_OOM,
            qf_xfm_destroy=lambda _x: destroyed.__setitem__(0, destroyed[0] + 1),
            qf_xfm_resident_vram_bytes=lambda _x, out: (setattr(out._obj, "value", 1 * GIB), qfc.QF_OK)[1],
            qf_last_error=lambda: b"host ram alloc failed",
        )
        raw_h = qfe.QFEngineHandle(raw_lib, ctypes.c_void_p(0x7777), capacity_bytes=1 * GIB)
        freed_raw, ret_raw = qfe.offload_handle_vram_with_oom_fallback(raw_h, qfe.QF_UINT64_MAX, allow_retire=True)
        self.assertEqual((freed_raw, ret_raw), (1 * GIB, True))
        self.assertEqual(destroyed[0], 1)
        self.assertIsNone(raw_h.xfm)

        # TOCTOU defense: if retain_reference_audio() is set concurrently, _retire_on_oom() MUST refuse
        # without clearing _reference_audio_pending or destroying xfm!
        destroyed_ref = [0]
        raw_lib_ref = types.SimpleNamespace(
            qf_xfm_unload_vram=lambda _x, _r, _f: qfc.QF_ERR_OOM,
            qf_xfm_destroy=lambda _x: destroyed_ref.__setitem__(0, destroyed_ref[0] + 1),
            qf_last_error=lambda: b"host ram alloc failed",
        )
        raw_h_ref = qfe.QFEngineHandle(raw_lib_ref, ctypes.c_void_p(0x7778), capacity_bytes=1 * GIB)
        try:
            raw_h_ref.retain_reference_audio(object())
            self.assertFalse(raw_h_ref._retire_on_oom())
            self.assertTrue(raw_h_ref.reference_audio_pending())
            self.assertIsNotNone(raw_h_ref.xfm)
            self.assertEqual(destroyed_ref[0], 0)
        finally:
            raw_h_ref.reference_audio_copy_completed()
            raw_h_ref._reference_audio_owner = None
            raw_h_ref._destroy_for_shutdown()

        # 7) Both Upscaler caches (qf_h3_latent_upscaler & qf_openh3_regenerate) invalidate & destroy on QF_ERR_OOM
        up_destroyed = []
        up_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=lambda _h, _r, _f: qfc.QF_ERR_OOM,
            qf_upscaler_destroy=lambda h: up_destroyed.append(h),
        )
        up_key = (("mock", 1), "/tmp/u.st", 0, 0, 0, b"{}")
        up_entry = qfup._CachedUpscalerEntry(up_key, up_lib, ctypes.c_void_p(0x8811))
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[up_key] = up_entry
        try:
            qfup.unload_native_upscaler_cache_vram(device_id=0)
            self.assertTrue(up_entry.retired)
            self.assertEqual(len(up_destroyed), 1)
        finally:
            qfup.clear_native_upscaler_cache()

        regen_destroyed = []
        regen_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=lambda _h, _r, _f: qfc.QF_ERR_OOM,
            qf_upscaler_destroy=lambda h: regen_destroyed.append(h),
        )
        regen_key = ((("id", id(regen_lib)), "/tmp/reg_oom.st", (1, 1), (1, 1)), 0, 0, "auth", 0)
        regen_entry = qfreg._UpscalerCacheEntry(0x8822, regen_lib)
        with qfreg._UPSCALER_CACHE_LOCK:
            qfreg._UPSCALER_CACHE[regen_key] = regen_entry
        try:
            qfreg.unload_upscaler_cache_vram(device_id=0)
            self.assertTrue(regen_entry.retired)
            self.assertEqual(regen_destroyed, [0x8822])
        finally:
            qfreg.clear_upscaler_cache()

    def test_mutation_m12_compiled_structured_oom_status_guard(self):
        """U12b (compiled M12): removing qf_status == QF_ERR_OOM from is_oom_exception kills stripped OOM retire."""
        stripped_oom = qfe.make_status_runtime_error("QF:VM_99", qfe.QF_ERR_OOM)
        self.assertTrue(qfe.is_oom_exception(stripped_oom))
        eng_ok = _MockLazyEngine(resident=2 * GIB, unload_exc=stripped_oom)
        self.assertEqual(
            qfe.offload_handle_vram_with_oom_fallback(eng_ok, qfe.QF_UINT64_MAX, allow_retire=True),
            (2 * GIB, True),
        )

        mut_is_oom = _compile_mutated_fn(
            qfe.is_oom_exception,
            qfe.is_oom_exception.__globals__,
            "if isinstance(st, int) and not isinstance(st, bool):\n        return st == _cs.QF_ERR_OOM",
            "if False:\n        return False",
            "m12_qf_status",
        )
        eng_mut = _MockLazyEngine(resident=2 * GIB, unload_exc=stripped_oom)
        with mock.patch.object(qfe, "is_oom_exception", side_effect=mut_is_oom):
            freed_m, ret_m = qfe.offload_handle_vram_with_oom_fallback(eng_mut, qfe.QF_UINT64_MAX, allow_retire=True)
        with self.assertRaises(AssertionError):
            self.assertTrue(ret_m)
        self.assertEqual((freed_m, ret_m), (0, False))
        self.assertFalse(eng_mut.retired)

    def test_e2_two_tier_offload_vs_release_all_and_state_sync_fidelity(self):
        """U13 + qf_unload state-sync fidelity: retired=False preserves evicted=True; failed/busy unload never corrupts flags."""
        # 1) offload_to_ram keeps handle reusable (0 destroy) and marks _qf_evicted_since_last_session=True
        eng = _MockLazyEngine(resident=2 * GIB, retire_ok=True)
        mdl = _DummyPatcherModel(eng)
        mdl._qf_pending_warm_bytes = 512 * MIB
        p = qfm.QFModelPatcher(mdl, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        qfu.unload_quantfunc_vram(mode="offload_to_ram", target="connected_only", model=p)
        self.assertFalse(eng.retired)
        self.assertTrue(mdl._qf_evicted_since_last_session)
        self.assertEqual(mdl._qf_pending_warm_bytes, 0)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng.calls)
        self.assertNotIn(("retire",), eng.calls)

        # 2) Tier 2 release_all on single consumer -> retire (0 D2H unload) and _qf_evicted_since_last_session=False
        eng2 = _MockLazyEngine(resident=2 * GIB, retire_ok=True)
        mdl2 = _DummyPatcherModel(eng2)
        mdl2._qf_evicted_since_last_session = True
        p2 = qfm.QFModelPatcher(mdl2, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        qfu.unload_quantfunc_vram(mode="release_all", target="connected_only", model=p2)
        self.assertTrue(eng2.retired)
        self.assertFalse(mdl2._qf_evicted_since_last_session)
        self.assertEqual(eng2.calls, [("end_session", False), ("retire",)])

        # 3) Multi-consumer (retire_for_full_unload returns False) -> soft offload, MUST set evicted=True (NOT False!)
        eng_shared = _MockLazyEngine(resident=2 * GIB, retire_ok=False)
        mdl_shared = _DummyPatcherModel(eng_shared)
        p_shared = qfm.QFModelPatcher(mdl_shared, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_shared_clone = p_shared.clone()
        qfu.unload_quantfunc_vram(mode="release_all", target="connected_only", model=p_shared)
        self.assertFalse(eng_shared.retired)
        self.assertTrue(mdl_shared._qf_evicted_since_last_session)
        self.assertTrue(p_shared_clone.model._qf_evicted_since_last_session)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_shared.calls)

        # 4) release_all + connected_only with end_session_if_open failure -> MUST NOT zero warm bytes or clear scratch
        eng_sess_fail = _MockLazyEngine(resident=2 * GIB, has_open_session=True, end_session_ok=False)
        mdl_sf = _DummyPatcherModel(eng_sess_fail)
        mdl_sf._qf_pending_warm_bytes = 512 * MIB
        mdl_sf._qf_evicted_since_last_session = False
        p_sf = qfm.QFModelPatcher(mdl_sf, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        qfu.unload_quantfunc_vram(mode="release_all", target="connected_only", model=p_sf)
        self.assertEqual(mdl_sf._qf_pending_warm_bytes, 512 * MIB)
        self.assertFalse(mdl_sf._qf_evicted_since_last_session)
        self.assertEqual(mdl_sf._scratch_cleared, 0)

        # 5) offload_to_ram when partially_unload fails/busy returning 0 while resident=2GiB -> MUST NOT forge evicted=True!
        busy_exc = qfe.make_status_runtime_error("QF:BUSY", qfe.QF_ERR_BUSY)
        eng_busy = _MockLazyEngine(resident=2 * GIB, unload_exc=busy_exc)
        mdl_busy = _DummyPatcherModel(eng_busy)
        mdl_busy._qf_pending_warm_bytes = 512 * MIB
        mdl_busy._qf_evicted_since_last_session = False
        p_busy = qfm.QFModelPatcher(mdl_busy, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        fake_lm_busy = types.SimpleNamespace(model=p_busy, currently_used=True)
        orig_loaded = list(mm.current_loaded_models)
        mm.current_loaded_models = [fake_lm_busy]
        try:
            freed_busy = qfu.unload_quantfunc_vram(mode="offload_to_ram", target="connected_only", model=p_busy)
            self.assertEqual(freed_busy, 0)
            self.assertFalse(mdl_busy._qf_evicted_since_last_session)
            self.assertEqual(mdl_busy._qf_pending_warm_bytes, 512 * MIB)
            self.assertEqual(mdl_busy._scratch_cleared, 0)
            self.assertTrue(fake_lm_busy.currently_used)
        finally:
            mm.current_loaded_models = orig_loaded

        # 6) release_all + ref_pending=True when offload fails (busy, resident stays 2GiB) -> MUST NOT forge evicted or clear scratch
        eng_ref_busy = _MockLazyEngine(resident=2 * GIB, ref_pending=True, unload_exc=busy_exc)
        mdl_rb = _DummyPatcherModel(eng_ref_busy)
        mdl_rb._qf_pending_warm_bytes = 512 * MIB
        mdl_rb._qf_evicted_since_last_session = False
        p_rb = qfm.QFModelPatcher(mdl_rb, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        qfu.unload_quantfunc_vram(mode="release_all", target="connected_only", model=p_rb)
        self.assertFalse(mdl_rb._qf_evicted_since_last_session)
        self.assertEqual(mdl_rb._qf_pending_warm_bytes, 512 * MIB)
        self.assertEqual(mdl_rb._scratch_cleared, 0)


class TestTrackE3ComponentHooksConcurrencyAndClipBounds(unittest.TestCase):
    """U14, U14b, U14c, U14d (compiled M13), U15, U16 (compiled M5)."""

    def test_e3_all_native_components_respond_to_free_memory_and_unload_all(self):
        """U14: H3 upscaler, OpenH3 regen upscaler, FastCLIP, live VAEs & live XFMs respond to pressured free_memory & unload_all."""
        cuda0 = torch.device("cuda", 0)
        # Seed both native upscaler caches
        up_destroyed = []
        up_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=lambda _h, _r, freed_p: (setattr(freed_p._obj, "value", 128 * MIB) or qfc.QF_OK),
            qf_upscaler_destroy=lambda h: up_destroyed.append(h),
        )
        up_key = (("mock", 14), "/tmp/up14.st", 0, 0, 0, b"{}")
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[up_key] = qfup._CachedUpscalerEntry(up_key, up_lib, ctypes.c_void_p(0x9910))

        regen_destroyed = []
        regen_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=lambda _h, _r, freed_p: (setattr(freed_p._obj, "value", 256 * MIB) or qfc.QF_OK),
            qf_upscaler_destroy=lambda h: regen_destroyed.append(h),
        )
        regen_key = ((("id", id(regen_lib)), "/tmp/reg.st", (1, 1), (1, 1)), 0, 0, "auth", 0)
        with qfreg._UPSCALER_CACHE_LOCK:
            qfreg._UPSCALER_CACHE[regen_key] = qfreg._UpscalerCacheEntry(0x9901, regen_lib)

        lib_fc = _MockFastClipLib(resident=512 * MIB)
        _clip, _p_fc, hld_fc = _make_fast_clip_patcher(lib_fc, device_id=0)
        live_vae = _MockLazyEngine(resident=384 * MIB, device_id=0)
        live_xfm = _MockLazyEngine(resident=1 * GIB, device_id=0)
        try:
            # 1) Early stop once upscalers satisfy memory_required (FastCLIP/VAE/XFM untouched)
            free_state = [100 * MIB]
            orig_up = qfup.unload_native_upscaler_cache_vram
            orig_regen = qfreg.unload_upscaler_cache_vram

            def _spy_up(device_id=None):
                f = orig_up(device_id=device_id)
                free_state[0] += f
                return f

            def _spy_regen(device_id=None):
                f = orig_regen(device_id=device_id)
                free_state[0] += f
                return f

            with (
                mock.patch.object(mm, "get_free_memory", side_effect=lambda _d: free_state[0]),
                mock.patch.object(qfup, "unload_native_upscaler_cache_vram", side_effect=_spy_up),
                mock.patch.object(qfreg, "unload_upscaler_cache_vram", side_effect=_spy_regen),
                mock.patch.object(qfe, "live_vae_handles", return_value=[live_vae]),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[live_xfm]),
            ):
                freed = qfu.reclaim_untracked_native_vram(cuda0, 300 * MIB)
            self.assertGreaterEqual(freed, 384 * MIB)
            self.assertEqual(lib_fc.calls, [])
            self.assertEqual(live_vae.calls, [])
            self.assertEqual(live_xfm.calls, [])

            # 2) Under deep pressure (always short), live_vae & live_xfm are reclaimed while active_stage_patchers skips FastCLIP
            with (
                mock.patch.object(mm, "get_free_memory", return_value=0),
                mock.patch.object(qfe, "live_vae_handles", return_value=[live_vae]),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[live_xfm]),
                qfe.active_stage_patchers(hld_fc),
            ):
                freed_deep = qfu.reclaim_untracked_native_vram(cuda0, 4 * GIB)
            self.assertEqual(lib_fc.calls, [])
            self.assertIn(("unload_vram", 0), live_vae.calls)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), live_xfm.calls)
            self.assertGreaterEqual(freed_deep, 384 * MIB + 1 * GIB)

            # 3) _clear_upscaler_cache_safe clears both H3 upscaler & qf_openh3_regenerate via sys.modules
            plugin._clear_upscaler_cache_safe()
            self.assertEqual(regen_destroyed, [0x9901])
            self.assertEqual(len(up_destroyed), 1)
        finally:
            qfup.clear_native_upscaler_cache()
            qfreg.clear_upscaler_cache()
            hld_fc.close()

    def test_e3_active_cuda_devices_empty_cache_non_dit_only_and_m13_compiled(self):
        """U14b & U14d (compiled M13): _active_cuda_device_indices covers all 6 registries; compiled M13 fails oracle."""
        lib_fc0 = _MockFastClipLib(resident=256 * MIB)
        _c0, _p0, hld0 = _make_fast_clip_patcher(lib_fc0, device_id=0)
        regen_key1 = ((("id", 1), "/tmp/reg1.st", (1, 1), (1, 1)), 1, 0, "auth", 0)
        with qfreg._UPSCALER_CACHE_LOCK:
            qfreg._UPSCALER_CACHE[regen_key1] = qfreg._UpscalerCacheEntry(
                0x9902, types.SimpleNamespace(qf_upscaler_destroy=lambda _h: None)
            )
        up_key2 = (("mock", 14), "/tmp/up_dev2.st", 0, 0, 2, b"{}")
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[up_key2] = qfup._CachedUpscalerEntry(
                up_key2, types.SimpleNamespace(qf_upscaler_destroy=lambda _h: None), ctypes.c_void_p(0x9903)
            )
        live_vae3 = types.SimpleNamespace(device_id=3)
        live_xfm4 = types.SimpleNamespace(device_id=4)
        try:
            with (
                mock.patch.object(plugin, "_PIPELINE_CACHE", {}),
                mock.patch.object(qfm, "_LIVE_PATCHERS", set()),
                mock.patch.object(qfe, "live_vae_handles", return_value=[live_vae3]),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[live_xfm4]),
            ):
                devs = plugin._active_cuda_device_indices()
                for expected_d in (0, 1, 2, 3, 4):
                    self.assertIn(expected_d, devs)

                # Compiled M13: drop non-DiT registries from _active_cuda_device_indices -> returns []
                mut_active = _compile_mutated_fn(
                    plugin._active_cuda_device_indices,
                    plugin.__dict__,
                    'for fn_name in ("live_xfm_handles", "live_vae_handles"):',
                    'return sorted(devs)\n    for fn_name in ("live_xfm_handles", "live_vae_handles"):',
                    "m13_active_cuda_devs",
                )
                mut_devs = mut_active()
                with self.assertRaises(AssertionError):
                    self.assertIn(0, mut_devs)

            # Bare torch.device("cuda") flushes empty_cache when native VRAM is freed
            flushed_devs = []

            @contextlib.contextmanager
            def _rec_dev(d):
                flushed_devs.append(d)
                yield

            orig_fm = mm.free_memory
            try:
                with (
                    mock.patch.object(mm, "get_free_memory", return_value=0),
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(torch.cuda, "current_device", return_value=0),
                    mock.patch.object(torch.cuda, "device", _rec_dev),
                    mock.patch.object(torch.cuda, "empty_cache", return_value=None),
                ):
                    mm.free_memory = lambda *a, **kw: qfe.note_free_memory_native_freed(1024)
                    plugin._install_vram_lifecycle_hooks()
                    mm.free_memory(1 * GIB, torch.device("cuda"))
            finally:
                mm.free_memory = orig_fm
            self.assertIn(0, flushed_devs)
        finally:
            qfup.clear_native_upscaler_cache()
            qfreg.clear_upscaler_cache()
            hld0.close()

    def test_e3_concurrency_lock_safety_upscalers_pytorch_cache_clip_and_active_skip(self):
        """U14c: native/PyTorch upscaler in_use/refcount guards, OpenH3 regen concurrency, FastCLIP atomic close_if_idle."""
        # 1) H3 Latent Upscaler native: concurrent clear defers destroy while in_use > 0 (0 UAF)
        entered = threading.Event()
        proceed = threading.Event()
        destroyed_while_unloading = []

        def _slow_unload(h, _req, freed_p):
            entered.set()
            proceed.wait(timeout=2.0)
            if h is None or entry.handle is None:
                destroyed_while_unloading.append("UAF")
            freed_p._obj.value = 128 * MIB
            return qfc.QF_OK

        destroyed = []
        up_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=_slow_unload,
            qf_upscaler_destroy=lambda h: destroyed.append(h),
        )
        key = (("mock", 2), "/tmp/conc.st", 0, 0, 0, b"{}")
        entry = qfup._CachedUpscalerEntry(key, up_lib, ctypes.c_void_p(0xAA01))
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[key] = entry

        t = threading.Thread(target=qfup.unload_native_upscaler_cache_vram, kwargs={"device_id": 0})
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))
        qfup.clear_native_upscaler_cache()
        self.assertEqual(destroyed, [], "clear_native_upscaler_cache must defer destroy while in_use > 0")
        proceed.set()
        t.join(timeout=2.0)
        self.assertEqual(destroyed_while_unloading, [])
        self.assertEqual(len(destroyed), 1)

        # 2) H3 Latent Upscaler busy entry.lock skips non-blocking (<100ms)
        entry2 = qfup._CachedUpscalerEntry(key, up_lib, ctypes.c_void_p(0xAA02))
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[key] = entry2
        entry2.lock.acquire()
        try:
            t0 = time.monotonic()
            self.assertEqual(qfup.unload_native_upscaler_cache_vram(device_id=0), 0)
            self.assertLess(time.monotonic() - t0, 0.1)
        finally:
            entry2.lock.release()
            qfup.clear_native_upscaler_cache()

        # 3) PyTorch _MODEL_CACHE in_use protection: active borrowed model MUST NOT be moved to CPU mid-forward!
        to_calls = []

        class _FakeCudaParam:
            device = torch.device("cuda", 0)

        class _FakePyUpscaler:
            def __init__(self):
                self._qf_exec_lock = threading.Lock()

            def parameters(self):
                return iter([_FakeCudaParam()])

            def to(self, dev):
                to_calls.append(dev)
                return self

        fake_py_mod = _FakePyUpscaler()
        py_key = ("/tmp/fake_py_up.st", 1, 1, torch.float32)
        with qfup._MODEL_CACHE_LOCK:
            qfup._MODEL_CACHE[py_key] = fake_py_mod
            qfup._MODEL_CACHE_IN_USE[id(fake_py_mod)] = 1
        try:
            # While in_use == 1, unload_native_upscaler_cache_vram MUST skip mod.to("cpu")
            qfup.unload_native_upscaler_cache_vram(device_id=0)
            self.assertEqual(to_calls, [], "in-use PyTorch upscaler must NOT be offloaded mid-forward")
            # Release borrow -> now idle, unload_native_upscaler_cache_vram cleanly offloads to CPU
            qfup._release_cached_upscaler(fake_py_mod)
            qfup.unload_native_upscaler_cache_vram(device_id=0)
            self.assertEqual(to_calls, ["cpu"])
        finally:
            qfup._release_cached_upscaler(fake_py_mod)
            qfup.clear_upscaler_cache()

        # 4) OpenH3 Regenerate concurrent refcount deferral & busy lock non-blocking skip
        reg_entered = threading.Event()
        reg_proceed = threading.Event()
        reg_destroyed = []
        reg_uaf = []

        def _slow_reg_unload(h, _req, freed_p):
            reg_entered.set()
            reg_proceed.wait(timeout=2.0)
            if not reg_entry.handle:
                reg_uaf.append("UAF")
            freed_p._obj.value = 64 * MIB
            return qfc.QF_OK

        reg_lib = types.SimpleNamespace(
            qf_upscaler_unload_vram=_slow_reg_unload,
            qf_upscaler_destroy=lambda h: reg_destroyed.append(h),
        )
        reg_key = ((("id", id(reg_lib)), "/tmp/reg_conc.st", (1, 1), (1, 1)), 0, 0, "auth", 0)
        reg_entry = qfreg._UpscalerCacheEntry(0xBB01, reg_lib)
        with qfreg._UPSCALER_CACHE_LOCK:
            qfreg._UPSCALER_CACHE[reg_key] = reg_entry
        tr = threading.Thread(target=qfreg.unload_upscaler_cache_vram, kwargs={"device_id": 0})
        tr.start()
        self.assertTrue(reg_entered.wait(timeout=2.0))
        qfreg.clear_upscaler_cache()
        self.assertEqual(reg_destroyed, [], "clear_upscaler_cache must defer destroy while refcount > 0")
        reg_proceed.set()
        tr.join(timeout=2.0)
        self.assertEqual(reg_uaf, [])
        self.assertEqual(reg_destroyed, [0xBB01])

        reg_entry2 = qfreg._UpscalerCacheEntry(0xBB02, reg_lib)
        with qfreg._UPSCALER_CACHE_LOCK:
            qfreg._UPSCALER_CACHE[reg_key] = reg_entry2
        reg_entry2.lock.acquire()
        try:
            t0 = time.monotonic()
            self.assertEqual(qfreg.unload_upscaler_cache_vram(device_id=0), 0)
            self.assertLess(time.monotonic() - t0, 0.1)
        finally:
            reg_entry2.lock.release()
            qfreg.clear_upscaler_cache()

        # 5) FastCLIP busy lock or _encoding_depth > 0: unload_vram(non_blocking=True) AND atomic close_if_idle() skip safely
        lib_fc = _MockFastClipLib(resident=512 * MIB)
        _c, _p, hld_fc = _make_fast_clip_patcher(lib_fc)
        try:
            hld_fc._encoding_depth = 1
            self.assertEqual(hld_fc.unload_vram(non_blocking=True), 0)
            self.assertFalse(hld_fc.close_if_idle(non_blocking=True))
            self.assertFalse(hld_fc._closed)
            self.assertEqual(lib_fc.calls, [])
            hld_fc._encoding_depth = 0

            locked = threading.Event()
            release = threading.Event()

            def _hold():
                with hld_fc._lock:
                    locked.set()
                    release.wait(timeout=2.0)

            th = threading.Thread(target=_hold)
            th.start()
            self.assertTrue(locked.wait(timeout=2.0))
            t0 = time.monotonic()
            self.assertEqual(hld_fc.unload_vram(non_blocking=True), 0)
            self.assertFalse(hld_fc.close_if_idle(non_blocking=True))
            self.assertLess(time.monotonic() - t0, 0.1)
            self.assertFalse(hld_fc._closed)
            release.set()
            th.join(timeout=2.0)
            self.assertTrue(hld_fc.close_if_idle(non_blocking=True))
            self.assertTrue(hld_fc._closed)
        finally:
            hld_fc.close()

        # 6) sweep_untracked_native_for_unload_all retires lazy wrappers via CACHE_REGISTRY.list_lazy_wrapper_providers()
        #    (skipping active session & active_stage_patchers()) and offloads remaining untracked raw handles via QF_UINT64_MAX.
        active_xfm = _MockLazyEngine(resident=2 * GIB, has_open_session=True)
        staged_xfm = _MockLazyEngine(resident=2 * GIB, has_open_session=False)
        idle_xfm = _MockLazyEngine(resident=2 * GIB, has_open_session=False)
        idle_vae = _MockLazyEngine(resident=512 * MIB, has_open_session=False)
        lazy_provs = [
            qfe._qf_cache_reg.LiveHandleProviderEntry(
                name="test.lazy_vae", list_handles=lambda: [idle_vae], kind="vae",
            ),
            qfe._qf_cache_reg.LiveHandleProviderEntry(
                name="test.lazy_xfm", list_handles=lambda: [active_xfm, staged_xfm, idle_xfm], kind="xfm",
            ),
        ]
        with (
            mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "list_lazy_wrapper_providers", return_value=lazy_provs),
            mock.patch.object(qfe, "live_xfm_handles", return_value=[]),
            mock.patch.object(qfe, "live_vae_handles", return_value=[]),
            mock.patch.object(qffc, "live_clip_holders", return_value=[]),
            qfe.active_stage_patchers(staged_xfm),
        ):
            qfu.sweep_untracked_native_for_unload_all()
        self.assertEqual(active_xfm.calls, [])
        self.assertEqual(staged_xfm.calls, [])
        self.assertEqual(idle_xfm.calls, [("end_session", False), ("retire",)])
        self.assertEqual(idle_vae.calls, [("end_session", False), ("retire",)])

        # Raw native handles without a lazy wrapper fall back to VRAM offload with QF_UINT64_MAX
        fb_xfm = _MockLazyEngine(resident=2 * GIB, has_open_session=False)
        fb_xfm.retire_for_full_unload = None
        with (
            mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "list_lazy_wrapper_providers", return_value=[]),
            mock.patch.object(qfe, "live_xfm_handles", return_value=[fb_xfm]),
            mock.patch.object(qfe, "live_vae_handles", return_value=[]),
            mock.patch.object(qffc, "live_clip_holders", return_value=[]),
        ):
            qfu.sweep_untracked_native_for_unload_all()
        self.assertEqual(fb_xfm.calls, [("unload_vram", qfe.QF_UINT64_MAX)])

    def test_e3_fast_clip_partially_unload_bounds_and_m5_compiled(self):
        """U15 & U16 (compiled M5): FastCLIP partially_unload honors 0/-1/-inf/NaN; compiled M5 fails memory_to_free=0."""
        lib_fc = _MockFastClipLib(resident=512 * MIB)
        _c, p_fc, hld_fc = _make_fast_clip_patcher(lib_fc)
        try:
            for zero_arg in (0, -1, float("-inf"), float("nan")):
                self.assertEqual(p_fc.partially_unload(torch.device("cpu"), zero_arg), 0)
            self.assertEqual(lib_fc.calls, [])

            self.assertEqual(p_fc.partially_unload(torch.device("cpu"), None), 512 * MIB)
            self.assertEqual(len(lib_fc.calls), 1)

            lib_fc.resident = 256 * MIB
            self.assertEqual(p_fc.partially_unload(torch.device("cpu"), 1024), 256 * MIB)

            lib_fc.resident = 128 * MIB
            self.assertEqual(p_fc.partially_unload(torch.device("cpu"), float("inf")), 128 * MIB)

            lib_fc.resident = 128 * MIB
            lib_fc.unload_st = qfc.QF_ERR_INTERNAL
            self.assertEqual(p_fc.partially_unload(torch.device("cpu"), 1024), 0)
        finally:
            hld_fc.close()

        # Compiled M5: remove memory_to_free <= 0 guard in _FastClipPatcher.partially_unload
        mut_attach = _compile_mutated_fn(
            qffc._attach_fast_clip_adapters,
            qffc.__dict__,
            "if memory_to_free <= 0:\n                    return 0",
            "if False:\n                    return 0",
            "m5_fastclip_bounds",
        )
        lib_m5 = _MockFastClipLib(resident=256 * MIB)
        _cm, p_m5, hld_m5 = _make_fast_clip_patcher(lib_m5, attach_fn=mut_attach)
        try:
            p_m5.partially_unload(torch.device("cpu"), 0)
            with self.assertRaises(AssertionError):
                self.assertEqual(lib_m5.calls, [])
        finally:
            hld_m5.close()


class TestTrackE4UnloadVramNode(unittest.TestCase):
    """U17, U17b, U18 (compiled M6 & M6b)."""

    def test_e4_unload_vram_node_modes_targets_all_and_connected_and_m6_compiled(self):
        """U17 & compiled M6: connected_only & all for both offload_to_ram & release_all, passthrough, validation."""
        self.assertIn("QuantFuncUnloadVRAM", plugin.NODE_CLASS_MAPPINGS)
        self.assertEqual(plugin.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncUnloadVRAM"], "QuantFunc Unload VRAM")
        node = qfu.QuantFuncUnloadVRAM()

        eng_a = _MockLazyEngine(resident=2 * GIB)
        eng_b = _MockLazyEngine(resident=2 * GIB)
        p_a = qfm.QFModelPatcher(_DummyPatcherModel(eng_a), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_b = qfm.QFModelPatcher(_DummyPatcherModel(eng_b), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

        sentinel = {"samples": torch.zeros(1, 4, 2, 2)}
        (out,) = node.unload(mode="offload_to_ram", target="connected_only", any=sentinel, model=p_a)
        self.assertIs(out, sentinel)
        self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_a.calls)
        self.assertEqual(eng_b.calls, [], "connected_only must not touch unconnected models")
        self.assertEqual(p_b.loaded_size(), 2 * GIB)

        # Empty connected_only is a safe no-op
        (out_empty,) = node.unload(mode="offload_to_ram", target="connected_only", any=sentinel)
        self.assertIs(out_empty, sentinel)

        # Invalid mode / target fail closed with ValueError
        with self.assertRaises(ValueError):
            node.unload(mode="bogus", target="all")
        with self.assertRaises(ValueError):
            node.unload(mode="offload_to_ram", target="bogus")

        # target="all" + mode="offload_to_ram": unloads loaded patchers, live VAEs, live XFMs, FastCLIP (0 retire)
        eng_all_dit = _MockLazyEngine(resident=2 * GIB)
        mdl_all_dit = _DummyPatcherModel(eng_all_dit)
        p_all_dit = qfm.QFModelPatcher(mdl_all_dit, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        lm_all = types.SimpleNamespace(model=p_all_dit, currently_used=True)
        vae_all = _MockLazyEngine(resident=512 * MIB)
        xfm_untracked = _MockLazyEngine(resident=1 * GIB)
        lib_fc_all = _MockFastClipLib(resident=256 * MIB)
        _c_all, _p_all_fc, hld_fc_all = _make_fast_clip_patcher(lib_fc_all)
        orig_loaded = list(mm.current_loaded_models)
        mm.current_loaded_models = [lm_all]
        try:
            with (
                mock.patch.object(qfe, "live_vae_handles", return_value=[vae_all]),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[xfm_untracked]),
            ):
                (out_all,) = node.unload(mode="offload_to_ram", target="all", any=sentinel)
            self.assertIs(out_all, sentinel)
            self.assertFalse(eng_all_dit.retired)
            self.assertTrue(mdl_all_dit._qf_evicted_since_last_session)
            self.assertFalse(lm_all.currently_used)
            self.assertIn(("unload_vram", 0), vae_all.calls)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), xfm_untracked.calls)
            self.assertEqual(lib_fc_all.calls, [("unload", qfc.QF_OK)])
            self.assertFalse(hld_fc_all._closed)

            # target="all" + mode="release_all": calls mm.unload_all_models() and retires live VAE/XFM/FastCLIP
            unload_all_called = [0]
            vae_rel = _MockLazyEngine(resident=512 * MIB, retire_ok=True)
            xfm_rel = _MockLazyEngine(resident=1 * GIB, retire_ok=True)
            with (
                mock.patch.object(mm, "unload_all_models", side_effect=lambda: unload_all_called.__setitem__(0, unload_all_called[0] + 1)),
                mock.patch.object(qfe, "live_vae_handles", return_value=[vae_rel]),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[xfm_rel]),
            ):
                node.unload(mode="release_all", target="all", any=sentinel)
            self.assertEqual(unload_all_called[0], 1)
            self.assertTrue(vae_rel.retired)
            self.assertTrue(xfm_rel.retired)
            self.assertTrue(hld_fc_all._closed)
        finally:
            mm.current_loaded_models = orig_loaded
            hld_fc_all.close()

        # Compiled M6: connected_only falling through into target="all" evicts unconnected p_b2
        mut_unload_m6 = _compile_mutated_fn(
            qfu._unload_quantfunc_vram_under_barrier,
            qfu.__dict__,
            'if target == "connected_only":',
            "if False:",
            "m6_connected_only_fallthrough",
        )
        eng_a2 = _MockLazyEngine(resident=2 * GIB)
        eng_b2 = _MockLazyEngine(resident=2 * GIB)
        p_a2 = qfm.QFModelPatcher(_DummyPatcherModel(eng_a2), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_b2 = qfm.QFModelPatcher(_DummyPatcherModel(eng_b2), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        orig_loaded2 = list(mm.current_loaded_models)
        mm.current_loaded_models = [types.SimpleNamespace(model=p_b2, currently_used=True)]
        try:
            with mock.patch.object(qfu, "_unload_quantfunc_vram_under_barrier", mut_unload_m6):
                qfu.unload_quantfunc_vram(mode="offload_to_ram", target="connected_only", model=p_a2)
            with self.assertRaises(AssertionError):
                self.assertEqual(eng_b2.calls, [])
        finally:
            mm.current_loaded_models = orig_loaded2

    def test_e4_unload_vram_node_bundles_anytype_accounting_guards_and_m6b_compiled(self):
        """U17b & U18 (compiled M6b): bundles, _AnyType symmetry, LoadedModel sync, ref_audio guard, compiled M6b."""
        a = qfu._ANY_TYPE
        self.assertTrue("MODEL" == a)
        self.assertTrue(a == "MODEL")
        self.assertFalse("MODEL" != a)
        self.assertFalse(a != "MODEL")
        self.assertTrue(a in {a})
        self.assertTrue("*" in {a})
        self.assertFalse("MODEL" in {a})
        self.assertTrue(math.isnan(qfu.QuantFuncUnloadVRAM.IS_CHANGED()))

        vsr_xfm = _MockLazyEngine(resident=1 * GIB)
        vsr_vae = _MockLazyEngine(resident=512 * MIB)
        bundle = {"xfm": vsr_xfm, "vae": vsr_vae, "arch": "flashvsr"}
        aud_vae = _MockLazyEngine(resident=256 * MIB)
        lib_fc = _MockFastClipLib(resident=384 * MIB)
        clip_obj, _p_fc, hld_fc = _make_fast_clip_patcher(lib_fc)

        eng_m = _MockLazyEngine(resident=2 * GIB)
        mdl_m = _DummyPatcherModel(eng_m)
        mdl_m._qf_pending_warm_bytes = 512 * MIB
        p_m = qfm.QFModelPatcher(mdl_m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        p_m_clone = p_m.clone()
        fake_lm = types.SimpleNamespace(model=p_m, currently_used=True)
        orig_loaded = list(mm.current_loaded_models)
        mm.current_loaded_models = [fake_lm]
        try:
            qfu.unload_quantfunc_vram(
                mode="offload_to_ram", target="connected_only", any_val=bundle, model=p_m, vae=aud_vae, clip=clip_obj,
            )
            self.assertEqual(p_m.loaded_size(), 0)
            self.assertEqual(mdl_m._qf_pending_warm_bytes, 0)
            self.assertTrue(mdl_m._qf_evicted_since_last_session)
            self.assertFalse(fake_lm.currently_used)
            self.assertTrue(p_m_clone.model._qf_evicted_since_last_session)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), vsr_xfm.calls)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), vsr_vae.calls)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), aud_vae.calls)
            self.assertEqual(lib_fc.calls, [("unload", qfc.QF_OK)])

            # release_all protects reference_audio_pending() == True AND preserves evicted=True (R1 bug regression!)
            eng_ref = _MockLazyEngine(resident=1 * GIB, ref_pending=True)
            mdl_ref = _DummyPatcherModel(eng_ref)
            p_ref = qfm.QFModelPatcher(mdl_ref, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
            qfu.unload_quantfunc_vram(mode="release_all", target="connected_only", model=p_ref)
            self.assertFalse(eng_ref.retired)
            self.assertTrue(mdl_ref._qf_evicted_since_last_session)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_ref.calls)

            # Compiled M6b: omitting _sync_live_patchers_and_loaded_models in _offload_patcher_to_ram breaks LoadedModel sync
            mut_offload_m6b = _compile_mutated_fn(
                qfu._offload_patcher_to_ram,
                qfu.__dict__,
                "_sync_live_patchers_and_loaded_models(patcher, retired=retired, mm=mm)",
                "pass",
                "m6b_accounting_sync",
            )
            eng_m6b = _MockLazyEngine(resident=2 * GIB)
            mdl_m6b = _DummyPatcherModel(eng_m6b)
            p_m6b = qfm.QFModelPatcher(mdl_m6b, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
            fake_lm_m6b = types.SimpleNamespace(model=p_m6b, currently_used=True)
            mm.current_loaded_models = [fake_lm_m6b]
            mut_offload_m6b(p_m6b, mm=mm)
            with self.assertRaises(AssertionError):
                self.assertFalse(fake_lm_m6b.currently_used)
        finally:
            mm.current_loaded_models = orig_loaded
            hld_fc.close()


class TestTrackE5ZeroCrossRunPoisoning(unittest.TestCase):
    """U19, U19b, U19c, U20 (compiled M7 & M15)."""

    def test_e5_error_and_oom_cleanup_zero_cross_run_poisoning_and_m7_compiled(self):
        """U19 & compiled M7: DiT begin/step/step_av, H3 & H3Image _begin/_apply_model, FastVAE 4 ops, H3VAE 2 ops, FastCLIP."""
        # 1) _open_native_session failure -> non-OOM calls unload_vram(0), OOM calls unload_vram(QF_UINT64_MAX)
        for st_fail, exp_req in ((qfe.QF_ERR_INTERNAL, 0), (qfe.QF_ERR_OOM, qfe.QF_UINT64_MAX)):
            eng = _MockLazyEngine(resident=2 * GIB, device_id=0)
            eng.lib = types.SimpleNamespace(
                qf_xfm_session_begin=lambda *_a: st_fail,
                qf_last_error=lambda: b"QF:SB_FAIL",
            )
            m = qfm.QFImageSessionModel.__new__(qfm.QFImageSessionModel)
            m._qf = eng
            m._num_steps = 4
            m._ctx_key_assigner = qfm._CtxKeyAssigner()
            m._SUPPORTS_COND_SELECT = False
            m._SUPPORTS_AUDIO_COND_SELECT = False
            m._stage_last_sigma = None
            m.device = torch.device("cpu")
            m.current_patcher = None
            m._qf_load_device = None
            with self.assertRaises(RuntimeError) as ctx:
                m._open_native_session("TEST", (1, 4, 8), qfe.QF_DTYPE_BF16, 64, 64, {})
            self.assertEqual(getattr(ctx.exception, "qf_status", None), st_fail)
            self.assertIn(("unload_vram", exp_req), eng.calls)

        # Compiled M7a: removing _recover_after_error in _open_native_session fails session-begin cleanup oracle
        mut_open_m7 = _compile_mutated_fn(
            qfm.QFSessionModelMixin._open_native_session,
            qfm.__dict__,
            "self._recover_after_error(exc, session_begin_failed=True)",
            "pass",
            "m7_open_session_cleanup",
            owner_cls=qfm.QFSessionModelMixin,
        )
        eng_m7 = _MockLazyEngine(resident=2 * GIB, device_id=0)
        eng_m7.lib = types.SimpleNamespace(
            qf_xfm_session_begin=lambda *_a: qfe.QF_ERR_INTERNAL,
            qf_last_error=lambda: b"QF:SB_FAIL",
        )
        m_m7 = qfm.QFImageSessionModel.__new__(qfm.QFImageSessionModel)
        m_m7._qf = eng_m7
        m_m7._num_steps = 4
        m_m7._ctx_key_assigner = qfm._CtxKeyAssigner()
        m_m7._SUPPORTS_COND_SELECT = False
        m_m7._SUPPORTS_AUDIO_COND_SELECT = False
        m_m7._stage_last_sigma = None
        m_m7.device = torch.device("cpu")
        m_m7.current_patcher = None
        m_m7._qf_load_device = None
        with self.assertRaises(RuntimeError):
            mut_open_m7(m_m7, "TEST", (1, 4, 8), qfe.QF_DTYPE_BF16, 64, 64, {})
        with self.assertRaises(AssertionError):
            self.assertIn(("unload_vram", 0), eng_m7.calls)

        # 2) _call_denoise_step & _call_denoise_step_av on OOM & Cancel
        for fn_kind in ("step", "step_av"):
            for st_code, expect_exc_cls, expect_oom_ul in (
                (qfe.QF_ERR_OOM, RuntimeError, True),
                (qfe.QF_ERR_CANCELLED, mm.InterruptProcessingException, False),
            ):
                eng_s = _MockLazyEngine(resident=2 * GIB, device_id=0, has_open_session=True)
                eng_s.lib = types.SimpleNamespace(
                    qf_xfm_step=lambda *_a: st_code,
                    qf_xfm_step_av=lambda *_a: st_code,
                    qf_last_error=lambda: b"QF:STEP_FAIL",
                )
                ms = qfm.QFAVSessionModel.__new__(qfm.QFAVSessionModel)
                ms._qf = eng_s
                ms.device = torch.device("cpu")
                ms.current_patcher = None
                ms._qf_load_device = None
                ms._qf_needs_begin = False
                p_struct = qfc.QFStepParams() if fn_kind == "step" else qfc.QFStepAvParams()
                with (
                    mock.patch.object(mm, "throw_exception_if_processing_interrupted", return_value=None),
                    self.assertRaises(expect_exc_cls),
                ):
                    if fn_kind == "step":
                        ms._call_denoise_step(p_struct, "TEST_STEP")
                    else:
                        ms._call_denoise_step_av(p_struct, "TEST_STEP_AV")
                self.assertIn(("end_session", True), eng_s.calls)
                if expect_oom_ul:
                    self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng_s.calls)
                else:
                    self.assertNotIn(("unload_vram", qfe.QF_UINT64_MAX), eng_s.calls)

        # 3) H3 _begin clears real populated _kf_keep in finally even when _open_native_session raises + compiled M7b
        def _make_h3_model():
            h3m = qfh3m.QFH3Model.__new__(qfh3m.QFH3Model)
            h3m._qf = types.SimpleNamespace(lib=types.SimpleNamespace())
            h3m.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16)
            h3m.model_sampling = types.SimpleNamespace(shift=3.0, audio_shift=3.0, audio_scale=1.0)
            h3m._max_ctx_seq = 8
            h3m._min_ctx_seq = 8
            h3m._num_frames = 5
            h3m._fps = 24.0
            h3m._kf_keep = []
            h3m._pending_kf = []
            h3m._pending_ref_images = []
            h3m._pending_audio_refs = []
            h3m._pending_text_token_tags = None
            h3m.residency_opts = lambda: {}
            h3m._effective_cond_select_options = lambda: None
            h3m._open_native_session = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("begin boom"))
            return h3m

        kf_payload = {"keyframes": [{"latent": torch.zeros(1, 16, 1, 4, 4), "resolved_frame_index": 0}]}
        h3m_ok = _make_h3_model()
        with self.assertRaisesRegex(RuntimeError, "begin boom"):
            h3m_ok._begin(torch.zeros(1, 16, 2, 4, 4), torch.zeros(1, 8, 16), torch.zeros(1, 8, 16), av_payload=kf_payload)
        self.assertEqual(h3m_ok._kf_keep, [])

        # Compiled M7b: removing self._kf_keep = [] from finally leaks the keyframe tensor
        mut_h3_begin = _compile_mutated_fn(
            qfh3m.QFH3Model._begin,
            qfh3m.__dict__,
            "    finally:\n        self._kf_keep = []",
            "    finally:\n        pass",
            "m7_h3_kf_keep",
            owner_cls=qfh3m.QFH3Model,
        )
        h3m_mut = _make_h3_model()
        with self.assertRaisesRegex(RuntimeError, "begin boom"):
            mut_h3_begin(
                h3m_mut, torch.zeros(1, 16, 2, 4, 4), torch.zeros(1, 8, 16), torch.zeros(1, 8, 16), av_payload=kf_payload
            )
        with self.assertRaises(AssertionError):
            self.assertEqual(h3m_mut._kf_keep, [])

        # 4) QFH3ImageModel._begin passes latent_dims, clears populated _kf_keep in finally,
        #    AND QFH3ImageModel._apply_model calls _recover_after_error(exc) on OOM/exception!
        h3im = qfh3im.QFH3ImageModel.__new__(qfh3im.QFH3ImageModel)
        h3im._qf = types.SimpleNamespace(lib=types.SimpleNamespace(), current_session=None)
        h3im.latent_format = types.SimpleNamespace(spacial_downscale_ratio=16)
        h3im._max_ctx_seq = 8
        h3im._min_ctx_seq = 8
        h3im._sample_sigmas = [1.0, 0.5, 0.0]
        h3im._kf_keep = []
        h3im._bound_payload = {"refs": [{"kind": "image", "latent": torch.zeros(1, 16, 1, 4, 4)}]}
        h3im.residency_opts = lambda: {}
        h3im._effective_cond_select_options = lambda: None
        seen_im_ld = []

        def _fake_im_open(*_a, **kw):
            seen_im_ld.append(kw.get("latent_dims"))
            raise RuntimeError("h3_image begin boom")

        h3im._open_native_session = _fake_im_open
        with self.assertRaisesRegex(RuntimeError, "h3_image begin boom"):
            h3im._begin(torch.zeros(1, 16, 1, 8, 8), torch.zeros(1, 8, 16))
        self.assertEqual(seen_im_ld, [(1, 16, 1, 8, 8)])
        self.assertEqual(h3im._kf_keep, [])

        # QFH3ImageModel._apply_model calls _recover_after_error(exc)
        rec_seen = []
        h3im_apply = qfh3im.QFH3ImageModel.__new__(qfh3im.QFH3ImageModel)
        h3im_apply._qf = _MockLazyEngine(resident=2 * GIB, device_id=0, has_open_session=True)
        h3im_apply._qf_needs_begin = True
        h3im_apply._is_cfg_parallel_capable = lambda: False
        h3im_apply._extract_sigma_values = lambda *a, **k: [1.0]
        h3im_apply._sigma_step_index = lambda *a, **k: 0
        h3im_apply._stage_schedule = lambda *a, **k: (_ for _ in ()).throw(
            qfe.make_status_runtime_error("QF:IM_OOM", qfe.QF_ERR_OOM)
        )
        h3im_apply._recover_after_error = lambda exc=None, **kw: rec_seen.append(exc)
        with self.assertRaises(RuntimeError):
            h3im_apply._apply_model(
                torch.zeros((1, 16, 1, 4, 4), dtype=torch.bfloat16),
                torch.tensor([1.0]),
                c_crossattn=torch.zeros((1, 4, 8), dtype=torch.bfloat16),
            )
        self.assertEqual(len(rec_seen), 1)
        self.assertEqual(getattr(rec_seen[0], "qf_status", None), qfe.QF_ERR_OOM)

        # 5) Real FastVAE 4 entrypoints (decode_audio_ex, encode_audio_ex, decode, encode) cleanup on OOM vs non-OOM
        for exc_case, exp_req in (
            (RuntimeError("non-oom"), 0),
            (qfe.make_status_runtime_error("QF:FV_OOM", qfe.QF_ERR_OOM), qfe.QF_UINT64_MAX),
        ):
            # 5a) audio decode & audio encode
            eng_aud = _MockLazyEngine(resident=1 * GIB)
            eng_aud.query_audio_decode_output_shape = lambda _p: (2, 16, 2 * 16 * 4)
            eng_aud.new_audio_decode_ex_params = qfc.QFAudioVaeDecodeExParams
            eng_aud.new_audio_encode_ex_params = qfc.QFAudioVaeEncodeExParams
            eng_aud.decode_audio_ex = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            eng_aud.encode_audio_ex = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            fv_aud = qffv._QuantFuncFastVaeModel.__new__(qffv._QuantFuncFastVaeModel)
            torch.nn.Module.__init__(fv_aud)
            fv_aud._qf = eng_aud
            fv_aud._qf_is_native_vae = True
            fv_aud.family = "ltx25_audio"
            fv_aud.spec = types.SimpleNamespace(
                family="ltx25_audio", latent_dim=2, latent_channels=8, out_channels=2,
                spatial_scale=1, temporal_scale=1, audio_freq_bins=16, audio_sample_rate=16000,
                audio_hop_length=160, audio_downsample_factor=4, pad_channel_value=None,
            )
            fv_aud.latent_channels = 8
            fv_aud.out_channels = 2
            fv_aud.latent_frequency_bins = 16
            fv_aud.sample_rate = 16000
            fv_aud.mel_hop_length = 160
            fv_aud.latent_downsample_factor = 4
            fv_aud._parallel_devices = None
            fv_aud._target_device = torch.device("cpu")
            fv_aud.compute_dtype = torch.float32
            fv_aud._qf_patchers = set()
            fv_aud._ensure_native_or_fallback = lambda: True
            fv_aud._reclaim_vram_for_op = lambda *a, **k: None
            fv_aud._stage_keep_objects = lambda: (fv_aud, eng_aud)
            with self.assertRaises(RuntimeError):
                fv_aud.decode(torch.zeros((1, 8, 4, 16), dtype=torch.float32))
            self.assertEqual(eng_aud.calls[-1], ("unload_vram", exp_req))
            with self.assertRaises(RuntimeError):
                fv_aud.encode(torch.zeros((1, 2, 640), dtype=torch.float32))
            self.assertEqual(eng_aud.calls[-1], ("unload_vram", exp_req))

            # 5b) image/video decode & encode
            eng_vid = _MockLazyEngine(resident=1 * GIB)
            eng_vid.decode = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            eng_vid.encode = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            eng_vid.new_encode_params = qfc.QFVaeEncodeParams
            eng_vid.query_encode_output_shape = lambda _p: ((1, 16, 1, 2, 2), 1 * 16 * 1 * 2 * 2 * 4)
            fv_vid = qffv._QuantFuncFastVaeModel.__new__(qffv._QuantFuncFastVaeModel)
            torch.nn.Module.__init__(fv_vid)
            fv_vid._qf = eng_vid
            fv_vid._qf_is_native_vae = True
            fv_vid.family = "flux2"
            fv_vid.spec = types.SimpleNamespace(
                family="flux2", latent_dim=2, latent_channels=16, out_channels=3,
                spatial_scale=8, temporal_scale=1, pad_channel_value=None,
            )
            fv_vid.latent_channels = 16
            fv_vid.in_channels = 3
            fv_vid.out_channels = 3
            fv_vid.spatial_downscale_ratio = 8
            fv_vid.temporal_downscale_ratio = 1
            fv_vid._parallel_devices = None
            fv_vid.attention_mode = "auto"
            fv_vid.sparse_attention = "auto"
            fv_vid._target_device = torch.device("cpu")
            fv_vid.compute_dtype = torch.float32
            fv_vid._qf_patchers = set()
            fv_vid._ensure_native_or_fallback = lambda: True
            fv_vid._reclaim_vram_for_op = lambda *a, **k: None
            fv_vid._stage_keep_objects = lambda: (fv_vid, eng_vid)
            with self.assertRaises(RuntimeError):
                fv_vid.decode(torch.zeros((1, 16, 2, 2), dtype=torch.float32))
            self.assertEqual(eng_vid.calls[-1], ("unload_vram", exp_req))
            with self.assertRaises(RuntimeError):
                fv_vid.encode(torch.zeros((1, 3, 16, 16), dtype=torch.float32))
            self.assertEqual(eng_vid.calls[-1], ("unload_vram", exp_req))

        # 6) Real H3VAE _decode_native & _encode_native cleanup on OOM vs non-OOM
        for exc_case, exp_req in (
            (RuntimeError("h3v non-oom"), 0),
            (qfe.make_status_runtime_error("QF:H3V_OOM", qfe.QF_ERR_OOM), qfe.QF_UINT64_MAX),
        ):
            eng_h3 = _MockLazyEngine(resident=1 * GIB)
            eng_h3.decode = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            eng_h3.encode = lambda _p, _e=exc_case: (_ for _ in ()).throw(_e)
            eng_h3.query_encode_output_shape = lambda _p: ((1, 24, 2, 1, 1), 1 * 24 * 2 * 1 * 1 * 4)
            h3v_m = qfh3v._QuantFuncNativeVaeModel.__new__(qfh3v._QuantFuncNativeVaeModel)
            torch.nn.Module.__init__(h3v_m)
            h3v_m._qf = eng_h3
            h3v_m._qf_is_native_vae = True
            h3v_m.spec = types.SimpleNamespace(
                arch="sol", latent_channels=24, out_channels=3, vae_ratio=16, vae_ratio_t=4,
            )
            h3v_m.latent_channels = 24
            h3v_m.out_channels = 3
            h3v_m.vae_ratio = 16
            h3v_m.vae_ratio_t = 4
            h3v_m.time_block = 4
            h3v_m.tile_size = 512
            h3v_m._parallel_devices = None
            h3v_m.attention_mode = "auto"
            h3v_m.sparse_attention = "auto"
            h3v_m._target_device = torch.device("cpu")
            h3v_m.compute_dtype = torch.float32
            h3v_m._qf_patchers = set()
            h3v_m._reclaim_vram_for_op = lambda *a, **k: None
            h3v_m._stage_keep_objects = lambda: (h3v_m, eng_h3)
            with self.assertRaises(RuntimeError):
                h3v_m._decode_native(torch.zeros((1, 24, 1, 1, 1), dtype=torch.float32))
            self.assertEqual(eng_h3.calls[-1], ("unload_vram", exp_req))
            with self.assertRaises(RuntimeError):
                h3v_m._encode_native(torch.zeros((1, 3, 5, 16, 16), dtype=torch.float32))
            self.assertEqual(eng_h3.calls[-1], ("unload_vram", exp_req))

        # 7) FastCLIP encode() OOM sets qf_status, clears scratch, calls unload_vram, never masks original exc
        lib_fc = _MockFastClipLib(resident=512 * MIB, encode_st=qfc.QF_ERR_OOM, unload_st=qfc.QF_ERR_INTERNAL)
        _c, _p, hld_fc = _make_fast_clip_patcher(lib_fc, unload_after_encode=False)
        try:
            with self.assertRaises(RuntimeError) as ctx_fc:
                hld_fc.encode(input_ids_host=torch.zeros((1, 4), dtype=torch.int32), execution_device=torch.device("cpu"))
            self.assertEqual(getattr(ctx_fc.exception, "qf_status", None), qfc.QF_ERR_OOM)
            self.assertEqual(hld_fc._encoding_depth, 0)
            self.assertIsNone(hld_fc._scratch_out_buf)
            self.assertIn(("unload", qfc.QF_ERR_INTERNAL), lib_fc.calls)
        finally:
            hld_fc.close()

    def test_e5_vsr_pssr_live_session_first_order_m15_compiled_and_progressive_upscaler_oom(self):
        """U19b & compiled M15: live production VSR/PSSR session-first order, compiled M15, live ProgressiveSampler & Upscaler OOM."""
        # 1) LIVE production qf_vsr_common.execute_native_vsr_step (owns_session=True & False, OOM vs non-OOM)
        def _make_vsr_lib(st_fail, order, sess_open):
            def _begin(_x, _bp, out_s):
                sess_open[0] = True
                out_s._obj.value = 0x3333
                return qfc.QF_OK

            def _end(s):
                sess_open[0] = False
                order.append(("qf_xfm_session_end", int(getattr(s, "value", s))))
                return qfc.QF_OK

            def _unload(_h, req, freed_p):
                if sess_open[0]:
                    order.append(("QF_ERR_BUSY", int(req)))
                    return qfc.QF_ERR_BUSY
                order.append(("qf_xfm_unload_vram", int(req)))
                freed_p._obj.value = 0
                return qfc.QF_OK

            return types.SimpleNamespace(
                qf_version=lambda: b"0.0.29",
                qf_last_error=lambda: b"QF:STEP_ERR",
                qf_default_step_vsr_params=qfc.QFStepVsrParams,
                qf_xfm_step_vsr=lambda *_a: st_fail,
                qf_default_vae_decode_cond_params=qfc.QFVaeDecodeCondParams,
                qf_vae_decode_cond=lambda *_a: qfc.QF_OK,
                qf_default_vsr_color_fix_params=qfc.QFVsrColorFixParams,
                qf_vsr_color_fix=lambda *_a: qfc.QF_OK,
                qf_default_upscale_tile_plan_params=qfc.QFUpscaleTilePlanParams,
                qf_upscale_plan_tiles=lambda *_a: qfc.QF_OK,
                qf_xfm_session_begin=_begin,
                qf_xfm_session_end=_end,
                qf_xfm_unload_vram=_unload,
            )

        def _call_live_vsr(fn_vsr, st_fail, *, use_scope=False):
            order = []
            sess_open = [False]
            lib = _make_vsr_lib(st_fail, order, sess_open)
            xfm_ctx = types.SimpleNamespace(xfm=ctypes.c_void_p(0x4444), device_id=0)
            vae_ctx = types.SimpleNamespace(vae=ctypes.c_void_p(0x4445), device_id=0)
            tile_rgb = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
            cm = qfvsr.vsr_session_scope(low_vram_mode=False) if use_scope else contextlib.nullcontext()
            with cm, self.assertRaises(RuntimeError) as ctx:
                fn_vsr(
                    lib,
                    xfm_ctx=xfm_ctx,
                    vae_ctx=vae_ctx,
                    tile_rgb=tile_rgb,
                    out_h=32,
                    out_w=32,
                    sigma=1.0,
                    seed=1,
                    arch="flashvsr",
                    vae_arch="flashvsr_tcdecoder",
                    torch_mod=torch,
                )
            return order, ctx.exception

        for st_fail, exp_req in ((qfc.QF_ERR_OOM, qfc.QF_UINT64_MAX), (qfc.QF_ERR_INTERNAL, 0)):
            for use_scope in (False, True):
                order_v, exc_v = _call_live_vsr(qfvsr.execute_native_vsr_step, st_fail, use_scope=use_scope)
                self.assertEqual(getattr(exc_v, "qf_status", None), st_fail)
                self.assertEqual(order_v, [("qf_xfm_session_end", 0x3333), ("qf_xfm_unload_vram", exp_req)], (st_fail, use_scope))

        # Compiled M15a (VSR): moving unload into except before session_end triggers QF_ERR_BUSY & breaks order oracle
        mut_vsr_order = _compile_mutated_fn(
            qfvsr.execute_native_vsr_step,
            qfvsr.execute_native_vsr_step.__globals__,
            "        if not owns_session and scope is not None:\n"
            "            _vabi._close_scope_session(scope, suppress_errors=True)\n"
            "        raise",
            "        _vabi._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)\n"
            "        if not owns_session and scope is not None:\n"
            "            _vabi._close_scope_session(scope, suppress_errors=True)\n"
            "        raise",
            "m15a_vsr_order",
        )
        order_m15a, _ = _call_live_vsr(mut_vsr_order, qfc.QF_ERR_INTERNAL, use_scope=False)
        with self.assertRaises(AssertionError):
            self.assertEqual(order_m15a, [("qf_xfm_session_end", 0x3333), ("qf_xfm_unload_vram", 0)])
        self.assertEqual(order_m15a[0][0], "QF_ERR_BUSY")

        # Compiled M15b (VSR): removing bytes_requested=0 on non-OOM path evicts QF_UINT64_MAX weights
        mut_vsr_req = _compile_mutated_fn(
            qfvsr.execute_native_vsr_step,
            qfvsr.execute_native_vsr_step.__globals__,
            "_vabi._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)",
            "_vabi._release_xfm_workspace_best_effort(lib, xfm_ptr)",
            "m15b_vsr_non_oom_req",
        )
        order_m15b, _ = _call_live_vsr(mut_vsr_req, qfc.QF_ERR_INTERNAL, use_scope=False)
        with self.assertRaises(AssertionError):
            self.assertEqual(order_m15b, [("qf_xfm_session_end", 0x3333), ("qf_xfm_unload_vram", 0)])

        # 2) LIVE production qf_pssr._execute_native_pssr_window_tile (owns_session=True & False, OOM vs non-OOM)
        def _call_live_pssr(fn_pssr, st_fail, *, use_scope=False):
            order = []
            sess_open = [False]

            def _begin(_x, _bp, out_s):
                sess_open[0] = True
                out_s._obj.value = 0x5555
                return qfc.QF_OK

            def _end(s):
                sess_open[0] = False
                order.append(("qf_xfm_session_end", int(getattr(s, "value", s))))
                return qfc.QF_OK

            def _unload(_h, req, freed_p):
                if sess_open[0]:
                    order.append(("QF_ERR_BUSY", int(req)))
                    return qfc.QF_ERR_BUSY
                order.append(("qf_xfm_unload_vram", int(req)))
                freed_p._obj.value = 0
                return qfc.QF_OK

            plib = types.SimpleNamespace(
                qf_xfm_session_begin=_begin,
                qf_xfm_step=lambda *_a: st_fail,
                qf_xfm_session_end=_end,
                qf_xfm_unload_vram=_unload,
                qf_vae_encode=lambda *_a: qfc.QF_OK,
                qf_vae_decode=lambda *_a: qfc.QF_OK,
                qf_last_error=lambda: b"QF:PSSR_ERR",
            )
            pssr_cfg = {"latent_channels": 16, "spatial_scale": 8, "temporal_scale": 4, "flow_shift": 5.0}
            cm = qfvsr.vsr_session_scope(low_vram_mode=False) if use_scope else contextlib.nullcontext()
            with (
                cm,
                mock.patch.object(qfpssr, "_run_pssr_postprocess_op", return_value=None),
                self.assertRaises(RuntimeError) as ctx,
            ):
                fn_pssr(
                    plib,
                    xfm_ptr=ctypes.c_void_p(0x6666),
                    vae_ptr=ctypes.c_void_p(0x6667),
                    tile_rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                    tile_out_h=16,
                    tile_out_w=16,
                    nominal_times=[500],
                    pssr_cfg=pssr_cfg,
                    attention_backend="auto",
                    static_stabilize=0.0,
                    detail_restore=0.0,
                    conditioning=None,
                    device_id=0,
                    torch_mod=torch,
                    mid_vram_mode=False,
                )
            return order, ctx.exception

        for st_fail, exp_req in ((qfc.QF_ERR_OOM, qfc.QF_UINT64_MAX), (qfc.QF_ERR_INTERNAL, 0)):
            for use_scope in (False, True):
                order_p, exc_p = _call_live_pssr(qfpssr._execute_native_pssr_window_tile, st_fail, use_scope=use_scope)
                self.assertEqual(getattr(exc_p, "qf_status", None), st_fail)
                self.assertEqual(order_p, [("qf_xfm_session_end", 0x5555), ("qf_xfm_unload_vram", exp_req)], (st_fail, use_scope))

        # Compiled M15a & M15b on live PSSR
        mut_pssr_order = _compile_mutated_fn(
            qfpssr._execute_native_pssr_window_tile,
            qfpssr.__dict__,
            "        if not owns_session and scope is not None:\n"
            "            _qf_vsr._close_scope_session(scope, suppress_errors=True)  # noqa: SLF001\n"
            "        raise",
            "        _qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)\n"
            "        if not owns_session and scope is not None:\n"
            "            _qf_vsr._close_scope_session(scope, suppress_errors=True)  # noqa: SLF001\n"
            "        raise",
            "m15a_pssr_order",
        )
        order_pm15a, _ = _call_live_pssr(mut_pssr_order, qfc.QF_ERR_INTERNAL, use_scope=False)
        self.assertEqual(order_pm15a[0][0], "QF_ERR_BUSY")

        mut_pssr_req = _compile_mutated_fn(
            qfpssr._execute_native_pssr_window_tile,
            qfpssr.__dict__,
            "_qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr, bytes_requested=0)",
            "_qf_vsr._release_xfm_workspace_best_effort(lib, xfm_ptr)",
            "m15b_pssr_non_oom_req",
        )
        order_pm15b, _ = _call_live_pssr(mut_pssr_req, qfc.QF_ERR_INTERNAL, use_scope=False)
        with self.assertRaises(AssertionError):
            self.assertEqual(order_pm15b, [("qf_xfm_session_end", 0x5555), ("qf_xfm_unload_vram", 0)])

        # 3) Upscaler _borrow_native_upscaler 3-attempt OOM retry (idle evict -> keep_patchers=() with est_fn=None)
        qfup.clear_native_upscaler_cache()
        idle_key = (("mock", 9), "/tmp/idle.st", 0, 0, 0, b"{}")
        idle_destroyed = []
        idle_lib = types.SimpleNamespace(qf_upscaler_destroy=lambda h: idle_destroyed.append(h))
        with qfup._NATIVE_UPSCALER_CACHE_LOCK:
            qfup._NATIVE_UPSCALER_CACHE[idle_key] = qfup._CachedUpscalerEntry(idle_key, idle_lib, ctypes.c_void_p(0xD001))

        create_attempts = [0]
        reclaim_calls = []

        def _create_3(_p, out_h):
            create_attempts[0] += 1
            if create_attempts[0] < 3:
                return qfc.QF_ERR_OOM
            out_h._obj.value = 0xD003
            return qfc.QF_OK

        lib_3 = types.SimpleNamespace(
            qf_upscaler_create=_create_3,
            qf_upscaler_destroy=lambda _h: None,
            qf_last_error=lambda: b"oom",
        )
        new_key = (("mock", 9), "/tmp/new.st", 0, 0, 0, b"{}")
        c_params = qfc.QFUpscalerCreateParams()
        spec = qfup._native_upscaler_spec()
        try:
            with (
                mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", side_effect=lambda need, dev, keep_patchers=None: reclaim_calls.append((need, keep_patchers)) or 0),
                mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=15 * GIB),
            ):
                ent = qfup._borrow_native_upscaler(
                    lib_3, new_key, c_params, spec,
                    run_dev=torch.device("cuda", 0), require_native=True,
                    keep_patchers=("stage1_dit",), mm_mod=None, torch_mod=torch,
                )
            self.assertIsNotNone(ent)
            self.assertEqual(create_attempts[0], 3)
            self.assertEqual(len(idle_destroyed), 1)
            self.assertEqual(reclaim_calls, [(15 * GIB, ())])
        finally:
            qfup.clear_native_upscaler_cache()

        # 4) LIVE runtime qf_upscaler_run QF_ERR_OOM retry in _try_native_upscale_video_latent (qf_h3_latent_upscaler.py:2270-2282)
        qfup.clear_native_upscaler_cache()
        run_attempts = [0]
        borrow_keeps = []
        runtime_reclaims = []
        rt_lib = types.SimpleNamespace(
            qf_upscaler_create=lambda _p, out_h: (setattr(out_h._obj, "value", 0xE000 + run_attempts[0] + 1) or qfc.QF_OK),
            qf_upscaler_run=lambda _h, _rp: (
                run_attempts.__setitem__(0, run_attempts[0] + 1)
                or (qfc.QF_ERR_OOM if run_attempts[0] == 1 else qfc.QF_OK)
            ),
            qf_upscaler_destroy=lambda _h: None,
            qf_last_error=lambda: b"run oom",
            qf_version=lambda: b"0.0.29",
        )
        orig_borrow = qfup._borrow_native_upscaler

        def _spy_borrow(*args, **kwargs):
            borrow_keeps.append(kwargs.get("keep_patchers"))
            return orig_borrow(*args, **kwargs)

        class _CpuTorchProxy:
            float32 = torch.float32
            float16 = torch.float16
            bfloat16 = torch.bfloat16
            no_grad = staticmethod(torch.no_grad)
            isfinite = staticmethod(torch.isfinite)
            cuda = types.SimpleNamespace(is_available=lambda: False)

            @staticmethod
            def device(*_a, **_k):
                return torch.device("cpu")

            @staticmethod
            def empty(shape, dtype=None, device=None):
                return torch.zeros(shape, dtype=dtype or torch.float32)

        with tempfile.TemporaryDirectory() as td:
            up_file = Path(td) / "rt_up.safetensors"
            up_file.write_bytes(b"\x00" * 16)
            try:
                with (
                    mock.patch.object(qfe, "has_ready_so", return_value=True),
                    mock.patch.object(qfe, "load_lib", return_value=rt_lib),
                    mock.patch.object(qfe, "has_native_upscaler_api", return_value=True),
                    mock.patch.object(qfup, "_resolve_upscaler_env_dtype", return_value=(torch.float32, qfc.QF_DTYPE_FP32)),
                    mock.patch.object(qfup, "_get_minimax_norm_stats", return_value=(0.0, 1.0)),
                    mock.patch.object(qfe, "_sync_native_auth_config", return_value=None),
                    mock.patch.object(qfup, "_borrow_native_upscaler", side_effect=_spy_borrow),
                    mock.patch.object(qfe, "cuda_total_vram_bytes", return_value=15 * GIB),
                    mock.patch.object(
                        qfe,
                        "reclaim_comfy_vram_for_stage",
                        side_effect=lambda need, dev, keep_patchers=None: runtime_reclaims.append((need, keep_patchers)) or 0,
                    ),
                ):
                    out_rt = qfup._try_native_upscale_video_latent(
                        torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32),
                        4,
                        4,
                        str(up_file),
                        sharpness=1,
                        enable_chunking=False,
                        chunk_frames=None,
                        dev=torch.device("cuda", 0),
                        mm_mod=types.SimpleNamespace(soft_empty_cache=lambda: None),
                        torch_mod=_CpuTorchProxy,
                        keep_patchers=("stage1_dit",),
                    )
                self.assertIsNotNone(out_rt)
                self.assertEqual(run_attempts[0], 2)
                self.assertEqual(borrow_keeps, [("stage1_dit",), ()])
                self.assertEqual(runtime_reclaims, [(15 * GIB, ())])
            finally:
                qfup.clear_native_upscaler_cache()

        # 5) LIVE QuantFuncH3ProgressiveSampler.sample exception calls _recover_after_error on BOTH mm_low & mm_high
        rec_low = []
        rec_high = []
        mm_low = types.SimpleNamespace(_recover_after_error=lambda exc: rec_low.append(exc), _qf=None)
        mm_high = types.SimpleNamespace(_recover_after_error=lambda exc: rec_high.append(exc), _qf=None)
        guider_low = types.SimpleNamespace(
            model_patcher=types.SimpleNamespace(model=mm_low),
            sample=lambda *a, **k: (_ for _ in ()).throw(qfe.make_status_runtime_error("QF:PROG_OOM", qfe.QF_ERR_OOM)),
        )
        guider_high = types.SimpleNamespace(model_patcher=types.SimpleNamespace(model=mm_high))
        model_stub = types.SimpleNamespace(
            model=types.SimpleNamespace(
                latent_format=None,
                model_sampling=types.SimpleNamespace(audio_scale=1.0),
                _qf=types.SimpleNamespace(lib=types.SimpleNamespace()),
            )
        )
        sigmas_t = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
        lat_low = {"samples": torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32)}
        lat_hi = {"samples": torch.zeros((1, 4, 1, 4, 4), dtype=torch.float32)}
        with (
            mock.patch.object(qfprog, "_require_enhance_lib", return_value=types.SimpleNamespace()),
            mock.patch.object(csample, "prepare_noise", return_value=torch.zeros((1, 4, 1, 2, 2))),
            self.assertRaises(RuntimeError),
        ):
            qfprog.QuantFuncH3ProgressiveSampler().sample(
                model_stub,
                guider_low,
                guider_high,
                sigmas=sigmas_t,
                latent_low=lat_low,
                latent_high_template=lat_hi,
                noise_seed=7,
                split_step=1,
                sampler=types.SimpleNamespace(sample=lambda *a, **k: None),
            )
        self.assertEqual(len(rec_low), 1)
        self.assertEqual(len(rec_high), 1)
        self.assertEqual(getattr(rec_low[0], "qf_status", None), qfe.QF_ERR_OOM)
        self.assertEqual(getattr(rec_high[0], "qf_status", None), qfe.QF_ERR_OOM)

    def test_e5_recover_after_error_resolves_stage_cuda_device(self):
        """U19c: _resolve_stage_cuda_device resolves cuda:0 for device=None & device='cpu' when _qf.device_id=0; None for CPU stub."""
        oom_exc = qfe.make_status_runtime_error("QF:STEP_OOM", qfe.QF_ERR_OOM)
        for dev_val in (None, torch.device("cpu")):
            eng = _MockLazyEngine(resident=3 * GIB, device_id=0, has_open_session=True)
            m = qfm.QFAVSessionModel.__new__(qfm.QFAVSessionModel)
            m._qf = eng
            m.device = dev_val
            m.current_patcher = None
            m._qf_load_device = None
            m._qf_needs_begin = False
            self.assertEqual(m._resolve_stage_cuda_device(), torch.device("cuda", 0))
            empty_calls = [0]
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.__setitem__(0, empty_calls[0] + 1)),
            ):
                m._recover_after_error(oom_exc)
            self.assertIn(("end_session", True), eng.calls)
            self.assertIn(("unload_vram", qfe.QF_UINT64_MAX), eng.calls)
            self.assertEqual(empty_calls[0], 1)

        eng_cpu = _MockLazyEngine(resident=1 * GIB, device_id=None, has_open_session=True)
        m_cpu = qfm.QFAVSessionModel.__new__(qfm.QFAVSessionModel)
        m_cpu._qf = eng_cpu
        m_cpu.device = torch.device("cpu")
        m_cpu.current_patcher = None
        m_cpu._qf_load_device = None
        self.assertIsNone(m_cpu._resolve_stage_cuda_device())
        m_cpu._recover_after_error(qfe.make_status_runtime_error("QF:STEP_OOM", qfe.QF_ERR_OOM))
        self.assertEqual(eng_cpu.calls, [("end_session", True)])


class TestTrackE6Krea2GeometryLoraAndSlots(unittest.TestCase):
    """U21, U21b, U22 (compiled M8), U23, U23b, U24 (compiled M9/M9b), and _normalize_image_slots_rows."""

    @staticmethod
    def _make_krea2_stub(*, patch_size=2, scale=8, latent_channels=16):
        m = qfk2.QFKrea2Model.__new__(qfk2.QFKrea2Model)
        m._qf_patch_size = patch_size
        m.latent_format = types.SimpleNamespace(latent_channels=latent_channels, spacial_downscale_ratio=scale)
        return m

    def test_e6_krea2_geometry_validation_recommendation_and_m8_compiled(self):
        """U21 & U22 (compiled M8): Krea-2 odd spatial dims raise actionable ValueError before _begin(); compiled M8 kills."""
        m = self._make_krea2_stub(patch_size=2, scale=8, latent_channels=16)
        with self.assertRaises(ValueError) as ctx:
            m._validate_latent_geometry(torch.zeros((1, 16, 167, 94)))
        msg = str(ctx.exception)
        for token in ("divisible by 16", "94x167", "752x1336", "752x1328"):
            self.assertIn(token, msg)

        with self.assertRaises(ValueError) as ctx2:
            m._validate_latent_geometry(torch.zeros((1, 16, 166, 95)))
        self.assertIn("try 752x1328.", str(ctx2.exception))

        with self.assertRaises(ValueError) as ctx3:
            m._validate_latent_geometry(torch.zeros((1, 16, 1, 1)))
        self.assertIn("try 16x16.", str(ctx3.exception))

        m._validate_latent_geometry(torch.zeros((1, 16, 166, 94)))

        begins = [0]
        m._qf = types.SimpleNamespace(current_session=None)
        m._qf_needs_begin = True
        m._begin = lambda *a, **k: begins.__setitem__(0, begins[0] + 1)
        m._stage_schedule = lambda *a, **k: None
        m._recover_after_error = lambda *a, **k: None
        m._ctx_key_assigner = qfm._CtxKeyAssigner()
        m._step_i = 0
        with self.assertRaises(ValueError):
            m._apply_model(
                torch.zeros((1, 16, 167, 94), dtype=torch.bfloat16),
                torch.tensor([1.0]),
                c_crossattn=torch.zeros((1, 4, 8), dtype=torch.bfloat16),
            )
        self.assertEqual(begins[0], 0)

        # Compiled M8: disabling _validate_latent_geometry lets 94x167 pass without raising ValueError
        mut_val_m8 = _compile_mutated_fn(
            qfk2.QFKrea2Model._validate_latent_geometry,
            qfk2.__dict__,
            'if getattr(xin, "ndim", 0) != 4:',
            "if True:",
            "m8_krea2_geom",
            owner_cls=qfk2.QFKrea2Model,
        )
        m_mut = self._make_krea2_stub(patch_size=2, scale=8, latent_channels=16)
        with self.assertRaises(AssertionError):
            with self.assertRaises(ValueError):
                mut_val_m8(m_mut, torch.zeros((1, 16, 167, 94)))

    def test_e6_krea2_geometry_negatives_patch_size_and_missing_scale(self):
        """U21b: pre-patched 4D, 3D, invalid _qf_patch_size (True/0/-2) directly on _validate_latent_geometry, missing scale."""
        m = self._make_krea2_stub(patch_size=2, scale=8, latent_channels=16)
        m._validate_latent_geometry(torch.zeros((1, 64, 167, 94)))
        m._validate_latent_geometry(torch.zeros((1, 15698, 64)))

        self._make_krea2_stub(patch_size=1)._validate_latent_geometry(torch.zeros((1, 16, 167, 94)))

        # Direct _validate_latent_geometry rejection of invalid _qf_patch_size (True/False/0/-2)
        for bad_ps in (True, False, 0, -2):
            with self.assertRaisesRegex(ValueError, "invalid patch_size", msg=f"bad_ps={bad_ps!r}"):
                self._make_krea2_stub(patch_size=bad_ps)._validate_latent_geometry(torch.zeros((1, 16, 166, 94)))

        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            self._make_krea2_stub(patch_size=4, scale=8)._validate_latent_geometry(torch.zeros((1, 16, 166, 94)))

        with self.assertRaises(ValueError) as ctx_ns:
            self._make_krea2_stub(patch_size=2, scale=None)._validate_latent_geometry(torch.zeros((1, 16, 167, 94)))
        self.assertIn("try latent 94x166.", str(ctx_ns.exception))
        self.assertNotIn("divisible by 2)", str(ctx_ns.exception))

        with tempfile.TemporaryDirectory() as td:
            cfg_p = Path(td) / "config.json"
            for bad_ps in (True, False, 0, -2, "2"):
                cfg_p.write_text(json.dumps({"patch_size": bad_ps}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    qfk2._parse_patch_size(str(cfg_p))
            cfg_p.write_text(json.dumps({}), encoding="utf-8")
            self.assertEqual(qfk2._parse_patch_size(str(cfg_p)), 2)

            tdir = Path(td) / "transformer"
            tdir.mkdir()
            (tdir / "config.json").write_text(json.dumps({"patch_size": 4}), encoding="utf-8")
            fake_patcher = types.SimpleNamespace(model=types.SimpleNamespace())
            with mock.patch.object(qfm, "family_build", return_value=lambda _loras: fake_patcher):
                out_p = qfk2.register({})(str(Path(td) / "krea2.safetensors"), bundle_dir=td)
            self.assertEqual(out_p.model._qf_patch_size, 4)

    def test_e6_lora_fail_closed_official_url_krea2_bfl_roundtrip_and_m9_m9b_compiled(self):
        """U23, U23b, U24 (compiled M9 & M9b): Stock LoRA fail-closed, 6 foreign formats, Krea-2 BFL roundtrip, compiled M9/M9b."""
        eng = _MockLazyEngine(resident=1 * GIB)
        p = qfm.QFModelPatcher(_DummyPatcherModel(eng), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        with mock.patch.object(qfm, "_in_comfy_lora_load", return_value=True):
            with self.assertRaises(RuntimeError) as ctx_s:
                p.add_patches({}, 1.0)
            self.assertIn(qfm.NATIVE_LORA_NODE, str(ctx_s.exception))
            self.assertIn(LORA_DOC_URL, str(ctx_s.exception))
            p.add_patches({}, 0.0)

            # Compiled M9: removing raise RuntimeError(msg) in QFModelPatcher.add_patches fails Stock LoRA oracle
            mut_add_m9 = _compile_mutated_fn(
                qfm.QFModelPatcher.add_patches,
                qfm.__dict__,
                "raise RuntimeError(msg)",
                "pass",
                "m9_add_patches",
                owner_cls=qfm.QFModelPatcher,
            )
            with self.assertRaises(AssertionError):
                with self.assertRaises(RuntimeError):
                    mut_add_m9(p, {}, 1.0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            foreign_cases = (
                ("lycoris", ["transformer_blocks.0.attn.to_q.hada_w1_a"]),
                ("dora", ["transformer_blocks.0.attn.to_q.lora_A.weight", "transformer_blocks.0.attn.to_q.dora_scale"]),
                ("oft", ["transformer_blocks.0.attn.to_q.oft_blocks"]),
                ("kohya", ["lora_unet_blocks_0_attn_to_q.lora_down.weight"]),
                ("peft_adapter", ["transformer_blocks.0.attn.to_q.lora_A.default.weight"]),
                ("krea2_bfl_attn", ["blocks.0.attn.wq.lora_A.weight", "blocks.0.attn.wq.lora_B.weight"]),
                ("unrecognized", ["some.random.weight"]),
            )
            for label, keys in foreign_cases:
                fp = _write_minimal_st(td_p / f"{label}.safetensors", keys)
                with self.assertRaises(RuntimeError, msg=label) as ctx_f:
                    plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(fp))
                self.assertIn(LORA_DOC_URL, str(ctx_f.exception), label)
                if label == "kohya":
                    self.assertIn("kohya", str(ctx_f.exception).lower())

            fp_ok = _write_minimal_st(
                td_p / "canon.safetensors",
                ["transformer_blocks.0.attn.to_q.lora_A.weight", "transformer_blocks.0.attn.to_q.lora_B.weight"],
            )
            plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(fp_ok))

            fp_other = _write_minimal_st(
                td_p / "other_wq.safetensors",
                ["custom_layers.0.attn.wq.lora_A.weight", "custom_layers.0.attn.wq.lora_B.weight"],
            )
            plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(fp_other))

            bfl_in = _write_minimal_st(
                td_p / "krea2_attn_only.safetensors",
                [
                    "blocks.0.attn.wq.lora_A.weight",
                    "blocks.0.attn.wq.lora_B.weight",
                    "blocks.3.attn.wo.lora_A.weight",
                    "blocks.3.attn.wo.lora_B.weight",
                ],
            )
            with self.assertRaises(RuntimeError):
                plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(bfl_in))

            bfl_out = td_p / "krea2_attn_only_diff.safetensors"
            lora_conv.convert_file(str(bfl_in), str(bfl_out), verbose=False)
            out_keys, _ = plugin.QuantFuncNativeLoRA._read_lora_header_safe(str(bfl_out))
            self.assertIn("transformer_blocks.0.attn.to_q.lora_A.weight", out_keys)
            self.assertIn("transformer_blocks.3.attn.to_out.0.lora_B.weight", out_keys)
            plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(bfl_out))

            # Compiled M9b: removing _KREA2_ATTN_BLOCK_RE from convert_keys skips rename & breaks roundtrip
            conv_src = (PLUGIN_ROOT / "scripts" / "qf_lora_convert.py").read_text(encoding="utf-8")
            target = "or bool(_KREA2_ATTN_BLOCK_RE.match(strip_root(_split_role(nk)[0])))"
            self.assertEqual(conv_src.count(target), 1)
            mut_conv = types.ModuleType("qf_lora_convert_mut_m9b")
            exec(compile(conv_src.replace(target, "", 1), "qf_lora_convert_mut_m9b.py", "exec"), mut_conv.__dict__)  # noqa: S102
            _pairs, krea_applied = mut_conv.convert_keys(
                ["blocks.0.attn.wq.lora_A.weight", "blocks.0.attn.wq.lora_B.weight"], "diffusers"
            )
            self.assertFalse(krea_applied)
            mut_out = td_p / "krea2_attn_mut_out.safetensors"
            mut_conv.convert_file(str(bfl_in), str(mut_out), verbose=False)
            with self.assertRaises(RuntimeError):
                plugin.QuantFuncNativeLoRA._refuse_foreign_lora_format(str(mut_out))

    def test_normalize_image_slots_rows_rejects_float_bool_and_non_int_tensors(self):
        """Dim 3 closure: _normalize_image_slots_rows strictly accepts integers/int-tensors and rejects floats & bools."""
        norm = qfm.QFSessionModelMixin._normalize_image_slots_rows
        # Valid pure integer inputs
        self.assertEqual(norm(None), (True, None))
        self.assertEqual(norm([]), (True, [[]]))
        self.assertEqual(norm([1, 2]), (True, [[1, 2]]))
        self.assertEqual(norm((3, 4)), (True, [[3, 4]]))
        self.assertEqual(norm([[1, 2], [3, 4]]), (True, [[1, 2], [3, 4]]))
        self.assertEqual(norm([torch.tensor(5, dtype=torch.int64), torch.tensor(6, dtype=torch.int32)]), (True, [[5, 6]]))
        self.assertEqual(norm(torch.tensor([1, 2], dtype=torch.int64)), (True, [[1, 2]]))
        self.assertEqual(norm(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)), (True, [[1, 2], [3, 4]]))
        self.assertEqual(norm([torch.tensor([1, 2], dtype=torch.int64)]), (True, [[1, 2]]))

        # Invalid float / bool / string / non-integer tensors & bool-returning __index__ MUST fail closed
        class _BoolIndex:
            def __index__(self):
                return True

        for bad_raw in (
            [1.7],
            [1.0, 2.0],
            [[1.5, 2]],
            [True],
            [[False, 1]],
            [_BoolIndex()],
            ["1"],
            [torch.tensor(True)],
            [torch.tensor(1.5)],
            torch.tensor([True, False]),
            torch.tensor([[True, False]]),
            torch.tensor([1.0, 2.0]),
            torch.tensor([[1.0, 2.0]]),
            [torch.tensor([1.0, 2.0])],
            [torch.tensor([True, False])],
            torch.zeros((1, 2, 2), dtype=torch.int64),
        ):
            ok, rows = norm(bad_raw)
            self.assertFalse(ok, f"expected rejection for {bad_raw!r}")
            self.assertIsNone(rows)

    def test_r2_cr_fastclip_post_cb_and_vae_retire_on_oom_closure(self):
        """R2 CR Dim 2/3/4 closure: post_cb isolation on FastCLIP close, busy offload_to_ram gating, VAE _retire_on_oom bool."""
        # 1) close_if_idle()==True + post_cb() raising MUST STILL sync live patchers/loaded models & return (before, True)!
        sync_calls = []

        class _CloseIdleClip:
            def __init__(self):
                self.clip_handle = object()
                self.closed = False

            def resident_vram_bytes(self):
                return 0 if self.closed else 512 * MIB

            def close_if_idle(self, *, non_blocking=False):
                self.closed = True
                return True

            def _post_unload_cb(self):
                raise RuntimeError("aux move boom")

        clip_idle = _CloseIdleClip()
        orig_sync = qfu._sync_live_patchers_and_loaded_models
        try:
            qfu._sync_live_patchers_and_loaded_models = lambda obj, *, retired, mm=None: sync_calls.append(
                (obj, retired)
            )
            freed, retired = qfu._release_single_handle(clip_idle, mm=types.SimpleNamespace())
        finally:
            qfu._sync_live_patchers_and_loaded_models = orig_sync
        self.assertTrue(clip_idle.closed)
        self.assertEqual((freed, retired), (512 * MIB, True))
        self.assertEqual(sync_calls, [(clip_idle, True)])

        # 1b) Fallback close() branch + post_cb() raising MUST ALSO still sync & return (before, True)
        sync_calls_fb = []

        class _FallbackCloseClip:
            def __init__(self):
                self.clip_handle = object()
                self._encoding_depth = 0
                self._lock = threading.RLock()
                self.closed = False

            def resident_vram_bytes(self):
                return 0 if self.closed else 256 * MIB

            def close(self):
                self.closed = True

            def _post_unload_cb(self):
                raise RuntimeError("aux move boom fallback")

        clip_fb = _FallbackCloseClip()
        try:
            qfu._sync_live_patchers_and_loaded_models = lambda obj, *, retired, mm=None: sync_calls_fb.append(
                (obj, retired)
            )
            freed_fb, retired_fb = qfu._release_single_handle(clip_fb, mm=types.SimpleNamespace())
        finally:
            qfu._sync_live_patchers_and_loaded_models = orig_sync
        self.assertTrue(clip_fb.closed)
        self.assertEqual((freed_fb, retired_fb), (256 * MIB, True))
        self.assertEqual(sync_calls_fb, [(clip_fb, True)])

        # 2) unload_quantfunc_vram(mode="offload_to_ram", target="all") MUST NOT call _post_unload_cb() on busy FastCLIP!
        post_cb_calls = []

        class _BusyClip:
            def __init__(self):
                self.clip_handle = object()
                self._encoding_depth = 1
                self._lock = threading.RLock()

            def resident_vram_bytes(self):
                return 512 * MIB

            def unload_vram(self, *_a, **_kw):
                return 0

            def _post_unload_cb(self):
                post_cb_calls.append("moved_aux_to_cpu")

        busy_clip = _BusyClip()
        fc_mod = qfu._loaded_submodule("qf_fast_clip")
        self.assertIsNotNone(fc_mod)
        orig_live_clips = fc_mod.live_clip_holders
        orig_offload = qfe.offload_handle_vram_with_oom_fallback
        try:
            fc_mod.live_clip_holders = lambda: [busy_clip]
            qfe.offload_handle_vram_with_oom_fallback = lambda h, *a, **kw: (0, False) if h is busy_clip else (0, False)
            freed_all = qfu.unload_quantfunc_vram(
                mode="offload_to_ram", target="all", model=None,
            )
        finally:
            fc_mod.live_clip_holders = orig_live_clips
            qfe.offload_handle_vram_with_oom_fallback = orig_offload
        self.assertEqual(freed_all, 0)
        self.assertEqual(post_cb_calls, [])

        # 3) QFVaeEngineHandle._retire_on_oom() returns False if already _destroying or vae is None, True once when destroyed
        vh = qfe.QFVaeEngineHandle.__new__(qfe.QFVaeEngineHandle)
        vh._destroy_lock = threading.RLock()
        vh._destroying = True
        vh.vae = object()
        vh.lib = types.SimpleNamespace()
        self.assertFalse(vh._retire_on_oom())

        vh._destroying = False
        vh.vae = None
        self.assertFalse(vh._retire_on_oom())

        destroyed_ptrs = []
        vh.vae = object()
        vh.lib = types.SimpleNamespace(qf_vae_destroy=lambda p: destroyed_ptrs.append(p))
        self.assertTrue(vh._retire_on_oom())
        self.assertEqual(len(destroyed_ptrs), 1)
        self.assertFalse(vh._retire_on_oom())

    def test_track10e_f_idle_retire_env_direct_oneshot_and_post_unload_cb(self):
        """Track 10E-F U10/M09: QF_FASTCLIP_IDLE_RETIRE all 8 values > Auto DirectOneShot exempt > busy/missing fallback + cb lifecycle."""
        _hl = importlib.import_module(f"{PKG_NAME}.qf_internal.clip.holder")

        class _StatsClipLib:
            def __init__(self, payload, *, status=qfc.QF_OK):
                self.payload = payload
                self.status = status

            def qf_last_error(self):
                return b""

            def qf_clip_destroy(self, _h):
                pass

            def qf_clip_get_stats(self, _h, buf, buf_cap, out_len_ptr):
                if self.status != qfc.QF_OK:
                    return self.status
                raw = self.payload if isinstance(self.payload, bytes) else json.dumps(self.payload).encode("utf-8")
                cap = int(buf_cap.value if hasattr(buf_cap, "value") else buf_cap)
                n = min(len(raw) + 1, cap)
                ctypes.memmove(buf, raw[: max(0, n - 1)] + b"\x00", n)
                out_len_ptr._obj.value = n
                return qfc.QF_OK

        def _make_holder(lib_obj, tmp_path, stat4):
            info = qfc.QFClipInfo()
            info.struct_size = ctypes.sizeof(qfc.QFClipInfo)
            info.arch = qfc.QF_CLIP_ARCH_QWEN3
            info.hidden_size = 16
            info.num_layers = 1
            info.act_dtype = qfc.QF_DTYPE_FP16
            info.estimated_weight_bytes = 13 * GIB
            return _hl._FastClipHandleHolder(  # noqa: SLF001
                lib=lib_obj,
                clip_handle=0xA101,
                info=info,
                device_id=0,
                unload_after_encode=False,
                real_path=tmp_path,
                cfg_snapshot={"attn_backend": "auto"},
                ckpt_stat4=stat4,
            )

        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            st = os.stat(tmp.name)
            stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            h_direct = _make_holder(_StatsClipLib({"direct_streaming": True, "host_weight_backup_bytes": 0}), tmp.name, stat4)
            h_preload = _make_holder(_StatsClipLib({"direct_streaming": False, "host_weight_backup_bytes": 0}), tmp.name, stat4)
            h_backup = _make_holder(_StatsClipLib({"direct_streaming": True, "host_weight_backup_bytes": 4096}), tmp.name, stat4)
            h_missing_bk = _make_holder(_StatsClipLib({"direct_streaming": True}), tmp.name, stat4)
            h_empty = _make_holder(_StatsClipLib({}), tmp.name, stat4)
            h_int_flag = _make_holder(_StatsClipLib({"direct_streaming": 1, "host_weight_backup_bytes": 0}), tmp.name, stat4)
            h_bool_bk = _make_holder(_StatsClipLib({"direct_streaming": True, "host_weight_backup_bytes": False}), tmp.name, stat4)
            h_bad_json = _make_holder(_StatsClipLib(b"{bad"), tmp.name, stat4)
            h_err_st = _make_holder(_StatsClipLib({}, status=5), tmp.name, stat4)
            h_no_fn = _make_holder(types.SimpleNamespace(qf_last_error=lambda: b"", qf_clip_destroy=lambda _h: None), tmp.name, stat4)
            all_h = (h_direct, h_preload, h_backup, h_missing_bk, h_empty, h_int_flag, h_bool_bk, h_bad_json, h_err_st, h_no_fn)
            try:
                with (
                    mock.patch.object(_hl, "_query_host_ram_bytes", return_value=(32 * GIB, 11 * GIB)),
                    mock.patch("os.path.getsize", return_value=13 * GIB),
                ):
                    # All 8 truthy/falsy values strictly override stats!
                    for falsy in ("0", "off", "false", "no", " NO "):
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": falsy}):
                            self.assertFalse(h_preload.should_retire_on_idle_unload())
                            self.assertFalse(h_direct.should_retire_on_idle_unload())
                    for truthy in ("1", "on", "true", "yes", " YES "):
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": truthy}):
                            self.assertTrue(h_direct.should_retire_on_idle_unload())
                            self.assertTrue(h_preload.should_retire_on_idle_unload())

                    # Auto (unset and "auto")
                    for env_map in ({}, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                        with mock.patch.dict(os.environ, env_map, clear=False):
                            if not env_map:
                                os.environ.pop("QF_FASTCLIP_IDLE_RETIRE", None)
                            self.assertFalse(h_direct.should_retire_on_idle_unload())
                            for h_retire in (h_preload, h_backup, h_missing_bk, h_empty, h_int_flag, h_bool_bk, h_bad_json, h_err_st, h_no_fn):
                                with self.subTest(env=env_map, payload=getattr(h_retire.lib, "payload", None)):
                                    self.assertTrue(h_retire.should_retire_on_idle_unload())

                    # Busy _encoding_depth > 0 or locked by another thread -> zero crash, fallback True on tight 32G RAM
                    h_direct._encoding_depth = 1
                    try:
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                            self.assertTrue(h_direct.should_retire_on_idle_unload())
                    finally:
                        h_direct._encoding_depth = 0

                    locked = threading.Event()
                    rel = threading.Event()

                    def _hold():
                        with h_direct._lock:
                            locked.set()
                            rel.wait(timeout=2.0)

                    th = threading.Thread(target=_hold)
                    th.start()
                    self.assertTrue(locked.wait(timeout=1.0))
                    try:
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                            self.assertTrue(h_direct.should_retire_on_idle_unload())
                    finally:
                        rel.set()
                        th.join(timeout=2.0)

                    # Invalid env strings fall back to Auto
                    for bad_env in ("maybe", "2"):
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": bad_env}):
                            self.assertFalse(h_direct.should_retire_on_idle_unload())
                            self.assertTrue(h_preload.should_retire_on_idle_unload())

                    # float 0.0 / str "0" backup bytes rejected -> fail-safe fallback True on tight 32G RAM
                    for bad_bk in (0.0, "0"):
                        h_bad_bk = _make_holder(_StatsClipLib({"direct_streaming": True, "host_weight_backup_bytes": bad_bk}), tmp.name, stat4)
                        try:
                            with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                                self.assertTrue(h_bad_bk.should_retire_on_idle_unload())
                        finally:
                            h_bad_bk.close()

                    # _can_reopen() == False returns False even with QF_FASTCLIP_IDLE_RETIRE=yes
                    h_no_reopen = _hl._FastClipHandleHolder(  # noqa: SLF001
                        lib=_StatsClipLib({"direct_streaming": False, "host_weight_backup_bytes": 0}),
                        clip_handle=0xA109,
                        info=h_direct.info,
                        device_id=0,
                        unload_after_encode=False,
                        real_path=None,
                        cfg_snapshot=None,
                        ckpt_stat4=None,
                    )
                    try:
                        with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "yes"}):
                            self.assertFalse(h_no_reopen.should_retire_on_idle_unload())
                    finally:
                        h_no_reopen.close()

                    # M09 compiled mutations on should_retire_on_idle_unload
                    mut_ignore_yes = _compile_mutated_fn(
                        _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                        _hl.__dict__,
                        "        if mode in _TRUTHY_ENV_VALUES:\n            return True",
                        "        if mode in _TRUTHY_ENV_VALUES:\n            pass",
                        "m09_ignore_yes",
                    )
                    with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "yes"}):
                        self.assertFalse(mut_ignore_yes(h_direct))

                    mut_drop_exempt = _compile_mutated_fn(
                        _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                        _hl.__dict__,
                        "            return False\n    est_weight_bytes",
                        "            pass\n    est_weight_bytes",
                        "m09_drop_exempt",
                    )
                    with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                        self.assertTrue(mut_drop_exempt(h_direct))

                    mut_allow_bool_bk = _compile_mutated_fn(
                        _hl._FastClipHandleHolder.should_retire_on_idle_unload,  # noqa: SLF001
                        _hl.__dict__,
                        "            and not isinstance(backup_bytes, bool)",
                        "            and True",
                        "m09_allow_bool_bk",
                    )
                    with mock.patch.dict(os.environ, {"QF_FASTCLIP_IDLE_RETIRE": "auto"}):
                        self.assertFalse(mut_allow_bool_bk(h_bool_bk))

                # Direct close() and close_if_idle() invoke _post_unload_cb exactly once
                cb_close = []
                h_c = _make_holder(_StatsClipLib({}), tmp.name, stat4)
                h_c._post_unload_cb = lambda: cb_close.append("close")  # noqa: SLF001
                h_c.close()
                self.assertEqual(cb_close, ["close"])

                cb_idle = []
                h_i = _make_holder(_StatsClipLib({}), tmp.name, stat4)
                h_i._post_unload_cb = lambda: cb_idle.append("idle")  # noqa: SLF001
                self.assertTrue(h_i.close_if_idle(non_blocking=True))
                self.assertEqual(cb_idle, ["idle"])
            finally:
                for h_obj in all_h:
                    h_obj.close()


class TestP0PostFreeZeroD2HAndExactFreedBytes(unittest.TestCase):
    """Real raw QFEngineHandle/QFVaeEngineHandle + QFLazyEngine + QFLazyVsr* 0-D2H POST /free & freed_bytes tests."""

    def _make_real_handle_lib(self, xfm_vram: int, vae_vram: int):
        events: list[tuple[str, int]] = []
        state = {"xfm_res": xfm_vram, "vae_res": vae_vram, "next_ptr": 0x7100}

        class _RealNativeLib:
            def qf_xfm_resident_vram_bytes(self, h, out_ptr):
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = state["xfm_res"]
                return qfc.QF_OK

            def qf_xfm_unload_vram(self, h, req, freed_ptr):
                events.append(("xfm_unload_vram", int(req)))
                freed = state["xfm_res"]
                state["xfm_res"] = 0
                ctypes.cast(freed_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = freed
                return qfc.QF_OK

            def qf_xfm_destroy(self, h):
                events.append(("xfm_destroy", int(getattr(h, "value", h) or 0)))
                state["xfm_res"] = 0

            def qf_vae_resident_vram_bytes(self, h, out_ptr):
                ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = state["vae_res"]
                return qfc.QF_OK

            def qf_vae_unload_vram(self, h, req, freed_ptr):
                events.append(("vae_unload_vram", int(req)))
                freed = state["vae_res"]
                state["vae_res"] = 0
                ctypes.cast(freed_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = freed
                return qfc.QF_OK

            def qf_vae_destroy(self, h):
                events.append(("vae_destroy", int(getattr(h, "value", h) or 0)))
                state["vae_res"] = 0

        return _RealNativeLib(), events, state

    def test_post_free_retires_detached_dit_and_vsr_with_zero_d2h_on_real_handles(self):
        """Real QFEngineHandle / QFVaeEngineHandle behind lazy wrappers undergo 0-D2H retire on POST /free."""
        le = importlib.import_module(f"{plugin.__name__}.qf_internal.model_patchers.lazy_engine")
        vsr_exec = importlib.import_module(f"{plugin.__name__}.qf_internal.vsr.execute_step")

        dit_bytes = 3 * GIB
        vsr_xfm_bytes = 2 * GIB
        vsr_vae_bytes = 512 * MIB
        dit_lib, dit_events, _dit_st = self._make_real_handle_lib(dit_bytes, 0)
        vsr_lib, vsr_events, _vsr_st = self._make_real_handle_lib(vsr_xfm_bytes, vsr_vae_bytes)

        # Real raw handles (neither has retire_for_full_unload!)
        raw_dit = qfe.QFEngineHandle(dit_lib, ctypes.c_void_p(0xD101))
        raw_dit.device_id = 0
        raw_vsr_xfm = qfe.QFEngineHandle(vsr_lib, ctypes.c_void_p(0xD201))
        raw_vsr_xfm.device_id = 0
        raw_vsr_vae = qfe.QFVaeEngineHandle(vsr_lib, ctypes.c_void_p(0xD301), device_id=0)
        self.assertFalse(hasattr(raw_dit, "retire_for_full_unload"))
        self.assertFalse(hasattr(raw_vsr_xfm, "retire_for_full_unload"))
        self.assertFalse(hasattr(raw_vsr_vae, "retire_for_full_unload"))

        def _retire_dit(_ck, real_h, _req):
            real_h.destroy()
            return True

        lazy_dit = le.QFLazyEngine(lambda: (raw_dit, "dit_ck"), retire=_retire_dit)
        lazy_dit._real = raw_dit
        lazy_dit._ckey = "dit_ck"

        def _mk_xfm2():
            h = qfe.QFEngineHandle(vsr_lib, ctypes.c_void_p(0xD202))
            h.device_id = 0
            return h

        lazy_vsr_xfm = vsr_exec.QFLazyVsrXfmHandle(
            raw_vsr_xfm,
            factory=_mk_xfm2,
            lib=vsr_lib,
            device_id=0,
        )
        lazy_vsr_vae = vsr_exec.QFLazyVsrVaeHandle(
            raw_vsr_vae,
            factory=lambda: qfe.QFVaeEngineHandle(vsr_lib, ctypes.c_void_p(0xD302), device_id=0),
            lib=vsr_lib,
            device_id=0,
        )

        try:
            with (
                mock.patch.object(qfe, "live_xfm_handles", return_value=[raw_dit, raw_vsr_xfm]),
                mock.patch.object(qfe, "live_vae_handles", return_value=[raw_vsr_vae]),
                mock.patch.object(qffc, "live_clip_holders", return_value=[]),
            ):
                freed = qfu.sweep_untracked_native_for_unload_all()

            self.assertEqual(freed, dit_bytes + vsr_xfm_bytes + vsr_vae_bytes)
            # Zero FullEvict D2H calls; direct native destroy on all 3!
            self.assertEqual([e[0] for e in dit_events], ["xfm_destroy"])
            self.assertEqual(sorted(e[0] for e in vsr_events), ["vae_destroy", "xfm_destroy"])
            self.assertFalse(lazy_dit.materialized)
            self.assertFalse(lazy_vsr_xfm.materialized)
            self.assertFalse(lazy_vsr_vae.materialized)
        finally:
            raw_dit.xfm = None
            raw_vsr_xfm.xfm = None
            raw_vsr_vae.vae = None

    def test_release_all_freed_bytes_exact_excludes_cpu_cache_entry_counts_and_mutation(self):
        """release_all/all sums exact VRAM bytes across hooked mm.unload_all_models & never adds CPU entry counts."""
        st_hdr = importlib.import_module(f"{plugin.__name__}.qf_internal.introspection.safetensors_header")
        le = importlib.import_module(f"{plugin.__name__}.qf_internal.model_patchers.lazy_engine")
        unodes = importlib.import_module(f"{plugin.__name__}.qf_internal.nodes.utility_nodes")
        vsr_exec = importlib.import_module(f"{plugin.__name__}.qf_internal.vsr.execute_step")

        loaded_bytes = 4 * GIB
        detached_bytes = 2 * GIB
        vsr_bytes = 1 * GIB
        lib_loaded, ev_loaded, _ = self._make_real_handle_lib(loaded_bytes, 0)
        lib_det, ev_det, _ = self._make_real_handle_lib(detached_bytes, 0)
        lib_vsr, ev_vsr, _ = self._make_real_handle_lib(vsr_bytes, 0)

        raw_loaded = qfe.QFEngineHandle(lib_loaded, ctypes.c_void_p(0xE101))
        raw_loaded.device_id = 0
        raw_det = qfe.QFEngineHandle(lib_det, ctypes.c_void_p(0xE201))
        raw_det.device_id = 0
        raw_vsr = qfe.QFEngineHandle(lib_vsr, ctypes.c_void_p(0xE301))
        raw_vsr.device_id = 0

        lazy_loaded = le.QFLazyEngine(lambda: (raw_loaded, "ld_ck"), retire=lambda _ck, r, _q: (r.destroy() or True))
        lazy_loaded._real = raw_loaded
        lazy_loaded._ckey = "ld_ck"
        lazy_det = le.QFLazyEngine(lambda: (raw_det, "dt_ck"), retire=lambda _ck, r, _q: (r.destroy() or True))
        lazy_det._real = raw_det
        lazy_det._ckey = "dt_ck"

        def _mk_vsr2():
            h = qfe.QFEngineHandle(lib_vsr, ctypes.c_void_p(0xE302))
            h.device_id = 0
            return h

        lazy_vsr = vsr_exec.QFLazyVsrXfmHandle(
            raw_vsr,
            factory=_mk_vsr2,
            lib=lib_vsr,
            device_id=0,
        )

        # Populate 3 CPU-only cache entries (safetensors header cache) that MUST NOT add "+3" to freed_bytes!
        with st_hdr._ST_HEADER_CACHE_LOCK:
            for idx in range(3):
                st_hdr._ST_HEADER_CACHE[f"__p0_test_cpu_{idx}"] = ({"k": idx}, 64)

        mdl_loaded = _DummyPatcherModel(lazy_loaded)
        patcher_loaded = qfm.QFModelPatcher(
            mdl_loaded, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
        )
        fake_lm = types.SimpleNamespace(model=patcher_loaded, currently_used=True)

        fake_mm = types.SimpleNamespace(
            current_loaded_models=[fake_lm],
            soft_empty_cache=lambda: None,
            cleanup_models=lambda: None,
            free_memory=lambda *a, **kw: None,
        )

        def _orig_unload_all():
            # Simulates ComfyUI unloading models currently in current_loaded_models
            lazy_loaded.retire_for_full_unload()
            fake_mm.current_loaded_models.clear()

        fake_mm.unload_all_models = _orig_unload_all
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.model_management = fake_mm

        try:
            with (
                mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.model_management": fake_mm}),
                mock.patch.object(unodes, "comfy", fake_comfy, create=True),
                mock.patch.object(qfe, "live_xfm_handles", return_value=[]),
                mock.patch.object(qfe, "live_vae_handles", return_value=[]),
                mock.patch.object(qffc, "live_clip_holders", return_value=[]),
            ):
                unodes._install_vram_lifecycle_hooks()
                freed = qfu.unload_quantfunc_vram(mode="release_all", target="all")

            # Exact sum: 4 GiB (loaded) + 2 GiB (detached) + 1 GiB (VSR) = 7 GiB — NOT 0, NOT 3, NOT 7 GiB + 3!
            self.assertEqual(freed, loaded_bytes + detached_bytes + vsr_bytes)
            self.assertEqual([e[0] for e in ev_loaded], ["xfm_destroy"])
            self.assertEqual([e[0] for e in ev_det], ["xfm_destroy"])
            self.assertEqual([e[0] for e in ev_vsr], ["xfm_destroy"])
            # CPU caches were still cleared even though their entry count was not added to freed_bytes!
            with st_hdr._ST_HEADER_CACHE_LOCK:
                for idx in range(3):
                    self.assertNotIn(f"__p0_test_cpu_{idx}", st_hdr._ST_HEADER_CACHE)

            # Mutation arm: CPU-only pool returning entry count (3) MUST yield 0 from release_all_caches()
            reg = qfe._qf_cache_reg.VramCacheRegistry()
            reg.register_cache(
                "cpu_meta_pool",
                offload_vram=None,
                release_all=lambda _ctx: 3,
                holds_gpu_resources=False,
            )
            reg.register_cache(
                "gpu_pool",
                offload_vram=lambda _ctx: 0,
                release_all=lambda _ctx: 4096,
                holds_gpu_resources=True,
            )
            ctx_m = qfe._qf_cache_reg.UnloadContext(
                mode="release_all", device_id=None, active_ids=frozenset(), active_idents=frozenset(),
            )
            self.assertEqual(reg.release_all_caches(ctx_m), 4096)
        finally:
            raw_loaded.xfm = None
            raw_det.xfm = None
            raw_vsr.xfm = None
            with st_hdr._ST_HEADER_CACHE_LOCK:
                for idx in range(3):
                    st_hdr._ST_HEADER_CACHE.pop(f"__p0_test_cpu_{idx}", None)

    def test_r2_p1_freed_bytes_dead_consumer_loaded_model_and_upscaler_pools(self):
        """R2 P1: pre-unload dead-consumer sweep, LoadedModel.model_loaded_memory(), and borrowed vs idle upscaler pools."""
        import types

        unodes = importlib.import_module(f"{PKG_NAME}.qf_internal.nodes.utility_nodes")
        ksr = importlib.import_module(f"{PKG_NAME}.qf_internal.vsr.kandinsky_sr")
        up_pool_mod = importlib.import_module(f"{PKG_NAME}.qf_internal.vsr._upscaler_pool")

        dead_pipe_bytes = 1 * GIB
        dead_vae_bytes = 512 * MIB
        lm_total_bytes = 3 * GIB
        lm_weight_only_bytes = 2 * GIB
        lm_fallback_bytes = 1 * GIB

        # 1) Pre-unload dead-consumer sweeps + ComfyUI LoadedModel.model_loaded_memory() preference
        lm_full = types.SimpleNamespace(
            model=types.SimpleNamespace(),
            model_loaded_memory=lambda: lm_total_bytes,
            model_loaded_weight_memory=lambda: lm_weight_only_bytes,
        )
        lm_weight_only = types.SimpleNamespace(
            model=types.SimpleNamespace(),
            model_loaded_weight_memory=lambda: lm_fallback_bytes,
        )
        fake_mm = types.SimpleNamespace(
            current_loaded_models=[lm_full, lm_weight_only],
            soft_empty_cache=lambda: None,
            cleanup_models=lambda: None,
            free_memory=lambda *a, **kw: None,
        )
        fake_mm.unload_all_models = lambda: fake_mm.current_loaded_models.clear()
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.model_management = fake_mm

        pipe_sweep_calls = [0]
        vae_sweep_calls = [0]

        def _fake_dead_pipes(*_a, **_kw):
            pipe_sweep_calls[0] += 1
            return dead_pipe_bytes if pipe_sweep_calls[0] == 1 else 0

        def _fake_dead_vaes(*_a, **_kw):
            vae_sweep_calls[0] += 1
            return dead_vae_bytes if vae_sweep_calls[0] == 1 else 0

        with (
            mock.patch.dict(sys.modules, {"comfy": fake_comfy, "comfy.model_management": fake_mm}),
            mock.patch.object(unodes, "comfy", fake_comfy, create=True),
            mock.patch.object(unodes, "_sweep_dead_pipelines", side_effect=_fake_dead_pipes),
            mock.patch.object(unodes, "_sweep_dead_vae_safe", side_effect=_fake_dead_vaes),
            mock.patch.object(unodes, "_clear_upscaler_cache_safe", return_value=0),
            mock.patch.object(qfe._qf_cache_reg.CACHE_REGISTRY, "list_lazy_wrapper_providers", return_value=[]),
            mock.patch.object(qfe, "live_xfm_handles", return_value=[]),
            mock.patch.object(qfe, "live_vae_handles", return_value=[]),
            mock.patch.object(qffc, "live_clip_holders", return_value=[]),
        ):
            unodes._install_vram_lifecycle_hooks()
            freed = qfu.unload_quantfunc_vram(mode="release_all", target="all")

        # Must include pre-unload dead pipe + dead VAE + lm_full.model_loaded_memory (3 GiB, not 2 GiB) + lm_weight_only (1 GiB)
        self.assertEqual(freed, dead_pipe_bytes + dead_vae_bytes + lm_total_bytes + lm_fallback_bytes)

        # 2) All 3 upscaler pools: borrowed entry returns 0 bytes (deferred), idle entry returns exact resident bytes
        for pool_name, pool_obj, release_fn in (
            ("h3_upscaler", qfup._NATIVE_UPSCALER_POOL, qfup._release_h3_upscaler_caches),
            ("openh3_regen", qfreg._UPSCALER_POOL, qfreg._release_openh3_upscaler_cache),
            ("kandinsky_sr", ksr._KANDINSKY_UPSCALER_POOL, ksr._release_kandinsky_upscaler_cache),
        ):
            destroyed_handles: list[int] = []
            vram_by_handle = {0xAA01: 512 * MIB, 0xAA02: 256 * MIB}

            class _PoolStubLib:
                def qf_upscaler_resident_vram_bytes(self, h, out_u64):
                    tok = int(getattr(h, "value", h) or 0)
                    out_u64._obj.value = vram_by_handle.get(tok, 0)
                    return 0

                def qf_upscaler_destroy(self, h):
                    tok = int(getattr(h, "value", h) or 0)
                    destroyed_handles.append(tok)

            stub_lib = _PoolStubLib()
            pool_obj.clear()
            e_borrowed = up_pool_mod.NativeUpscalerEntry(("p", 0, "borrowed"), stub_lib, ctypes.c_void_p(0xAA01))
            e_idle = up_pool_mod.NativeUpscalerEntry(("p", 0, "idle"), stub_lib, ctypes.c_void_p(0xAA02))
            e_borrowed.in_use = 1
            e_idle.in_use = 0
            with pool_obj.lock:
                pool_obj.entries[("p", 0, "borrowed")] = e_borrowed
                pool_obj.entries[("p", 0, "idle")] = e_idle
            try:
                freed_pool = release_fn(None)
                # Only the idle 256 MiB handle was destroyed immediately; borrowed 512 MiB is deferred -> 0!
                self.assertEqual(freed_pool, 256 * MIB, f"{pool_name} prematurely counted borrowed entry")
                self.assertEqual(destroyed_handles, [0xAA02], f"{pool_name} destroyed borrowed entry early")
                self.assertTrue(e_borrowed.retired)
                self.assertIsNotNone(e_borrowed.handle)
                # Releasing the borrowed entry now destroys it
                pool_obj.release(e_borrowed, key=("p", 0, "borrowed"))
                self.assertEqual(destroyed_handles, [0xAA02, 0xAA01])
            finally:
                pool_obj.clear()

    def test_r3_upscaler_pool_concurrent_query_destroy_failure_and_loaded_model_fallback(self):
        """R3 P1/P2: resident_vram_bytes borrows entry against concurrent clear, destroy error yields 0, LoadedModel fallback."""
        import types

        up_pool_mod = importlib.import_module(f"{PKG_NAME}.qf_internal.vsr._upscaler_pool")
        pool = up_pool_mod.NativeUpscalerPool(
            name="test.r3.pool",
            max_entries=4,
            device_id_from_key=lambda k: int(k[1]),
        )

        # 1) Concurrent clear_and_measure_freed_bytes() during resident_vram_bytes() MUST NOT destroy entry mid-query
        destroyed: list[int] = []
        clear_result: list[int] = []

        class _QueryRaceLib:
            def qf_upscaler_resident_vram_bytes(self, h, out_u64):
                tok = int(getattr(h, "value", h) or 0)
                clear_result.append(pool.clear_and_measure_freed_bytes())
                self.assert_not_destroyed(tok)
                out_u64._obj.value = 256 * MIB
                return 0

            def assert_not_destroyed(self, tok):
                assert tok not in destroyed, f"entry {tok:#x} destroyed mid-query!"

            def qf_upscaler_destroy(self, h):
                destroyed.append(int(getattr(h, "value", h) or 0))

        e1 = up_pool_mod.NativeUpscalerEntry(("p", 0, "q"), _QueryRaceLib(), ctypes.c_void_p(0xBB01))
        with pool.lock:
            pool.entries[("p", 0, "q")] = e1

        res_bytes = pool.resident_vram_bytes(device_id=0)
        self.assertEqual(res_bytes, 256 * MIB)
        self.assertEqual(clear_result, [0], "clear during active resident query must defer & report 0 bytes")
        self.assertEqual(destroyed, [0xBB01], "deferred retired entry destroys cleanly after query releases borrow")

        # 2) Failed qf_upscaler_destroy (raises) returns False and clear_and_measure_freed_bytes() reports 0 bytes
        class _FailDestroyLib:
            def qf_upscaler_resident_vram_bytes(self, _h, out_u64):
                out_u64._obj.value = 256 * MIB
                return 0

            def qf_upscaler_destroy(self, _h):
                raise RuntimeError("native destroy boom")

        e2 = up_pool_mod.NativeUpscalerEntry(("p", 0, "fail"), _FailDestroyLib(), ctypes.c_void_p(0xBB02))
        with pool.lock:
            pool.entries[("p", 0, "fail")] = e2
        self.assertEqual(pool.clear_and_measure_freed_bytes(), 0)
        self.assertIsNone(e2.handle)

        # 3) _loaded_model_mem_bytes() falls back to model_loaded_weight_memory() when model_loaded_memory() raises
        lm_raising = types.SimpleNamespace(
            model_loaded_memory=lambda: (_ for _ in ()).throw(RuntimeError("mem query boom")),
            model_loaded_weight_memory=lambda: 1 * GIB,
        )
        self.assertEqual(qfu._loaded_model_mem_bytes(lm_raising), 1 * GIB)


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--cpu"], verbosity=2)
