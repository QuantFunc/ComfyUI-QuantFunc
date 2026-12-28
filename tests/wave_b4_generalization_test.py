#!/usr/bin/env python3
"""Wave B4 generalization & CR R1 closure tests for ComfyUI-QuantFunc:
  1. lazy_engine.detach() interpreter-shutdown & missing-.model resilience + compiled mutation kill.
  2. Sibling detach() shutdown guards across fast_vae_comfy, h3_image_vae, and clip/comfy_adapter.
  3. Single-source qf_internal.capi.vram_budget.validate_vram_budget_mb across clip (probe_config &
     holder), h3_audio_vae, vsr/capi_abi, and vsr/pssr (incl. u32 vs u64 cap separation & mutation).
  4. Single-source _REFS_SPEEDUP_INPUT constant in qf_internal/nodes/loaders.py preserving exact
     INPUT_TYPES widget order & default=False across all 13 loaders.
"""
from __future__ import annotations

import ctypes
import importlib
import inspect
from pathlib import Path
import sys
import textwrap
import types
from typing import Any
import unittest
from unittest import mock

_PLUGIN_DIR = Path(__file__).resolve().parents[1]
_PKG = "_qf_wave_b4_pkg"


def _ensure_pkg() -> types.ModuleType:
    if _PKG in sys.modules:
        return sys.modules[_PKG]
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = [str(_PLUGIN_DIR)]
    sys.modules[_PKG] = pkg
    return pkg


def _ensure_comfy_stubs() -> dict[str, Any]:
    """Install minimal comfy.* module stubs ONLY when comfy is not already importable."""
    saved: dict[str, Any] = {}
    if "comfy.model_patcher" in sys.modules:
        return saved
    try:
        import comfy.model_patcher  # noqa: F401
        return saved
    except Exception:
        pass

    class _StubModelPatcher:
        def __init__(self, model=None):
            self.model = model
            self.super_detach_calls = []

        def detach(self, unpatch_all=True):
            calls = getattr(self, "super_detach_calls", None)
            if calls is not None:
                calls.append(unpatch_all)
            return getattr(self, "model", None)

    comfy_mod = types.ModuleType("comfy")
    comfy_mod.__path__ = []
    submods = {
        "comfy": comfy_mod,
        "comfy.conds": types.ModuleType("comfy.conds"),
        "comfy.model_base": types.ModuleType("comfy.model_base"),
        "comfy.model_management": types.ModuleType("comfy.model_management"),
        "comfy.model_patcher": types.ModuleType("comfy.model_patcher"),
        "comfy.nested_tensor": types.ModuleType("comfy.nested_tensor"),
        "comfy.patcher_extension": types.ModuleType("comfy.patcher_extension"),
        "comfy.supported_models": types.ModuleType("comfy.supported_models"),
        "comfy.sd": types.ModuleType("comfy.sd"),
        "comfy.ldm": types.ModuleType("comfy.ldm"),
        "comfy.ldm.minimax": types.ModuleType("comfy.ldm.minimax"),
        "comfy.ldm.minimax.vae": types.ModuleType("comfy.ldm.minimax.vae"),
    }
    submods["comfy.model_patcher"].ModelPatcher = _StubModelPatcher
    submods["comfy.model_patcher"].CallbacksMP = types.SimpleNamespace(ON_DETACH="on_detach")
    submods["comfy.model_base"].BaseModel = object
    submods["comfy.sd"].VAE = object
    submods["comfy.ldm"].__path__ = []
    submods["comfy.ldm.minimax"].__path__ = []
    submods["comfy.ldm.minimax"].vae = submods["comfy.ldm.minimax.vae"]
    submods["comfy.ldm"].minimax = submods["comfy.ldm.minimax"]
    submods["comfy.ldm.minimax.vae"].MiniMaxH3VideoVAE = object
    submods["comfy.model_management"].get_torch_device = lambda: "cpu"
    submods["comfy.model_management"].unet_offload_device = lambda: "cpu"
    submods["comfy.model_management"].current_loaded_models = []
    for name, mod in submods.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod
        if name.startswith("comfy.") and name.count(".") == 1:
            setattr(comfy_mod, name.split(".", 1)[1], mod)
    return saved


def _restore_modules(saved: dict[str, Any]) -> None:
    for name, orig in saved.items():
        if orig is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = orig


class TestWaveB4ComfyGeneralization(unittest.TestCase):
    def test_lazy_engine_detach_shutdown_missing_model_exceptions_and_mutation(self) -> None:
        _ensure_pkg()
        saved_comfy = _ensure_comfy_stubs()
        try:
            le = importlib.import_module(f"{_PKG}.qf_internal.model_patchers.lazy_engine")

            class _FakeModel:
                def __init__(self):
                    self._qf_pending_warm_bytes = 123
                    self._qf_evicted_since_last_session = False
                    self._qf_needs_begin = False

                def _release_scratch_buffers(self):
                    pass

                def _clear_schedule_cache(self):
                    pass

            class _DummyPatcher(le.QFModelPatcher):
                def __init__(self, model=None, eng=None, *, set_model_attr=True):
                    if set_model_attr:
                        self.model = model
                    self._eng = eng
                    self.super_detach_calls = []

                def _engine(self):
                    return self._eng

            def _make_fake_qfe(*, unload_all=False, on_unload=None):
                def _offload(eng, *_a, **_kw):
                    if on_unload is not None:
                        return on_unload(eng)
                    return eng.unload_vram()

                return types.SimpleNamespace(
                    QF_UINT64_MAX=(1 << 64) - 1,
                    in_free_memory=lambda: False,
                    in_unload_all_models=lambda: unload_all,
                    is_handle_protected_in_free_memory=lambda *_a, **_kw: False,
                    offload_handle_vram_with_oom_fallback=_offload,
                    note_free_memory_native_freed=lambda *_a, **_kw: None,
                )

            model = _FakeModel()
            patcher = _DummyPatcher(model)

            # 1. qfe cleared to None during interpreter shutdown: MUST NOT raise AttributeError.
            with mock.patch.object(le, "qfe", None):
                self.assertIs(patcher.detach(unpatch_all=False), model)
                self.assertIs(patcher.detach(unpatch_all=True), model)

            # 2. sys.is_finalizing() == True: returns self.model immediately without touching qfe or super().detach.
            boom_qfe = mock.MagicMock()
            boom_qfe.in_free_memory.side_effect = AssertionError("must not call qfe during finalization")
            boom_qfe.in_unload_all_models.side_effect = AssertionError("must not call qfe during finalization")
            with mock.patch.object(le, "qfe", boom_qfe), \
                 mock.patch.object(le.sys, "is_finalizing", return_value=True):
                self.assertIs(patcher.detach(unpatch_all=False), model)
                self.assertIs(patcher.detach(unpatch_all=True), model)
            boom_qfe.in_free_memory.assert_not_called()
            boom_qfe.in_unload_all_models.assert_not_called()

            # 3. sys cleared to None: returns self.model cleanly.
            with mock.patch.object(le, "sys", None):
                self.assertIs(patcher.detach(unpatch_all=False), model)

            # 4a. end_session_if_open raises + _cp=None -> warning guard prevents AttributeError.
            class _EndBoomEng:
                def end_session_if_open(self):
                    raise RuntimeError("end_session boom")

                def unload_vram(self, *_a, **_kw):
                    return (0, False)

            with mock.patch.object(le, "qfe", _make_fake_qfe()), \
                 mock.patch.object(le, "_cp", None):
                self.assertIs(_DummyPatcher(model, eng=_EndBoomEng()).detach(unpatch_all=True), model)

            # 4b. retire_for_full_unload raises + _cp=None -> warning guard prevents AttributeError & falls back.
            class _RetireBoomEng:
                def __init__(self):
                    self.unload_called = False

                def end_session_if_open(self):
                    return (True, True)

                def retire_for_full_unload(self):
                    raise RuntimeError("retire boom")

                def unload_vram(self, *_a, **_kw):
                    self.unload_called = True
                    return (64, False)

            eng_ret = _RetireBoomEng()
            with mock.patch.object(le, "qfe", _make_fake_qfe(unload_all=True)), \
                 mock.patch.object(le, "_cp", None):
                self.assertIs(_DummyPatcher(model, eng=eng_ret).detach(unpatch_all=True), model)
            self.assertTrue(eng_ret.unload_called)

            # 4c. unload_vram raises + _cp=None -> warning guard prevents AttributeError.
            class _UnloadBoomEng:
                def end_session_if_open(self):
                    return (False, True)

                def unload_vram(self, *_a, **_kw):
                    raise RuntimeError("synthetic unload error")

            with mock.patch.object(le, "qfe", _make_fake_qfe()), \
                 mock.patch.object(le, "_cp", None):
                self.assertIs(_DummyPatcher(model, eng=_UnloadBoomEng()).detach(unpatch_all=True), model)

            # 4d. Mid-detach transition to sys.is_finalizing()=True skips super().detach().
            finalizing_state = {"val": False}

            class _FlipEng:
                def end_session_if_open(self):
                    return (False, True)

                def unload_vram(self, *_a, **_kw):
                    finalizing_state["val"] = True
                    return (128, False)

            p_mid = _DummyPatcher(model, eng=_FlipEng())
            with mock.patch.object(le, "qfe", _make_fake_qfe()), \
                 mock.patch.object(le.sys, "is_finalizing", side_effect=lambda: finalizing_state["val"]), \
                 mock.patch.object(le.QFModelPatcher.__mro__[1], "detach", side_effect=AssertionError("super().detach must not run when finalizing")):
                self.assertIs(p_mid.detach(unpatch_all=True), model)

            # 4e. Patcher missing .model attribute: end_session_if_open -> (True, True) must NOT falsely set
            #     closed=False, so retire_for_full_unload STILL runs and detach returns None cleanly.
            class _RetireTrackEng:
                def __init__(self):
                    self.retired = False

                def end_session_if_open(self):
                    return (True, True)

                def retire_for_full_unload(self):
                    self.retired = True
                    return True

            eng_nomdl = _RetireTrackEng()
            p_nomdl = _DummyPatcher(eng=eng_nomdl, set_model_attr=False)
            with mock.patch.object(le, "qfe", _make_fake_qfe(unload_all=True)):
                self.assertIsNone(p_nomdl.detach(unpatch_all=True))
            self.assertTrue(eng_nomdl.retired, "missing .model must not raise inside end_session block and drop closed=True")

            # 4f. Compiled mutation kill: removing the top shutdown guard makes qfe=None raise AttributeError!
            detach_src = textwrap.dedent(inspect.getsource(le.QFModelPatcher.detach))
            guard_line = "    if sys is None or sys.is_finalizing() or qfe is None:\n        return getattr(self, \"model\", None)\n"
            mut_src = detach_src.replace(guard_line, "", 1)
            self.assertNotEqual(mut_src, detach_src)
            mut_ns: dict[str, Any] = {}
            exec(mut_src, {**le.__dict__, "qfe": None}, mut_ns)
            with self.assertRaises(AttributeError):
                mut_ns["detach"](patcher, unpatch_all=False)
        finally:
            _restore_modules(saved_comfy)

    def test_sibling_detach_shutdown_guards_fast_vae_h3_vae_and_fast_clip(self) -> None:
        _ensure_pkg()
        saved_comfy = _ensure_comfy_stubs()
        try:
            # 1. fast_vae_comfy._QuantFuncFastVaePatcher.detach
            fvc = importlib.import_module(f"{_PKG}.qf_internal.vae.fast_vae_comfy")
            fast_cls = fvc._get_fast_comfy_vae_classes()[0]
            fast_inst = object.__new__(fast_cls)
            fast_inst.model = object()
            with mock.patch.object(fvc, "qfe", None):
                self.assertIs(fast_inst.detach(unpatch_all=False), fast_inst.model)
                self.assertIs(fast_inst.detach(unpatch_all=True), fast_inst.model)
            with mock.patch.object(fvc.sys, "is_finalizing", return_value=True):
                self.assertIs(fast_inst.detach(unpatch_all=False), fast_inst.model)
            # _log cleared to None while unload_vram raises -> no AttributeError
            fast_boom = object.__new__(fast_cls)
            fast_boom.model = types.SimpleNamespace(
                _qf=types.SimpleNamespace(unload_vram=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
            )
            fake_qfe_vae = types.SimpleNamespace(
                QF_UINT64_MAX=(1 << 64) - 1,
                in_free_memory=lambda: False,
                in_unload_all_models=lambda: False,
                is_handle_protected_in_free_memory=lambda *_a, **_kw: False,
                offload_handle_vram_with_oom_fallback=lambda eng, *_a, **_kw: eng.unload_vram(),
                note_free_memory_native_freed=lambda *_a, **_kw: None,
            )
            with mock.patch.object(fvc, "qfe", fake_qfe_vae), mock.patch.object(fvc, "_log", None):
                self.assertIs(fast_boom.detach(unpatch_all=True), fast_boom.model)
            # Mid-detach transition to finalizing skips trailing super().detach()
            fvc_fin_calls = iter([False, True])
            with mock.patch.object(fvc, "qfe", fake_qfe_vae), mock.patch.object(fvc, "_log", None), \
                 mock.patch.object(fvc.sys, "is_finalizing", side_effect=lambda: next(fvc_fin_calls, True)), \
                 mock.patch.object(
                     sys.modules["comfy.model_patcher"].ModelPatcher, "detach",
                     side_effect=AssertionError("must not call super().detach() once finalizing"),
                 ):
                self.assertIs(fast_boom.detach(unpatch_all=True), fast_boom.model)

            # 2. h3_image_vae._QuantFuncNativeVaePatcher.detach
            h3iv = importlib.import_module(f"{_PKG}.qf_internal.vae.h3_image_vae")
            h3iv._get_comfy_vae_classes()
            h3_cls = next(
                c for c in sys.modules["comfy.model_patcher"].ModelPatcher.__subclasses__()
                if c.__name__ == "_QuantFuncNativeVaePatcher"
            )
            h3_inst = object.__new__(h3_cls)
            h3_inst.model = object()
            with mock.patch.object(h3iv, "qfe", None):
                self.assertIs(h3_inst.detach(unpatch_all=False), h3_inst.model)
                self.assertIs(h3_inst.detach(unpatch_all=True), h3_inst.model)
            with mock.patch.object(h3iv.sys, "is_finalizing", return_value=True):
                self.assertIs(h3_inst.detach(unpatch_all=False), h3_inst.model)
            h3_boom = object.__new__(h3_cls)
            h3_boom.model = types.SimpleNamespace(
                _qf=types.SimpleNamespace(unload_vram=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
            )
            with mock.patch.object(h3iv, "qfe", fake_qfe_vae), mock.patch.object(h3iv, "_log", None):
                self.assertIs(h3_boom.detach(unpatch_all=True), h3_boom.model)
            h3_fin_calls = iter([False, True])
            with mock.patch.object(h3iv, "qfe", fake_qfe_vae), mock.patch.object(h3iv, "_log", None), \
                 mock.patch.object(h3iv.sys, "is_finalizing", side_effect=lambda: next(h3_fin_calls, True)), \
                 mock.patch.object(
                     sys.modules["comfy.model_patcher"].ModelPatcher, "detach",
                     side_effect=AssertionError("must not call super().detach() once finalizing"),
                 ):
                self.assertIs(h3_boom.detach(unpatch_all=True), h3_boom.model)

            # 3. clip/comfy_adapter._QuantFuncFastClipPatcher.detach
            cad = importlib.import_module(f"{_PKG}.qf_internal.clip.comfy_adapter")
            cb_called: list[tuple[Any, bool]] = []
            fake_base = types.SimpleNamespace(
                model=object(),
                load_device="cpu",
                offload_device="cpu",
                current_device="cpu",
                _qf_clip_holder=object(),
                eject_model=lambda: None,
                model_patches_to=lambda _d: None,
                unpatch_model=lambda *_a, **_kw: None,
                _sync_native_accounting=lambda: None,
                get_all_callbacks=lambda *_a: [lambda obj, ua: cb_called.append((obj, ua))],
            )
            fake_base_cls = sys.modules["comfy.model_patcher"].ModelPatcher
            # Exercise real _QuantFuncFastClipPatcher via _build_fast_clip_patcher_class when available,
            # or directly inspect & compile the nested detach method with _qfe=None / is_finalizing=True.
            cad_src = inspect.getsource(cad)
            self.assertIn("if sys is None or sys.is_finalizing() or _qfe is None:", cad_src)
            # Instantiate via the factory using stubbed comfy.model_patcher
            clip_patcher_cls = cad._make_fast_clip_patcher_class(
                sys.modules["comfy.model_patcher"], lambda _d: None
            ) if hasattr(cad, "_make_fast_clip_patcher_class") else None
            if clip_patcher_cls is not None:
                clip_inst = object.__new__(clip_patcher_cls)
                clip_inst.model = fake_base.model
                with mock.patch.object(cad, "_qfe", None):
                    self.assertIs(clip_inst.detach(unpatch_all=False), fake_base.model)
                with mock.patch.object(cad.sys, "is_finalizing", return_value=True):
                    self.assertIs(clip_inst.detach(unpatch_all=True), fake_base.model)
            else:
                # Extract the real detach function from _wrap_comfy_clip_model_patcher AST and execute directly
                import ast

                tree = ast.parse(cad_src)
                detach_fn_ast = next(
                    n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "detach"
                )
                stub_mp = sys.modules["comfy.model_patcher"]
                if not hasattr(stub_mp, "CallbacksMP"):
                    stub_mp.CallbacksMP = types.SimpleNamespace(ON_DETACH="on_detach")
                ns_clip: dict[str, Any] = {
                    "Any": Any,
                    "sys": cad.sys,
                    "_qfe": None,
                    "_pc": None,
                    "_hl": None,
                    "mp": stub_mp,
                    "bg_prefetcher": None,
                    "_offload_aux_modules": lambda _d: None,
                }
                exec(compile(ast.Module(body=[detach_fn_ast], type_ignores=[]), "clip_detach", "exec"), ns_clip)
                # (a) Entry guard: _qfe=None
                self.assertIs(ns_clip["detach"](fake_base, unpatch_all=False), fake_base.model)
                self.assertEqual(cb_called, [])
                # (b) Entry guard: sys.is_finalizing()=True
                ns_clip["_qfe"] = mock.MagicMock(in_free_memory=mock.MagicMock(side_effect=AssertionError("must not call")))
                with mock.patch.object(cad.sys, "is_finalizing", return_value=True):
                    self.assertIs(ns_clip["detach"](fake_base, unpatch_all=True), fake_base.model)
                self.assertEqual(cb_called, [])
                # (c) _pc=None + offload_handle_vram_with_oom_fallback raises -> L1690-1691 null-safe log + ON_DETACH runs
                fake_qfe_clip_boom = types.SimpleNamespace(
                    in_free_memory=lambda: False,
                    in_unload_all_models=lambda: False,
                    is_handle_protected_in_free_memory=lambda *_a, **_kw: False,
                    offload_handle_vram_with_oom_fallback=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("clip_boom")),
                    note_free_memory_native_freed=lambda *_a, **_kw: None,
                )
                ns_clip["_qfe"] = fake_qfe_clip_boom
                ns_clip["_pc"] = None
                cb_called.clear()
                self.assertIs(ns_clip["detach"](fake_base, unpatch_all=True), fake_base.model)
                self.assertEqual(cb_called, [(fake_base, True)])
                # (d) Mid-detach transition to sys.is_finalizing()=True -> L1701-1702 skips ON_DETACH callbacks
                cb_called.clear()
                clip_fin_calls = iter([False, True])
                with mock.patch.object(cad.sys, "is_finalizing", side_effect=lambda: next(clip_fin_calls, True)):
                    self.assertIs(ns_clip["detach"](fake_base, unpatch_all=True), fake_base.model)
                self.assertEqual(cb_called, [])
                _ = fake_base_cls
        finally:
            _restore_modules(saved_comfy)

    def test_single_source_validate_vram_budget_mb_across_all_consumers_and_mutation(self) -> None:
        _ensure_pkg()
        vb = importlib.import_module(f"{_PKG}.qf_internal.capi.vram_budget")
        h3a = importlib.import_module(f"{_PKG}.qf_internal.vae.h3_audio_vae")
        vsr_abi = importlib.import_module(f"{_PKG}.qf_internal.vsr.capi_abi")
        pssr = importlib.import_module(f"{_PKG}.qf_internal.vsr.pssr")
        clip_pc = importlib.import_module(f"{_PKG}.qf_internal.clip.probe_config")
        clip_hl = importlib.import_module(f"{_PKG}.qf_internal.clip.holder")
        qf_capi = importlib.import_module(f"{_PKG}.qf_capi")

        u64_max = (1 << 44) - 1
        u32_max = (1 << 32) - 1
        self.assertEqual(vb.MAX_VRAM_BUDGET_MB, u64_max)
        self.assertEqual(vb.MAX_CLIP_VRAM_BUDGET_MB, u32_max)
        self.assertEqual(h3a._MAX_VRAM_BUDGET_MB, u64_max)
        self.assertEqual(vsr_abi.vsr_limits().max_vram_budget_mb, u64_max)
        self.assertEqual(pssr._pssr_limits().max_vram_budget_mb, u64_max)
        self.assertEqual(clip_pc._clip_limits().max_vram_budget_mb, u32_max)

        # Canonical helper boundaries
        self.assertEqual(vb.validate_vram_budget_mb(0), 0)
        self.assertEqual(vb.validate_vram_budget_mb(u64_max), u64_max)
        for bad in (True, False, -1, 1.5, "1024", u64_max + 1):
            with self.assertRaises(ValueError):
                vb.validate_vram_budget_mb(bad)

        # Consumer parity: h3_audio_vae & vsr/capi_abi
        self.assertEqual(h3a.validate_vram_budget_mb(8192), 8192)
        self.assertEqual(vsr_abi.validate_vram_budget_mb(8192), 8192)
        with self.assertRaisesRegex(ValueError, "QuantFuncH3VAE: vram_budget_mb"):
            h3a.validate_vram_budget_mb(True)
        with self.assertRaisesRegex(ValueError, "QuantFuncH3VAE: vram_budget_mb"):
            h3a.validate_vram_budget_mb(u64_max + 1)
        with self.assertRaises(ValueError):
            vsr_abi.validate_vram_budget_mb(u64_max + 1)

        # Direct PSSR consumer (pssr.py:1476) rejects MAX_VRAM_BUDGET_MB + 1, bool, negative
        pssr_loader = pssr.QuantFuncPSSRLoader()
        for bad_pssr in (u64_max + 1, True, -1):
            with self.assertRaisesRegex(ValueError, "vram_budget_mb"):
                pssr_loader.load(
                    base_model="dummy.safetensors",
                    draft_model="none",
                    vae_name="dummy_vae.safetensors",
                    attention_backend="auto",
                    offload_mode="auto",
                    vram_budget_mb=bad_pssr,
                    pinned_memory=False,
                )

        # Direct FastCLIP consumers (probe_config._build_clip_config AND holder._FastClipHandleHolder)
        cfg = clip_pc._build_clip_config(
            device_id=0, attn_backend="auto", sparse_attn="off",
            vram_budget_mb=u32_max, enable_cuda_graph="auto",
        )
        self.assertEqual(int(cfg.vram_budget_mb), u32_max)
        for bad_clip in (True, -1, u32_max + 1):
            with self.assertRaisesRegex(ValueError, "QuantFuncFastCLIP: vram_budget_mb"):
                clip_pc._build_clip_config(
                    device_id=0, attn_backend="auto", sparse_attn="off",
                    vram_budget_mb=bad_clip, enable_cuda_graph="auto",
                )
            with self.assertRaisesRegex(ValueError, "QuantFuncFastCLIP: vram_budget_mb"):
                clip_hl._FastClipHandleHolder(
                    lib=types.SimpleNamespace(qf_clip_destroy=lambda _h: None),
                    clip_handle=ctypes.c_void_p(0),
                    info=qf_capi.QFClipInfo(),
                    device_id=0,
                    unload_after_encode=False,
                    vram_budget_mb=bad_clip,
                )

        # Mutation arm: raising clip cap from u32_max to u64_max would accept u32_max + 1 and wrap c_uint32 to 0!
        self.assertEqual(vb.validate_vram_budget_mb(u32_max + 1, max_mb=u64_max), u32_max + 1)
        wrapped = ctypes.c_uint32(u32_max + 1).value
        self.assertEqual(wrapped, 0, "u32_max + 1 silently wraps to 0 in c_uint32 without u32 cap")

    def test_loaders_single_source_refs_speedup_widget_order_parity(self) -> None:
        _ensure_pkg()
        saved_comfy = _ensure_comfy_stubs()
        saved_fp = sys.modules.get("folder_paths")
        if saved_fp is None:
            fp_mod = types.ModuleType("folder_paths")
            fp_mod.get_filename_list = lambda *_a, **_kw: []
            fp_mod.get_full_path = lambda *_a, **_kw: None
            fp_mod.get_folder_paths = lambda *_a, **_kw: []
            sys.modules["folder_paths"] = fp_mod
        try:
            loaders = importlib.import_module(f"{_PKG}.qf_internal.nodes.loaders")
            self.assertTrue(loaders._util._IMPORT_OK)

            with mock.patch.object(loaders._util, "_transformer_choices", return_value=["dummy.safetensors"]), \
                 mock.patch.object(loaders._util, "_shipped_presets", return_value=["preset.json"]):
                common_std_with_refs = [
                    "model_config", "attention_backend", "sparse_attn", "step_cache",
                    "block_cache", "parallel_config", "quality_enhance", "refs_speedup",
                    "pinned_memory", "refine_steps", "refine_step_anchor", "gpu_devices",
                ]
                common_no_refs = [
                    "model_config", "attention_backend", "sparse_attn", "step_cache",
                    "block_cache", "parallel_config", "quality_enhance",
                    "pinned_memory", "refine_steps", "refine_step_anchor", "gpu_devices",
                ]
                expected_orders = {
                    "QuantFuncLTXLoader": common_no_refs[:-1] + ["refs_speedup", "gpu_devices"],
                    "QuantFuncKrea2Loader": common_no_refs,
                    "QuantFuncQwenImage21Loader": common_std_with_refs,
                    "QuantFuncH3Loader": [
                        "model_config", "attention_backend", "sparse_attn", "step_cache",
                        "block_cache", "parallel_config", "quality_enhance", "audio_enhance",
                        "refs_speedup", "pinned_memory", "refine_steps", "refine_step_anchor",
                        "gpu_devices",
                    ],
                    "QuantFuncH3ImageLoader": common_std_with_refs,
                    "QuantFuncMOSSImageLoader": common_std_with_refs,
                    "QuantFuncFlux2Loader": common_std_with_refs,
                    "QuantFuncFlux3Loader": common_std_with_refs,
                    "QuantFuncQwenImageLoader": common_std_with_refs,
                    "QuantFuncWan22Loader": common_no_refs,
                    "QuantFuncScail2Loader": common_no_refs,
                    "QuantFuncIdeogram46Loader": common_std_with_refs,
                    "QuantFuncZImageLoader": common_std_with_refs,
                    "QuantFuncFibo2Loader": common_std_with_refs,
                }
                refs_enabled_count = 0
                for cls_name, want_keys in expected_orders.items():
                    cls = getattr(loaders, cls_name)
                    schema = cls.INPUT_TYPES()
                    opt = schema["optional"]
                    self.assertEqual(list(opt.keys()), want_keys, f"widget order drift on {cls_name}")
                    if "refs_speedup" in opt:
                        refs_enabled_count += 1
                        self.assertIs(opt["refs_speedup"], loaders._REFS_SPEEDUP_INPUT)
                        self.assertEqual(opt["refs_speedup"][0], "BOOLEAN")
                        self.assertIs(opt["refs_speedup"][1]["default"], False)
                        self.assertIn("tooltip", opt["refs_speedup"][1])
                self.assertEqual(refs_enabled_count, 11)
        finally:
            if saved_fp is None:
                sys.modules.pop("folder_paths", None)
            _restore_modules(saved_comfy)


if __name__ == "__main__":
    unittest.main()
