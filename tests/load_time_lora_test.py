#!/usr/bin/env python3
"""Unified in-place LoRA hot-swap contract for QuantFunc PC Engine (qf_xfm_set_loras).

PC Engine retires the legacy BF16 load_time rebuild path: every LoRA stack shares ONE pure
transformer handle and hot-swaps in place via qf_xfm_set_loras(xfm, json_array).
"""
import ast
import contextlib
import contextvars
import copy
import json
import os
import tempfile
import threading
import unittest
import weakref
import sys
from pathlib import Path
from types import SimpleNamespace as NS

Q = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source as _read_logical_source  # noqa: E402


def _read_src(path):
    p = Path(path)
    if p.parent == Q:
        return _read_logical_source(Q, p.name)
    return p.read_text(encoding="utf-8")


def function(path, name):
    return next(n for n in ast.walk(ast.parse(_read_src(path)))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def install(nodes, env):
    exec(compile(ast.Module(body=copy.deepcopy(nodes), type_ignores=[]), "actual_candidate_ast", "exec"), env)


class Lazy:
    def __init__(self, factory, **kwargs):
        self.factory = factory
        self._lora = []


class Model:
    def __init__(self, engine):
        self._qf = engine


class Patcher:
    def __init__(self, model, **kwargs):
        self.model = model
        self.adopted = None

    def adopt_comfy_state_from(self, old):
        self.adopted = old
        return self


def make_actual_fixture(testcase):
    """Extract actual PC Engine _get_engine + QFLazyEngine lifecycle over synthetic C seams."""
    acquisition = contextvars.ContextVar("acquisition", default=None)

    @contextlib.contextmanager
    def acquiring(consumer):
        token = acquisition.set(NS(consumer=consumer))
        try:
            yield
        finally:
            acquisition.reset(token)

    class Handle:
        calls = 0

        @classmethod
        def create(cls, lib, *, create_params, capacity_bytes=0):
            cls.calls += 1
            if cls.calls == 1:
                raise RuntimeError("injected first create refusal")
            result = cls()
            result.lib = lib
            result.xfm = object()
            result.capacity_bytes = capacity_bytes
            result.current_session = None
            result.step_count = 0
            result.sampler_step_count = 0
            result.applied_lora_sig = "[]"
            result.applied_api_key = None
            result.loras_applied = []
            result.set_loras = lambda loras: result.loras_applied.append(copy.deepcopy(loras))
            return result

    qfe = NS(
        load_lib=lambda *_a, **_k: "lib",
        loaded_so_path=lambda: "engine.so",
        library_identity=lambda lib: "image-id",
        estimate_vram=lambda lib, params: NS(bytes=64, reason=None),
        QFEngineHandle=Handle,
        info=lambda *a, **k: None,
        console_safe=str,
    )
    qfmp = NS(_current_engine_cache_acquisition=lambda: acquisition.get())
    create_locks = {}
    engine_env = dict(
        os=os, json=json, threading=threading, qfe=qfe, qfmp=qfmp,
        _ENGINE_IDENTITY_LOCK=threading.RLock(),
        _CREATE_LOCKS=create_locks,
        _PIPELINE_CACHE={},
        _prepare_params=lambda weights_path, cfg, dev, api_key=None: NS(
            weights_path=weights_path, device_id=dev, observed_cfg=copy.deepcopy(cfg)),
        _pin_pipeline_consumer_locked=lambda k: None,
        _sweep_dead_pipelines=lambda k: None,
    )
    install([function(Q / "__init__.py", name) for name in ("_create_lock_for", "_engine_recipe", "_get_engine")], engine_env)

    class ActualLazy:
        pass

    epoch_env = dict(qfe=qfe)
    install([function(Q / "qf_modelpatcher.py", "_session_key_epoch")], epoch_env)
    cls_node = next(n for n in ast.walk(ast.parse(_read_src(Q / "qf_modelpatcher.py")))
                    if isinstance(n, ast.ClassDef) and n.name == "QFLazyEngine")
    for name in ("__init__", "_adopt_real", "_drop_dead_real", "ensure", "_apply_runtime_lora", "lora_set", "_lora_sig"):
        method = next(c for c in cls_node.body if isinstance(c, ast.FunctionDef) and c.name == name)
        env = dict(qfe=qfe, _engine_cache_acquisition=acquiring, json=json,
                   _session_key_epoch=epoch_env["_session_key_epoch"],
                   _LIVE_LAZY_ENGINES=weakref.WeakSet(),
                   _LIVE_LAZY_ENGINES_LOCK=threading.RLock(),
                   _LORA_DRAIN_RETRY_S=0.0, warn_lora_not_loaded=lambda: None,
                   _cp=NS(_LORA_DRAIN_RETRY_S=0.0, _QF_ENGINE_CACHE_ACQUISITION=acquiring,
                          _engine_cache_acquisition=acquiring, qfe=qfe))
        install([method], env)
        setattr(ActualLazy, name, env[name])
    ActualLazy._apply_runtime_api_key = lambda self: False
    return locals()


class UnifiedLoRATests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "adapter.safetensors"
        self.path.write_bytes(b"original lora bytes")
        self.captured = []
        self.env = dict(
            os=os, weakref=weakref, QFLazyEngine=Lazy, QFModelPatcher=Patcher,
            QF_LORA_STACK_ATTR="_stack", QF_LORA_REBUILD_ATTR="_rebuild",
            LOADER_SIG=NS(get=lambda: "sig"), LOADER_API_KEY=NS(get=lambda: None),
            current_torch_device=lambda: ("cpu", 0), ensure_model_config_attrs=lambda m: None,
            comfy=NS(model_management=NS(unet_offload_device=lambda: "cpu")),
            qfe=NS(info=lambda *a, **k: None, normalize_weight_bit_mode=lambda v=None: "auto"),
        )
        self.env["_cp"] = NS(
            QF_LORA_STACK_ATTR="_stack",
            QF_LORA_REBUILD_ATTR="_rebuild",
            LOADER_SIG=self.env["LOADER_SIG"],
            LOADER_API_KEY=self.env["LOADER_API_KEY"],
            LOADER_PARALLEL_CONFIG=NS(get=lambda: None),
            current_torch_device=self.env["current_torch_device"],
            ensure_model_config_attrs=self.env["ensure_model_config_attrs"],
            _resolve_parallel_for_build=lambda p, c: (None, c),
            comfy=self.env["comfy"],
            qfe=self.env["qfe"],
        )
        install([function(Q / "qf_modelpatcher.py", n) for n in ("make_engine_factory", "tag_lora_rebuild", "family_build")],
                self.env)
        self.env["_cp"].make_engine_factory = self.env["make_engine_factory"]
        self.env["_cp"].tag_lora_rebuild = self.env["tag_lora_rebuild"]
        self.deps = {
            "get_engine": lambda *a, **k: self.captured.append((a, k)) or (NS(), "key"),
            "bind_pipeline_model": lambda *a: None,
            "read_auth": lambda *a: None,
        }
        self.entry = {"path": str(self.path), "scale": 1.0}

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return self.env["family_build"](
            self.deps, "model.safetensors", {"model_arch": "krea2", "config_path": "/cfg.json"},
            lambda c: NS(), {}, lambda c, e, d: Model(e), "label")

    def test_no_load_time_widget_and_unified_in_place_apply(self):
        src = ast.parse(_read_src(Q / "__init__.py"))
        cls = next(n for n in ast.walk(src) if isinstance(n, ast.ClassDef) and n.name == "QuantFuncNativeLoRA")
        env = {
            "qfmp": NS(rebuild_of=lambda p: p.model._rebuild, lora_stack_of=lambda p: list(p.model._stack)),
            "_resolve_lora": lambda n: str(self.path),
            "_lora_choices": lambda: ["adapter"],
        }
        env["_util"] = NS(
            qfmp=env["qfmp"],
            _resolve_lora=env["_resolve_lora"],
            _lora_choices=env["_lora_choices"],
        )
        install([cls], env)
        Node = env["QuantFuncNativeLoRA"]
        spec = Node.INPUT_TYPES()
        self.assertNotIn("application", spec.get("required", {}))
        self.assertNotIn("application", spec.get("optional", {}))
        node = Node()
        node._refuse_foreign_lora_format = lambda p: None
        base = self.build()([])
        out = node.apply(base, "adapter", 1.0)[0]
        self.assertIs(out.adopted, base)
        out.model._qf.factory()
        self.assertNotIn("lora", self.captured[-1][1]["create_cfg"])
        self.assertEqual(out.model._qf._lora, [self.entry])
        self.assertEqual(out.model._stack, [self.entry])
        second = node.apply(out, "adapter", 0.5)[0]
        self.assertIs(second.adopted, out)
        self.assertEqual(second.model._stack, [self.entry, {"path": str(self.path), "scale": 0.5}])

    def test_recipe_cache_key_is_pure_weight_recipe(self):
        env = dict(os=os, json=json, qfe=NS(load_lib=lambda *_a, **_k: "lib", loaded_so_path=lambda: "engine.so"))
        install([function(Q / "__init__.py", "_engine_recipe")], env)
        recipe = env["_engine_recipe"]
        for cfg in (None, {}, {"model_arch": "ltx25", "pinned_memory": True}):
            want = ("engine.so", "model.safetensors", 0, json.dumps(cfg or {}, sort_keys=True))
            self.assertEqual(recipe("model.safetensors", cfg), ("lib", want, cfg))

    def test_failed_create_does_not_publish_and_retry_publishes_once(self):
        f = make_actual_fixture(self)
        env, LazyCls, Handle = f["engine_env"], f["ActualLazy"], f["Handle"]
        lazy = LazyCls(lambda: env["_get_engine"]("model.safetensors", {"model_arch": "krea2"}))
        with self.assertRaisesRegex(RuntimeError, "injected first create refusal"):
            lazy.ensure()
        self.assertEqual(len(env["_PIPELINE_CACHE"]), 0)
        self.assertIsNone(lazy._real)

        real = lazy.ensure()
        self.assertEqual(Handle.calls, 2)
        self.assertEqual(len(env["_PIPELINE_CACHE"]), 1)
        self.assertIs(lazy._real, real)
        self.assertEqual(real.loras_applied, [])

        second = LazyCls(lazy._factory)
        second._lora = [self.entry]
        self.assertIs(second.ensure(), real)
        self.assertEqual(Handle.calls, 2)
        self.assertEqual(real.loras_applied, [[self.entry]])
        self.assertIs(second.ensure(), real)
        self.assertEqual(real.loras_applied, [[self.entry]])
        self.assertIs(lazy.ensure(), real)
        self.assertEqual(real.loras_applied, [[self.entry], []])

    def test_trunk_mismatch_and_malformed_header_guard(self):
        import struct

        init_src = _read_src(Q / "__init__.py")
        tree = ast.parse(init_src)
        max_assign = next(
            n for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_MAX_LORA_HEADER_BYTES" for t in n.targets)
        )
        const_env = {}
        install([max_assign], const_env)
        self.assertEqual(const_env["_MAX_LORA_HEADER_BYTES"], 128 * 1024 * 1024)

        cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "QuantFuncNativeLoRA")
        warnings_seen = []

        class _LogCapture:
            def warning(self, msg, *args):
                warnings_seen.append(msg % args if args else msg)

        env = {
            "__file__": str(Q / "__init__.py"),
            "os": os,
            "json": json,
            "struct": struct,
            "_MAX_LORA_HEADER_BYTES": const_env["_MAX_LORA_HEADER_BYTES"],
            "_log": _LogCapture(),
            "qfmp": NS(rebuild_of=lambda p: p.model._rebuild, lora_stack_of=lambda p: list(p.model._stack), warn_lora_not_loaded=lambda: None),
            "_resolve_lora": lambda n: str(self.path),
            "_lora_choices": lambda: ["adapter"],
        }
        env["_util"] = NS(
            _log=env["_log"],
            qfmp=env["qfmp"],
            _resolve_lora=env["_resolve_lora"],
            _lora_choices=env["_lora_choices"],
        )
        env["_lp"] = NS(_MAX_LORA_HEADER_BYTES=const_env["_MAX_LORA_HEADER_BYTES"])
        env["_qf_fac_n"] = NS(PLUGIN_ROOT=str(Q), root_package=lambda _p: "")
        install([cls], env)
        Node = env["QuantFuncNativeLoRA"]

        def _write_st(fname, header_obj):
            p = Path(self.tmp.name) / fname
            raw = json.dumps(header_obj).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00")
            return p

        def _fake_model(family, xfm_name):
            return NS(model=NS(_qf_loader_sig=(family, xfm_name, "preset", False)))

        valid_tensor = {"dtype": "BF16", "shape": [1, 1], "data_offsets": [0, 2]}

        # 1. Trunk mismatch: flex_ref2av on FL2VA base -> clear warning
        p_ref = _write_st("flex_ref2av_adapter-qf-bf16.safetensors", {
            "__metadata__": {"base_model": "MiniMaxAI/MiniMax-H3", "source_file": "flex_ref2av_adapter.safetensors"},
            "blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        got = Node._preflight_lora_compatibility(str(p_ref), _fake_model("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
        self.assertEqual(len(got), 1)
        self.assertIn("trunk mismatch", got[0].lower())
        self.assertEqual(len(warnings_seen), 1)

        # 2. Matching trunk: flex_ref2av on Ref2VA un-distilled base -> 0 warnings
        warnings_seen.clear()
        got_ok = Node._preflight_lora_compatibility(str(p_ref), _fake_model("minimax-h3", "minimax_h3_ref2va_quantfunc_int4_r64_base.safetensors"))
        self.assertEqual(got_ok, [])
        self.assertEqual(warnings_seen, [])

        # 3. Reverse trunk mismatch: flex_fl2av on Ref2VA base -> warning
        p_fl = _write_st("flex_fl2av_adapter-qf-bf16.safetensors", {
            "__metadata__": {"base_model": "MiniMaxAI/MiniMax-H3", "source_file": "flex_fl2av_adapter.safetensors"},
            "blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        got_rev = Node._preflight_lora_compatibility(str(p_fl), _fake_model("minimax-h3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"))
        self.assertEqual(len(got_rev), 1)
        self.assertIn("trunk mismatch", got_rev[0].lower())

        # 3b. LightX2V ref2v_ LoRA with upstream copy-pasted fl2va base_model metadata:
        #     Ref2VA base -> 0 warnings; FL2VA base -> trunk mismatch warning
        p_ref2v = _write_st("minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors", {
            "__metadata__": {"base_model": "Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16.safetensors"},
            "blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        got_ref2v_ok = Node._preflight_lora_compatibility(
            str(p_ref2v), _fake_model("minimax-h3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
        )
        self.assertEqual(got_ref2v_ok, [])
        self.assertEqual(warnings_seen, [])

        warnings_seen.clear()
        got_ref2v_mis = Node._preflight_lora_compatibility(
            str(p_ref2v), _fake_model("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        )
        self.assertEqual(len(got_ref2v_mis), 1)
        self.assertIn("trunk mismatch", got_ref2v_mis[0].lower())
        self.assertEqual(len(warnings_seen), 1)

        # Clean ref2v_ filename without misleading metadata behaves symmetrically
        p_ref2v_clean = _write_st("minimax_h3_ref2v_custom_lora.safetensors", {
            "__metadata__": {"base_model": "MiniMaxAI/MiniMax-H3"},
            "blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        self.assertEqual(
            Node._preflight_lora_compatibility(
                str(p_ref2v_clean), _fake_model("minimax-h3", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
            ),
            [],
        )
        got_ref2v_clean_mis = Node._preflight_lora_compatibility(
            str(p_ref2v_clean), _fake_model("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        )
        self.assertEqual(len(got_ref2v_clean_mis), 1)
        self.assertIn("trunk mismatch", got_ref2v_clean_mis[0].lower())

        # 3c. Neutral filename (no trunk token) falls back to metadata trunk fields (kills else: False, False mutant)
        for fname, meta, ok_base, bad_base in (
            ("custom_h3_lora_a.safetensors", {"base_model": "Comfy-Org/MiniMax-H3 minimax_h3_ref2va_bf16.safetensors"},
             "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
            ("custom_h3_lora_b.safetensors", {"source_file": "minimax_h3_fl2va_custom.safetensors"},
             "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        ):
            p_neutral = _write_st(fname, {
                "__metadata__": meta,
                "blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor,
            })
            warnings_seen.clear()
            self.assertEqual(Node._preflight_lora_compatibility(str(p_neutral), _fake_model("minimax-h3", ok_base)), [])
            got_meta_mis = Node._preflight_lora_compatibility(str(p_neutral), _fake_model("minimax-h3", bad_base))
            self.assertEqual(len(got_meta_mis), 1)
            self.assertIn("trunk mismatch", got_meta_mis[0].lower())

        # 4. Flex LoRA on distilled 8steps r128 base -> warning
        warnings_seen.clear()
        got_dist = Node._preflight_lora_compatibility(str(p_fl), _fake_model("minimax-h3", "minimax_h3_fl2va_quantfunc_int4_r128_8steps.safetensors"))
        self.assertEqual(len(got_dist), 1)
        self.assertIn("distilled", got_dist[0].lower())

        # 5. Cross-family mismatch: H3 LoRA on Krea-2 model & LTX LoRA on H3 model -> warning
        warnings_seen.clear()
        got_fam1 = Node._preflight_lora_compatibility(str(p_ref), _fake_model("krea2", "krea2_turbo_quantfunc_int4.safetensors"))
        self.assertEqual(len(got_fam1), 1)
        self.assertIn("family mismatch", got_fam1[0].lower())

        p_ltx = _write_st("ltx_style.safetensors", {
            "__metadata__": {"ss_base_model_version": "ltx2"},
            "blocks.0.attn.to_q.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        got_fam2 = Node._preflight_lora_compatibility(str(p_ltx), _fake_model("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
        self.assertEqual(len(got_fam2), 1)
        self.assertIn("family mismatch", got_fam2[0].lower())

        # 5b. qwenimage21 & krea2 family detection (matching -> 0 warnings; mismatch -> warning)
        p_qwen = _write_st("qwen_style.safetensors", {
            "__metadata__": {"base_model": "Qwen/Qwen-Image-2.1"},
            "blocks.0.attn.to_q.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        self.assertEqual(Node._preflight_lora_compatibility(str(p_qwen), _fake_model("qwenimage21", "qwen_image_21_int4.safetensors")), [])
        self.assertEqual(warnings_seen, [])
        got_qwen_mis = Node._preflight_lora_compatibility(str(p_qwen), _fake_model("krea2", "krea2_turbo_quantfunc_int4.safetensors"))
        self.assertEqual(len(got_qwen_mis), 1)
        self.assertIn("family mismatch", got_qwen_mis[0].lower())

        p_krea = _write_st("krea_style.safetensors", {
            "__metadata__": {"target_format": "krea-2"},
            "blocks.0.attn.to_q.lora_A.weight": valid_tensor,
        })
        warnings_seen.clear()
        self.assertEqual(Node._preflight_lora_compatibility(str(p_krea), _fake_model("krea2", "krea2_turbo_quantfunc_int4.safetensors")), [])
        self.assertEqual(warnings_seen, [])
        got_krea_mis = Node._preflight_lora_compatibility(str(p_krea), _fake_model("qwenimage21", "qwen_image_21_int4.safetensors"))
        self.assertEqual(len(got_krea_mis), 1)
        self.assertIn("family mismatch", got_krea_mis[0].lower())

        # 5c. _read_lora_header_safe: raw_meta is None, valid symlink, dangling symlink, unreadable chmod 000
        p_nometa = _write_st("no_meta.safetensors", {"blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor})
        k_nm, m_nm = Node._read_lora_header_safe(str(p_nometa))
        self.assertEqual(k_nm, ["blocks.0.attn.qkv_proj.lora_A.weight"])
        self.assertEqual(m_nm, {})
        warnings_seen.clear()
        self.assertEqual(Node._preflight_lora_compatibility(str(p_nometa), _fake_model("minimax-h3", "minimax_h3_fl2va.safetensors")), [])

        if hasattr(os, "symlink"):
            p_link_ok = Path(self.tmp.name) / "valid_link.safetensors"
            os.symlink(str(p_ref), str(p_link_ok))
            k_lk, m_lk = Node._read_lora_header_safe(str(p_link_ok))
            self.assertEqual(k_lk, ["blocks.0.attn.qkv_proj.lora_A.weight"])
            self.assertEqual(m_lk["base_model"], "MiniMaxAI/MiniMax-H3")

            p_link_dead = Path(self.tmp.name) / "dangling_link.safetensors"
            os.symlink(str(Path(self.tmp.name) / "does_not_exist.safetensors"), str(p_link_dead))
            warnings_seen.clear()
            w_dead = Node._preflight_lora_compatibility(str(p_link_dead), _fake_model("minimax-h3", "minimax_h3_fl2va.safetensors"))
            self.assertEqual(len(w_dead), 1)
            self.assertIn("header preflight skipped", w_dead[0])
            with self.assertRaises(RuntimeError):
                Node._refuse_foreign_lora_format(str(p_link_dead))

        if os.name == "posix" and getattr(os, "geteuid", lambda: 1)() != 0:
            p_unreadable = _write_st("unreadable.safetensors", {"blocks.0.attn.qkv_proj.lora_A.weight": valid_tensor})
            os.chmod(p_unreadable, 0o000)
            try:
                warnings_seen.clear()
                w_perm = Node._preflight_lora_compatibility(str(p_unreadable), _fake_model("minimax-h3", "minimax_h3_fl2va.safetensors"))
                self.assertEqual(len(w_perm), 1)
                self.assertIn("header preflight skipped", w_perm[0])
                with self.assertRaises(RuntimeError):
                    Node._refuse_foreign_lora_format(str(p_unreadable))
            finally:
                os.chmod(p_unreadable, 0o644)

        # 6. Malformed / oversized (>128 MiB) / fstat out-of-bounds / truncated / non-dict JSON / bad __metadata__
        #    -> _preflight_lora_compatibility safely warns without crashing; _refuse_foreign_lora_format raises RuntimeError
        malformed_cases = [
            ("oversized_gt_128m.safetensors", struct.pack("<Q", 128 * 1024 * 1024 + 1) + b"{}"),
            ("zero_len_hdr.safetensors", struct.pack("<Q", 0) + b"{}"),
            ("fstat_oob.safetensors", struct.pack("<Q", 4096) + b'{"a":1}'),
            ("tiny_trunc.safetensors", b"\x01\x02\x03"),
            ("bad_json.safetensors", struct.pack("<Q", 4) + b"{bad"),
            ("json_list.safetensors", struct.pack("<Q", 7) + b"[1,2,3]"),
            ("meta_not_dict.safetensors", struct.pack("<Q", len(b'{"__metadata__":[1,2]}')) + b'{"__metadata__":[1,2]}'),
            ("meta_non_str_val.safetensors", struct.pack("<Q", len(b'{"__metadata__":{"k":123}}')) + b'{"__metadata__":{"k":123}}'),
        ]
        for fname, raw_bytes in malformed_cases:
            with self.subTest(malformed=fname):
                mp = Path(self.tmp.name) / fname
                mp.write_bytes(raw_bytes)
                warnings_seen.clear()
                w = Node._preflight_lora_compatibility(str(mp), _fake_model("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
                self.assertEqual(len(w), 1)
                self.assertIn("header preflight skipped", w[0])
                self.assertEqual(len(warnings_seen), 1)
                with self.assertRaises(RuntimeError):
                    Node._refuse_foreign_lora_format(str(mp))

        # 7. Real QuantFuncNativeLoRA().apply() path triggers _preflight_lora_compatibility warning + F4c mutation arm
        def _run_apply_oracle(node_cls):
            rebuilt_stacks = []

            class _FakePatcher:
                def __init__(self):
                    self.model = NS(
                        _qf_loader_sig=("minimax-h3", "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "preset", False),
                        _stack=[],
                        _rebuild=lambda stk: (rebuilt_stacks.append(copy.deepcopy(stk)), _FakePatcher())[1],
                    )
                    self.adopted = None

                def adopt_comfy_state_from(self, old):
                    self.adopted = old
                    return self

            warnings_seen.clear()
            out_tuple = node_cls().apply(_FakePatcher(), "flex_ref2av_adapter-qf-bf16.safetensors", 0.75)
            self.assertEqual(len(out_tuple), 1)
            self.assertEqual(len(rebuilt_stacks), 1)
            self.assertEqual(rebuilt_stacks[0], [{"path": str(p_ref), "scale": 0.75}])
            self.assertTrue(
                any("trunk mismatch" in msg.lower() for msg in warnings_seen),
                f"QuantFuncNativeLoRA.apply() failed to emit preflight trunk mismatch warning: {warnings_seen!r}",
            )

        env["_resolve_lora"] = lambda _n: str(p_ref)
        env["_util"]._resolve_lora = env["_resolve_lora"]
        _run_apply_oracle(Node)

        # Mutation F4c: drop self._preflight_lora_compatibility(path, model) from apply() -> oracle MUST fail!
        mut_cls = copy.deepcopy(cls)
        apply_fn = next(n for n in mut_cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply")
        orig_len = len(apply_fn.body)
        apply_fn.body = [
            stmt for stmt in apply_fn.body
            if not (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "_preflight_lora_compatibility"
            )
        ]
        self.assertEqual(len(apply_fn.body), orig_len - 1, "mutation must remove exactly the preflight call")
        mut_env = dict(env)
        install([mut_cls], mut_env)
        with self.assertRaises(AssertionError):
            _run_apply_oracle(mut_env["QuantFuncNativeLoRA"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
