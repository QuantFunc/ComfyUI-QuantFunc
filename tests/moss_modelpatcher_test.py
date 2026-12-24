#!/usr/bin/env python3
"""CPU-only unit and contract suite for MOSS-Image (qf_moss_modelpatcher + QuantFuncMOSSImageLoader).

Covers U19 & U21:
  - Loader registration, configs/ loading, file_hints acceptance & cross-family refusal, empty API key
  - Explicit override of extra_conds/concat_cond/_apply_model never touching self.diffusion_model
    (and directly calling BaseModel.extra_conds rather than MOSSImage.extra_conds)
  - All 4 ref_latents_method enums + default omission + qf_xfm_step_refs dispatch
  - rope_options + context_attention_biases (asymmetric CFG, zero cfg_context_key bit hijacking,
    uuid=None key-0 binding + digest-change session rotation)
  - Control adapter in_channels=384 concat_cond + c_concat keeping 128-ch output & 128-ch c_concat refusal
"""
import ctypes
import importlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

_PLUGIN = Path(__file__).resolve().parents[1]


def _resolve_comfy_root():
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root and (Path(env_root) / "comfy" / "model_management.py").is_file():
        return env_root
    p = Path(__file__).resolve()
    for _ in range(6):
        parent = p.parent
        if parent == p:
            break
        p = parent
        if (p / "comfy" / "model_management.py").is_file():
            return str(p)
    return None


_COMFY_ROOT = _resolve_comfy_root()
if _COMFY_ROOT is None:
    print("[SKIP] moss_modelpatcher_test: set COMFY_ROOT to a ComfyUI checkout")
    raise SystemExit(77)

if _COMFY_ROOT not in sys.path:
    sys.path.insert(0, _COMFY_ROOT)
_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.model_base  # noqa: E402
import comfy.supported_models  # noqa: E402
import torch  # noqa: E402
sys.argv = _saved_argv

_PKG_NAME = "qf_moss_test_pkg"
if _PKG_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PKG_NAME, str(_PLUGIN / "__init__.py"), submodule_search_locations=[str(_PLUGIN)])
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_PKG_NAME] = _mod
    _spec.loader.exec_module(_mod)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _banned_terms as _bt  # noqa: E402

qf_init = sys.modules[_PKG_NAME]
qfe = importlib.import_module(f"{_PKG_NAME}.qf_engine")
qfmp = importlib.import_module(f"{_PKG_NAME}.qf_modelpatcher")
qmoss = importlib.import_module(f"{_PKG_NAME}.qf_moss_modelpatcher")
name_matches_hints = importlib.import_module(f"{_PKG_NAME}.qf_file_hints").name_matches_hints


def _write_st(path, tensors, metadata=None):
    hdr = {}
    offset = 0
    for name, (dtype_str, shape) in tensors.items():
        n_elem = 1
        for d in shape:
            n_elem *= int(d)
        n_bytes = n_elem * 4
        hdr[name] = {"dtype": dtype_str, "shape": list(shape), "data_offsets": [offset, offset + n_bytes]}
        offset += n_bytes
    if metadata is not None:
        hdr["__metadata__"] = metadata
    raw = json.dumps(hdr).encode("utf-8")
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\0" * offset)


def _write_raw_st(path, raw_bytes, header_len=None):
    len_prefix = len(raw_bytes) if header_len is None else int(header_len)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len_prefix))
        fh.write(raw_bytes)


class _FakeMossLib:
    def __init__(self, with_step_refs=True):
        self.events = []
        self._next_tok = 0x5000
        if with_step_refs:
            self.qf_xfm_step_refs = self._step_refs

    def qf_last_error(self):
        return b"stub moss error"

    def qf_xfm_session_begin(self, _xfm, params_ref, session_ref):
        p = params_ref._obj
        tok = self._next_tok
        self._next_tok += 1
        session_ref._obj.value = tok
        self.events.append(("begin", {
            "token": tok,
            "width": int(p.width),
            "height": int(p.height),
            "num_steps": int(p.num_steps),
            "max_context_dims": tuple(int(v) for v in p.max_context_dims),
            "options": json.loads(p.options_json.decode("utf-8")),
        }))
        return qfe.QF_OK

    def qf_xfm_step(self, session, params_ref):
        p = params_ref._obj
        dims = tuple(int(p.dims[i]) for i in range(4))
        self.events.append(("step", {
            "token": int(session.value),
            "struct_size": int(p.struct_size),
            "dims": dims,
            "step_index": int(p.step_index),
            "ctx_key": int(p.cfg_context_key),
            "out_cap": int(p.velocity_out_capacity),
        }))
        return qfe.QF_OK

    def _step_refs(self, session, params_ref):
        rp = params_ref._obj
        n = int(rp.num_refs)
        ref_dims = [tuple(int(rp.ref_dims[4 * k + j]) for j in range(4)) for k in range(n)]
        slots = [int(rp.image_slots[k]) for k in range(n)]
        self.events.append(("step_refs", {
            "token": int(session.value),
            "dims": tuple(int(rp.base.dims[i]) for i in range(4)),
            "ctx_key": int(rp.base.cfg_context_key),
            "num_refs": n,
            "ref_dims": ref_dims,
            "slots": slots,
        }))
        return qfe.QF_OK

    def qf_xfm_session_end(self, session):
        self.events.append(("end", int(session.value)))
        return qfe.QF_OK

    def qf_xfm_destroy(self, _xfm):
        return qfe.QF_OK


class _FakeEngine(qfe.QFEngineHandle):
    def __init__(self, with_step_refs=True):
        lib = _FakeMossLib(with_step_refs=with_step_refs)
        super().__init__(lib, ctypes.c_void_p(0xBEEF), capacity_bytes=4096)
        self.applied_api_key = ""


class MossModelPatcherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qf_moss_unit_")
        self.cfg_dir = _PLUGIN / "configs" / "moss-image"
        self.default_st = os.path.join(self.tmp, "moss_image_sft_int8_convrot.safetensors")
        _write_st(self.default_st, {
            "video_embedder.weight": ("BF16", [3072, 128]),
            "final_linear_video.weight": ("BF16", [128, 3072]),
        })

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_model(self, weights_path=None, with_step_refs=True):
        eng = _FakeEngine(with_step_refs=with_step_refs)
        eng.applied_api_key = ""
        deps = {
            "get_engine": lambda *a, **k: (eng, ("k", weights_path)),
            "bind_pipeline_model": lambda *a, **k: None,
            "read_auth": lambda *a, **k: ("", "https://service.quantfunc.com"),
        }
        tok = qfmp.LOADER_API_KEY.set("")
        try:
            patcher = qmoss.register(deps)(weights_path or self.default_st, bundle_dir=str(self.cfg_dir))
        finally:
            qfmp.LOADER_API_KEY.reset(tok)
        patcher.model.set_attn_backend("auto")
        patcher.model.set_video_enhance(True)
        return patcher.model, eng

    def test_u19_loader_registration_hints_and_zero_api_key(self):
        self.assertIn("QuantFuncMOSSImageLoader", qf_init.NODE_CLASS_MAPPINGS)
        cls = qf_init.NODE_CLASS_MAPPINGS["QuantFuncMOSSImageLoader"]
        self.assertEqual(qf_init.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncMOSSImageLoader"], "QuantFunc MOSS-Image Loader")
        self.assertEqual(cls.QF_FAMILY, "moss-image")

        spec = cls.INPUT_TYPES()
        self.assertEqual(spec["optional"]["sparse_attn"][1]["default"], "off")
        self.assertEqual(spec["optional"]["attention_backend"][1]["default"], "auto")
        self.assertIs(spec["optional"]["quality_enhance"][1]["default"], False)
        self.assertIs(spec["optional"]["pinned_memory"][1]["default"], False)

        # Zero banned terms
        self.assertEqual(_bt.term_hits(cls.DESCRIPTION) + _bt.mode_id_hits(cls.DESCRIPTION) + _bt.desc_hits(cls.DESCRIPTION), [])
        for part in ("required", "optional"):
            for k, v in spec[part].items():
                tt = v[1].get("tooltip", "")
                self.assertEqual(_bt.term_hits(tt) + _bt.mode_id_hits(tt) + _bt.desc_hits(tt), [],
                                 f"tooltip hit for {k}: {tt!r}")

        manifest = json.loads((self.cfg_dir / "qf_native.json").read_text(encoding="utf-8"))
        pats = manifest["file_hints"]["transformer1"]
        for good in ("moss_image_sft_int8_convrot.safetensors", "moss_image_sft_W4A8.safetensors"):
            self.assertTrue(name_matches_hints(good, pats), good)
        for bad in ("minimax_h3_image_pruned_int8_convrot.safetensors",
                    "qwen3.5_9b_w4a8_gptq.safetensors",
                    "flux2-vae.safetensors"):
            self.assertFalse(name_matches_hints(bad, pats), bad)

        self.assertTrue(qmoss.matches("MOSSImagePipeline", ""))
        self.assertTrue(qmoss.matches("", "MossImageTransformer2DModel"))
        self.assertFalse(qmoss.matches("MiniMaxH3ImagePipeline", ""))

        for k, meth in (
            (qmoss._FallbackMOSSImageSupported, "__init__"),
            (qmoss._FallbackMOSSImage, "__init__"),
            (qmoss.QFMossImageModel, "extra_conds"),
            (qmoss.QFMossImageModel, "concat_cond"),
            (qmoss.QFMossImageModel, "_apply_model"),
        ):
            self.assertTrue(getattr(getattr(k, meth), "__qf_console_safe__", False), f"{k.__name__}.{meth}")

    def test_u21_extra_conds_never_touches_diffusion_model_or_moss_base(self):
        model, _ = self._build_model()
        model.diffusion_model = None

        x = torch.randn((1, 128, 32, 32), dtype=torch.float32)
        ctx = torch.randn((1, 8, 4096), dtype=torch.bfloat16)
        ref = torch.randn((1, 128, 16, 16), dtype=torch.float32)
        bias = torch.zeros((1, 8), dtype=torch.float32)

        def _forbid_moss_base(*a, **k):
            raise AssertionError("QFMossImageModel.extra_conds must bypass MOSSImage.extra_conds and call BaseModel.extra_conds")

        with mock.patch.object(qmoss._MOSS_IMAGE_BASE, "extra_conds", side_effect=_forbid_moss_base, create=True), \
             mock.patch.object(qfe, "load_lib", return_value=qmoss._FakeLib if hasattr(qmoss, "_FakeLib") else _FakeMossLib()):
            out = model.extra_conds(
                noise=x, cross_attn=ctx, reference_latents=[ref],
                reference_latents_method=None, context_attention_bias=bias,
                concat_latent_image=ref, device=x.device,
            )
        self.assertEqual(out["ref_latents_method"].cond, "index_timestep_zero_isolated")
        self.assertEqual(len(out["ref_latents"].cond), 1)
        self.assertIn("context_attention_bias", out)

    def test_u21_all_4_ref_latents_methods_and_invalid_rejected(self):
        all_methods = [
            None,
            "index_timestep_zero_isolated",
            "index_timestep_zero_text_start",
            "index_timestep_zero",
            "index",
        ]
        x = torch.randn((1, 128, 32, 32), dtype=torch.float32)
        ctx = torch.randn((1, 6, 4096), dtype=torch.bfloat16)
        refs = [torch.randn((1, 128, 16, 16)), torch.randn((1, 128, 24, 24))]
        for raw_method in all_methods:
            with self.subTest(method=raw_method):
                model, eng = self._build_model()
                model.diffusion_model = None
                with mock.patch.object(qfe, "load_lib", return_value=eng.lib):
                    conds = model.extra_conds(
                        noise=x, cross_attn=ctx, reference_latents=refs,
                        reference_latents_method=raw_method,
                    )
                    want_method = "index_timestep_zero_isolated" if raw_method is None else raw_method
                    den = model._apply_model(
                        x, torch.tensor([1.0]),
                        c_crossattn=conds["c_crossattn"].cond,
                        ref_latents=conds["ref_latents"].cond,
                        ref_latents_method=conds["ref_latents_method"].cond,
                        transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": ["u1"]},
                    )
                self.assertEqual(tuple(den.shape), (1, 128, 32, 32))
                begins = [d for k, d in eng.lib.events if k == "begin"]
                step_refs = [d for k, d in eng.lib.events if k == "step_refs"]
                self.assertEqual(begins[0]["options"]["ref_latents_method"], want_method)
                self.assertEqual(step_refs[0]["num_refs"], 2)
                self.assertEqual(step_refs[0]["ref_dims"], [(1, 128, 16, 16), (1, 128, 24, 24)])

        model_bad, eng_bad = self._build_model()
        with mock.patch.object(qfe, "load_lib", return_value=eng_bad.lib):
            with self.assertRaises(RuntimeError):
                model_bad.extra_conds(noise=x, cross_attn=ctx, reference_latents=refs,
                                      reference_latents_method="invalid_method")
            with self.assertRaises(RuntimeError):
                model_bad.extra_conds(noise=x, cross_attn=ctx, reference_latents=[torch.randn(1, 64, 16, 16)])
            with self.assertRaises(RuntimeError):
                model_bad.extra_conds(noise=x, cross_attn=ctx,
                                      reference_latents=[torch.randn(1, 128, 8, 8)] * (qfe.QF_MAX_STEP_REFS + 1))
            with self.assertRaises(RuntimeError):
                model_bad.extra_conds(noise=x, cross_attn=ctx, reference_latents=[torch.randn(1, 128, 1, 8, 8)])
            with self.assertRaises(RuntimeError):
                model_bad.extra_conds(noise=x, cross_attn=torch.randn(1, 4096))
            for ignored_key in qmoss.QFMossImageModel._ENGINE_IGNORED_COND_KEYS:
                with self.subTest(ignored_key=ignored_key):
                    with self.assertRaises(RuntimeError):
                        model_bad.extra_conds(**{ignored_key: torch.zeros(1)})
            # Normal CLIPLoader(type="moss_image") -> CLIPTextEncode emits attention_mask;
            # upstream MOSSImage._forward ignores it via **kwargs, so extra_conds must accept it.
            out_am = model_bad.extra_conds(noise=x, cross_attn=ctx, attention_mask=torch.ones(1, 8))
            self.assertIn("c_crossattn", out_am)

        # Missing qf_xfm_step_refs in old engine must fail-closed
        model_norefs, eng_norefs = self._build_model(with_step_refs=False)
        with mock.patch.object(qfe, "load_lib", return_value=eng_norefs.lib):
            with self.assertRaises(RuntimeError):
                model_norefs.extra_conds(noise=x, cross_attn=ctx, reference_latents=refs)

    def test_u21_rope_options_and_asymmetric_cfg_and_zero_key_bias_rotation(self):
        # Test BOTH uncond-first and cond-first ordering for asymmetric CFG context_attention_bias
        for order in ("cond_first", "uncond_first"):
            with self.subTest(order=order):
                model, eng = self._build_model()
                model.diffusion_model = None
                x = torch.randn((1, 128, 32, 32), dtype=torch.float32)
                ctx_c = torch.randn((1, 10, 4096), dtype=torch.bfloat16)
                ctx_u = torch.randn((1, 5, 4096), dtype=torch.bfloat16)
                bias_c = torch.linspace(-0.5, 0.5, 10).unsqueeze(0)
                c_cond = model.extra_conds(noise=x, cross_attn=ctx_c, context_attention_bias=bias_c)
                c_uncond = model.extra_conds(noise=x, cross_attn=ctx_u)
                ro = {"scale_x": 1.25, "scale_y": 0.0, "shift_t": 0.0, "shift_x": 1.0, "shift_y": 0.0}
                sched = [1.0, 0.5, 0.0]
                if order == "cond_first":
                    model._apply_model(x, torch.tensor([1.0]), c_crossattn=c_cond["c_crossattn"].cond,
                                       context_attention_bias=c_cond["context_attention_bias"].cond,
                                       transformer_options={"sample_sigmas": sched, "uuids": ["cid"], "rope_options": ro})
                    model._apply_model(x, torch.tensor([1.0]), c_crossattn=c_uncond["c_crossattn"].cond,
                                       transformer_options={"sample_sigmas": sched, "uuids": ["uid"], "rope_options": ro})
                else:
                    model._apply_model(x, torch.tensor([1.0]), c_crossattn=c_uncond["c_crossattn"].cond,
                                       transformer_options={"sample_sigmas": sched, "uuids": ["uid"], "rope_options": ro})
                    model._apply_model(x, torch.tensor([1.0]), c_crossattn=c_cond["c_crossattn"].cond,
                                       context_attention_bias=c_cond["context_attention_bias"].cond,
                                       transformer_options={"sample_sigmas": sched, "uuids": ["cid"], "rope_options": ro})
                # Step 1 must NOT open a third session (bias keys stable!)
                model._apply_model(x, torch.tensor([0.5]), c_crossattn=c_uncond["c_crossattn"].cond,
                                   transformer_options={"sample_sigmas": sched, "uuids": ["uid"], "rope_options": ro})
                model._apply_model(x, torch.tensor([0.5]), c_crossattn=c_cond["c_crossattn"].cond,
                                   context_attention_bias=c_cond["context_attention_bias"].cond,
                                   transformer_options={"sample_sigmas": sched, "uuids": ["cid"], "rope_options": ro})

                begins = [d for k, d in eng.lib.events if k == "begin"]
                steps = [d for k, d in eng.lib.events if k == "step"]
                last_opts = begins[-1]["options"]
                self.assertEqual(last_opts["rope_options"], ro)
                biases = last_opts["context_attention_biases"]
                self.assertEqual(len(biases), 1)
                expected_c_key = 1 if order == "cond_first" else 2
                self.assertEqual(biases[0]["cfg_context_key"], expected_c_key)
                self.assertEqual(len(biases[0]["bias"]), 10)
                # Ensure zero bit-hijacking on cfg_context_key across all steps
                for st in steps:
                    self.assertIn(st["ctx_key"], (1, 2))
                self.assertEqual(len(begins), 1 if order == "cond_first" else 2)

        # uuid=None -> key 0 with bias must keep key==0 and rotate session when bias digest changes
        m0, e0 = self._build_model()
        x = torch.randn((1, 128, 16, 16), dtype=torch.float32)
        ctx = torch.randn((1, 4, 4096), dtype=torch.bfloat16)
        b1 = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        b2 = torch.tensor([[0.5, 0.6, 0.7, 0.8]])
        m0._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, context_attention_bias=b1,
                        transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": [None]})
        m0._apply_model(x, torch.tensor([0.5]), c_crossattn=ctx, context_attention_bias=b2,
                        transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": [None]})
        m0._apply_model(x, torch.tensor([0.2]), c_crossattn=ctx,
                        transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": [None]})
        begins0 = [d for k, d in e0.lib.events if k == "begin"]
        steps0 = [d for k, d in e0.lib.events if k == "step"]
        self.assertEqual(len(begins0), 3)
        self.assertEqual(begins0[0]["options"]["context_attention_biases"][0]["cfg_context_key"], 0)
        self.assertEqual(begins0[1]["options"]["context_attention_biases"][0]["cfg_context_key"], 0)
        self.assertNotIn("context_attention_biases", begins0[2]["options"])
        self.assertTrue(all(st["ctx_key"] == 0 for st in steps0))

        # Same-batch ctx_key bias conflicts fail-closed (explicit uuids=[None, None] AND duplicate uuid)
        m_conf, _ = self._build_model()
        x2 = torch.randn((2, 128, 16, 16), dtype=torch.float32)
        ctx2 = torch.randn((2, 4, 4096), dtype=torch.bfloat16)
        b_diff = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]])
        with self.assertRaises(RuntimeError):
            m_conf._apply_model(x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2, context_attention_bias=b_diff,
                                transformer_options={"sample_sigmas": [1.0, 0.0], "uuids": [None, None]})
        with self.assertRaises(RuntimeError):
            m_conf._apply_model(x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2, context_attention_bias=b_diff,
                                transformer_options={"sample_sigmas": [1.0, 0.0], "uuids": ["dup", "dup"]})
        # Omitted uuids on batch=2 assigns pairwise-disjoint anon chunk keys (no conflict)
        m_anon, e_anon = self._build_model()
        out_anon = m_anon._apply_model(x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2, context_attention_bias=b_diff,
                                       transformer_options={"sample_sigmas": [1.0, 0.0]})
        self.assertEqual(tuple(out_anon.shape), (2, 128, 16, 16))
        anon_steps = [d["ctx_key"] for k, d in e_anon.lib.events if k == "step"]
        self.assertEqual(len(set(anon_steps)), 2)
        # Same uuid with identical bias rows succeeds and loops batch=2 cleanly
        m_dup_ok, e_dup_ok = self._build_model()
        b_same = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]])
        out_b2 = m_dup_ok._apply_model(x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2, context_attention_bias=b_same,
                                       transformer_options={"sample_sigmas": [1.0, 0.0], "uuids": ["k0", "k1"]})
        self.assertEqual(tuple(out_b2.shape), (2, 128, 16, 16))
        self.assertEqual(len([d for k, d in e_dup_ok.lib.events if k == "step"]), 2)

        # Exceeding _MAX_CONTEXT_ATTN_BIASES (16) entries raises RuntimeError
        m_cap, _ = self._build_model()
        for idx in range(16):
            m_cap._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, context_attention_bias=b1,
                               transformer_options={"sample_sigmas": [1.0, 0.0], "uuids": [f"u_{idx}"]})
        with self.assertRaises(RuntimeError):
            m_cap._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, context_attention_bias=b1,
                               transformer_options={"sample_sigmas": [1.0, 0.0], "uuids": ["u_overflow"]})

        # Thorough _bias_row_to_f32_list_and_digest negative and boundary checks (incl. 1-D positive)
        vals_1d, _ = qmoss._bias_row_to_f32_list_and_digest(torch.tensor([0.1, 0.2, 0.3, 0.4]), 0, 4)
        self.assertEqual(len(vals_1d), 4)
        for bad_bias_args in (
            ([[0.1, 0.2]], 0, 2),
            (torch.tensor([[True, False]]), 0, 2),
            (torch.zeros((0, 4)), 0, 4),
            (torch.ones((2, 4)), -1, 4),
            (torch.ones((2, 4)), 2, 4),
            (torch.ones((1, 1, 4)), 0, 4),
            (torch.zeros((0,)), 0, None),
            (torch.zeros((1, 0)), 0, None),
            (torch.zeros((1, 4097)), 0, None),
            (torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]), 0, 4),
            (torch.tensor([[float("inf"), 0.0, 0.0, 0.0]]), 0, 4),
            (torch.full((1, 4), 1e300, dtype=torch.float64), 0, 4),
            (torch.ones((1, 5)), 0, 4),
        ):
            with self.subTest(bad_bias=repr(bad_bias_args[0])[:35], row_idx=bad_bias_args[1]):
                with self.assertRaises(RuntimeError):
                    qmoss._bias_row_to_f32_list_and_digest(*bad_bias_args)

        # Comprehensive _validate_rope_options positive ({}, None, valid bounds) & negative arms
        self.assertIsNone(qmoss._validate_rope_options(None))
        self.assertIsNone(qmoss._validate_rope_options({}))
        ro_bound = qmoss._validate_rope_options({"scale_x": 0.0, "scale_y": 1e-3, "shift_t": -2.5, "shift_y": 0.0, "shift_x": 1e3})
        self.assertEqual(ro_bound["scale_y"], 1e-3)
        for bad_ro in (
            ["scale_x"],
            {"unknown": 1.0},
            {"scale_x": True},
            {"shift_x": "1.0"},
            {"shift_y": float("nan")},
            {"shift_t": float("inf")},
            {"scale_x": -1.0},
            {"scale_y": 1e-4},
            {"scale_x": 1001.0},
        ):
            with self.subTest(bad_rope=bad_ro):
                with self.assertRaises(RuntimeError):
                    qmoss._validate_rope_options(bad_ro)

        # Control / c_crossattn None guards in _apply_model
        with self.assertRaises(RuntimeError):
            m0._apply_model(x, torch.tensor([1.0]), c_crossattn=None, transformer_options={"sample_sigmas": [1.0, 0.0]})
        with self.assertRaises(RuntimeError):
            m0._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, control=object(),
                            transformer_options={"sample_sigmas": [1.0, 0.0]})

    def test_u21_control_adapter_384_c_concat_and_128_refusal(self):
        # Standard 128ch refuses c_concat
        m128, _ = self._build_model()
        x = torch.randn((1, 128, 32, 32), dtype=torch.float32)
        ctx = torch.randn((1, 6, 4096), dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError):
            m128._apply_model(x, torch.tensor([1.0]), c_concat=torch.zeros(1, 256, 32, 32), c_crossattn=ctx,
                              transformer_options={"sample_sigmas": [1.0, 0.0]})

        # Control Adapter in_channels=384 keeps self._out & calculate_denoised at [1, 128, H, W]
        st384 = os.path.join(self.tmp, "moss_image_ctrl_w4a8.safetensors")
        _write_st(st384, {
            "video_embedder.weight": ("BF16", [3072, 384]),
            "final_linear_video.weight": ("BF16", [128, 3072]),
        })
        m384, e384 = self._build_model(weights_path=st384)
        m384.diffusion_model = None
        ctrl = torch.randn((1, 256, 32, 32), dtype=torch.float32)
        ref = torch.randn((1, 128, 16, 16), dtype=torch.float32)
        with mock.patch.object(qfe, "load_lib", return_value=e384.lib):
            conds = m384.extra_conds(
                noise=x, cross_attn=ctx, concat_latent_image=ctrl,
                reference_latents=[ref], device=x.device,
            )
        self.assertEqual(tuple(conds["c_concat"].cond.shape), (1, 256, 32, 32))
        self.assertEqual(tuple(conds["ref_latents"].cond[0].shape), (1, 384, 16, 16))
        den = m384._apply_model(
            x, torch.tensor([1.0]),
            c_concat=conds["c_concat"].cond,
            c_crossattn=conds["c_crossattn"].cond,
            ref_latents=conds["ref_latents"].cond,
            ref_latents_method=conds["ref_latents_method"].cond,
            transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": ["c1"]},
        )
        self.assertEqual(tuple(den.shape), (1, 128, 32, 32))
        self.assertEqual(tuple(m384._out.shape), (1, 128, 32, 32))
        sr = [d for k, d in e384.lib.events if k == "step_refs"][0]
        self.assertEqual(sr["dims"], (1, 384, 32, 32))
        self.assertEqual(sr["ref_dims"], [(1, 384, 16, 16)])

        # Standard 128ch concat_cond returns None; 384ch concat_cond with None returns zero tensor; wrong ch raises
        self.assertIsNone(m128.concat_cond(noise=x))
        zeros_cc = m384.concat_cond(noise=x)
        self.assertEqual(tuple(zeros_cc.shape), (1, 256, 32, 32))
        self.assertEqual(float(zeros_cc.abs().max().item()), 0.0)
        with self.assertRaises(RuntimeError):
            m384.concat_cond(noise=x, concat_latent_image=torch.zeros(1, 128, 32, 32))

        # 384ch _apply_model without c_concat or with incompatible c_concat shape fails closed
        with self.assertRaises(RuntimeError):
            m384._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx,
                              transformer_options={"sample_sigmas": [1.0, 0.0]})
        for bad_cc in (torch.zeros(1, 256, 16, 16), torch.zeros(1, 128, 32, 32)):
            with self.subTest(bad_cc_shape=tuple(bad_cc.shape)):
                with self.assertRaises(RuntimeError):
                    m384._apply_model(x, torch.tensor([1.0]), c_concat=bad_cc, c_crossattn=ctx,
                                      transformer_options={"sample_sigmas": [1.0, 0.0]})

        # model.diffusion_model.* prefixed safetensors header parses cleanly
        pref_st = os.path.join(self.tmp, "moss_prefixed.safetensors")
        _write_st(pref_st, {
            "model.diffusion_model.video_embedder.weight": ("BF16", [3072, 384]),
            "model.diffusion_model.final_linear_video.weight": ("BF16", [128, 3072]),
        })
        m_pref, _ = self._build_model(weights_path=pref_st)
        self.assertEqual(m_pref._in_channels, 384)

        # Invalid video_embedder channel counts, header shape dims, final_linear_video rows, raw container, missing config
        for bad_ch in (64, 192, 640):
            with self.subTest(bad_in_channels=bad_ch):
                bp = os.path.join(self.tmp, f"bad_{bad_ch}.safetensors")
                _write_st(bp, {"video_embedder.weight": ("BF16", [3072, bad_ch])})
                with self.assertRaises(RuntimeError):
                    self._build_model(weights_path=bp)

        bad_headers = [
            ("non_2d_embedder", {"video_embedder.weight": {"dtype": "BF16", "shape": [3072]}}),
            ("non_dict_entry", {"video_embedder.weight": "not_an_object"}),
            ("bad_str_dim", {"video_embedder.weight": {"dtype": "BF16", "shape": [3072, "bad"]}}),
            ("bad_none_dim", {"video_embedder.weight": {"dtype": "BF16", "shape": [3072, None]}}),
            ("bad_bool_dim", {"video_embedder.weight": {"dtype": "BF16", "shape": [3072, True]}}),
            ("neg_dim", {"video_embedder.weight": {"dtype": "BF16", "shape": [3072, -128]}}),
            ("bad_final_rows", {
                "video_embedder.weight": {"dtype": "BF16", "shape": [3072, 128]},
                "final_linear_video.weight": {"dtype": "BF16", "shape": [64, 3072]},
            }),
            ("bad_final_shape_bool", {
                "video_embedder.weight": {"dtype": "BF16", "shape": [3072, 128]},
                "final_linear_video.weight": {"dtype": "BF16", "shape": [True, 3072]},
            }),
        ]
        for label, hdr_obj in bad_headers:
            with self.subTest(bad_hdr=label):
                bp = os.path.join(self.tmp, f"bad_hdr_{label}.safetensors")
                _write_raw_st(bp, json.dumps(hdr_obj).encode("utf-8"))
                with self.assertRaises(RuntimeError):
                    self._build_model(weights_path=bp)

        for label, raw_bytes, hdr_len in (
            ("header_over_limit", b"{}", 64 * 1024 * 1024 + 8),
            ("header_truncated", b'{"a":', 128),
            ("header_non_object", b"[1, 2, 3]", None),
        ):
            with self.subTest(raw_st=label):
                bp = os.path.join(self.tmp, f"raw_{label}.safetensors")
                _write_raw_st(bp, raw_bytes, header_len=hdr_len)
                with self.assertRaises(RuntimeError):
                    self._build_model(weights_path=bp)

        with self.assertRaises(RuntimeError):
            qmoss.register({})(self.default_st, bundle_dir=os.path.join(self.tmp, "missing_bundle"))

    def test_u22_universal_accel_quality_guard_and_session_caches(self):
        x1 = torch.randn((1, 128, 32, 32), dtype=torch.float32)
        ctx1 = torch.randn((1, 6, 4096), dtype=torch.bfloat16)
        ref = torch.randn((1, 128, 16, 16), dtype=torch.float32)
        sigmas = [1.0, 0.5, 0.0]

        def _session_ratio(opts):
            keys = [k for k, v in opts.items() if isinstance(v, float) and k not in ("step_cache_thresh", "block_cache_thresh")]
            self.assertEqual(len(keys), 1)
            return opts[keys[0]]

        # 1) T2I B=1 single-cond with quality_enhance=False -> 0.85 + cache thresholds emitted
        m_t2i, e_t2i = self._build_model()
        m_t2i.diffusion_model = None
        m_t2i.set_video_enhance(False)
        m_t2i.set_step_cache(0.05)
        m_t2i.set_block_cache(0.04)
        c_t2i = m_t2i.extra_conds(noise=x1, cross_attn=ctx1, device=x1.device)
        m_t2i._apply_model(
            x1, torch.tensor([1.0]), c_crossattn=c_t2i["c_crossattn"].cond,
            transformer_options={"sample_sigmas": sigmas, "uuids": ["t1"]},
        )
        opts_t2i = [d for k, d in e_t2i.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_t2i), 0.85)
        self.assertEqual(opts_t2i["step_cache_thresh"], 0.05)
        self.assertEqual(opts_t2i["block_cache_thresh"], 0.04)

        # 2) Edit (ref_latents) with quality_enhance=False -> 1.0, caches still emitted
        m_edit, e_edit = self._build_model()
        m_edit.diffusion_model = None
        m_edit.set_video_enhance(False)
        m_edit.set_step_cache(0.05)
        m_edit.set_block_cache(0.04)
        with mock.patch.object(qfe, "load_lib", return_value=e_edit.lib):
            c_edit = m_edit.extra_conds(noise=x1, cross_attn=ctx1, reference_latents=[ref], device=x1.device)
        m_edit._apply_model(
            x1, torch.tensor([1.0]), c_crossattn=c_edit["c_crossattn"].cond,
            ref_latents=c_edit["ref_latents"].cond,
            ref_latents_method=c_edit["ref_latents_method"].cond,
            transformer_options={"sample_sigmas": sigmas, "uuids": ["e1"]},
        )
        opts_edit = [d for k, d in e_edit.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_edit), 1.0)
        self.assertEqual(opts_edit["step_cache_thresh"], 0.05)
        self.assertEqual(opts_edit["block_cache_thresh"], 0.04)

        # 3) Batched B=2 CFG with quality_enhance=False -> 1.0
        m_b2, e_b2 = self._build_model()
        m_b2.diffusion_model = None
        m_b2.set_video_enhance(False)
        x2 = torch.randn((2, 128, 32, 32), dtype=torch.float32)
        ctx2 = torch.randn((2, 6, 4096), dtype=torch.bfloat16)
        m_b2._apply_model(
            x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2,
            transformer_options={"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]},
        )
        opts_b2 = [d for k, d in e_b2.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_b2), 1.0)

        # 4) quality_enhance=True T2I -> 1.0
        m_qe, e_qe = self._build_model()
        m_qe.diffusion_model = None
        m_qe.set_video_enhance(True)
        m_qe._apply_model(
            x1, torch.tensor([1.0]), c_crossattn=ctx1,
            transformer_options={"sample_sigmas": sigmas, "uuids": ["q1"]},
        )
        opts_qe = [d for k, d in e_qe.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_qe), 1.0)


class _BareCDLL(ctypes.CDLL):
    """Real ctypes.CDLL subclass missing qf_version without calling dlopen."""

    def __init__(self):
        pass

    def __getattr__(self, name):
        raise AttributeError(name)


class TestMossRefineOptions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qf_moss_refine_")
        self.cfg_dir = _PLUGIN / "configs" / "moss-image"
        self.default_st = os.path.join(self.tmp, "moss_t2i_4steps_quantfunc_int4.safetensors")
        _write_st(self.default_st, {
            "video_embedder.weight": ("BF16", [3072, 128]),
            "final_linear_video.weight": ("BF16", [128, 3072]),
        })

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_patcher(self, *, version_bytes=b"0.0.28", bare_cdll=False, no_version=False):
        eng = _FakeEngine(with_step_refs=True)
        if bare_cdll:
            eng.lib = _BareCDLL()
        elif not no_version:
            eng.lib.qf_version = lambda: version_bytes
        deps = {
            "get_engine": lambda *a, **k: (eng, ("k", self.default_st)),
            "bind_pipeline_model": lambda *a, **k: None,
            "read_auth": lambda *a, **k: ("", "https://service.quantfunc.com"),
        }
        tok = qfmp.LOADER_API_KEY.set("")
        try:
            patcher = qmoss.register(deps)(self.default_st, bundle_dir=str(self.cfg_dir))
        finally:
            qfmp.LOADER_API_KEY.reset(tok)
        patcher.model.diffusion_model = None
        patcher.model.set_attn_backend("auto")
        patcher.model.set_video_enhance(True)
        return patcher, eng

    def test_c01_step_count_exact_matrix(self):
        for n in range(1, 21):
            self.assertEqual(qfe.compute_refine_step_count(5.0, n), 1, f"5% at N={n}")
        self.assertEqual(qfe.compute_refine_step_count(5.0, 21), 2)
        self.assertEqual(qfe.compute_refine_step_count(25.0, 20), 5)
        for n in range(1, 101):
            self.assertEqual(qfe.compute_refine_step_count(1.0, n), 1, f"1% at N={n}")
        self.assertEqual(qfe.compute_refine_step_count(1.0, 101), 2)
        self.assertEqual(qfe.compute_refine_step_count(0.0, 20), 0)
        self.assertEqual(qfe.compute_refine_step_count(100.0, 4), 4)

    def test_c02_loader_default_emits_step0_refine(self):
        patcher, eng = self._build_patcher(version_bytes=b"0.0.28")
        loader = qf_init.NODE_CLASS_MAPPINGS["QuantFuncMOSSImageLoader"]()
        it = loader.INPUT_TYPES()
        self.assertNotIn("refine_algo", it.get("required", {}))
        self.assertNotIn("refine_algo", it.get("optional", {}))
        self.assertNotIn("refine_algo", it.get("hidden", {}))
        self.assertNotIn("refine_step_pct", it.get("optional", {}))
        self.assertEqual(it["optional"]["refine_steps"][0], "INT")
        self.assertEqual(it["optional"]["refine_steps"][1]["default"], 1)
        with mock.patch.dict(os.environ, {"QF_REFINE_ALGO": "2xq4"}, clear=False):
            with mock.patch.object(qf_init, "_run_family_load", return_value=patcher):
                (out_p,) = loader.load(self.default_st)
            x1 = torch.randn((1, 128, 32, 32), dtype=torch.float32)
            ctx1 = torch.randn((1, 6, 4096), dtype=torch.bfloat16)
            out_p.model._apply_model(
                x1, torch.tensor([1.0]), c_crossattn=ctx1,
                transformer_options={"sample_sigmas": [1.0, 0.75, 0.5, 0.25, 0.0], "uuids": ["c02"]},
            )
        opts = [d for k, d in eng.lib.events if k == "begin"][-1]["options"]
        self.assertNotIn("refine_steps", opts)
        self.assertEqual(opts["refine_step_pct"], qfe.refine_steps_to_pct(1, 4))
        self.assertEqual(qfe.compute_refine_step_count(opts["refine_step_pct"], 4), 1)
        self.assertNotIn("refine_algo", opts)
        self.assertEqual(opts["refine_step_anchor"], "first")

    def test_c03_explicit_zero_overrides_engine_default(self):
        for env_val in (None, "25"):
            for kw in ({"refine_steps": 0}, {"refine_step_pct": 0.0}):
                with self.subTest(env_val=env_val, kw=kw):
                    patcher, eng = self._build_patcher(version_bytes=b"0.0.28")
                    loader = qf_init.NODE_CLASS_MAPPINGS["QuantFuncMOSSImageLoader"]()
                    env_patch = {"QF_REFINE_STEP_PCT": env_val} if env_val is not None else {}
                    with mock.patch.dict(os.environ, env_patch, clear=False):
                        if env_val is None:
                            os.environ.pop("QF_REFINE_STEP_PCT", None)
                        with mock.patch.object(qf_init, "_run_family_load", return_value=patcher):
                            (out_p,) = loader.load(self.default_st, **kw)
                        x1 = torch.randn((1, 128, 32, 32), dtype=torch.float32)
                        ctx1 = torch.randn((1, 6, 4096), dtype=torch.bfloat16)
                        out_p.model._apply_model(
                            x1, torch.tensor([1.0]), c_crossattn=ctx1,
                            transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": ["c03"]},
                        )
                    opts = [d for k, d in eng.lib.events if k == "begin"][-1]["options"]
                    self.assertEqual(opts.get("refine_step_pct"), 0.0)
                    self.assertNotIn("refine_steps", opts)
                    self.assertNotIn("refine_algo", opts)
                    self.assertNotIn("refine_step_anchor", opts)

    def test_c05_engine_version_gate_three_way(self):
        # 1) <0.0.28, unparsed 0.0.0-pc, garbage, and real ctypes.CDLL missing qf_version all Fail-Closed for steps/pct > 0
        for label, kw in (
            ("v027", {"version_bytes": b"0.0.27"}),
            ("unparsed_pc", {"version_bytes": b"0.0.0-pc"}),
            ("garbage", {"version_bytes": b"garbage"}),
            ("bare_cdll", {"bare_cdll": True}),
        ):
            for ref_kw in (
                {"refine_steps": 1, "refine_step_anchor": "first"},
                {"refine_step_pct": 5.0, "refine_step_anchor": "first"},
            ):
                with self.subTest(case=label, ref_kw=ref_kw):
                    patcher, _ = self._build_patcher(**kw)
                    patcher.model.set_refine_options(**ref_kw)
                    with self.assertRaises(RuntimeError) as ctx:
                        patcher.model.residency_opts()
                    msg = str(ctx.exception)
                    self.assertIn("python update.py --engine-only", msg)
                    self.assertIn("0.0.28", msg)

        # 2) refine_steps == 0 / pct == 0.0 on 0.0.27 cleanly omits refine keys (zero crash)
        for ref_kw in ({"refine_steps": 0}, {"refine_step_pct": 0.0}):
            p27, _ = self._build_patcher(version_bytes=b"0.0.27")
            p27.model.set_refine_options(**ref_kw)
            ro27 = p27.model.residency_opts()
            self.assertNotIn("refine_step_pct", ro27)
            self.assertNotIn("refine_algo", ro27)

        # 3) minimal non-CDLL stub without qf_version uses native v0.0.30 integer refine_steps (even without _num_steps)
        p_stub, _ = self._build_patcher(no_version=True)
        p_stub.model._num_steps = 4
        p_stub.model.set_refine_options(refine_steps=1, refine_step_anchor="first")
        ro_stub = p_stub.model.residency_opts()
        self.assertEqual(ro_stub["refine_steps"], 1)
        self.assertNotIn("refine_step_pct", ro_stub)
        self.assertNotIn("refine_algo", ro_stub)
        self.assertEqual(ro_stub["refine_step_anchor"], "first")
        # Without _num_steps staged yet, native integer refine_steps still emits cleanly (no fake pct guess)
        p_stub.model._num_steps = 0
        ro_stub_0 = p_stub.model.residency_opts()
        self.assertEqual(ro_stub_0["refine_steps"], 1)
        self.assertNotIn("refine_step_pct", ro_stub_0)
        # Legacy explicit refine_step_pct still works without _num_steps
        p_stub.model.set_refine_options(refine_step_pct=5.0, refine_step_anchor="first")
        ro_stub_pct = p_stub.model.residency_opts()
        self.assertEqual(ro_stub_pct["refine_step_pct"], 5.0)
        self.assertNotIn("refine_algo", ro_stub_pct)
        self.assertEqual(ro_stub_pct["refine_step_anchor"], "first")

    def test_c06_validate_inputs_and_bad_env_code(self):
        cls = qf_init.NODE_CLASS_MAPPINGS["QuantFuncMOSSImageLoader"]
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_steps=1, refine_step_anchor="first"), True)
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_steps=0, refine_step_anchor="last"), True)
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_steps=64, refine_step_anchor="auto"), True)
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_steps=1, refine_step_anchor="ends"), True)
        for bad_steps in (True, False, -1, 65, 1.5, float("nan"), "1"):
            res = cls.VALIDATE_INPUTS("auto", refine_steps=bad_steps)
            self.assertIsInstance(res, str, f"expected str error for refine_steps={bad_steps!r}")
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_step_pct=5.0, refine_step_anchor="first"), True)
        self.assertIs(cls.VALIDATE_INPUTS("auto", refine_step_pct=0.0, refine_step_anchor="last"), True)
        for bad_pct in (True, False, float("nan"), float("inf"), float("-inf"), -0.1, 100.1, "abc"):
            res = cls.VALIDATE_INPUTS("auto", refine_step_pct=bad_pct)
            self.assertIsInstance(res, str, f"expected str error for refine_step_pct={bad_pct!r}")
        for bad_algo in ("2xq4", "2XQ4", "fp16", "invalid", True):
            with self.assertRaises(ValueError):
                qfe.normalize_refine_options({"refine_algo": bad_algo})
        self.assertEqual(qfe.normalize_refine_options({"refine_algo": "INT8CONVROT"}), {"refine_algo": "int8convrot"})
        for bad_anchor in ("middle", "invalid", True):
            self.assertIsInstance(cls.VALIDATE_INPUTS("auto", refine_step_anchor=bad_anchor), str)

        p_env, _ = self._build_patcher(version_bytes=b"0.0.28")
        p_env.model.set_refine_options(refine_steps=None, refine_step_pct=None)
        with mock.patch.dict(os.environ, {"QF_REFINE_STEP_PCT": "abc"}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                p_env.model.residency_opts()
        self.assertIn("CA_OPT_RPCT", str(ctx.exception))

    def test_c07_mutations_zero_override_and_v028_gate(self):
        # M-C1: mutating _ENGINE_HAS_DEFAULT_REFINE = False breaks MOSS explicit 0 override
        p1, _ = self._build_patcher(version_bytes=b"0.0.28")
        p1.model.set_refine_options(refine_steps=0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QF_REFINE_STEP_PCT", None)
            self.assertEqual(p1.model.residency_opts().get("refine_step_pct"), 0.0)
            with mock.patch.object(qmoss.QFMossImageModel, "_ENGINE_HAS_DEFAULT_REFINE", False):
                self.assertNotIn("refine_step_pct", p1.model.residency_opts())

        # M-C2: lowering _MIN_ENGINE_VERSION_V028 to (0, 0, 27) lets 0.0.27 slip past the gate
        p2, _ = self._build_patcher(version_bytes=b"0.0.27")
        p2.model._num_steps = 4
        p2.model.set_refine_options(refine_steps=1, refine_step_anchor="first")
        with self.assertRaises(RuntimeError):
            p2.model.residency_opts()
        with mock.patch.object(qfe, "_MIN_ENGINE_VERSION_V028", (0, 0, 27)):
            self.assertEqual(p2.model.residency_opts().get("refine_step_pct"), 12.5)

        # M-RA1 (UT-A2-M3): restoring automatic refine_algo injection into build_effective_refine_wire_opts must fail assertion
        rw_path = Path(__file__).resolve().parents[1] / "qf_internal" / "runtime_policy" / "refine_wire.py"
        rw_src = rw_path.read_text(encoding="utf-8")
        inject_anchor = (
            '            out: dict[str, Any] = {"refine_steps": eff_steps}\n'
            '            if "refine_step_anchor" in norm:'
        )
        self.assertIn(inject_anchor, rw_src)
        mut_src = rw_src.replace(
            inject_anchor,
            '            out: dict[str, Any] = {"refine_steps": eff_steps, "refine_algo": "int8convrot"}\n'
            '            if "refine_step_anchor" in norm:',
            1,
        )
        _rw = sys.modules[f"{_PKG_NAME}.qf_internal.runtime_policy.refine_wire"]

        mut_ns = dict(_rw.__dict__)
        exec(compile(mut_src, str(rw_path), "exec"), mut_ns)
        p_mut, _ = self._build_patcher(version_bytes=b"0.0.30")
        p_mut.model._num_steps = 4
        p_mut.model.set_refine_options(refine_steps=1, refine_step_anchor="first")
        with mock.patch.object(
            _rw, "build_effective_refine_wire_opts", mut_ns["build_effective_refine_wire_opts"]
        ):
            mut_out = p_mut.model._effective_refine_opts()
        self.assertIn("refine_algo", mut_out)
        with self.assertRaises(AssertionError):
            self.assertNotIn("refine_algo", mut_out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
