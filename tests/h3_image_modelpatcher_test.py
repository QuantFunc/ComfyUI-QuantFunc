#!/usr/bin/env python3
"""CPU-only unit and contract suite for MiniMax-H3-Image (qf_h3_image_modelpatcher + QuantFuncH3ImageLoader).

Covers U19 & U20:
  - Loader registration, configs/ loading, file_hints acceptance & cross-family refusal, empty API key
  - Header __metadata__['config'] PDD sigma parsing, config.json fallback, fail-closed invalid metadata
  - Upstream-absent fallback MiniMaxH3ImageModelSampling parity (< 1e-6) & @qfe.console_safe_methods
  - 5-D [1, 24, 1, H, W] step dispatch (never squeezed), sample_sigmas options_json, odd H/W pad & crop
  - minimax_refs image-only enforcement, batch > 1 rejection, diffusion_model=None zero AttributeError
"""
import ctypes
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import types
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
    print("[SKIP] h3_image_modelpatcher_test: set COMFY_ROOT to a ComfyUI checkout")
    raise SystemExit(77)

if _COMFY_ROOT not in sys.path:
    sys.path.insert(0, _COMFY_ROOT)
_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.model_base  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.supported_models  # noqa: E402
import torch  # noqa: E402
sys.argv = _saved_argv

_PKG_NAME = "qf_h3img_test_pkg"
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
qh3i = importlib.import_module(f"{_PKG_NAME}.qf_h3_image_modelpatcher")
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


class _FakeH3ImageLib:
    def __init__(self, fill_value=2.0, indexed=False):
        self.events = []
        self._next_tok = 0x4000
        self.fill_value = fill_value
        self.indexed = indexed
        self._last_step_dims = None
        self._keep_out_bufs = []

    def qf_last_error(self):
        return b"stub h3_image error"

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
        dims = tuple(int(p.dims[i]) for i in range(5))
        self._last_step_dims = dims
        self.events.append(("step", {
            "token": int(session.value),
            "struct_size": int(p.struct_size),
            "dims": dims,
            "step_index": int(p.step_index),
            "total_steps": int(p.total_steps),
            "ctx_key": int(p.cfg_context_key),
            "sigma": float(p.sigma),
        }))
        n_elem = 1
        for d in dims:
            n_elem *= d
        if self.indexed:
            idx = torch.arange(n_elem, dtype=torch.float32)
            vals = (idx % 97) * 0.125 + 1.0
            out_t = vals.to(torch.bfloat16).view(torch.uint16).contiguous()
        else:
            out_t = torch.full((n_elem,), self.fill_value, dtype=torch.bfloat16).view(torch.uint16).contiguous()
        ctypes.memmove(p.velocity_out, out_t.data_ptr(), n_elem * 2)
        return qfe.QF_OK

    def qf_xfm_vram_need_bytes(self, _xfm, _dims_arr, _ndims, out_ref):
        out_ref._obj.value = 0
        return qfe.QF_OK

    def qf_xfm_session_end(self, session):
        self.events.append(("end", int(session.value)))
        return qfe.QF_OK

    def qf_xfm_destroy(self, _xfm):
        return qfe.QF_OK


class _FakeEngine(qfe.QFEngineHandle):
    def __init__(self, fill_value=2.0, indexed=False):
        lib = _FakeH3ImageLib(fill_value=fill_value, indexed=indexed)
        super().__init__(lib, ctypes.c_void_p(0xBEEF), capacity_bytes=4096)
        self.applied_api_key = ""
        self.end_calls = 0

    def end_session_if_open(self):
        self.end_calls += 1
        return super().end_session_if_open()


class H3ImageModelPatcherTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qf_h3img_unit_")
        self.cfg_dir = _PLUGIN / "configs" / "minimax-h3-image"
        self.cfg_json = self.cfg_dir / "transformer" / "config.json"
        self.default_st = os.path.join(self.tmp, "minimax_h3_image_pruned_int8_convrot.safetensors")
        _write_st(self.default_st, {"video_patch_proj.weight": ("F32", [5376, 96])})

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_model(self, weights_path=None, fill_value=2.0, indexed=False):
        eng = _FakeEngine(fill_value=fill_value, indexed=indexed)
        eng.applied_api_key = ""
        deps = {
            "get_engine": lambda *a, **k: (eng, ("k", weights_path)),
            "bind_pipeline_model": lambda *a, **k: None,
            "read_auth": lambda *a, **k: ("", "https://service.quantfunc.com"),
        }
        token = qfmp.LOADER_API_KEY.set("")
        try:
            patcher = qh3i.register(deps)(weights_path or self.default_st, bundle_dir=str(self.cfg_dir))
        finally:
            qfmp.LOADER_API_KEY.reset(token)
        patcher.model.set_attn_backend("auto")
        patcher.model.set_video_enhance(True)
        patcher.model.current_patcher = patcher
        return patcher.model, eng

    def test_u19_loader_registration_hints_and_zero_api_key(self):
        self.assertIn("QuantFuncH3ImageLoader", qf_init.NODE_CLASS_MAPPINGS)
        cls = qf_init.NODE_CLASS_MAPPINGS["QuantFuncH3ImageLoader"]
        self.assertEqual(qf_init.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncH3ImageLoader"], "QuantFunc MiniMax-H3-Image Loader")
        self.assertEqual(cls.QF_FAMILY, "minimax-h3-image")

        spec = cls.INPUT_TYPES()
        self.assertEqual(spec["optional"]["sparse_attn"][1]["default"], "off")
        self.assertEqual(spec["optional"]["attention_backend"][1]["default"], "auto")
        self.assertIs(spec["optional"]["quality_enhance"][1]["default"], False)
        self.assertIs(spec["optional"]["pinned_memory"][1]["default"], False)

        # Zero banned terms in loader DESCRIPTION or tooltips
        desc = cls.DESCRIPTION
        self.assertEqual(_bt.term_hits(desc) + _bt.mode_id_hits(desc) + _bt.desc_hits(desc), [])
        for part in ("required", "optional"):
            for k, v in spec[part].items():
                tt = v[1].get("tooltip", "")
                self.assertEqual(_bt.term_hits(tt) + _bt.mode_id_hits(tt) + _bt.desc_hits(tt), [],
                                 f"tooltip hit for {k}: {tt!r}")

        # Manifest hints accept official names and refuse cross-family / non-DiT files
        manifest = json.loads((self.cfg_dir / "qf_native.json").read_text(encoding="utf-8"))
        pats = manifest["file_hints"]["transformer1"]
        for good in ("minimax_h3_image_pruned_int8_convrot.safetensors", "minimax_h3_image_pruned_w4a8.safetensors"):
            self.assertTrue(name_matches_hints(good, pats), good)
        for bad in ("minimax_h3_fl2va_4step_quantfunc_int4_r128.safetensors",
                    "moss_image_sft_int8_convrot.safetensors",
                    "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                    "minimax_h3_image_vae_fp16.safetensors"):
            self.assertFalse(name_matches_hints(bad, pats), bad)

        self.assertTrue(qh3i.matches("MiniMaxH3ImagePipeline", ""))
        self.assertTrue(qh3i.matches("", "MiniMaxH3ImageTransformer3DModel"))
        self.assertFalse(qh3i.matches("MiniMaxH3Pipeline", "MiniMaxH3Transformer3DModel"))

        # Zero API key leaves create_cfg free of api_key
        captured = []
        deps = {
            "get_engine": lambda wp, create_cfg=None, device_id=0, api_key="": (
                captured.append((wp, create_cfg, api_key)) or (_FakeEngine(), ("k",))
            ),
            "bind_pipeline_model": lambda *a, **k: None,
            "read_auth": lambda *a, **k: ("", "https://service.quantfunc.com"),
        }
        tok = qfmp.LOADER_API_KEY.set("")
        try:
            p = qh3i.register(deps)(self.default_st, bundle_dir=str(self.cfg_dir))
            p.model._qf.ensure()
        finally:
            qfmp.LOADER_API_KEY.reset(tok)
        self.assertEqual(captured[0][2], "")
        self.assertEqual(captured[0][1]["model_arch"], "minimax_h3_image")

    def test_u20_pdd_metadata_and_fallback_and_validation(self):
        # Fallback to transformer/config.json when checkpoint metadata lacks config
        default_doc = json.loads(self.cfg_json.read_text(encoding="utf-8"))
        m_default, _ = self._build_model(self.default_st)
        self.assertEqual(m_default.model_config.unet_config["pdd_sigmas"], default_doc["pdd_sigmas"])
        self.assertEqual(m_default.model_config.unet_config["pdd_steps"], default_doc["pdd_steps"])

        # Metadata overrides config.json
        custom_sigmas = [1.0, 0.8, 0.5, 0.2, 0.0]
        meta_st = os.path.join(self.tmp, "custom_meta.safetensors")
        _write_st(
            meta_st,
            {"video_patch_proj.weight": ("F32", [5376, 96]), "final_layer.video_out.weight": ("F32", [384, 5376])},
            metadata={"config": json.dumps({"transformer": {"pdd_steps": 4, "pdd_sigmas": custom_sigmas}})},
        )
        m_meta, _ = self._build_model(meta_st)
        self.assertEqual(m_meta.model_config.unet_config["pdd_sigmas"], custom_sigmas)
        self.assertEqual(m_meta.model_config.unet_config["pdd_steps"], 4)

        # Invalid metadata, corrupt header / bad shape dims, prefix matching, missing config
        bad_cases = [
            ("corrupt_json", "{not valid", {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("non_dict_meta", json.dumps([1, 2, 3]), {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("oversized_meta", "{" + " " * (64 * 1024 + 8) + "}", {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("ascending_sigma", json.dumps({"transformer": {"pdd_steps": 2, "pdd_sigmas": [0.5, 0.8, 0.0]}}),
             {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("out_of_range_sigma", json.dumps({"transformer": {"pdd_steps": 2, "pdd_sigmas": [1.5, 0.5, 0.0]}}),
             {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("len_mismatch", json.dumps({"transformer": {"pdd_steps": 4, "pdd_sigmas": [1.0, 0.5, 0.0]}}),
             {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("too_many_steps", json.dumps({"transformer": {"pdd_steps": 65, "pdd_sigmas": [1.0] * 66}}),
             {"video_patch_proj.weight": ("F32", [5376, 96])}),
            ("video_out_rows_mismatch", json.dumps({"transformer": {"pdd_steps": 4, "pdd_sigmas": custom_sigmas}}),
             {"video_patch_proj.weight": ("F32", [5376, 96]), "final_layer.video_out.weight": ("F32", [576, 5376])}),
            ("prefixed_video_out_rows_mismatch", json.dumps({"transformer": {"pdd_steps": 4, "pdd_sigmas": custom_sigmas}}),
             {"model.diffusion_model.video_patch_proj.weight": ("F32", [5376, 96]),
              "model.diffusion_model.final_layer.video_out.weight": ("F32", [576, 5376])}),
        ]
        for label, cfg_str, tensors in bad_cases:
            with self.subTest(bad_case=label):
                p = os.path.join(self.tmp, f"{label}.safetensors")
                _write_st(p, tensors, metadata={"config": cfg_str})
                with self.assertRaises(RuntimeError):
                    self._build_model(p)

        # Valid model.diffusion_model.* prefixed weights match cleanly
        prefixed_ok = os.path.join(self.tmp, "prefixed_ok.safetensors")
        _write_st(
            prefixed_ok,
            {
                "model.diffusion_model.video_patch_proj.weight": ("F32", [5376, 96]),
                "model.diffusion_model.final_layer.video_out.weight": ("F32", [384, 5376]),
            },
            metadata={"config": json.dumps({"transformer": {"pdd_steps": 4, "pdd_sigmas": custom_sigmas}})},
        )
        m_pref, _ = self._build_model(prefixed_ok)
        self.assertEqual(m_pref.model_config.unet_config["pdd_steps"], 4)

        # Malformed safetensors container / shape dims fail-closed with RuntimeError
        for label, raw_bytes, hdr_len in (
            ("header_over_limit", b"{}", 64 * 1024 * 1024 + 8),
            ("header_truncated", b'{"a":', 128),
            ("header_non_object", b"[1, 2, 3]", None),
        ):
            with self.subTest(raw_st=label):
                bp = os.path.join(self.tmp, f"{label}.safetensors")
                _write_raw_st(bp, raw_bytes, header_len=hdr_len)
                with self.assertRaises(RuntimeError):
                    self._build_model(bp)

        for bad_shape in (["bad", 96], [5376, None], [True, 96], [-5376, 96]):
            with self.subTest(bad_shape=bad_shape):
                bp = os.path.join(self.tmp, f"bad_shape_{type(bad_shape[0]).__name__}_{bad_shape[1]}.safetensors")
                raw_hdr = json.dumps({"video_patch_proj.weight": {"dtype": "F32", "shape": bad_shape}}).encode("utf-8")
                _write_raw_st(bp, raw_hdr)
                with self.assertRaises(RuntimeError):
                    self._build_model(bp)

        # Missing transformer/config.json rejected
        with self.assertRaises(RuntimeError):
            qh3i.register({})(self.default_st, bundle_dir=os.path.join(self.tmp, "missing_bundle"))

    def test_u20_fallback_sampling_parity_and_console_safe_methods(self):
        sigmas = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]
        cfg = qfmp.ensure_model_config_attrs(qh3i._H3_IMAGE_SUPPORTED({
            "image_model": "minimax_h3_image",
            "disable_unet_model_creation": True,
            "pdd_sigmas": sigmas,
        }))
        fb_sampling = qh3i._FallbackMiniMaxH3ImageModelSampling(cfg)
        ref_grid = torch.tensor(sigmas, dtype=torch.float32).flip(0)
        for t_val in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            t = torch.tensor(t_val * fb_sampling.multiplier)
            got = float(fb_sampling.sigma(t).item())
            n = len(sigmas) - 1
            pos = max(0.0, min(1.0, t_val)) * n
            i = min(int(pos), n - 1)
            expected = float(torch.lerp(ref_grid[i], ref_grid[i + 1], pos - i).item())
            self.assertLess(abs(got - expected), 1e-6)
        self.assertEqual(fb_sampling.percent_to_sigma(0.0), 1.0)
        self.assertEqual(fb_sampling.percent_to_sigma(1.0), 0.0)
        for p_val in (0.1, 0.25, 0.5, 0.75, 0.9):
            expected_p = float(fb_sampling.sigma(torch.tensor((1.0 - p_val) * fb_sampling.multiplier)).item())
            self.assertLess(abs(fb_sampling.percent_to_sigma(p_val) - expected_p), 1e-6)

        # @qfe.console_safe_methods wraps methods on fallback model, sampling, and QFH3ImageModel
        for cls, meth in (
            (qh3i._FallbackMiniMaxH3ImageModelSampling, "sigma"),
            (qh3i._FallbackMiniMaxH3ImageModelSampling, "percent_to_sigma"),
            (qh3i._FallbackMiniMaxH3ImageSupported, "__init__"),
            (qh3i._FallbackMiniMaxH3Image, "__init__"),
            (qh3i.QFH3ImageModel, "extra_conds"),
            (qh3i.QFH3ImageModel, "_apply_model"),
        ):
            self.assertTrue(getattr(getattr(cls, meth), "__qf_console_safe__", False), f"{cls.__name__}.{meth}")

        # Verify console_safe sanitizes exception text for cp932 console encoding
        @qfe.console_safe_methods
        class _ProbeSampling(qh3i._FallbackMiniMaxH3ImageModelSampling):
            def sigma(self, timestep):
                if getattr(self, "_boom", False):
                    raise RuntimeError("bad \u4e2d\u6587 path")
                return super().sigma(timestep)
        probe = _ProbeSampling(cfg)
        probe._boom = True
        with mock.patch.object(sys, "stdout", types.SimpleNamespace(encoding="cp932")):
            with self.assertRaises(RuntimeError) as cm:
                probe.sigma(torch.tensor(0.5))
            str(cm.exception).encode("cp932", errors="strict")

    def test_u20_runtime_5d_odd_hw_refs_and_guards(self):
        model, eng = self._build_model(fill_value=2.0)
        model.diffusion_model = None  # Must NEVER access diffusion_model

        x_even = torch.ones((1, 24, 1, 64, 64), dtype=torch.float32)
        ctx = torch.randn((1, 12, 5120), dtype=torch.bfloat16)
        ref_img = torch.randn((1, 24, 1, 32, 32), dtype=torch.bfloat16)
        tags = torch.tensor([1, 1, 0, 0, 0, 1], dtype=torch.long)

        conds = model.extra_conds(
            noise=x_even, cross_attn=ctx,
            minimax_refs=[{"kind": "image", "latent": ref_img}],
            minimax_token_tags=tags,
        )
        sample_sigmas = [1.0, 0.75, 0.5, 0.0]
        den = model._apply_model(
            x_even, torch.tensor([1.0]),
            c_crossattn=conds["c_crossattn"].cond,
            minimax_payload=conds["minimax_payload"].cond,
            transformer_options={"sample_sigmas": sample_sigmas, "uuids": ["g0"]},
        )
        self.assertEqual(tuple(den.shape), (1, 24, 1, 64, 64))
        begins = [d for k, d in eng.lib.events if k == "begin"]
        steps = [d for k, d in eng.lib.events if k == "step"]
        self.assertEqual(len(begins), 1)
        self.assertEqual(begins[0]["options"]["sample_sigmas"], sample_sigmas)
        self.assertEqual(begins[0]["options"]["av_conds"][0]["kind"], "image")
        self.assertEqual(begins[0]["options"]["text_vision_row_ranges"], [[2, 3]])
        self.assertEqual(steps[0]["dims"], (1, 24, 1, 64, 64))
        model.process_latent_out(den)

        # Odd H/W (63 x 65) zero-padded to (64 x 66) for step and cropped back with exact pixel parity
        model2, eng2 = self._build_model(indexed=True)
        model2.diffusion_model = None
        x_odd = torch.ones((1, 24, 1, 63, 65), dtype=torch.float32)
        conds2 = model2.extra_conds(noise=x_odd, cross_attn=ctx)
        den_odd = model2._apply_model(
            x_odd, torch.tensor([0.5]),
            c_crossattn=conds2["c_crossattn"].cond,
            minimax_payload=conds2["minimax_payload"].cond,
            transformer_options={"sample_sigmas": [1.0, 0.5, 0.0]},
        )
        self.assertEqual(tuple(den_odd.shape), (1, 24, 1, 63, 65))
        self.assertEqual(tuple(model2._out.shape), (1, 24, 1, 63, 65))
        padded_expected = (((torch.arange(24 * 64 * 66, dtype=torch.float32) % 97) * 0.125 + 1.0)
                           .to(torch.bfloat16).reshape(1, 24, 1, 64, 66))[:, :, :, :63, :65]
        self.assertTrue(torch.equal(model2._out.cpu(), padded_expected))
        expected_den = model2.model_sampling.calculate_denoised(torch.tensor([0.5]), padded_expected.float(), x_odd)
        self.assertTrue(torch.allclose(den_odd.cpu(), expected_den, atol=1e-5))
        begins2 = [d for k, d in eng2.lib.events if k == "begin"]
        steps2 = [d for k, d in eng2.lib.events if k == "step"]
        self.assertEqual((begins2[0]["width"], begins2[0]["height"]), (66 * 16, 64 * 16))
        self.assertEqual(steps2[0]["dims"], (1, 24, 1, 64, 66))

        # Comprehensive negative guards across extra_conds, _apply_model, _validate_sample_sigmas, inpaint
        with self.assertRaises(RuntimeError):
            model2.scale_latent_inpaint()
        for bad_ref in (
            {"kind": "image", "latent": ref_img},
            ["not_a_dict"],
            [{"kind": "audio", "audio_latent": torch.randn(1, 32, 2, 10)}],
            [{"kind": "video", "latent": torch.randn(1, 24, 2, 16, 16)}],
            [{"kind": "image"}],
            [{"kind": "image", "latent": torch.randn(1, 24, 16, 16)}],
            [{"kind": "image", "latent": torch.randn(2, 24, 1, 16, 16)}],
            [{"kind": "image", "latent": torch.randn(1, 24, 2, 16, 16)}],
            [{"kind": "image", "latent": ref_img, "audio_latent": torch.randn(1, 8, 2, 4)}],
        ):
            with self.subTest(bad_ref=type(bad_ref).__name__):
                with self.assertRaises(RuntimeError):
                    model2.extra_conds(minimax_refs=bad_ref)
        with self.assertRaises(RuntimeError):
            model2.extra_conds(cross_attn=torch.randn(1, 5120))
        with self.assertRaises(RuntimeError):
            model2.extra_conds(noise=torch.ones(1, 24, 64, 64))
        with self.assertRaises(RuntimeError):
            model2.extra_conds(noise=torch.ones(1, 24, 2, 64, 64))
        with self.assertRaises(RuntimeError):
            model2.extra_conds(noise=torch.ones(2, 24, 1, 64, 64))
        for ignored_key in qh3i.QFH3ImageModel._ENGINE_IGNORED_COND_KEYS:
            with self.subTest(ignored_key=ignored_key):
                with self.assertRaises(RuntimeError):
                    model2.extra_conds(**{ignored_key: [{"latent": ref_img}] if "keyframes" in ignored_key else torch.zeros(1)})

        with self.assertRaises(RuntimeError):
            model2._apply_model(torch.ones(2, 24, 1, 64, 64), torch.tensor([1.0]), c_crossattn=ctx,
                                transformer_options={"sample_sigmas": [1.0, 0.0]})
        with self.assertRaises(RuntimeError):
            model2._apply_model(torch.ones(1, 24, 2, 64, 64), torch.tensor([1.0]), c_crossattn=ctx,
                                transformer_options={"sample_sigmas": [1.0, 0.0]})
        with self.assertRaises(RuntimeError):
            model2._apply_model(x_even, torch.tensor([1.0]), c_crossattn=None,
                                transformer_options={"sample_sigmas": [1.0, 0.0]})
        with self.assertRaises(RuntimeError):
            model2._apply_model(x_even, torch.tensor([1.0]), c_crossattn=ctx, control=object(),
                                transformer_options={"sample_sigmas": [1.0, 0.0]})
        with self.assertRaises(RuntimeError):
            model2._apply_model(x_even, torch.tensor([1.0]), c_crossattn=ctx, transformer_options={})
        with self.assertRaises(RuntimeError):
            model2._apply_model(x_even, torch.tensor([1.0]), c_crossattn=ctx,
                                c_concat=torch.ones(1, 24, 1, 64, 64),
                                transformer_options={"sample_sigmas": [1.0, 0.0]})
        # Mid-run ref count mismatch rejected fail-closed
        model_ref, _ = self._build_model()
        c_edit = model_ref.extra_conds(noise=x_even, cross_attn=ctx, minimax_refs=[{"kind": "image", "latent": ref_img}])
        model_ref._apply_model(
            x_even, torch.tensor([1.0]), c_crossattn=c_edit["c_crossattn"].cond,
            minimax_payload=c_edit["minimax_payload"].cond,
            transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": ["e1"]},
        )
        with self.assertRaises(RuntimeError):
            model_ref._apply_model(
                x_even, torch.tensor([0.5]), c_crossattn=c_edit["c_crossattn"].cond,
                minimax_payload={},
                transformer_options={"sample_sigmas": [1.0, 0.5, 0.0], "uuids": ["e2"]},
            )

        for bad_sigmas in (
            None,
            "1.0,0.0",
            b"1.0",
            42,
            torch.tensor([True, False]),
            [True, False],
            [1.0, "bad", 0.0],
            [1.0],
            [1.0 - float(i) / 1024.0 for i in range(1025)],
            [1.0, -0.1, 0.0],
            [1.0, float("nan"), 0.0],
            [float("inf"), 0.0],
            [0.2, 0.8],
        ):
            with self.subTest(bad_sigmas=repr(bad_sigmas)[:40]):
                with self.assertRaises(RuntimeError):
                    qh3i._validate_sample_sigmas(bad_sigmas)

    def test_u20_cfg_greater_than_one_real_comfy_calc_cond_batch(self):
        # Verify real ComfyUI encode_model_conds + calc_cond_batch executes sequential batch=1
        # for CFG > 1.0 (equal-length T2I AND shared minimax_refs Edit) without batching to B=2.
        for mode in ("t2i_equal_len", "edit_shared_refs"):
            with self.subTest(mode=mode):
                model, eng = self._build_model(fill_value=1.25)
                model.diffusion_model = None
                x = torch.ones((1, 24, 1, 64, 64), dtype=torch.float32)
                ctx_pos = torch.randn((1, 10, 5120), dtype=torch.bfloat16)
                ctx_neg = torch.randn((1, 10, 5120), dtype=torch.bfloat16)
                ref_img = torch.randn((1, 24, 1, 32, 32), dtype=torch.bfloat16)
                cond_pos_in = {"cross_attn": ctx_pos, "model_conds": {}, "uuid": "pos-1"}
                cond_neg_in = {"cross_attn": ctx_neg, "model_conds": {}, "uuid": "neg-1"}
                if mode == "edit_shared_refs":
                    shared_refs = [{"kind": "image", "latent": ref_img}]
                    cond_pos_in["minimax_refs"] = shared_refs
                    cond_neg_in["minimax_refs"] = shared_refs
                    cond_pos_in["minimax_token_tags"] = torch.tensor([1, 0, 0, 1], dtype=torch.long)
                    cond_neg_in["minimax_token_tags"] = torch.tensor([1, 1], dtype=torch.long)

                self.assertFalse(qh3i._H3ImagePayload({}).can_concat(qh3i._H3ImagePayload({})))
                encoded_pos = comfy.samplers.encode_model_conds(
                    model.extra_conds, [cond_pos_in], x, torch.device("cpu"), "positive")
                encoded_neg = comfy.samplers.encode_model_conds(
                    model.extra_conds, [cond_neg_in], x, torch.device("cpu"), "negative")
                outs = comfy.samplers.calc_cond_batch(
                    model, [encoded_pos, encoded_neg], x, torch.tensor([1.0]),
                    {"transformer_options": {"sample_sigmas": [1.0, 0.5, 0.0]}},
                )
                self.assertEqual(len(outs), 2)
                self.assertEqual(tuple(outs[0].shape), (1, 24, 1, 64, 64))
                self.assertEqual(tuple(outs[1].shape), (1, 24, 1, 64, 64))
                steps = [d for k, d in eng.lib.events if k == "step"]
                self.assertEqual(len(steps), 2)
                self.assertTrue(all(st["dims"] == (1, 24, 1, 64, 64) for st in steps))
                self.assertEqual({st["ctx_key"] for st in steps}, {1, 2})

        # True batch_size=2 latent must still be rejected cleanly through encode_model_conds & calc_cond_batch
        m_b2, _ = self._build_model()
        m_b2.diffusion_model = None
        x_b2 = torch.ones((2, 24, 1, 64, 64), dtype=torch.float32)
        with self.assertRaises(RuntimeError):
            comfy.samplers.encode_model_conds(
                m_b2.extra_conds,
                [{"cross_attn": torch.randn((1, 10, 5120), dtype=torch.bfloat16), "model_conds": {}, "uuid": "b2"}],
                x_b2, torch.device("cpu"), "positive")

    def test_u21_universal_accel_quality_guard_and_session_caches(self):
        x = torch.ones((1, 24, 1, 64, 64), dtype=torch.float32)
        ctx = torch.randn((1, 10, 5120), dtype=torch.bfloat16)
        ref_img = torch.randn((1, 24, 1, 32, 32), dtype=torch.bfloat16)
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
        c_t2i = m_t2i.extra_conds(noise=x, cross_attn=ctx)
        m_t2i._apply_model(
            x, torch.tensor([1.0]), c_crossattn=c_t2i["c_crossattn"].cond,
            minimax_payload=c_t2i["minimax_payload"].cond,
            transformer_options={"sample_sigmas": sigmas, "uuids": ["t1"]},
        )
        opts_t2i = [d for k, d in e_t2i.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_t2i), 0.85)
        self.assertEqual(opts_t2i["step_cache_thresh"], 0.05)
        self.assertEqual(opts_t2i["block_cache_thresh"], 0.04)

        # 2) Edit via minimax_payload["refs"] with quality_enhance=False -> 1.0 + cache thresholds emitted
        m_edit, e_edit = self._build_model()
        m_edit.diffusion_model = None
        m_edit.set_video_enhance(False)
        m_edit.set_step_cache(0.05)
        m_edit.set_block_cache(0.04)
        m_edit._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx,
            minimax_payload={"refs": [{"kind": "image", "latent": ref_img}]},
            transformer_options={"sample_sigmas": sigmas, "uuids": ["e1"]},
        )
        opts_edit = [d for k, d in e_edit.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_edit), 1.0)
        self.assertEqual(opts_edit["step_cache_thresh"], 0.05)
        self.assertEqual(opts_edit["block_cache_thresh"], 0.04)

        # 3) Multi-cond (cond_or_uncond=[0, 1]) with quality_enhance=False -> 1.0
        m_cfg, e_cfg = self._build_model()
        m_cfg.diffusion_model = None
        m_cfg.set_video_enhance(False)
        m_cfg._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx,
            minimax_payload={},
            transformer_options={"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]},
        )
        opts_cfg = [d for k, d in e_cfg.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_cfg), 1.0)

        # 4) quality_enhance=True T2I -> 1.0
        m_qe, e_qe = self._build_model()
        m_qe.diffusion_model = None
        m_qe.set_video_enhance(True)
        m_qe._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx,
            minimax_payload={},
            transformer_options={"sample_sigmas": sigmas, "uuids": ["q1"]},
        )
        opts_qe = [d for k, d in e_qe.lib.events if k == "begin"][-1]["options"]
        self.assertEqual(_session_ratio(opts_qe), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
