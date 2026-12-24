"""Pure-CPU unit and mutation tests for Track D3 Phase 1-B ComfyUI modules:
  - qf_ideogram46_modelpatcher.py (+ QuantFuncIdeogram46Scheduler)
  - qf_zimage_modelpatcher.py
  - configs/ideogram-4.6-dev/{qf_native.json, transformer/config.json}
  - configs/z-image/{qf_native.json, transformer/config.json}
"""
import ast
import ctypes
import importlib
import json
import math
import os
import struct
import sys
import types

import pytest
import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PLUGIN_DIR = os.path.dirname(_TESTS_DIR)


def _ensure_comfy_on_path():
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root and os.path.isfile(os.path.join(env_root, "comfy", "model_base.py")):
        if env_root not in sys.path:
            sys.path.insert(0, env_root)
        return env_root
    cur = _PLUGIN_DIR
    for _ in range(6):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
        if os.path.isfile(os.path.join(cur, "comfy", "model_base.py")):
            if cur not in sys.path:
                sys.path.insert(0, cur)
            return cur
    return None


_COMFY_ROOT = _ensure_comfy_on_path()
if _COMFY_ROOT is None:
    if __name__ == "__main__":
        print("[SKIP] COMFY_ROOT not available; set COMFY_ROOT to run ComfyUI unit tests")
        sys.exit(77)
    pytest.skip("COMFY_ROOT not available; set COMFY_ROOT to run ComfyUI unit tests", allow_module_level=True)

_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
import comfy.model_base  # noqa: E402, F401
import comfy.supported_models  # noqa: E402, F401
sys.argv = _saved_argv


def _import_plugin_pkg():
    pkg_name = "qf_native_d3_testpkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [_PLUGIN_DIR]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    return pkg


_PKG = _import_plugin_pkg()
qfe = importlib.import_module(f"{_PKG.__name__}.qf_engine")
qfmp = importlib.import_module(f"{_PKG.__name__}.qf_modelpatcher")
qf_cs = importlib.import_module(f"{_PKG.__name__}.qf_cond_select")
q_ideo = importlib.import_module(f"{_PKG.__name__}.qf_ideogram46_modelpatcher")
q_zimg = importlib.import_module(f"{_PKG.__name__}.qf_zimage_modelpatcher")


def _write_mini_safetensors(path, tensors, metadata=None):
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset],
        }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
    return path


def _ideogram46_valid_tensors(prefix=""):
    return {
        f"{prefix}ref_latent_proj.weight": ("BF16", [4608, 512]),
        f"{prefix}reference_latent_indicator.weight": ("BF16", [2, 4608]),
        f"{prefix}embed_image_indicator.weight": ("BF16", [2, 4608]),
        f"{prefix}input_proj.weight": ("BF16", [4608, 128]),
    }


def _zimage_valid_tensors(prefix="", diffusers_attn=False):
    attn_key = f"{prefix}layers.0.attention.to_q.weight" if diffusers_attn else f"{prefix}layers.0.attention.qkv.weight"
    return {
        f"{prefix}cap_pad_token": ("F32", [1, 3840]),
        f"{prefix}x_pad_token": ("F32", [1, 3840]),
        f"{prefix}cap_embedder.1.weight": ("F32", [3840, 2560]),
        f"{prefix}t_embedder.mlp.0.weight": ("F32", [1024, 256]),
        f"{prefix}noise_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
        f"{prefix}context_refiner.0.attention.qkv.weight": ("I8", [11520, 3840]),
        attn_key: ("I8", [11520, 3840]),
    }


class _FakeLib:
    def __init__(self, *, support_step_refs=True):
        self.begin_calls = []
        self.step_calls = []
        self.step_refs_calls = []
        self.end_calls = 0
        if support_step_refs:
            self.qf_xfm_step_refs = self._qf_xfm_step_refs

    def qf_xfm_session_begin(self, xfm, params_ptr, out_sess_ptr):
        bpx = params_ptr._obj
        opts = json.loads(bpx.options_json.decode("utf-8")) if bpx.options_json else {}
        self.begin_calls.append({
            "width": int(bpx.width),
            "height": int(bpx.height),
            "max_context_dims": tuple(int(v) for v in bpx.max_context_dims),
            "opts": opts,
        })
        out_sess_ptr._obj.value = 0x1234
        return qfe.QF_OK

    def qf_xfm_step(self, session, params_ptr):
        p = params_ptr._obj
        self.step_calls.append({
            "dims": tuple(int(v) for v in p.dims),
            "context_ptr": int(p.context or 0),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "sigma": float(p.sigma),
            "step_index": int(p.step_index),
            "total_steps": int(p.total_steps),
            "cfg_context_key": int(p.cfg_context_key),
        })
        return qfe.QF_OK

    def _qf_xfm_step_refs(self, session, rp_ptr):
        rp = rp_ptr._obj
        n = int(rp.num_refs)
        p = rp.base
        slots = [int(rp.image_slots[k]) for k in range(n)]
        ref_dims = [tuple(int(rp.ref_dims[k * 4 + j]) for j in range(4)) for k in range(n)]
        self.step_refs_calls.append({
            "dims": tuple(int(v) for v in p.dims),
            "context_ptr": int(p.context or 0),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "num_refs": n,
            "ref_dims": ref_dims,
            "image_slots": slots,
        })
        return qfe.QF_OK


class _FakeEngine:
    def __init__(self, *, support_step_refs=True):
        self.lib = _FakeLib(support_step_refs=support_step_refs)
        self.xfm = ctypes.c_void_p(0xBEEF)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.device_id = None

    def ensure(self):
        return self

    def end_session_if_open(self):
        was_open = self.current_session is not None
        self.current_session = None
        return was_open, True


def _ref_ideogram46_sigmas(num_steps, width, height, mu, std, alpha):
    logsnr_min = -15.0
    logsnr_max = 18.0
    mean = mu + alpha * math.log((width * height) / (512 * 512))
    u = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t_min = 1.0 / (1.0 + math.exp(0.5 * logsnr_max))
    t_max = 1.0 / (1.0 + math.exp(0.5 * logsnr_min))
    t = t.clamp(t_min, t_max)
    sigmas = (1.0 - t).flip(0)
    sigmas[-1] = 0.0
    return sigmas.to(torch.float32)


def _make_ideo_model(monkeypatch, *, support_step_refs=True):
    eng = _FakeEngine(support_step_refs=support_step_refs)
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    manifest = q_ideo._load_ideogram46_manifest()
    cfg = q_ideo._Ideogram46Supported({
        "image_model": "ideogram46",
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
    })
    model = q_ideo.QFIdeogram46Model(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


def _make_zimage_model(monkeypatch, *, support_step_refs=True):
    eng = _FakeEngine(support_step_refs=support_step_refs)
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    manifest = q_zimg._load_zimage_manifest()
    cfg = q_zimg._ZImageSupported({
        "image_model": "lumina2",
        "dim": 3840,
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
    })
    model = q_zimg.QFZImageModel(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


# ── P01: Manifest schema & fail-closed checkpoint header validation ──────────


def test_manifests_and_transformer_configs_schema():
    ideo_mf = q_ideo._load_ideogram46_manifest()
    assert ideo_mf["family"] == "ideogram46"
    assert ideo_mf["require_header_check"] is True
    assert ideo_mf["required_tensor_hints"] == [
        "ref_latent_proj.weight",
        "reference_latent_indicator.weight",
        "embed_image_indicator.weight",
        "input_proj.weight",
    ]
    assert ideo_mf["assistant_prompt_tokens"] == 3
    assert ideo_mf["ref_patch_size"] == 2
    assert len(ideo_mf["latent_format_scale"]) == 128
    assert len(ideo_mf["latent_format_shift"]) == 128
    assert ideo_mf["latent_format_scale"][0] == pytest.approx(1.0997508)
    assert ideo_mf["latent_format_scale"][-1] == pytest.approx(1.0401514)
    assert ideo_mf["latent_format_shift"][0] == pytest.approx(-0.053351695)
    assert ideo_mf["latent_format_shift"][-1] == pytest.approx(0.01660836)
    ss = ideo_mf["sampling_settings"]
    assert (ss["steps"], ss["mu"], ss["std"], ss["alpha"]) == (12, 1.25, 2.25, 0.25)

    zimg_mf = q_zimg._load_zimage_manifest()
    assert zimg_mf["family"] == "zimage"
    assert zimg_mf["require_header_check"] is True
    assert zimg_mf["required_tensor_hints"] == ["cap_pad_token", "x_pad_token"]
    for ex in ("dec_net.cond_embed.weight", "clip_text_pooled_proj.0.weight", "__ming_image__"):
        assert ex in zimg_mf["exclude_tensor_hints"]
    assert zimg_mf["sampling_settings"]["shift"] == pytest.approx(3.0)
    assert zimg_mf["memory_usage_factor"] == pytest.approx(2.8)


def test_hints_ideogram46_accepts_46_and_rejects_disguised_40(tmp_path):
    manifest = q_ideo._load_ideogram46_manifest()

    # Positive 1: without source_config (matches official int8 layout)
    p_valid_no_sc = _write_mini_safetensors(tmp_path / "ideogram-4.6-dev-convrot.safetensors", _ideogram46_valid_tensors())
    q_ideo._require_ideogram46_checkpoint(str(p_valid_no_sc), manifest=manifest, latent_channels=128)

    # Positive 2: with source_config._class_name == Ideogram46Transformer2DModel and model.diffusion_model. prefix
    p_valid_sc = _write_mini_safetensors(
        tmp_path / "ideogram-4.6-dev-mixed.safetensors",
        _ideogram46_valid_tensors(prefix="model.diffusion_model."),
        metadata={"source_config": json.dumps({"_class_name": "Ideogram46Transformer2DModel"})},
    )
    q_ideo._require_ideogram46_checkpoint(str(p_valid_sc), manifest=manifest, latent_channels=128)

    # Negative 1: disguised legacy 4.0 filename missing ref_latent_proj.weight
    t_legacy_a = _ideogram46_valid_tensors()
    t_legacy_a.pop("ref_latent_proj.weight")
    p_legacy_a = _write_mini_safetensors(tmp_path / "ideogram-4.6-dev.safetensors", t_legacy_a)
    with pytest.raises(RuntimeError, match="missing required Ideogram 4.6"):
        q_ideo._require_ideogram46_checkpoint(str(p_legacy_a), manifest=manifest, latent_channels=128)

    # Negative 2: disguised legacy 4.0 missing reference_latent_indicator.weight
    t_legacy_b = _ideogram46_valid_tensors()
    t_legacy_b.pop("reference_latent_indicator.weight")
    p_legacy_b = _write_mini_safetensors(tmp_path / "ideogram-4.6-dev-v2.safetensors", t_legacy_b)
    with pytest.raises(RuntimeError, match="reference_latent_indicator.weight"):
        q_ideo._require_ideogram46_checkpoint(str(p_legacy_b), manifest=manifest, latent_channels=128)

    # Negative 3: wrong source_config._class_name even if tensors look present
    p_wrong_cls = _write_mini_safetensors(
        tmp_path / "ideogram-4.6-spoof.safetensors",
        _ideogram46_valid_tensors(),
        metadata={"source_config": json.dumps({"_class_name": "Ideogram4Transformer2DModel"})},
    )
    with pytest.raises(RuntimeError, match="_class_name"):
        q_ideo._require_ideogram46_checkpoint(str(p_wrong_cls), manifest=manifest, latent_channels=128)

    # Negative 4: empty 0-length stub rejected fail-closed
    p_empty = tmp_path / "ideogram-4.6-empty.safetensors"
    p_empty.write_bytes(b"\0" * 16)
    with pytest.raises(RuntimeError, match="header could not be read"):
        q_ideo._require_ideogram46_checkpoint(str(p_empty), manifest=manifest, latent_channels=128)

    # matches() strict 4.6 discrimination
    assert q_ideo.matches("Ideogram46Pipeline")
    assert q_ideo.matches("", "Ideogram46Transformer2DModel")
    assert not q_ideo.matches("Ideogram4Pipeline")
    assert not q_ideo.matches("", "Ideogram4Transformer2DModel")


def test_hints_zimage_accepts_zimage_and_rejects_lumina2_and_pixelspace(tmp_path):
    manifest = q_zimg._load_zimage_manifest()
    cfg_path = os.path.join(_PLUGIN_DIR, "configs", "z-image", "transformer", "config.json")
    cfg_doc = json.loads(open(cfg_path, encoding="utf-8").read())

    # Positive: ComfyUI fused qkv and Diffusers split to_q
    p_comfy = _write_mini_safetensors(tmp_path / "z_image_turbo_convrot.safetensors", _zimage_valid_tensors())
    q_zimg._require_zimage_checkpoint(str(p_comfy), cfg_doc=cfg_doc, manifest=manifest)

    p_diff = _write_mini_safetensors(
        tmp_path / "z_image_diffusers.safetensors",
        _zimage_valid_tensors(prefix="model.diffusion_model.", diffusers_attn=True),
    )
    q_zimg._require_zimage_checkpoint(str(p_diff), cfg_doc=cfg_doc, manifest=manifest)

    # Positive: pure packed 4-bit attention and embedders (no sibling .weight) pass
    for packed_suf in (".qw_i4_packed", ".qw_fp4_packed", ".qweight_n64"):
        t_pk = _zimage_valid_tensors()
        t_pk.pop("layers.0.attention.qkv.weight")
        t_pk[f"layers.0.attention.qkv{packed_suf}"] = ("U8", [11520, 1920])
        t_pk.pop("cap_embedder.1.weight")
        t_pk[f"cap_embedder.1{packed_suf}"] = ("U8", [3840, 1280])
        t_pk.pop("t_embedder.mlp.0.weight")
        t_pk[f"t_embedder.mlp.0{packed_suf}"] = ("U8", [1024, 128])
        p_pk = _write_mini_safetensors(tmp_path / f"z_image_packed_{packed_suf.strip('.')}.safetensors", t_pk)
        q_zimg._require_zimage_checkpoint(str(p_pk), cfg_doc=cfg_doc, manifest=manifest)

    # Positive: managed-kv sealed U8 half-K embedder with weight_scale passes
    t_mkv = _zimage_valid_tensors()
    t_mkv["layers.0.attention.qkv.weight"] = ("U8", [11520, 1920])
    t_mkv["layers.0.attention.qkv.weight_scale"] = ("F32", [11520])
    t_mkv["cap_embedder.1.weight"] = ("U8", [3840, 1280])
    t_mkv["cap_embedder.1.weight_scale"] = ("F32", [3840])
    p_mkv = _write_mini_safetensors(
        tmp_path / "z_image_managed_kv.safetensors",
        t_mkv,
        metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "test-zimg-kv"},
    )
    q_zimg._require_zimage_checkpoint(str(p_mkv), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 1: Lumina-2.0 disguised as z_image (has refiners, lacks cap_pad_token & x_pad_token)
    t_lumina = _zimage_valid_tensors()
    t_lumina.pop("cap_pad_token")
    t_lumina.pop("x_pad_token")
    p_lumina = _write_mini_safetensors(tmp_path / "z_image_spoof_lumina2.safetensors", t_lumina)
    with pytest.raises(RuntimeError, match="missing required Z-Image"):
        q_zimg._require_zimage_checkpoint(str(p_lumina), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 2: ZImagePixelSpace / NewBie / MingImage excluded hints
    for bad_key in ("dec_net.cond_embed.weight", "clip_text_pooled_proj.0.weight", "__ming_image__.weight"):
        t_bad = _zimage_valid_tensors()
        t_bad[bad_key] = ("F32", [16, 16])
        p_bad = _write_mini_safetensors(tmp_path / f"z_image_bad_{abs(hash(bad_key))}.safetensors", t_bad)
        with pytest.raises(RuntimeError, match="excluded variant"):
            q_zimg._require_zimage_checkpoint(str(p_bad), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 3: wrong cap_embedder shape (Lumina-2.0 2304 dim)
    t_dim = _zimage_valid_tensors()
    t_dim["cap_embedder.1.weight"] = ("F32", [2304, 2304])
    p_dim = _write_mini_safetensors(tmp_path / "z_image_wrong_dim.safetensors", t_dim)
    with pytest.raises(RuntimeError, match="cap_embedder.1.weight"):
        q_zimg._require_zimage_checkpoint(str(p_dim), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 4: pure packed wrong cap_embedder dim (no sibling .weight) MUST NOT bypass guard
    t_pk_bad_cap = _zimage_valid_tensors()
    t_pk_bad_cap.pop("cap_embedder.1.weight")
    t_pk_bad_cap["cap_embedder.1.qw_i4_packed"] = ("U8", [3840, 1152])
    p_pk_bad_cap = _write_mini_safetensors(tmp_path / "z_image_packed_bad_cap.safetensors", t_pk_bad_cap)
    with pytest.raises(RuntimeError, match="cap_embedder.1.qw_i4_packed"):
        q_zimg._require_zimage_checkpoint(str(p_pk_bad_cap), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 5: pure packed wrong t_embedder dim (no sibling .weight) rejected
    t_pk_bad_t = _zimage_valid_tensors()
    t_pk_bad_t.pop("t_embedder.mlp.0.weight")
    t_pk_bad_t["t_embedder.mlp.0.qw_fp4_packed"] = ("U8", [1024, 64])
    p_pk_bad_t = _write_mini_safetensors(tmp_path / "z_image_packed_bad_t.safetensors", t_pk_bad_t)
    with pytest.raises(RuntimeError, match="t_embedder.mlp.0.qw_fp4_packed"):
        q_zimg._require_zimage_checkpoint(str(p_pk_bad_t), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 6: BF16 half-K on packed suffix rejected (not U8/I8)
    t_pk_bf16 = _zimage_valid_tensors()
    t_pk_bf16.pop("cap_embedder.1.weight")
    t_pk_bf16["cap_embedder.1.qw_i4_packed"] = ("BF16", [3840, 1280])
    p_pk_bf16 = _write_mini_safetensors(tmp_path / "z_image_packed_bf16_halfk.safetensors", t_pk_bf16)
    with pytest.raises(RuntimeError, match="cap_embedder.1.qw_i4_packed"):
        q_zimg._require_zimage_checkpoint(str(p_pk_bf16), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 7: unsealed U8 half-K .weight without comfy_quant or managed_kv rejected
    t_unsealed_u8 = _zimage_valid_tensors()
    t_unsealed_u8["cap_embedder.1.weight"] = ("U8", [3840, 1280])
    p_unsealed_u8 = _write_mini_safetensors(tmp_path / "z_image_unsealed_u8_halfk.safetensors", t_unsealed_u8)
    with pytest.raises(RuntimeError, match="cap_embedder.1.weight"):
        q_zimg._require_zimage_checkpoint(str(p_unsealed_u8), cfg_doc=cfg_doc, manifest=manifest)

    # Negative 8: missing layers.0 attention weights rejected (has_attn == False)
    t_no_attn = _zimage_valid_tensors()
    t_no_attn.pop("layers.0.attention.qkv.weight")
    p_no_attn = _write_mini_safetensors(tmp_path / "z_image_no_attn.safetensors", t_no_attn)
    with pytest.raises(RuntimeError, match="lacks expected Z-Image transformer/refiner blocks"):
        q_zimg._require_zimage_checkpoint(str(p_no_attn), cfg_doc=cfg_doc, manifest=manifest)

    assert q_zimg.matches("ZImagePipeline")
    assert q_zimg.matches("", "ZImageTransformer2DModel")
    assert not q_zimg.matches("Lumina2Pipeline")


# ── P02: ComfyUI 0.47.0 forward-compat, scheduler alpha=0.25 & attention_mask ─


def test_compat047_fallback_latent_format_and_upstream_preference(monkeypatch):
    import comfy.latent_formats as lf

    manifest = q_ideo._load_ideogram46_manifest()

    # Simulate ComfyUI 0.47.0 without comfy.latent_formats.Ideogram46
    monkeypatch.delattr(lf, "Ideogram46", raising=False)
    fmt = q_ideo._resolve_ideogram46_latent_format(manifest)
    assert isinstance(fmt, q_ideo._FallbackIdeogram46LatentFormat)
    assert isinstance(fmt, lf.Flux2)
    assert fmt.latent_channels == 128
    assert fmt.spacial_downscale_ratio == 16

    x = torch.randn(2, 128, 4, 4, dtype=torch.float32)
    scale = torch.tensor(manifest["latent_format_scale"], dtype=torch.float32).view(1, 128, 1, 1)
    shift = torch.tensor(manifest["latent_format_shift"], dtype=torch.float32).view(1, 128, 1, 1)
    y = fmt.process_in(x)
    assert torch.allclose(y, x * scale + shift, atol=1e-6)
    assert torch.allclose(fmt.process_out(y), x, atol=1e-6)

    # Simulate ComfyUI 0.48+ with upstream Ideogram46
    class _UpstreamStub(lf.Flux2):
        pass

    monkeypatch.setattr(lf, "Ideogram46", _UpstreamStub, raising=False)
    fmt_up = q_ideo._resolve_ideogram46_latent_format(manifest)
    assert isinstance(fmt_up, _UpstreamStub)


def test_compat047_scheduler_alpha025_parity_and_validation():
    node = q_ideo.QuantFuncIdeogram46Scheduler()
    inp = node.INPUT_TYPES()
    assert inp["required"]["steps"][1]["default"] == 12
    assert inp["required"]["mu"][1]["default"] == pytest.approx(1.25)
    assert inp["required"]["std"][1]["default"] == pytest.approx(2.25)
    assert inp["optional"]["alpha"][1]["default"] == pytest.approx(0.25)

    (sigmas,) = node.get_sigmas(steps=12, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25)
    expected = _ref_ideogram46_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    assert sigmas.dtype == torch.float32
    assert sigmas.shape == (13,)
    assert float(sigmas[-1]) == 0.0
    assert bool(torch.all(sigmas[:-1] > sigmas[1:]))
    assert torch.allclose(sigmas, expected, atol=1e-6)

    # Must strictly differ from ComfyUI 0.47.0's hardcoded alpha=0.5 schedule
    legacy_alpha = _ref_ideogram46_sigmas(12, 1024, 1024, 1.25, 2.25, 0.5)
    assert float((sigmas - legacy_alpha).abs().max()) > 1e-2

    # Non-square resolution check
    sig_rect = q_ideo.compute_ideogram46_sigmas(steps=8, width=1536, height=768, mu=1.25, std=2.25, alpha=0.25)
    assert torch.allclose(sig_rect, _ref_ideogram46_sigmas(8, 1536, 768, 1.25, 2.25, 0.25), atol=1e-6)

    # Validation boundaries
    for bad_kw in (
        {"steps": 0},
        {"steps": True},
        {"width": 0},
        {"height": -16},
        {"std": 0.0},
        {"alpha": -0.1},
        {"mu": float("nan")},
    ):
        with pytest.raises(ValueError):
            q_ideo.compute_ideogram46_sigmas(**bad_kw)


def test_compat047_attention_mask_trim_all_zero_hole_and_edit_guard(monkeypatch):
    model, eng = _make_ideo_model(monkeypatch)
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    t_opts = {"sample_sigmas": sigmas}

    # 1) Trailing zero mask trims S=8 -> eff_len=5
    mask_trim = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.int64)
    conds = model.extra_conds(cross_attn=ctx, attention_mask=mask_trim, noise=x)
    assert "attention_mask" in conds
    model._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_trim, transformer_options=t_opts)
    assert eng.lib.step_calls[-1]["context_dims"] == (1, 5, 64)
    assert eng.lib.step_calls[-1]["context_ptr"] != 0

    # 2) All-zero mask (eff_len==0) without refs -> image-only unconditional (context=0, dims=(0,0,0))
    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    mask_zero = torch.zeros((1, 8), dtype=torch.int64)
    model._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_zero, transformer_options=t_opts)
    assert eng.lib.step_calls[-1]["context_ptr"] == 0
    assert eng.lib.step_calls[-1]["context_dims"] == (0, 0, 0)

    # 3) Pure c_crossattn=None without refs -> image-only unconditional
    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    model._apply_model(x, torch.tensor([1.0]), c_crossattn=None, transformer_options=t_opts)
    assert eng.lib.step_calls[-1]["context_ptr"] == 0
    assert eng.lib.step_calls[-1]["context_dims"] == (0, 0, 0)

    # 4) Non-trailing middle zero hole -> fail-closed in BOTH extra_conds and _apply_model
    mask_hole = torch.tensor([[1, 1, 0, 1, 1, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="non-trailing zero hole"):
        model.extra_conds(cross_attn=ctx, attention_mask=mask_hole, noise=x)
    with pytest.raises(RuntimeError, match="non-trailing zero hole"):
        model._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_hole, transformer_options=t_opts)

    # 5) All-zero mask OR c_crossattn=None WITH ref_latents -> fail-closed
    ref = torch.randn(1, 128, 5, 7, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="eff_len=0"):
        model._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_zero, ref_latents=[ref],
            transformer_options=t_opts,
        )
    with pytest.raises(RuntimeError, match="c_crossattn is None"):
        model._apply_model(
            x, torch.tensor([1.0]), c_crossattn=None, ref_latents=[ref], transformer_options=t_opts,
        )

    # 6) Edit with eff_len <= assistant_prompt_tokens (3) -> fail-closed; eff_len == 4 -> passes with zero slots
    mask_short = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="assistant_prompt_tokens"):
        model._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_short, ref_latents=[ref],
            transformer_options=t_opts,
        )

    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    mask_ok = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.int64)
    model._apply_model(
        x, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_ok, ref_latents=[ref],
        transformer_options=t_opts,
    )
    assert eng.lib.step_refs_calls[-1]["context_dims"] == (1, 4, 64)
    assert eng.lib.step_refs_calls[-1]["ref_dims"] == [(1, 128, 5, 7)]
    assert eng.lib.step_refs_calls[-1]["image_slots"] == [0]


# ── P03: attention_backend forwarding, M10 R1/R2 mutation, OpSec/banned terms ─


def test_ideogram46_example_workflows_use_auto_attn_backend():
    import json
    from pathlib import Path

    sys.path.insert(0, _TESTS_DIR)
    bt = importlib.import_module("_banned_terms")

    for wf_name in ("QuantFunc-Ideogram46-t2i.json", "QuantFunc-Ideogram46-edit.json"):
        wf_path = Path(_PLUGIN_DIR) / "example_workflows" / wf_name
        data = json.loads(wf_path.read_text(encoding="utf-8"))
        by_id = {n["id"]: n for n in data["nodes"]}

        loader_node = by_id[2]
        assert loader_node["type"] == "QuantFuncIdeogram46Loader"
        assert loader_node["widgets_values"][2] == "auto", wf_name
        assert loader_node["widgets_values_named"]["attention_backend"] == "auto", wf_name

        clip_node = by_id[3]
        assert clip_node["type"] == "QuantFuncFastCLIP"
        assert clip_node["widgets_values"][2] == "int8", wf_name
        assert clip_node["widgets_values_named"]["attention_backend"] == "int8", wf_name

        note_node = by_id[1]
        assert note_node["type"] == "MarkdownNote"
        note_text = note_node["widgets_values"][0]
        assert note_node["widgets_values_named"]["text"] == note_text, wf_name
        assert bt.term_hits(note_text) == [], f"term_hits in {wf_name}: {bt.term_hits(note_text)}"
        assert bt.mode_id_hits(note_text) == [], f"mode_id_hits in {wf_name}: {bt.mode_id_hits(note_text)}"
        assert "pre-set to `auto`" in note_text, wf_name
        assert "预置 **`auto`**" in note_text, wf_name
        for stale in ("pre-set to int8", "pre-set to `int8`", "预置 int8", "预置 **`int8`**"):
            assert stale not in note_text, f"stale wording {stale!r} in {wf_name}"
        attn_lines = [line for line in note_text.splitlines() if "`attention_backend`" in line]
        assert len(attn_lines) == 2, f"expected EN+ZH attention_backend lines in {wf_name}, got {attn_lines}"
        for line in attn_lines:
            assert bt.desc_hits(line) == [], f"desc_hits in {wf_name} line {line!r}: {bt.desc_hits(line)}"


def test_ideogram46_attention_backend_auto_fp16_and_explicit_passthrough(monkeypatch):
    model, _eng = _make_ideo_model(monkeypatch)

    for auto_val in ("auto", "AUTO", "", None):
        model.set_attn_backend(auto_val)
        assert model.dial_opts()["attention_backend"] == "fp16"

    for explicit in ("fp16", "i4xi8", "int8", "int4"):
        model.set_attn_backend(explicit)
        assert model.dial_opts()["attention_backend"] == explicit


def test_mutation_m10_no_hardcoded_values_catches_planted_literals():
    sys.path.insert(0, _TESTS_DIR)
    nhv = importlib.import_module("no_hardcoded_values_test")

    # Clean real files pass R1 and R2
    found = {rel for rel, _name, _line in nhv.named_constants()}
    assert "qf_ideogram46_modelpatcher.py" not in found
    assert "qf_zimage_modelpatcher.py" not in found
    assert not nhv.written_down_factors()

    # M10 Mutation: planting a module constant or function literal >= 3 is caught
    assert nhv._numeric(ast.parse("_ASSISTANT_PROMPT_TOKENS = 3").body[0].value)
    assert nhv._numeric(ast.parse("_SCALE = [1.0997508, 1.0879266]").body[0].value)
    assert nhv._big(ast.parse("3").body[0].value)
    assert not nhv._big(ast.parse("2").body[0].value)


def test_opsec_and_banned_terms_clean_on_all_new_files(tmp_path):
    import shutil
    from pathlib import Path

    sys.path.insert(0, _TESTS_DIR)
    bt = importlib.import_module("_banned_terms")
    opsec = importlib.import_module("public_opsec_ip_hygiene_test")

    new_files = [
        "qf_ideogram46_modelpatcher.py",
        "qf_zimage_modelpatcher.py",
        "configs/ideogram-4.6-dev/qf_native.json",
        "configs/ideogram-4.6-dev/transformer/config.json",
        "configs/z-image/qf_native.json",
        "configs/z-image/transformer/config.json",
        "tests/ideogram46_zimage_unit_test.py",
    ]
    for rel in new_files:
        src = Path(_PLUGIN_DIR) / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        text = src.read_text(encoding="utf-8")
        assert bt.term_hits(text) == [], f"term_hits in {rel}: {bt.term_hits(text)}"
        assert bt.mode_id_hits(text) == [], f"mode_id_hits in {rel}: {bt.mode_id_hits(text)}"

    assert opsec.check_tier1(tmp_path) == []
    assert opsec.check_tier2(tmp_path, check_cas_default_doc=False) == []
    assert opsec.check_tier3(tmp_path) == []

    # Scheduler user-visible text must have zero desc_hits
    sched = q_ideo.QuantFuncIdeogram46Scheduler
    assert bt.desc_hits(sched.DESCRIPTION) == []
    for tip in sched.OUTPUT_TOOLTIPS:
        assert bt.desc_hits(tip) == []
    for section in sched.INPUT_TYPES().values():
        for _name, spec in section.items():
            tip = spec[1].get("tooltip", "")
            assert bt.desc_hits(tip) == [], f"desc_hits in scheduler tooltip: {tip!r}"


# ── P04: refs_speedup (ref_patch_size=2) & Z-Image Omni fail-closed ──────────


def test_cond_select_ideogram46_passes_ref_patch_size_2_and_shapes(monkeypatch):
    model, eng = _make_ideo_model(monkeypatch)
    assert model._SUPPORTS_COND_SELECT is True
    assert model._ref_patch_size == 2

    # extra_conds_shapes 2x2 ref cell count for odd (9, 7) -> 5 * 4 = 20
    shapes = model.extra_conds_shapes(reference_latents=[torch.zeros(1, 128, 9, 7)])
    assert shapes["ref_latents"] == [1, 16, 20]

    captured = {}

    def _spy_build_step_ref_session_opts(cp_opts, ref_latents, **kwargs):
        captured["cp_opts"] = cp_opts
        captured["ref_latents"] = ref_latents
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(qf_cs, "build_step_ref_session_opts", _spy_build_step_ref_session_opts)
    model.set_refs_speedup(True)

    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    ref = torch.randn(1, 128, 9, 7, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    model._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, ref_latents=[ref], transformer_options={"sample_sigmas": sigmas})
    assert captured["kwargs"].get("ref_patch_size") == 2
    assert len(captured["ref_latents"]) == 1
    assert eng.lib.step_refs_calls[-1]["num_refs"] == 1


def test_omni_reject_and_t2i_zimage_model(monkeypatch):
    model, eng = _make_zimage_model(monkeypatch)
    assert model._SUPPORTS_COND_SELECT is True
    assert model._ref_patch_size == 2
    assert model.model_config.sampling_settings["shift"] == pytest.approx(3.0)
    assert model.model_config.memory_usage_factor == pytest.approx(2.8)
    assert model.latent_format.latent_channels == 16

    x = torch.randn(2, 16, 17, 19, dtype=torch.bfloat16)  # B=2 CFG + odd spatial
    ctx = torch.randn(2, 12, 2560, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)

    # Fail-closed refusal of all unsupported Omni / NewBie / Control keys
    for bad_key, bad_val in (
        ("clip_vision_outputs", [object()]),
        ("unclip_conditioning", [{"clip_vision_output": object()}]),
        ("reference_latents_text_embeds", [torch.zeros(1, 4, 2560)]),
        ("pooled_output", torch.zeros(1, 128)),
        ("reference_latents_method", "index"),
        ("cross_attn_controlnet", torch.zeros(1, 4, 16)),
        ("noise_concat", torch.zeros(1, 16, 4, 4)),
        ("concat_latent_image", torch.zeros(1, 16, 4, 4)),
        ("concat_mask", torch.zeros(1, 1, 4, 4)),
        ("hooks", object()),
    ):
        with pytest.raises(RuntimeError, match=bad_key):
            model.extra_conds(cross_attn=ctx, noise=x, **{bad_key: bad_val})

    # Direct _apply_model refusal of siglip_feats / ref_contexts / clip_text_pooled
    for bad_key in ("siglip_feats", "ref_contexts", "clip_text_pooled"):
        with pytest.raises(RuntimeError, match=bad_key):
            model._apply_model(
                x[:1], torch.tensor([1.0]), c_crossattn=ctx[:1],
                transformer_options={"sample_sigmas": sigmas},
                **{bad_key: [torch.zeros(1, 4, 4, 64)]},
            )

    # Standard T2I Base CFG (B=2, odd spatial 17x19 -> width=152, height=136)
    conds = model.extra_conds(cross_attn=ctx, attention_mask=torch.ones(2, 12), noise=x)
    assert "c_crossattn" in conds
    out = model._apply_model(
        x, torch.tensor([1.0, 1.0]), c_crossattn=ctx,
        transformer_options={"sample_sigmas": sigmas, "uuids": ["pos", "neg"]},
    )
    assert tuple(out.shape) == (2, 16, 17, 19)
    assert eng.lib.begin_calls[-1]["width"] == 19 * 8
    assert eng.lib.begin_calls[-1]["height"] == 17 * 8
    assert len(eng.lib.step_calls) == 2

    # Z-Image Omni ref_latents (16ch) -> qf_xfm_step_refs with zero image_slots; reject 128ch
    bad_ref = torch.randn(1, 128, 8, 8)
    with pytest.raises(RuntimeError, match="must match 16"):
        model.extra_conds(cross_attn=ctx[:1], reference_latents=[bad_ref], noise=x[:1])

    good_ref = torch.randn(1, 16, 8, 10, dtype=torch.bfloat16)
    conds_omni = model.extra_conds(cross_attn=ctx[:1], reference_latents=[good_ref], noise=x[:1])
    assert "ref_latents" in conds_omni
    assert model.extra_conds_shapes(reference_latents=[good_ref])["ref_latents"] == [1, 16, 80]

    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    model._apply_model(
        x[:1], torch.tensor([1.0]), c_crossattn=ctx[:1],
        ref_latents=[good_ref], transformer_options={"sample_sigmas": sigmas},
    )
    assert eng.lib.step_refs_calls[-1]["num_refs"] == 1
    assert eng.lib.step_refs_calls[-1]["ref_dims"] == [(1, 16, 8, 10)]
    assert eng.lib.step_refs_calls[-1]["image_slots"] == [0]

    # Z-Image Omni refs_speedup wiring (ref_patch_size=2 + provenance propagation)
    captured = {}

    def _spy_build_step_ref_session_opts(cp_opts, ref_latents, **kwargs):
        captured["cp_opts"] = cp_opts
        captured["ref_latents"] = ref_latents
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(qf_cs, "build_step_ref_session_opts", _spy_build_step_ref_session_opts)
    model.set_refs_speedup(True)
    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    model._apply_model(
        x[:1], torch.tensor([1.0]), c_crossattn=ctx[:1],
        ref_latents=[good_ref], transformer_options={"sample_sigmas": sigmas},
    )
    assert captured["kwargs"].get("ref_patch_size") == 2
    assert len(captured["ref_latents"]) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
