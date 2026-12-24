"""Pure-CPU unit, boundary, and mutation tests for QFWan22A14BModel & QFWan22TI2VModel (Track D1 Phase 1-B):
  - qf_wan_modelpatcher.py
  - configs/wan-2.2/{qf_native.json, transformer/config.json}
"""
import ctypes
import importlib
import json
import os
import shutil
import struct
import sys
import types
from pathlib import Path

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
    pkg_name = "qf_native_d1_wan_testpkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [_PLUGIN_DIR]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    return pkg


_PKG = _import_plugin_pkg()
qfe = importlib.import_module(f"{_PKG.__name__}.qf_engine")
qf_fh = importlib.import_module(f"{_PKG.__name__}.qf_file_hints")
q_wan = importlib.import_module(f"{_PKG.__name__}.qf_wan_modelpatcher")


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


def _wan_tensors(*, dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, naming="comfy", prefix="", num_blocks=1):
    out = {
        f"{prefix}patch_embedding.weight": ("F32", [dim, in_dim, 1, 2, 2]),
    }
    if naming == "comfy":
        out[f"{prefix}head.modulation"] = ("BF16", [1, 2, dim])
        out[f"{prefix}head.head.weight"] = ("BF16", [out_dim * 4, dim])
        for b in range(num_blocks):
            out[f"{prefix}blocks.{b}.self_attn.q.weight"] = ("I8", [dim, dim])
            out[f"{prefix}blocks.{b}.ffn.0.weight"] = ("I8", [ffn_dim, dim])
    else:
        out[f"{prefix}scale_shift_table"] = ("BF16", [1, 2, dim])
        out[f"{prefix}proj_out.weight"] = ("BF16", [out_dim * 4, dim])
        for b in range(num_blocks):
            out[f"{prefix}blocks.{b}.attn1.to_q.weight"] = ("I8", [dim, dim])
            out[f"{prefix}blocks.{b}.ffn.net.0.proj.weight"] = ("I8", [ffn_dim, dim])
    return out


class _FakeLib:
    def __init__(self):
        self.begin_calls = []
        self.step_calls = []

    def qf_xfm_session_begin(self, xfm, params_ptr, out_sess_ptr):
        bpx = params_ptr._obj
        opts = json.loads(bpx.options_json.decode("utf-8")) if bpx.options_json else {}
        self.begin_calls.append({
            "width": int(bpx.width),
            "height": int(bpx.height),
            "max_context_dims": tuple(int(v) for v in bpx.max_context_dims),
            "opts": opts,
        })
        out_sess_ptr._obj.value = 0x3000 + len(self.begin_calls)
        return qfe.QF_OK

    def qf_xfm_step(self, session, params_ptr):
        p = params_ptr._obj
        self.step_calls.append({
            "dims": tuple(int(v) for v in p.dims),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "sigma": float(p.sigma),
            "step_index": int(p.step_index),
            "total_steps": int(p.total_steps),
            "cfg_context_key": int(p.cfg_context_key),
        })
        return qfe.QF_OK


class _FakeEngine:
    def __init__(self):
        self.lib = _FakeLib()
        self.xfm = ctypes.c_void_p(0xD00D)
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


def _make_wan_a14b(monkeypatch, *, image_to_video=False):
    eng = _FakeEngine()
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    mf = q_wan._load_wan22_manifest()
    in_dim = 36 if image_to_video else 16
    sup_cls = q_wan._Wan22A14BI2VSupported if image_to_video else q_wan._Wan22A14BT2VSupported
    cfg = sup_cls({
        "image_model": "wan2.1",
        "model_type": "i2v" if image_to_video else "t2v",
        "dim": 5120,
        "in_dim": in_dim,
        "out_dim": 16,
        "disable_unet_model_creation": True,
        "_qf_manifest": mf,
        "_qf_wan_variant": "a14b_i2v" if image_to_video else "a14b_t2v",
    })
    model = q_wan.QFWan22A14BModel(cfg, eng, device=torch.device("cpu"), image_to_video=image_to_video)
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


def _make_wan_ti2v(monkeypatch):
    eng = _FakeEngine()
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    mf = q_wan._load_wan22_manifest()
    cfg = q_wan._Wan22TI2VSupported({
        "image_model": "wan2.1",
        "model_type": "t2v",
        "dim": 3072,
        "in_dim": 48,
        "out_dim": 48,
        "disable_unet_model_creation": True,
        "_qf_manifest": mf,
        "_qf_wan_variant": "ti2v_5b",
    })
    model = q_wan.QFWan22TI2VModel(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


# ── Manifest & Strict Wan 2.2 ONLY Header Validation ──────────────────────────


def test_wan22_manifest_and_dual_naming_validation(tmp_path):
    mf = q_wan._load_wan22_manifest()
    assert mf["family"] == "wan"
    assert mf["concat_mask_channels"] == 4
    assert len(mf["allowed_geometries"]) == 3

    patterns = mf["file_hints"]["transformer1"]
    assert qf_fh.name_matches_hints("wan2.2-a14b-t2v-high-int8-convrot.safetensors", patterns)
    assert qf_fh.name_matches_hints("wan2.2-ti2v-5b-a8w4.safetensors", patterns)
    assert not qf_fh.name_matches_hints("wan2.1-t2v-1.3b-convrot.safetensors", patterns)

    # Positive: all 3 Wan 2.2 variants across ComfyUI & Diffusers naming + wrapper prefixes
    cases = [
        ("a14b_t2v", 5120, 16, 16, 13824, "comfy", ""),
        ("a14b_t2v", 5120, 16, 16, 13824, "diffusers", "transformer."),
        ("a14b_i2v", 5120, 36, 16, 13824, "comfy", "model.diffusion_model."),
        ("a14b_i2v", 5120, 36, 16, 13824, "diffusers", ""),
        ("ti2v_5b", 3072, 48, 48, 14336, "comfy", ""),
        ("ti2v_5b", 3072, 48, 48, 14336, "diffusers", "model.diffusion_model."),
    ]
    for idx, (exp_var, dim, ind, outd, ffn, naming, pfx) in enumerate(cases):
        p = _write_mini_safetensors(
            tmp_path / f"wan22_ok_{idx}.safetensors",
            _wan_tensors(dim=dim, in_dim=ind, out_dim=outd, ffn_dim=ffn, naming=naming, prefix=pfx),
        )
        info = q_wan._require_wan22_checkpoint(str(p), manifest=mf)
        assert info["variant"] == exp_var
        assert info["naming"] == naming

    # Negative 1: Wan 2.1 1.3B (dim=1536, ffn=8960) rejected fail-closed
    p_13b = _write_mini_safetensors(
        tmp_path / "wan21_13b.safetensors",
        _wan_tensors(dim=1536, in_dim=16, out_dim=16, ffn_dim=8960),
    )
    with pytest.raises(RuntimeError, match="Wan 2.1 1.3B"):
        q_wan._require_wan22_checkpoint(str(p_13b), manifest=mf)

    # Negative 2: All ComfyUI & Diffusers Wan 2.1 CLIP keys and special extensions rejected fail-closed
    bad_extra_keys = (
        "img_emb.proj.0.weight",
        "blocks.0.cross_attn.k_img.weight",
        "blocks.0.cross_attn.v_img.weight",
        "blocks.0.cross_attn.norm_k_img.weight",
        "condition_embedder.image_embedder.proj.weight",
        "blocks.0.attn2.add_k_proj.weight",
        "blocks.0.attn2.add_v_proj.weight",
        "blocks.0.attn2.norm_added_k.weight",
        "vace_patch_embedding.weight",
        "control_adapter.conv.weight",
        "casual_audio_encoder.encoder.final_linear.weight",
        "audio_proj.audio_proj_glob_1.layer.bias",
        "face_adapter.fuser_blocks.0.k_norm.weight",
        "patch_embedding_pose.weight",
        "patch_embedding_mask.weight",
        "patch_embedding_global.weight",
        "lq_proj_in.conv1.weight",
        "ref_conv.weight",
        "double_blocks.0.img_attn.qkv.weight",
        "input_blocks.0.0.weight",
    )
    for bad_k in bad_extra_keys:
        t = _wan_tensors(dim=5120, in_dim=36, out_dim=16, ffn_dim=13824)
        t[bad_k] = ("BF16", [16, 16])
        p_bad = _write_mini_safetensors(tmp_path / f"wan_bad_{abs(hash(bad_k))}.safetensors", t)
        with pytest.raises(RuntimeError, match="unsupported Wan 2.1 / extension"):
            q_wan._require_wan22_checkpoint(str(p_bad), manifest=mf)

    # Negative 3: Mismatched ffn_dim or mismatched multi-block count rejected
    p_ffn = _write_mini_safetensors(
        tmp_path / "wan_bad_ffn.safetensors",
        _wan_tensors(dim=5120, in_dim=16, out_dim=16, ffn_dim=8960),
    )
    with pytest.raises(RuntimeError, match="ffn_dim"):
        q_wan._require_wan22_checkpoint(str(p_ffn), manifest=mf)

    p_layers = _write_mini_safetensors(
        tmp_path / "wan_bad_layers.safetensors",
        _wan_tensors(dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, num_blocks=30),
    )
    with pytest.raises(RuntimeError, match="block count 30 != expected 40"):
        q_wan._require_wan22_checkpoint(str(p_layers), manifest=mf)

    # Positive & negative for packed 4-bit attention and FFN weights (ComfyUI & Diffusers naming)
    for packed_suf in (".qw_i4_packed", ".qw_fp4_packed", ".qweight_n64"):
        t_pk = _wan_tensors(dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, naming="comfy")
        t_pk.pop("blocks.0.self_attn.q.weight")
        t_pk[f"blocks.0.self_attn.q{packed_suf}"] = ("U8", [5120, 2560])
        t_pk.pop("blocks.0.ffn.0.weight")
        t_pk[f"blocks.0.ffn.0{packed_suf}"] = ("U8", [13824, 2560])
        p_pk = _write_mini_safetensors(tmp_path / f"wan22_packed_{packed_suf.strip('.')}.safetensors", t_pk)
        info_pk = q_wan._require_wan22_checkpoint(str(p_pk), manifest=mf)
        assert info_pk["variant"] == "a14b_t2v"

        t_pk_bad = dict(t_pk)
        t_pk_bad[f"blocks.0.ffn.0{packed_suf}"] = ("U8", [8960, 2560])
        p_pk_bad = _write_mini_safetensors(tmp_path / f"wan22_packed_bad_{packed_suf.strip('.')}.safetensors", t_pk_bad)
        with pytest.raises(RuntimeError, match="ffn_dim"):
            q_wan._require_wan22_checkpoint(str(p_pk_bad), manifest=mf)

        t_dpk = _wan_tensors(dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, naming="diffusers")
        t_dpk.pop("blocks.0.attn1.to_q.weight")
        t_dpk[f"blocks.0.attn1.to_q{packed_suf}"] = ("U8", [5120, 2560])
        t_dpk.pop("blocks.0.ffn.net.0.proj.weight")
        t_dpk[f"blocks.0.ffn.net.0.proj{packed_suf}"] = ("U8", [13824, 2560])
        p_dpk = _write_mini_safetensors(tmp_path / f"wan22_diff_packed_{packed_suf.strip('.')}.safetensors", t_dpk)
        info_dpk = q_wan._require_wan22_checkpoint(str(p_dpk), manifest=mf)
        assert info_dpk["variant"] == "a14b_t2v"

        t_dpk_bad = dict(t_dpk)
        t_dpk_bad[f"blocks.0.ffn.net.0.proj{packed_suf}"] = ("U8", [8960, 2560])
        p_dpk_bad = _write_mini_safetensors(
            tmp_path / f"wan22_diff_packed_bad_{packed_suf.strip('.')}.safetensors", t_dpk_bad
        )
        with pytest.raises(RuntimeError, match="ffn_dim"):
            q_wan._require_wan22_checkpoint(str(p_dpk_bad), manifest=mf)

    # Negative 4: Missing blocks.0 attention weights rejected fail-closed (has_block_attn == False)
    t_no_attn = _wan_tensors(dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, naming="comfy")
    t_no_attn.pop("blocks.0.self_attn.q.weight")
    p_no_attn = _write_mini_safetensors(tmp_path / "wan22_no_block_attn.safetensors", t_no_attn)
    with pytest.raises(RuntimeError, match="lacks expected blocks.0 attention weights"):
        q_wan._require_wan22_checkpoint(str(p_no_attn), manifest=mf)

    # matches() rejects Wan 2.1 and VACE
    assert q_wan.matches("WanPipeline")
    assert q_wan.matches("", "WanTransformer3DModel")
    assert not q_wan.matches("Wan21Pipeline")
    assert not q_wan.matches("WanVacePipeline")


# ── P05: A14B (WAN21) vs TI2V-5B (WAN22) Contracts & 9 Refused Categories ────


def test_p05_a14b_vs_ti2v_contracts_i2v_36to16_frame_t_scales_and_rope(monkeypatch):
    # 1) A14B T2V & I2V vs TI2V scale_latent_inpaint contract distinction
    m_t2v, eng_t2v = _make_wan_a14b(monkeypatch, image_to_video=False)
    m_i2v, eng_i2v = _make_wan_a14b(monkeypatch, image_to_video=True)
    m_ti2v, eng_ti2v = _make_wan_ti2v(monkeypatch)

    assert m_t2v._SUPPORTS_COND_SELECT is False
    assert m_i2v._SUPPORTS_COND_SELECT is False
    assert m_ti2v._SUPPORTS_COND_SELECT is False
    assert isinstance(m_t2v, comfy.model_base.WAN21)
    assert isinstance(m_i2v, comfy.model_base.WAN21)
    assert isinstance(m_ti2v, comfy.model_base.WAN22)

    sig = torch.tensor([0.5])
    noise_16 = torch.ones(1, 16, 3, 8, 8)
    lat_16 = torch.zeros(1, 16, 3, 8, 8)
    inpaint_a14b = m_i2v.scale_latent_inpaint(sig, noise_16, lat_16)
    expected_a14b = m_i2v.model_sampling.noise_scaling(sig, noise_16, lat_16)
    assert torch.allclose(inpaint_a14b, expected_a14b)

    noise_48 = torch.ones(1, 48, 3, 8, 8)
    lat_48 = torch.full((1, 48, 3, 8, 8), 0.25)
    inpaint_ti2v = m_ti2v.scale_latent_inpaint(sig, noise_48, lat_48)
    assert inpaint_ti2v is lat_48

    # 2) A14B T2V forward (odd 15x17, F=3 -> num_frames=9, width=136, height=120) + rope_options.scale_t
    x_t2v = torch.randn(1, 16, 3, 15, 17, dtype=torch.bfloat16)
    ctx = torch.randn(1, 12, 4096, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    t_opts = {
        "sample_sigmas": sigmas,
        "rope_options": {"scale_t": 1.25, "scale_x": 0.0, "shift_y": 2.0},
    }
    out_t2v = m_t2v._apply_model(x_t2v, torch.tensor([1.0]), c_crossattn=ctx, transformer_options=t_opts)
    assert tuple(out_t2v.shape) == (1, 16, 3, 15, 17)
    assert eng_t2v.lib.begin_calls[-1]["width"] == 17 * 8
    assert eng_t2v.lib.begin_calls[-1]["height"] == 15 * 8
    assert eng_t2v.lib.begin_calls[-1]["opts"]["num_frames"] == 9
    assert eng_t2v.lib.begin_calls[-1]["opts"]["rope_options"] == {"scale_t": 1.25, "scale_x": 0.0, "shift_y": 2.0}
    assert eng_t2v.lib.step_calls[-1]["dims"] == (1, 16, 3, 15, 17)

    # Invalid rope_options bounds rejected
    for bad_ro in (
        {"scale_t": 5e-4},
        {"scale_t": 2e3},
        {"scale_t": float("nan")},
        {"scale_t": float("inf")},
        {"unknown_key": 1.0},
    ):
        m_t2v._qf.end_session_if_open()
        m_t2v._qf_needs_begin = True
        with pytest.raises(RuntimeError, match="rope_options"):
            m_t2v._apply_model(
                x_t2v, torch.tensor([1.0]), c_crossattn=ctx,
                transformer_options={"sample_sigmas": sigmas, "rope_options": bad_ro},
            )

    # 3) A14B I2V 36->16ch via concat_cond (no CLIP)
    x_i2v = torch.randn(1, 16, 3, 8, 10, dtype=torch.bfloat16)
    img_lat = torch.randn(1, 16, 3, 8, 10, dtype=torch.bfloat16)
    cmask = torch.ones(1, 1, 3, 8, 10, dtype=torch.bfloat16)
    cmask[:, :, 0] = 0.0
    conds_i2v = m_i2v.extra_conds(
        cross_attn=ctx, noise=x_i2v, device=torch.device("cpu"),
        concat_latent_image=img_lat, concat_mask=cmask, concat_mask_index=0,
    )
    assert "c_concat" in conds_i2v
    c_concat = conds_i2v["c_concat"].cond
    assert tuple(c_concat.shape) == (1, 20, 3, 8, 10)  # 4 mask + 16 image
    out_i2v = m_i2v._apply_model(
        x_i2v, torch.tensor([1.0]), c_concat=c_concat, c_crossattn=ctx,
        transformer_options={"sample_sigmas": sigmas},
    )
    assert tuple(out_i2v.shape) == (1, 16, 3, 8, 10)
    assert eng_i2v.lib.step_calls[-1]["dims"] == (1, 36, 3, 8, 10)

    # 4) TI2V-5B 48->48ch + denoise_mask -> frame_t_scales + all-1.0 omission + spatial mask refusal
    x_ti2v = torch.randn(1, 48, 3, 8, 10, dtype=torch.bfloat16)
    dm = torch.ones(1, 1, 3, 8, 10, dtype=torch.float32)
    dm[:, :, 0] = 0.0
    conds_ti2v = m_ti2v.extra_conds(cross_attn=ctx, noise=x_ti2v, denoise_mask=dm)
    assert "denoise_mask" in conds_ti2v
    out_ti2v = m_ti2v._apply_model(
        x_ti2v, torch.tensor([1.0]), c_crossattn=ctx, denoise_mask=dm,
        transformer_options={"sample_sigmas": sigmas},
    )
    assert tuple(out_ti2v.shape) == (1, 48, 3, 8, 10)
    assert eng_ti2v.lib.begin_calls[-1]["width"] == 10 * 16
    assert eng_ti2v.lib.begin_calls[-1]["height"] == 8 * 16
    assert eng_ti2v.lib.begin_calls[-1]["opts"]["frame_t_scales"] == [0.0, 1.0, 1.0]

    # All-1.0 denoise_mask -> omits frame_t_scales
    m_ti2v._qf.end_session_if_open()
    m_ti2v._qf_needs_begin = True
    dm_all1 = torch.ones(1, 1, 3, 8, 10, dtype=torch.float32)
    m_ti2v.extra_conds(cross_attn=ctx, noise=x_ti2v, denoise_mask=dm_all1)
    m_ti2v._apply_model(
        x_ti2v, torch.tensor([1.0]), c_crossattn=ctx, denoise_mask=dm_all1,
        transformer_options={"sample_sigmas": sigmas},
    )
    assert "frame_t_scales" not in eng_ti2v.lib.begin_calls[-1]["opts"]

    # Spatially varying denoise_mask rejected fail-closed
    dm_spatial = torch.ones(1, 1, 3, 8, 10, dtype=torch.float32)
    dm_spatial[0, 0, 0, 0, 0] = 0.0
    with pytest.raises(RuntimeError, match="varies within frame"):
        m_ti2v.extra_conds(cross_attn=ctx, noise=x_ti2v, denoise_mask=dm_spatial)

    # TI2V rejects concat_latent_image / concat_mask; T2V rejects concat_latent_image / concat_mask
    with pytest.raises(RuntimeError, match="concat_latent_image"):
        m_ti2v.extra_conds(cross_attn=ctx, noise=x_ti2v, concat_latent_image=x_ti2v)
    with pytest.raises(RuntimeError, match="concat_latent_image"):
        m_t2v.extra_conds(cross_attn=ctx, noise=x_t2v, concat_latent_image=x_t2v)


def test_p05_reject_all_9_unsupported_wan_condition_categories(monkeypatch):
    m_i2v, _ = _make_wan_a14b(monkeypatch, image_to_video=True)
    m_ti2v, _ = _make_wan_ti2v(monkeypatch)
    x_16 = torch.randn(1, 16, 3, 8, 8, dtype=torch.bfloat16)
    x_48 = torch.randn(1, 48, 3, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)

    # All 9 unsupported categories (+ extra aliases & context_attention_bias)
    refused_cases = (
        ("clip_vision_output", object()),
        ("clip_fea", torch.zeros(1, 257, 1280)),
        ("time_dim_concat", torch.zeros(1, 16, 1, 8, 8)),
        ("reference_latents", [torch.zeros(1, 16, 1, 8, 8)]),
        ("reference_latent", torch.zeros(1, 16, 8, 8)),
        ("context_latents", [torch.zeros(1, 16, 3, 8, 8)]),
        ("concat_mask_index", 16),
        ("vace_context", torch.zeros(1, 96, 3, 8, 8)),
        ("vace_strength", [1.0]),
        ("camera_conditions", torch.zeros(1, 6, 3, 8, 8)),
        ("audio_embed", torch.zeros(1, 16, 1024)),
        ("control", object()),
        ("cross_attn_controlnet", torch.zeros(1, 4, 16)),
        ("hooks", object()),
        ("context_attention_bias", torch.zeros(1, 8)),
    )
    for model, x in ((m_i2v, x_16), (m_ti2v, x_48)):
        for key, val in refused_cases:
            with pytest.raises(RuntimeError, match=key):
                model.extra_conds(cross_attn=ctx, noise=x, **{key: val})
            with pytest.raises(RuntimeError):
                model._apply_model(
                    x, torch.tensor([1.0]), c_crossattn=ctx,
                    transformer_options={"sample_sigmas": sigmas},
                    **{key: val},
                )


def test_p07_wan_hygiene_opsec_r1_r2_and_substrate_clean(tmp_path):
    sys.path.insert(0, _TESTS_DIR)
    nhv = importlib.import_module("no_hardcoded_values_test")
    subref = importlib.import_module("substrate_reference_test")
    bt = importlib.import_module("_banned_terms")
    opsec = importlib.import_module("public_opsec_ip_hygiene_test")

    found = {rel for rel, _name, _line in nhv.named_constants()}
    assert "qf_wan_modelpatcher.py" not in found
    assert not [h for h in nhv.written_down_factors() if "qf_wan_modelpatcher.py" in h]
    assert not [d for d in subref.dangling(_PLUGIN_DIR) if "qf_wan_modelpatcher.py" in d]

    new_files = [
        "qf_wan_modelpatcher.py",
        "configs/wan-2.2/qf_native.json",
        "configs/wan-2.2/transformer/config.json",
        "tests/wan_modelpatcher_test.py",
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


def test_p08_wan22_batched_cfg_ratio_guard_and_m9c(monkeypatch):
    import inspect
    import textwrap

    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    x1 = torch.randn(1, 16, 3, 8, 8, dtype=torch.bfloat16)
    ctx1 = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    x2 = torch.randn(2, 16, 3, 8, 8, dtype=torch.bfloat16)
    ctx2 = torch.randn(2, 8, 4096, dtype=torch.bfloat16)

    def _session_ratio(opts):
        keys = [k for k, v in opts.items() if isinstance(v, float) and k not in ("step_cache_thresh", "block_cache_thresh")]
        assert len(keys) == 1, f"expected single session ratio key, got {keys}"
        return opts[keys[0]]

    # 1) B=1 with quality_enhance=False -> 0.80 + step_cache_thresh / block_cache_thresh
    m, eng = _make_wan_a14b(monkeypatch, image_to_video=False)
    m.set_video_enhance(False)
    m.set_step_cache(0.05)
    m.set_block_cache(0.04)
    m._apply_model(x1, torch.tensor([1.0]), c_crossattn=ctx1, transformer_options={"sample_sigmas": sigmas, "uuids": ["a"]})
    b1_opts = eng.lib.begin_calls[-1]["opts"]
    assert _session_ratio(b1_opts) == 0.80
    assert b1_opts["step_cache_thresh"] == 0.05
    assert b1_opts["block_cache_thresh"] == 0.04
    m.process_latent_out(x1)

    # 2) B=2 batched CFG with quality_enhance=False -> 1.0 even though _begin receives sliced xin[0:1]
    m._qf_needs_begin = True
    m._apply_model(
        x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2,
        transformer_options={"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["p", "n"]},
    )
    b2_opts = eng.lib.begin_calls[-1]["opts"]
    assert _session_ratio(b2_opts) == 1.0
    assert b2_opts["step_cache_thresh"] == 0.05
    assert b2_opts["block_cache_thresh"] == 0.04
    m.process_latent_out(x2)

    # 3) Reset on process_latent_out: subsequent B=1 restores 0.80
    m._qf_needs_begin = True
    m._apply_model(x1, torch.tensor([1.0]), c_crossattn=ctx1, transformer_options={"sample_sigmas": sigmas, "uuids": ["b"]})
    assert _session_ratio(eng.lib.begin_calls[-1]["opts"]) == 0.80
    m.process_latent_out(x1)

    # 4) quality_enhance=True on B=1 -> 1.0
    m.set_video_enhance(True)
    m._qf_needs_begin = True
    m._apply_model(x1, torch.tensor([1.0]), c_crossattn=ctx1, transformer_options={"sample_sigmas": sigmas, "uuids": ["c"]})
    assert _session_ratio(eng.lib.begin_calls[-1]["opts"]) == 1.0

    # 5) TI2V-5B B=2 also enforces 1.0
    m_ti2v, eng_ti2v = _make_wan_ti2v(monkeypatch)
    m_ti2v.set_video_enhance(False)
    x_ti2v_b2 = torch.randn(2, 48, 3, 8, 8, dtype=torch.bfloat16)
    m_ti2v._apply_model(
        x_ti2v_b2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2,
        transformer_options={"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["tp", "tn"]},
    )
    assert _session_ratio(eng_ti2v.lib.begin_calls[-1]["opts"]) == 1.0

    # 6) Mutation M9c: removing `self._run_batch = batch` before `self._begin(xin[0:1], ctx[0:1])`
    #    leaves _run_batch at 1 (equivalent to reading sliced x_group.shape[0] inside _begin), so B=2 wrongly emits 0.80.
    src = textwrap.dedent(inspect.getsource(q_wan._QFWan22Base._apply_model))
    anchor = "self._run_batch = batch"
    assert anchor in src
    mut_src = src.replace(anchor, "pass", 1)
    ns = {}
    exec(compile(mut_src, "<mut_m9c>", "exec"), q_wan.__dict__, ns)
    m_mut, eng_mut = _make_wan_a14b(monkeypatch, image_to_video=False)
    m_mut.set_video_enhance(False)
    ns["_apply_model"](
        m_mut, x2, torch.tensor([1.0, 1.0]), c_crossattn=ctx2,
        transformer_options={"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["mp", "mn"]},
    )
    assert _session_ratio(eng_mut.lib.begin_calls[-1]["opts"]) == 0.80


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
