"""Pure-CPU unit, boundary, and mutation tests for QFQwenImageModel (Track D1 Phase 1-B):
  - qf_qwen_image_modelpatcher.py
  - configs/qwen-image/{qf_native.json, transformer/config.json}
"""
import ast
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
    pkg_name = "qf_native_d1_qi_testpkg"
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
qf_fh = importlib.import_module(f"{_PKG.__name__}.qf_file_hints")
q_qi = importlib.import_module(f"{_PKG.__name__}.qf_qwen_image_modelpatcher")
q_moss = importlib.import_module(f"{_PKG.__name__}.qf_moss_modelpatcher")
q_qi21 = importlib.import_module(f"{_PKG.__name__}.qf_qwenimage21_modelpatcher")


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


def _qwen_image_valid_tensors(prefix="", zero_cond_tensor=False, layered=False):
    out = {
        f"{prefix}img_in.weight": ("BF16", [3072, 64]),
        f"{prefix}txt_norm.weight": ("BF16", [3584]),
        f"{prefix}txt_in.weight": ("BF16", [3072, 3584]),
        f"{prefix}transformer_blocks.0.img_mod.1.weight": ("I8", [18432, 3072]),
        f"{prefix}transformer_blocks.0.txt_mod.1.weight": ("I8", [18432, 3072]),
        f"{prefix}transformer_blocks.0.attn.to_q.weight": ("I8", [3072, 3072]),
        f"{prefix}norm_out.linear.weight": ("BF16", [6144, 3072]),
        f"{prefix}proj_out.weight": ("BF16", [64, 3072]),
    }
    if zero_cond_tensor:
        out[f"{prefix}__index_timestep_zero__"] = ("BF16", [1])
    if layered:
        out[f"{prefix}time_text_embed.addition_t_embedding.weight"] = ("BF16", [2, 3072])
    return out


class _FakeLib:
    def __init__(self, *, support_step_refs=True):
        self.begin_calls = []
        self.step_calls = []
        self.step_refs_calls = []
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
        out_sess_ptr._obj.value = 0x2000 + len(self.begin_calls)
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

    def _qf_xfm_step_refs(self, session, rp_ptr):
        rp = rp_ptr._obj
        n = int(rp.num_refs)
        p = rp.base
        slots = [int(rp.image_slots[k]) for k in range(n)]
        ref_dims = [tuple(int(rp.ref_dims[k * 4 + j]) for j in range(4)) for k in range(n)]
        self.step_refs_calls.append({
            "dims": tuple(int(v) for v in p.dims),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "num_refs": n,
            "ref_dims": ref_dims,
            "image_slots": slots,
            "cfg_context_key": int(p.cfg_context_key),
        })
        return qfe.QF_OK


class _FakeEngine:
    def __init__(self, *, support_step_refs=True):
        self.lib = _FakeLib(support_step_refs=support_step_refs)
        self.xfm = ctypes.c_void_p(0xCAFE)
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


def _make_qi_model(monkeypatch, *, default_ref_method="index", zero_cond_t=False, use_additional_t_cond=False):
    eng = _FakeEngine(support_step_refs=True)
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    manifest = q_qi._load_qwen_image_manifest()
    cfg = q_qi._QwenImageSupported({
        "image_model": "qwen_image",
        "disable_unet_model_creation": True,
        "default_ref_method": default_ref_method,
        "zero_cond_t": zero_cond_t,
        "use_additional_t_cond": use_additional_t_cond,
        "_qf_manifest": manifest,
    })
    model = q_qi.QFQwenImageModel(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


# ── Manifest, File Hints Collision Safety, & Checkpoint Header Variants ───────


def test_manifest_config_and_published_names_no_collision():
    mf = q_qi._load_qwen_image_manifest()
    assert mf["family"] == "qwen-image"
    assert mf["ref_patch_size"] == 2
    assert mf["max_context_attn_biases"] == 16
    assert mf["max_context_attn_bias_len"] == 4096
    assert mf["sampling_settings"]["shift"] == pytest.approx(1.15)
    assert mf["memory_usage_factor"] == pytest.approx(1.8)

    cfg = json.loads((Path(_PLUGIN_DIR) / "configs" / "qwen-image" / "transformer" / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_layers"] == 60
    assert cfg["joint_attention_dim"] == 3584
    assert cfg["axes_dims_rope"] == [16, 56, 56]

    patterns = mf["file_hints"]["transformer1"]
    assert qf_fh.name_matches_hints("qwen-image-2512-int8-convrot.safetensors", patterns)
    assert qf_fh.name_matches_hints("qwen_image_edit_2511_a8w4.safetensors", patterns)
    assert qf_fh.name_matches_hints("qwen-image-layered-mixed.safetensors", patterns)

    # Zero collision with Nunchaku legacy files and Qwen-Image-2.1 published files
    pub = json.loads((Path(_TESTS_DIR) / "published_names.json").read_text(encoding="utf-8"))
    for repo_name in ("Nunchaku-Qwen-Image-2512", "Nunchaku-Qwen-Image-EDIT-2511", "Qwen-Image-2.1-4bit"):
        for fname in pub["repos"][repo_name]["files"]:
            assert not qf_fh.name_matches_hints(fname, patterns), f"file_hints collided with {repo_name}/{fname}"


def test_header_variant_detection_and_fail_closed(tmp_path):
    mf = q_qi._load_qwen_image_manifest()

    # T2I 2512 / Edit 2509
    p_2512 = _write_mini_safetensors(tmp_path / "qi_2512.safetensors", _qwen_image_valid_tensors())
    info = q_qi._require_qwen_image_checkpoint(str(p_2512), manifest=mf)
    assert info == {"default_ref_method": "index", "zero_cond_t": False, "use_additional_t_cond": False}

    # Edit 2511 via __index_timestep_zero__ tensor (with model.diffusion_model. prefix)
    p_2511_t = _write_mini_safetensors(
        tmp_path / "qi_2511_tensor.safetensors",
        _qwen_image_valid_tensors(prefix="model.diffusion_model.", zero_cond_tensor=True),
    )
    info = q_qi._require_qwen_image_checkpoint(str(p_2511_t), manifest=mf)
    assert info["default_ref_method"] == "index_timestep_zero"
    assert info["zero_cond_t"] is True

    # Edit 2511 via metadata.config.zero_cond_t = true (top-level & nested transformer)
    p_2511_m1 = _write_mini_safetensors(
        tmp_path / "qi_2511_meta1.safetensors",
        _qwen_image_valid_tensors(),
        metadata={"config": json.dumps({"zero_cond_t": True})},
    )
    assert q_qi._require_qwen_image_checkpoint(str(p_2511_m1), manifest=mf)["default_ref_method"] == "index_timestep_zero"

    p_2511_m2 = _write_mini_safetensors(
        tmp_path / "qi_2511_meta2.safetensors",
        _qwen_image_valid_tensors(),
        metadata={"config": json.dumps({"transformer": {"zero_cond_t": True}})},
    )
    assert q_qi._require_qwen_image_checkpoint(str(p_2511_m2), manifest=mf)["default_ref_method"] == "index_timestep_zero"

    # Layered via addition_t_embedding.weight (takes precedence over zero_cond_t -> negative_index)
    p_lay = _write_mini_safetensors(
        tmp_path / "qi_layered.safetensors",
        _qwen_image_valid_tensors(zero_cond_tensor=True, layered=True),
    )
    info_lay = q_qi._require_qwen_image_checkpoint(str(p_lay), manifest=mf)
    assert info_lay["default_ref_method"] == "negative_index"
    assert info_lay["use_additional_t_cond"] is True

    # Reject Qwen-Image-2.1 disguised as Qwen-Image 60L
    t_qi21 = _qwen_image_valid_tensors()
    t_qi21["txt_in.text_norm.weight"] = ("BF16", [4096])
    p_qi21 = _write_mini_safetensors(tmp_path / "qi_spoof_21.safetensors", t_qi21)
    with pytest.raises(RuntimeError, match="excluded variant"):
        q_qi._require_qwen_image_checkpoint(str(p_qi21), manifest=mf)

    # Reject missing required key & empty stub
    t_miss = _qwen_image_valid_tensors()
    t_miss.pop("txt_norm.weight")
    p_miss = _write_mini_safetensors(tmp_path / "qi_miss.safetensors", t_miss)
    with pytest.raises(RuntimeError, match="missing required"):
        q_qi._require_qwen_image_checkpoint(str(p_miss), manifest=mf)

    p_empty = tmp_path / "qi_empty.safetensors"
    p_empty.write_bytes(b"\0" * 16)
    with pytest.raises(RuntimeError, match="header could not be read"):
        q_qi._require_qwen_image_checkpoint(str(p_empty), manifest=mf)

    # matches() strict separation from Qwen-Image-2.1
    assert q_qi.matches("QwenImagePipeline")
    assert q_qi.matches("QwenImageEditPipeline")
    assert q_qi.matches("QwenImageLayeredPipeline")
    assert q_qi.matches("", "QwenImageTransformer2DModel")
    assert not q_qi.matches("QwenImage21Pipeline")
    assert not q_qi.matches("", "QwenImage21Transformer2DModel")


# ── P03: attention_mask & context_attention_bias Full Boundary Suite ──────────


def test_p03_attention_mask_conversion_skip_and_fail_closed(monkeypatch):
    model, eng = _make_qi_model(monkeypatch)
    x_bf = torch.randn(1, 16, 1, 8, 8, dtype=torch.bfloat16)
    x_fp16 = torch.randn(1, 16, 1, 8, 8, dtype=torch.float16)
    ctx = torch.randn(1, 6, 3584, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    t_opts = {"sample_sigmas": sigmas, "uuids": ["pos"]}

    # 1) Bool mask with masked tail -> exact (mask.to(bf16) - 1.0) * finfo(bf16).max
    mask_bool = torch.tensor([[True, True, True, False, False, False]], dtype=torch.bool)
    conds = model.extra_conds(cross_attn=ctx, attention_mask=mask_bool, noise=x_bf)
    assert "attention_mask" in conds
    model._apply_model(x_bf, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_bool, transformer_options=t_opts)
    biases = eng.lib.begin_calls[-1]["opts"]["context_attention_biases"]
    assert len(biases) == 1
    assert biases[0]["cfg_context_key"] == 1
    expected_neg_bf16 = -float(torch.finfo(torch.bfloat16).max)
    assert biases[0]["bias"][:3] == [0.0, 0.0, 0.0]
    assert biases[0]["bias"][3:] == [pytest.approx(expected_neg_bf16)] * 3

    # 2) Integer {0, 1} mask with fp16 noise -> uses finfo(fp16).max
    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    mask_int = torch.tensor([[1, 1, 0, 0, 1, 0]], dtype=torch.int64)
    model._apply_model(x_fp16, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_int, transformer_options=t_opts)
    expected_neg_fp16 = -float(torch.finfo(torch.float16).max)
    assert eng.lib.begin_calls[-1]["opts"]["context_attention_biases"][0]["bias"] == [
        0.0, 0.0, pytest.approx(expected_neg_fp16), pytest.approx(expected_neg_fp16), 0.0, pytest.approx(expected_neg_fp16)
    ]

    # 3) All-1 bool/int mask and all-0 float mask -> omitted (no context_attention_biases emitted)
    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    mask_all1 = torch.ones((1, 6), dtype=torch.int64)
    conds_all1 = model.extra_conds(cross_attn=ctx, attention_mask=mask_all1, noise=x_bf)
    assert "attention_mask" not in conds_all1
    model._apply_model(x_bf, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_all1, transformer_options=t_opts)
    assert "context_attention_biases" not in eng.lib.begin_calls[-1]["opts"]

    model._qf.end_session_if_open()
    model._qf_needs_begin = True
    mask_all0_f = torch.zeros((1, 6), dtype=torch.float32)
    model._apply_model(x_bf, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_all0_f, transformer_options=t_opts)
    assert "context_attention_biases" not in eng.lib.begin_calls[-1]["opts"]

    # 4) Float -inf saturates ONLY original -inf to -finfo(bias_dtype).max; bias_changed reopens session
    mask_neginf = torch.tensor([[0.0, -1.5, float("-inf"), 0.0, float("-inf"), 0.0]], dtype=torch.float64)
    prev_begins = len(eng.lib.begin_calls)
    model._apply_model(x_bf, torch.tensor([0.5]), c_crossattn=ctx, attention_mask=mask_neginf, transformer_options=t_opts)
    assert len(eng.lib.begin_calls) == prev_begins + 1
    assert eng.lib.begin_calls[-1]["opts"]["context_attention_biases"][0]["bias"] == [
        0.0, pytest.approx(-1.5), pytest.approx(expected_neg_bf16), 0.0, pytest.approx(expected_neg_bf16), 0.0
    ]

    # 5) Negative controls: ALL MUST FAIL-CLOSED
    # 5a) Dual-param conflict: attention_mask + context_attention_bias simultaneously
    good_bias = torch.tensor([[0.0, 0.0, -5.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="cannot both be provided"):
        model.extra_conds(cross_attn=ctx, attention_mask=mask_bool, context_attention_bias=good_bias, noise=x_bf)
    with pytest.raises(RuntimeError, match="cannot both be provided"):
        model._apply_model(
            x_bf, torch.tensor([1.0]), c_crossattn=ctx, attention_mask=mask_bool,
            context_attention_bias=good_bias, transformer_options=t_opts,
        )

    # 5b) float64 finite overflow (-1e300 / +1e300) MUST NOT be washed to -inf
    mask_f64_huge_neg = torch.tensor([[0.0, -1e300, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="exceeding float32 range"):
        model.extra_conds(cross_attn=ctx, attention_mask=mask_f64_huge_neg, noise=x_bf)
    mask_f64_huge_pos = torch.tensor([[0.0, 1e300, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(RuntimeError, match="exceeding float32 range"):
        model.extra_conds(cross_attn=ctx, attention_mask=mask_f64_huge_pos, noise=x_bf)

    # 5c) NaN and +inf rejected in float32 & float64
    for bad_val in (float("nan"), float("inf")):
        for dt in (torch.float32, torch.float64):
            m_bad = torch.tensor([[0.0, bad_val, 0.0, 0.0, 0.0, 0.0]], dtype=dt)
            with pytest.raises(RuntimeError, match="NaN or \\+inf"):
                model.extra_conds(cross_attn=ctx, attention_mask=m_bad, noise=x_bf)

    # 5d) Integer value outside {0, 1} (e.g. 2 or -1)
    for bad_int in (2, -1):
        m_int_bad = torch.tensor([[1, bad_int, 1, 1, 1, 1]], dtype=torch.int64)
        with pytest.raises(RuntimeError, match="strictly 0 or 1"):
            model.extra_conds(cross_attn=ctx, attention_mask=m_int_bad, noise=x_bf)

    # 5e) Length > 4096 rejected
    ctx_4097 = torch.randn(1, 4097, 3584, dtype=torch.bfloat16)
    m_4097 = torch.ones((1, 4097), dtype=torch.bool)
    m_4097[0, -1] = False
    with pytest.raises(RuntimeError, match="out of range"):
        model.extra_conds(cross_attn=ctx_4097, attention_mask=m_4097, noise=x_bf)

    # 5f) 3D and 4D attention_mask rejected
    with pytest.raises(RuntimeError, match="1-D or 2-D"):
        model.extra_conds(cross_attn=ctx, attention_mask=torch.ones(1, 1, 6), noise=x_bf)
    with pytest.raises(RuntimeError, match="1-D or 2-D"):
        model.extra_conds(cross_attn=ctx, attention_mask=torch.ones(1, 1, 1, 6), noise=x_bf)

    # 5g) Zero-regression checks on sibling models: MOSS ignores attention_mask, QI21 rejects it
    assert "attention_mask" not in q_moss.QFMossImageModel._ENGINE_IGNORED_COND_KEYS
    assert "attention_mask" in q_qi21.QFQwenImage21Model._ENGINE_IGNORED_COND_KEYS


def test_p04_mutation_m_p2_float64_order_and_patch_size():
    # M-P2a: demonstrate that naive cast-to-f32-before-check would wash -1e300 to -inf and pass,
    # whereas production _attention_mask_row_to_bias_and_digest catches it BEFORE casting.
    bad_f64 = torch.tensor([[0.0, -1e300, 0.0]], dtype=torch.float64)
    naive_f32 = bad_f64.to(torch.float32)
    assert bool(torch.isneginf(naive_f32[0, 1]).item())  # mutated order WOULD turn -1e300 into -inf!
    with pytest.raises(RuntimeError, match="exceeding float32 range"):
        q_qi._attention_mask_row_to_bias_and_digest(bad_f64, 0, 3, 4096, torch.bfloat16)


# ── All Modes (T2I, Edit 2509/2511, Layered, Offset, Odd H/W, 5D refs_speedup) ─


def test_modes_layered_5d_refs_speedup_and_ignored_conds(monkeypatch):
    # Layered model: T = layers + 1 = 5, additional_t_cond in {0, 1}
    model, eng = _make_qi_model(
        monkeypatch,
        default_ref_method="negative_index",
        use_additional_t_cond=True,
    )
    assert model.default_ref_method == "negative_index"
    assert model.use_additional_t_cond is True
    assert model._SUPPORTS_COND_SELECT is True
    assert model._ref_patch_size == 2

    x_lay = torch.randn(1, 16, 5, 15, 17, dtype=torch.bfloat16)  # T=5, odd 15x17
    ctx = torch.randn(1, 8, 3584, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    t_opts = {"sample_sigmas": sigmas}

    conds = model.extra_conds(cross_attn=ctx, additional_t_cond=1, noise=x_lay)
    assert conds["additional_t_cond"].cond == 1
    out = model._apply_model(x_lay, torch.tensor([1.0]), c_crossattn=ctx, additional_t_cond=1, transformer_options=t_opts)
    assert tuple(out.shape) == (1, 16, 5, 15, 17)
    assert eng.lib.begin_calls[-1]["width"] == 17 * 8
    assert eng.lib.begin_calls[-1]["height"] == 15 * 8
    assert eng.lib.begin_calls[-1]["opts"]["additional_t_cond"] == 1
    assert eng.lib.step_calls[-1]["dims"] == (1, 16, 5, 15, 17)

    # Switching additional_t_cond 1 -> 0 reopens session
    prev_b = len(eng.lib.begin_calls)
    model._apply_model(x_lay, torch.tensor([0.5]), c_crossattn=ctx, additional_t_cond=0, transformer_options=t_opts)
    assert len(eng.lib.begin_calls) == prev_b + 1
    assert eng.lib.begin_calls[-1]["opts"]["additional_t_cond"] == 0

    # Non-Layered model rejects additional_t_cond=1 and invalid values
    model_t2i, eng_t2i = _make_qi_model(monkeypatch, default_ref_method="index", use_additional_t_cond=False)
    with pytest.raises(RuntimeError, match="Layered checkpoint"):
        model_t2i.extra_conds(cross_attn=ctx, additional_t_cond=1, noise=x_lay[:, :, :1])
    for bad_atc in (2, -1, True):
        with pytest.raises(RuntimeError, match="additional_t_cond"):
            model_t2i.extra_conds(cross_attn=ctx, additional_t_cond=bad_atc, noise=x_lay[:, :, :1])

    # Valid & invalid ref_latents_method
    for valid_m in ("index", "index_timestep_zero", "negative_index", "offset"):
        c_m = model_t2i.extra_conds(cross_attn=ctx, reference_latents_method=valid_m, noise=x_lay[:, :, :1])
        assert c_m["ref_latents_method"].cond == valid_m
    for bad_m in ("index_timestep_zero_isolated", "bogus"):
        with pytest.raises(RuntimeError, match="unsupported reference_latents_method"):
            model_t2i.extra_conds(cross_attn=ctx, reference_latents_method=bad_m, noise=x_lay[:, :, :1])

    # 5D [B, 16, 1, 15, 17] ref latent + provenance + wrap_provenance_cond_list + ref_patch_size=2
    ref_5d = torch.randn(1, 16, 1, 15, 17, dtype=torch.bfloat16)
    ref_5d_bad_t = torch.randn(1, 16, 2, 15, 17, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="temporal dim T=2 must be 1"):
        model_t2i.extra_conds(cross_attn=ctx, reference_latents=[ref_5d_bad_t], noise=x_lay[:, :, :1])

    # Extra shapes: odd 15x17 -> ceil(15/2) * ceil(17/2) = 8 * 9 = 72 (not 15*17=255)
    shapes = model_t2i.extra_conds_shapes(reference_latents=[ref_5d])
    assert shapes["ref_latents"] == [1, 16, 72]

    # Provenance propagation & 4D Wan21 normalization without 4D->5D broadcast corruption
    ref_4d = torch.randn(1, 16, 15, 17, dtype=torch.bfloat16)
    conds_edit = model_t2i.extra_conds(cross_attn=ctx, reference_latents=[ref_5d, ref_4d], noise=x_lay[:, :, :1])
    proc_refs = conds_edit["ref_latents"].cond
    assert [tuple(r.shape) for r in proc_refs] == [(1, 16, 15, 17), (1, 16, 15, 17)]
    assert tuple(model_t2i.process_latent_out(ref_4d).shape) == (1, 16, 15, 17)

    # refs_speedup spy: passes ref_patch_size=2 and 4D squeezed _begin_ref_latents
    captured = {}

    def _spy_build_step_ref_session_opts(cp_opts, ref_latents, **kwargs):
        captured["cp_opts"] = cp_opts
        captured["ref_latents"] = ref_latents
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr(qf_cs, "build_step_ref_session_opts", _spy_build_step_ref_session_opts)
    model_t2i.set_refs_speedup(True)
    x_4d = torch.randn(1, 16, 15, 17, dtype=torch.bfloat16)
    model_t2i._apply_model(
        x_4d, torch.tensor([1.0]), c_crossattn=ctx, ref_latents=[ref_5d],
        transformer_options=t_opts,
    )
    assert captured["kwargs"].get("ref_patch_size") == 2
    assert [tuple(r.shape) for r in captured["ref_latents"]] == [(1, 16, 15, 17)]
    assert eng_t2i.lib.step_refs_calls[-1]["ref_dims"] == [(1, 16, 15, 17)]
    assert eng_t2i.lib.step_refs_calls[-1]["image_slots"] == [0]

    # Refusal of ignored conds
    for bad_key in ("cross_attn_controlnet", "noise_concat", "concat_latent_image", "concat_mask", "hooks"):
        with pytest.raises(RuntimeError, match=bad_key):
            model_t2i.extra_conds(cross_attn=ctx, noise=x_4d, **{bad_key: torch.zeros(1)})


# ── P07: Hygiene, OpSec Tier-1/2/3, R1/R2 & Substrate Verification ────────────


def test_p07_hygiene_opsec_r1_r2_and_substrate_clean(tmp_path):
    sys.path.insert(0, _TESTS_DIR)
    nhv = importlib.import_module("no_hardcoded_values_test")
    subref = importlib.import_module("substrate_reference_test")
    bt = importlib.import_module("_banned_terms")
    opsec = importlib.import_module("public_opsec_ip_hygiene_test")

    found = {rel for rel, _name, _line in nhv.named_constants()}
    assert "qf_qwen_image_modelpatcher.py" not in found
    assert not [h for h in nhv.written_down_factors() if "qf_qwen_image_modelpatcher.py" in h]
    assert not [d for d in subref.dangling(_PLUGIN_DIR) if "qf_qwen_image_modelpatcher.py" in d]

    # Mutation check: planting -1e4 or a module constant is caught by nhv
    assert nhv._big(ast.parse("-10000.0").body[0].value)
    assert nhv._numeric(ast.parse("_MAX_LEN = 4096").body[0].value)

    new_files = [
        "qf_qwen_image_modelpatcher.py",
        "configs/qwen-image/qf_native.json",
        "configs/qwen-image/transformer/config.json",
        "tests/qwen_image_modelpatcher_test.py",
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


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
