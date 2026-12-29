"""Pure-CPU unit, contract, and mutation tests for FIBO 2.0 ComfyUI modules:
  - qf_fibo2_modelpatcher.py
  - configs/fibo2/{qf_native.json, transformer/config.json}
  - example_workflows/QuantFunc-Fibo2-{t2i,edit-turbo,edit-multi-reference}.json
"""
import ast
import ctypes
import fnmatch
import importlib
import json
import math
import os
from pathlib import Path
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
    pkg_name = "qf_native_d4_fibo2_testpkg"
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
q_fibo2 = importlib.import_module(f"{_PKG.__name__}.qf_fibo2_modelpatcher")


def _write_safetensors_with_payloads(path, tensors, metadata=None, payloads=None):
    """Write a minimal safetensors file with optional real byte payloads for sidecar tensors."""
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payloads = payloads or {}
    body = bytearray()
    for name, (dtype, shape) in tensors.items():
        if name in payloads:
            raw = payloads[name]
            start = len(body)
            body.extend(raw)
            end = len(body)
        else:
            start = len(body)
            end = len(body)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(body)
    return path


def _fibo2_repacked_tensors(prefix="", include_attn_configs=True, include_comfy_quant=False):
    out = {
        f"{prefix}perceiver.latent_queries": ("BF16", [512, 3584]),
        f"{prefix}x_embedder.weight": ("BF16", [3584, 128]),
        f"{prefix}t_embedder.mlp.0.weight": ("BF16", [1024, 256]),
        f"{prefix}layers.0.attention.qkv.weight": ("I8", [10752, 3584]),
        f"{prefix}layers.0.feed_forward.w13.weight": ("I8", [19456, 3584]),
        f"{prefix}layers.0.feed_forward.w2.weight": ("I8", [3584, 9728]),
        f"{prefix}final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    payloads = {}
    if include_comfy_quant:
        cq_bytes = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")
        out[f"{prefix}layers.0.attention.qkv.comfy_quant"] = ("U8", [len(cq_bytes)])
        payloads[f"{prefix}layers.0.attention.qkv.comfy_quant"] = cq_bytes
    if include_attn_configs:
        cfg_bytes = json.dumps({"precision": "int8", "block_size": 64}).encode("utf-8")
        for idx in range(40):
            key = f"{prefix}layers.{idx}.attention.comfy_attention.config"
            out[key] = ("U8", [len(cfg_bytes)])
            payloads[key] = cfg_bytes
    return out, payloads


class _MockFibo2Lib:
    """Pure-CPU mock v0.0.27 native engine library for QFFibo2Model tests."""

    def __init__(self, *, version=b"0.0.27", arch_code=89):
        self._version = version
        self._arch_code = arch_code
        self._next_sid = 100
        self.sessions = []
        self.steps = []
        self.step_refs = []
        self.ended_sessions = []
        self._last_err = b""

    def qf_version(self):
        return self._version

    def qf_last_error(self):
        return self._last_err

    def qf_device_query_caps(self, dev_idx, caps_ptr):
        caps = caps_ptr._obj
        caps.arch_code = int(self._arch_code)
        return qfe.QF_OK

    def qf_xfm_session_begin(self, xfm, params_ptr, out_session_ptr):
        p = params_ptr._obj
        opts = json.loads(p.options_json.decode("utf-8")) if p.options_json else {}
        self._next_sid += 1
        sid = self._next_sid
        out_session_ptr._obj.value = sid
        self.sessions.append({
            "sid": sid,
            "width": int(p.width),
            "height": int(p.height),
            "num_steps": int(p.num_steps),
            "max_context_dims": [int(p.max_context_dims[i]) for i in range(3)],
            "cond_dtype": int(p.cond_dtype),
            "options": opts,
        })
        return qfe.QF_OK

    def qf_xfm_session_end(self, session):
        self.ended_sessions.append(int(session.value))
        return qfe.QF_OK

    def qf_xfm_step(self, session, params_ptr):
        p = params_ptr._obj
        self.steps.append({
            "sid": int(session.value),
            "dims": [int(p.dims[i]) for i in range(4)],
            "dtype": int(p.dtype),
            "sigma": float(p.sigma),
            "step_index": int(p.step_index),
            "total_steps": int(p.total_steps),
            "context_dims": [int(p.context_dims[i]) for i in range(3)],
            "context_dtype": int(p.context_dtype),
            "cfg_context_key": int(p.cfg_context_key),
        })
        return qfe.QF_OK

    def qf_xfm_step_refs(self, session, params_ptr):
        rp = params_ptr._obj
        p = rp.base
        n = int(rp.num_refs)
        ref_dims = [[int(rp.ref_dims[k * 4 + j]) for j in range(4)] for k in range(n)]
        slots = [int(rp.image_slots[k]) for k in range(n)]
        self.step_refs.append({
            "sid": int(session.value),
            "dims": [int(p.dims[i]) for i in range(4)],
            "dtype": int(p.dtype),
            "sigma": float(p.sigma),
            "step_index": int(p.step_index),
            "total_steps": int(p.total_steps),
            "context_dims": [int(p.context_dims[i]) for i in range(3)],
            "context_dtype": int(p.context_dtype),
            "cfg_context_key": int(p.cfg_context_key),
            "num_refs": n,
            "ref_dims": ref_dims,
            "image_slots": slots,
        })
        return qfe.QF_OK


class _MockQFEngine:
    def __init__(self, lib):
        self.lib = lib
        self.xfm = ctypes.c_void_p(0xF1B02)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.device_id = 0

    def end_session_if_open(self):
        if self.current_session is not None:
            self.lib.qf_xfm_session_end(self.current_session)
            self.current_session = None
            return True, True
        return False, True


def _make_fibo2_model(lib=None):
    lib = lib or _MockFibo2Lib()
    manifest = q_fibo2._load_fibo2_manifest()
    cfg_doc = q_fibo2._load_fibo2_transformer_config()
    unet_cfg = {
        "image_model": "fibo2",
        "in_channels": int(cfg_doc["in_channels"]),
        "out_channels": int(cfg_doc["out_channels"]),
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
        "_qf_transformer_config": cfg_doc,
    }
    mc = q_fibo2._Fibo2Supported(unet_cfg)
    qfmp.ensure_model_config_attrs(mc)
    eng = _MockQFEngine(lib)
    model = q_fibo2.QFFibo2Model(mc, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, lib


# ── Configs, Manifest & Sampling Shift Parity ────────────────────────────────


def test_fibo2_configs_and_sampling_shift():
    manifest = q_fibo2._load_fibo2_manifest()
    cfg = q_fibo2._load_fibo2_transformer_config()

    assert manifest["family"] == "fibo2"
    assert manifest["min_engine_version"] == "0.0.27"
    assert manifest["convrot_groupsize"] == 256
    assert manifest["sampling_settings"] == {"shift": 1.15}
    assert manifest["memory_usage_factor"] == pytest.approx(17.0)
    hints = manifest["file_hints"]["transformer1"]
    assert len(hints) == 18
    assert any(fnmatch.fnmatch("fibo2_dev_int8_convrot.safetensors", pat) for pat in hints)
    assert any(fnmatch.fnmatch("fibo-2.0_edit_turbo_quantfunc.safetensors", pat) for pat in hints)
    assert any(fnmatch.fnmatch("fibo_2_dev_nvfp4.safetensors", pat) for pat in hints)

    assert cfg["_class_name"] == "BriaFibo2Transformer2DModel"
    assert cfg["in_channels"] == 128
    assert cfg["dim"] == 3584
    assert cfg["n_heads"] == 28
    assert cfg["head_dim"] == 128
    assert cfg["n_layers"] == 44
    assert cfg["n_refiner_layers"] == 2
    assert cfg["perceiver_layers"] == 2
    assert cfg["injection_layers"] == [6, 14, 22, 30, 38]
    assert cfg["cap_feat_dim"] == 7680
    assert cfg["max_gist_tokens"] == 512
    assert cfg["ffn_dim"] == 9728

    model, _ = _make_fibo2_model()
    assert model._SUPPORTS_COND_SELECT is True
    # ModelSamplingFlux(shift=1.15): at t = 1 - exp(1.15)/(9 + exp(1.15)), sigma == 0.9 exactly.
    text_images_start = math.exp(1.15) / (9.0 + math.exp(1.15))
    t_switch = 1.0 - text_images_start
    sigma_val = float(model.model_sampling.sigma(torch.tensor(t_switch, dtype=torch.float64)).item())
    assert sigma_val == pytest.approx(0.9, abs=1e-6)


def test_matches_positive_and_negative():
    assert q_fibo2.matches("Fibo2Pipeline")
    assert q_fibo2.matches("BriaFibo2Pipeline")
    assert q_fibo2.matches("QuantFuncFibo2Pipeline")
    assert q_fibo2.matches("", "BriaFibo2Transformer2DModel")
    assert q_fibo2.matches("", "QuantFuncFibo2Transformer")
    assert q_fibo2.matches("", "Fibo2")
    assert not q_fibo2.matches("Flux2Pipeline", "Flux2Transformer2DModel")
    assert not q_fibo2.matches("MOSSImagePipeline", "MossImageTransformer2DModel")
    assert not q_fibo2.matches("ZImagePipeline", "ZImageTransformer2DModel")


# ── Checkpoint Preflight & convrot_groupsize Alignment ───────────────────────


def test_preflight_valid_repacked_and_omitted_convrot_groupsize(tmp_path):
    tensors, payloads = _fibo2_repacked_tensors(include_attn_configs=True, include_comfy_quant=True)
    p1 = _write_safetensors_with_payloads(tmp_path / "fibo2_dev_int8_convrot.safetensors", tensors, payloads=payloads)
    _, info = q_fibo2._require_fibo2_checkpoint(str(p1), latent_channels=128)
    assert info["dim"] == 3584
    assert info["attn_config_count"] == 40

    # Omitting convrot_groupsize when convrot=True must default to 256 and pass (Engine parity).
    tensors2, payloads2 = _fibo2_repacked_tensors(include_attn_configs=False, include_comfy_quant=False)
    qmeta_omitted = json.dumps({"layers": {"layers.0.attention.qkv": {"format": "int8_tensorwise", "convrot": True}}})
    p2 = _write_safetensors_with_payloads(
        tmp_path / "fibo2_omitted_gs.safetensors",
        tensors2,
        metadata={"_quantization_metadata": qmeta_omitted},
        payloads=payloads2,
    )
    q_fibo2._require_fibo2_checkpoint(str(p2), latent_channels=128)

    # Same for .comfy_quant sidecar omitting convrot_groupsize.
    cq_omitted = json.dumps({"format": "int8_tensorwise", "convrot": True}).encode("utf-8")
    tensors3 = dict(tensors2)
    tensors3["layers.0.attention.qkv.comfy_quant"] = ("U8", [len(cq_omitted)])
    p3 = _write_safetensors_with_payloads(
        tmp_path / "fibo2_omitted_gs_cq.safetensors",
        tensors3,
        payloads={"layers.0.attention.qkv.comfy_quant": cq_omitted},
    )
    q_fibo2._require_fibo2_checkpoint(str(p3), latent_channels=128)


@pytest.mark.parametrize("bad_gs", [64, True, False, None, 0, "256", 128])
def test_preflight_rejects_invalid_convrot_groupsize(tmp_path, bad_gs):
    tensors, _ = _fibo2_repacked_tensors(include_attn_configs=False, include_comfy_quant=False)
    qmeta = json.dumps({
        "layers": {
            "layers.0.attention.qkv": {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": bad_gs,
            }
        }
    })
    p = _write_safetensors_with_payloads(
        tmp_path / f"fibo2_bad_gs_{type(bad_gs).__name__}.safetensors",
        tensors,
        metadata={"_quantization_metadata": qmeta},
    )
    with pytest.raises(ValueError, match="convrot_groupsize") as exc_info:
        q_fibo2._require_fibo2_checkpoint(str(p), latent_channels=128)
    # Rejection message must never leak internal tokens.
    msg_low = str(exc_info.value).lower()
    assert bytes.fromhex("77346138").decode("ascii") not in msg_low


def test_preflight_rejects_malformed_attn_config_dense_fp8_lora_and_foreign(tmp_path):
    # 1. Malformed comfy_attention.config (bad JSON)
    tensors, _ = _fibo2_repacked_tensors(include_attn_configs=False, include_comfy_quant=True)
    bad_json = b"{not valid json"
    tensors["layers.0.attention.comfy_attention.config"] = ("U8", [len(bad_json)])
    p_bad_json = _write_safetensors_with_payloads(
        tmp_path / "bad_attn_json.safetensors",
        tensors,
        payloads={
            "layers.0.attention.qkv.comfy_quant": json.dumps(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            ).encode("utf-8"),
            "layers.0.attention.comfy_attention.config": bad_json,
        },
    )
    with pytest.raises(ValueError, match="comfy_attention.config"):
        q_fibo2._require_fibo2_checkpoint(str(p_bad_json), latent_channels=128)

    # 2. Malformed comfy_attention.config (non-U8 dtype)
    tensors_dt, payloads_dt = _fibo2_repacked_tensors(include_attn_configs=False, include_comfy_quant=True)
    tensors_dt["layers.0.attention.comfy_attention.config"] = ("I8", [4])
    payloads_dt["layers.0.attention.comfy_attention.config"] = b"{  }"
    p_bad_dt = _write_safetensors_with_payloads(tmp_path / "bad_attn_dt.safetensors", tensors_dt, payloads=payloads_dt)
    with pytest.raises(ValueError, match="dtype"):
        q_fibo2._require_fibo2_checkpoint(str(p_bad_dt), latent_channels=128)

    # 3. Unquantized/dense BF16 checkpoint rejected in ComfyUI plugin
    dense_tensors = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "layers.0.attention.qkv.weight": ("BF16", [10752, 3584]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_dense = _write_safetensors_with_payloads(tmp_path / "dense_bf16.safetensors", dense_tensors)
    with pytest.raises(ValueError, match="unquantized/dense"):
        q_fibo2._require_fibo2_checkpoint(str(p_dense), latent_channels=128)

    # 4. FP8 weight rejected
    fp8_tensors = dict(dense_tensors)
    fp8_tensors["layers.0.attention.qkv.weight"] = ("F8_E4M3", [10752, 3584])
    p_fp8 = _write_safetensors_with_payloads(tmp_path / "fp8.safetensors", fp8_tensors)
    with pytest.raises(ValueError, match="FP8"):
        q_fibo2._require_fibo2_checkpoint(str(p_fp8), latent_channels=128)

    # 5. LoRA rejected
    lora_tensors = {"diffusion_model.layers.0.attention.qkv.lora_up.weight": ("BF16", [10752, 16])}
    p_lora = _write_safetensors_with_payloads(tmp_path / "lora.safetensors", lora_tensors)
    with pytest.raises(ValueError, match="LoRA"):
        q_fibo2._require_fibo2_checkpoint(str(p_lora), latent_channels=128)

    # 6. Foreign architecture (Z-Image) rejected
    zimg_tensors = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "cap_pad_token": ("BF16", [1, 3840]),
        "layers.0.attention.qkv.weight": ("I8", [10752, 3584]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_foreign = _write_safetensors_with_payloads(tmp_path / "foreign.safetensors", zimg_tensors)
    with pytest.raises(RuntimeError, match="incompatible architecture"):
        q_fibo2._require_fibo2_checkpoint(str(p_foreign), latent_channels=128)

    # 7. Wrong channel count in x_embedder rejected
    bad_ch, payloads_ch = _fibo2_repacked_tensors(include_attn_configs=False, include_comfy_quant=True)
    bad_ch["x_embedder.weight"] = ("BF16", [3584, 64])
    p_ch = _write_safetensors_with_payloads(tmp_path / "bad_ch.safetensors", bad_ch, payloads=payloads_ch)
    with pytest.raises(RuntimeError, match="x_embedder.weight input dim"):
        q_fibo2._require_fibo2_checkpoint(str(p_ch), latent_channels=128)


# ── QFFibo2Model Contract, Provenance, SM75 FP16 & Session Reopen ────────────


def test_extra_conds_provenance_and_negative_controls(monkeypatch):
    model, lib = _make_fibo2_model()
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: lib)

    raw_ref = torch.randn(1, 128, 4, 4, dtype=torch.float32)
    pixels = torch.rand(1, 64, 64, 3, dtype=torch.float32)
    assert qf_cs.register_latent_provenance(raw_ref, pixels)

    ctx = torch.randn(1, 32, 46080, dtype=torch.bfloat16)
    noise = torch.randn(1, 128, 4, 4, dtype=torch.float32)
    out = model.extra_conds(cross_attn=ctx, reference_latents=[raw_ref], noise=noise)
    assert "c_crossattn" in out
    assert "ref_latents" in out
    proc_ref = out["ref_latents"].cond[0]
    assert qf_cs.lookup_latent_provenance(proc_ref) is not None

    # Refused conditioning keys
    for bad_key in (
        "reference_latents_method",
        "context_attention_bias",
        "attention_mask",
        "pooled_output",
        "cross_attn_controlnet",
        "noise_concat",
        "concat_latent_image",
        "concat_mask",
        "hooks",
    ):
        with pytest.raises(RuntimeError, match=bad_key):
            model.extra_conds(cross_attn=ctx, noise=noise, **{bad_key: "x"})

    # >16 reference latents rejected
    with pytest.raises(RuntimeError, match="at most 16"):
        model.extra_conds(cross_attn=ctx, reference_latents=[raw_ref] * 17, noise=noise)

    # Wrong reference channels rejected
    with pytest.raises(RuntimeError, match="channels"):
        model.extra_conds(cross_attn=ctx, reference_latents=[torch.randn(1, 64, 4, 4)], noise=noise)

    # Wrong cross_attn feature dim rejected
    with pytest.raises(RuntimeError, match="feature dim"):
        model.extra_conds(cross_attn=torch.randn(1, 16, 4096), noise=noise)


def test_rope_options_shift_t_fail_closed_and_valid():
    model, lib = _make_fibo2_model()
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 16, 46080, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)

    # shift_t != 0 must fail closed
    for bad_st in (1.0, -0.5):
        with pytest.raises(RuntimeError, match="shift_t"):
            model._apply_model(
                x,
                torch.tensor([1.0]),
                c_crossattn=ctx,
                transformer_options={"sample_sigmas": sigmas, "rope_options": {"shift_t": bad_st}},
            )

    # Valid rope_options with scale_x=0.0, shift_x=3.5, shift_t=0.0 passes
    model._apply_model(
        x,
        torch.tensor([1.0]),
        c_crossattn=ctx,
        transformer_options={
            "sample_sigmas": sigmas,
            "rope_options": {"scale_x": 0.0, "shift_x": 3.5, "scale_y": 0.5, "shift_t": 0.0},
        },
    )
    assert lib.sessions[-1]["options"]["rope_options"] == {
        "scale_x": 0.0,
        "shift_x": 3.5,
        "scale_y": 0.5,
        "shift_t": 0.0,
    }


def test_apply_model_refuses_all_zero_initial_latent_control_concat_and_old_engine():
    model, _ = _make_fibo2_model()
    ctx = torch.randn(1, 16, 46080, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)

    # Initial all-zero latent must fail closed before engine step
    zeros = torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="ALL ZEROS"):
        model._apply_model(zeros, torch.tensor([1.0]), c_crossattn=ctx, transformer_options={"sample_sigmas": sigmas})

    # ControlNet & c_concat refused
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="ControlNet"):
        model._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx, control=object(), transformer_options={"sample_sigmas": sigmas}
        )
    with pytest.raises(RuntimeError, match="c_concat"):
        model._apply_model(
            x, torch.tensor([1.0]), c_crossattn=ctx, c_concat=x, transformer_options={"sample_sigmas": sigmas}
        )

    # Engine < 0.0.27 rejected
    old_lib = _MockFibo2Lib(version=b"0.0.26")
    old_model, _ = _make_fibo2_model(old_lib)
    with pytest.raises(RuntimeError, match="0.0.27"):
        old_model._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, transformer_options={"sample_sigmas": sigmas})


def test_sm75_fp16_auto_cast_and_cond_dtype():
    # arch_code=75 -> SM75 -> FP16 across x/ctx/refs/_out and cond_dtype == QF_DTYPE_FP16
    sm75_lib = _MockFibo2Lib(version=b"0.0.27", arch_code=75)
    model, _ = _make_fibo2_model(sm75_lib)
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 20, 46080, dtype=torch.bfloat16)
    ref = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)

    assert model._step_input_dtype(x) is torch.float16
    model._apply_model(
        x,
        torch.tensor([1.0]),
        c_crossattn=ctx,
        ref_latents=[ref],
        transformer_options={"sample_sigmas": sigmas},
    )
    assert sm75_lib.sessions[-1]["cond_dtype"] == qfe.QF_DTYPE_FP16
    assert sm75_lib.step_refs[-1]["dtype"] == qfe.QF_DTYPE_FP16
    assert sm75_lib.step_refs[-1]["context_dtype"] == qfe.QF_DTYPE_FP16
    assert sm75_lib.step_refs[-1]["image_slots"] == [0]
    assert model._out.dtype == torch.float16

    # Native BF16 GPU (arch_code=89) -> BF16
    sm89_lib = _MockFibo2Lib(version=b"0.0.27", arch_code=89)
    model89, _ = _make_fibo2_model(sm89_lib)
    assert model89._step_input_dtype(x) is torch.bfloat16


def test_text_render_variable_length_context_session_reopen_preserves_state():
    model, lib = _make_fibo2_model()
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx_short = torch.randn(1, 64, 46080, dtype=torch.bfloat16)
    ctx_long = torch.randn(1, 192, 46080, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.9, 0.45, 0.0], dtype=torch.float32)

    # Step 0 (sigma=1.0): shorter base caption (no text_render images)
    model._apply_model(
        x,
        torch.tensor([1.0]),
        c_crossattn=ctx_short,
        transformer_options={"sample_sigmas": sigmas, "uuids": ["pos_base"]},
    )
    assert len(lib.sessions) == 1
    assert lib.sessions[0]["max_context_dims"] == [1, 64, 46080]
    assert model._step_i == 1
    assert model._sess_denoise == 1
    key_before = dict(model._ctx_key_assigner._uuid_to_key)
    assert "pos_base" in key_before

    # Step 1 (sigma=0.9): TextEncodeFibo2 switches to longer text_render context (> _sess_max_ctx_seq)
    model._apply_model(
        x,
        torch.tensor([0.9]),
        c_crossattn=ctx_long,
        transformer_options={"sample_sigmas": sigmas, "uuids": ["pos_text_render"]},
    )
    assert len(lib.sessions) == 2
    assert len(lib.ended_sessions) == 1
    assert lib.sessions[1]["max_context_dims"] == [1, 192, 46080]
    # Run counters & prior UUID assignments must be preserved across reopen.
    assert model._step_i == 2
    assert model._sess_denoise == 2
    assert model._ctx_key_assigner._uuid_to_key["pos_base"] == key_before["pos_base"]
    assert model._ctx_key_assigner._uuid_to_key["pos_text_render"] != key_before["pos_base"]


def test_refs_speedup_auto_bind_selects_only_refs(monkeypatch):
    model, lib = _make_fibo2_model()
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: lib)
    model.set_refs_speedup(True)

    # Create two heterogeneous reference latents above the small-ref exemption (256x256 / 64 tokens).
    raw_ref1 = torch.randn(1, 128, 32, 32, dtype=torch.float32)
    raw_ref2 = torch.randn(1, 128, 48, 32, dtype=torch.float32)
    g = torch.Generator().manual_seed(17)
    pix1 = torch.full((1, 512, 512, 3), 0.2, dtype=torch.float32)
    pix1[:, :128, :128, :] = torch.rand((1, 128, 128, 3), generator=g, dtype=torch.float32)
    pix2 = torch.full((1, 768, 512, 3), 0.2, dtype=torch.float32)
    pix2[:, :128, :128, :] = torch.rand((1, 128, 128, 3), generator=g, dtype=torch.float32)
    assert qf_cs.register_latent_provenance(raw_ref1, pix1)
    assert qf_cs.register_latent_provenance(raw_ref2, pix2)

    ctx = torch.randn(1, 32, 46080, dtype=torch.bfloat16)
    noise = torch.randn(1, 128, 32, 32, dtype=torch.bfloat16)
    conds = model.extra_conds(cross_attn=ctx, reference_latents=[raw_ref1, raw_ref2], noise=noise)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)

    model._apply_model(
        noise,
        torch.tensor([1.0]),
        c_crossattn=ctx,
        ref_latents=conds["ref_latents"].cond,
        transformer_options={"sample_sigmas": sigmas},
    )
    opts = lib.sessions[-1]["options"]
    assert "step_ref_keep_masks" in opts
    assert len(opts["step_ref_keep_masks"]) == 2
    assert opts["step_ref_keep_masks"][0]["orig_tokens"] == 1024
    assert opts["step_ref_keep_masks"][1]["orig_tokens"] == 1536
    # Must never emit text_keep_plan; selection applies only to reference latents.
    assert "text_keep_plan" not in opts
    assert lib.step_refs[-1]["num_refs"] == 2
    assert lib.step_refs[-1]["ref_dims"] == [[1, 128, 32, 32], [1, 128, 48, 32]]
    assert lib.step_refs[-1]["image_slots"] == [0, 0]


# ── Example Workflows Contract Tests ─────────────────────────────────────────


def test_fibo2_example_workflows_contract():
    wf_specs = {
        "QuantFunc-Fibo2-t2i.json": (50, 5.0, True),
        "QuantFunc-Fibo2-edit-turbo.json": (4, 1.0, True),
        "QuantFunc-Fibo2-edit-multi-reference.json": (50, 5.0, True),
    }
    wf_dir = Path(_PLUGIN_DIR) / "example_workflows"
    for fname, (exp_steps, exp_cfg, exp_refs_speedup) in wf_specs.items():
        path = wf_dir / fname
        assert path.is_file(), f"Missing workflow {fname}"
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = data["nodes"]
        links = data["links"]
        node_ids = {n["id"] for n in nodes}
        link_ids = {lk[0] for lk in links}
        assert len(link_ids) == len(links)
        for lk in links:
            assert lk[1] in node_ids and lk[3] in node_ids

        loaders = [n for n in nodes if n["type"] == "QuantFuncFibo2Loader"]
        assert len(loaders) == 1
        loader = loaders[0]
        assert loader["properties"]["qf_layout"] == 12
        assert loader["properties"]["qf_sol_version"] == 3
        wv = loader["widgets_values"]
        assert len(wv) == 12
        assert wv[1] == "fibo2"
        assert wv[2] == "int8"
        assert wv[3] == "off"
        assert wv[4] == 0.0
        assert wv[5] == 0.0
        assert wv[6] is True
        assert wv[7] is exp_refs_speedup
        assert wv[8] is False
        assert wv[9] == 0.0
        assert wv[10] == "auto"
        assert wv[11] == "auto"

        samplers = [n for n in nodes if n["type"] == "KSampler"]
        assert len(samplers) == 1
        s = samplers[0]
        assert s.get("mode", 0) == 0
        assert s["widgets_values"][2] == exp_steps
        assert s["widgets_values"][3] == pytest.approx(exp_cfg)
        assert s["widgets_values"][4] == "res_multistep"

        notes = [n for n in nodes if n["type"] == "MarkdownNote"]
        assert len(notes) == 1
        note = notes[0]
        assert note["widgets_values"][0] == note["widgets_values_named"]["text"]
        assert "euler" not in note["widgets_values"][0].lower()


# ── Mutation & Hygiene Tests ─────────────────────────────────────────────────


def test_mutation_m_c1_no_hardcoded_values_gate():
    nhv_path = os.path.join(_TESTS_DIR, "no_hardcoded_values_test.py")
    spec = importlib.util.spec_from_file_location("_qf_nhv_fibo2_probe", nhv_path)
    nhv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nhv)

    # Real qf_fibo2_modelpatcher.py must have 0 R1 and 0 R2 violations.
    r1_fibo2 = [x for x in nhv.named_constants() if x[0] == "qf_fibo2_modelpatcher.py"]
    r2_fibo2 = [x for x in nhv.written_down_factors() if x.startswith("qf_fibo2_modelpatcher.py:")]
    assert r1_fibo2 == [], f"Unexpected R1 constants in qf_fibo2_modelpatcher.py: {r1_fibo2}"
    assert r2_fibo2 == [], f"Unexpected R2 factors in qf_fibo2_modelpatcher.py: {r2_fibo2}"

    # Mutation M-C1: planting dim = 3584 or w = x.shape[-1] * 16 is detected by the AST rules.
    assert nhv._numeric(ast.parse("_DIM = 3584").body[0].value)
    assert nhv._big(ast.parse("x.shape[-1] * 16").body[0].value.right)


def test_mutation_m_c2_convrot_groupsize_validator_arms():
    # Positive: omitted key passes; explicit 256 passes.
    q_fibo2._validate_fibo2_quant_entry({"format": "int8_tensorwise", "convrot": True}, "s", 256)
    q_fibo2._validate_fibo2_quant_entry(
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}, "s", 256
    )
    # Negative: bool True/False and gs=64 must fail.
    for bad in (64, True, False, None):
        with pytest.raises(ValueError):
            q_fibo2._validate_fibo2_quant_entry(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": bad}, "s", 256
            )


def test_fibo2_files_zero_opsec_leaks():
    # Dynamically constructed sensitive tokens (no plaintext in source).
    forbidden = (
        bytes.fromhex("6173796d5f77346138").decode("ascii"),
        bytes.fromhex("6173796d77346138").decode("ascii"),
        bytes.fromhex("77346138").decode("ascii"),
        bytes.fromhex("736d313030").decode("ascii"),
        bytes.fromhex("736d3930").decode("ascii"),
        bytes.fromhex("736d3830").decode("ascii"),
    )
    targets = [
        Path(_PLUGIN_DIR) / "qf_fibo2_modelpatcher.py",
        Path(_PLUGIN_DIR) / "configs" / "fibo2" / "qf_native.json",
        Path(_PLUGIN_DIR) / "configs" / "fibo2" / "transformer" / "config.json",
        Path(_PLUGIN_DIR) / "example_workflows" / "QuantFunc-Fibo2-t2i.json",
        Path(_PLUGIN_DIR) / "example_workflows" / "QuantFunc-Fibo2-edit-turbo.json",
        Path(_PLUGIN_DIR) / "example_workflows" / "QuantFunc-Fibo2-edit-multi-reference.json",
        Path(_PLUGIN_DIR) / "tests" / "fibo2_modelpatcher_test.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in text, f"OpSec leak ({tok!r}) found in {path.name}"


def test_preflight_accepts_v3_packed_and_managed_kv_and_rejects_spoofed_dense(tmp_path):
    # Positive 1: packed 4-bit integer checkpoint passes
    v3_i4 = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "layers.0.attention.qkv.qw_i4_packed": ("U8", [10752, 1792]),
        "layers.0.attention.qkv.sw_i4": ("F32", [10752]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_i4 = _write_safetensors_with_payloads(tmp_path / "fibo2_v3_i4.safetensors", v3_i4)
    q_fibo2._require_fibo2_checkpoint(str(p_i4), latent_channels=128)

    # Positive 2: packed 4-bit floating checkpoint passes
    v3_fp4 = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "layers.0.attention.qkv.qw_fp4_packed": ("U8", [10752, 1792]),
        "layers.0.attention.qkv.wscales_ue4m3_u8": ("U8", [10752, 224]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_fp4 = _write_safetensors_with_payloads(tmp_path / "fibo2_v3_fp4.safetensors", v3_fp4)
    q_fibo2._require_fibo2_checkpoint(str(p_fp4), latent_channels=128)

    # Positive 3: managed-kv quantized checkpoint passes
    kv_ok = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "layers.0.attention.qkv.weight": ("U8", [10752, 1792]),
        "layers.0.attention.qkv.weight_scale": ("F32", [10752]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_kv = _write_safetensors_with_payloads(
        tmp_path / "fibo2_kv.safetensors",
        kv_ok,
        metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "00000000-0000-0000-0000-000000000001"},
    )
    q_fibo2._require_fibo2_checkpoint(str(p_kv), latent_channels=128)

    # Negative: spoofed managed-kv on dense BF16 weights is still rejected fail-closed
    kv_dense = {
        "perceiver.latent_queries": ("BF16", [512, 3584]),
        "x_embedder.weight": ("BF16", [3584, 128]),
        "layers.0.attention.qkv.weight": ("BF16", [10752, 3584]),
        "layers.0.attention.qkv.weight_scale": ("F32", [10752]),
        "final_layer.linear.weight": ("BF16", [128, 3584]),
    }
    p_spoof = _write_safetensors_with_payloads(
        tmp_path / "fibo2_kv_spoof.safetensors",
        kv_dense,
        metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "00000000-0000-0000-0000-000000000001"},
    )
    with pytest.raises(ValueError, match="unquantized/dense"):
        q_fibo2._require_fibo2_checkpoint(str(p_spoof), latent_channels=128)


def test_attention_mask_noop_all_ones_and_fail_closed_mutations():
    import inspect
    import textwrap

    model, _ = _make_fibo2_model()
    ctx = torch.randn(1, 32, 46080, dtype=torch.bfloat16)
    noise = torch.randn(1, 128, 4, 4, dtype=torch.float32)

    assert "attention_mask" in q_fibo2.QFFibo2Model._ENGINE_IGNORED_COND_KEYS

    # Positive: 1D and 2D all-ones attention_mask across int64, bool, float32, bfloat16 pass as no-ops
    for dtype in (torch.int64, torch.bool, torch.float32, torch.bfloat16):
        for shape in ((32,), (1, 32), (2, 32)):
            mask = torch.ones(shape, dtype=dtype)
            out = model.extra_conds(cross_attn=ctx, noise=noise, attention_mask=mask)
            assert "c_crossattn" in out
            assert "attention_mask" not in out

    # Negative & boundary: non-all-1, sum==numel trick, NaN/-inf, empty, complex, meta, sparse, 0D, 3D/4D, non-Tensor all fail closed
    sparse_mask = torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1], dtype=torch.int64), (1, 4))
    csr_mask = torch.ones((1, 4), dtype=torch.int64).to_sparse_csr()
    meta_mask = torch.empty((1, 4), dtype=torch.int64, device="meta")
    bad_masks = (
        torch.tensor([[1, 1, 0]], dtype=torch.int64),
        torch.tensor([2, 0], dtype=torch.int64),
        torch.tensor([[1.0, float("nan")]], dtype=torch.float32),
        torch.tensor([[1.0, float("-inf")]], dtype=torch.float32),
        torch.ones(1, 0, dtype=torch.float32),
        torch.ones(0, dtype=torch.int64),
        torch.ones(1, 4, dtype=torch.complex64),
        meta_mask,
        sparse_mask,
        csr_mask,
        torch.tensor(1, dtype=torch.int64),
        torch.ones(1, 4, 4, dtype=torch.float32),
        torch.ones(1, 1, 4, 4, dtype=torch.float32),
        "x",
    )
    for bad_mask in bad_masks:
        with pytest.raises(RuntimeError, match="attention_mask"):
            model.extra_conds(cross_attn=ctx, noise=noise, attention_mask=bad_mask)

    # Scoping negative: other ignored keys with all-ones 2D tensor still fail closed
    with pytest.raises(RuntimeError, match="pooled_output"):
        model.extra_conds(cross_attn=ctx, noise=noise, pooled_output=torch.ones(1, 4, dtype=torch.float32))

    # Mutation arms on _is_noop_all_ones_text_mask
    fn = model._is_noop_all_ones_text_mask
    src = textwrap.dedent(inspect.getsource(fn)).replace("@staticmethod\n", "", 1)

    def _compile_mut(mut_src, label):
        ns = {"torch": torch}
        exec(compile(mut_src, f"<mut:{label}>", "exec"), ns)
        return ns["_is_noop_all_ones_text_mask"]

    # M-A: sum() == numel() allows [2, 0] -> negative assertion must turn RED
    assert "torch.all(val == 1).item()" in src
    mut_sum = _compile_mut(
        src.replace("torch.all(val == 1).item()", "val.sum().item() == val.numel()", 1),
        "sum_eq_numel",
    )
    with pytest.raises(AssertionError):
        assert not mut_sum(torch.tensor([2, 0], dtype=torch.int64))

    # M-B: dropping ndim check allows 3D spatial mask -> negative assertion must turn RED
    assert " or val.ndim not in (1, 2)" in src
    mut_ndim = _compile_mut(src.replace(" or val.ndim not in (1, 2)", "", 1), "no_ndim")
    with pytest.raises(AssertionError):
        assert not mut_ndim(torch.ones(1, 4, 4, dtype=torch.float32), allow_float=True)

    # M-C: dropping is_complex() allows complex 1+0j mask -> negative assertion must turn RED
    assert " or val.is_complex()" in src
    mut_cplx = _compile_mut(src.replace(" or val.is_complex()", "", 1), "no_complex")
    with pytest.raises(AssertionError):
        assert not mut_cplx(torch.ones(1, 4, dtype=torch.complex64))

    # M-D / M-E: dropping is_meta or is_sparse guard raises NotImplementedError / RuntimeError instead of returning False
    assert ' or getattr(val, "is_meta", False)' in src
    mut_meta = _compile_mut(src.replace(' or getattr(val, "is_meta", False)', "", 1), "no_meta")
    with pytest.raises((NotImplementedError, RuntimeError)):
        mut_meta(meta_mask)
    assert ' or getattr(val, "layout", torch.strided) != torch.strided' in src
    mut_sparse = _compile_mut(src.replace(' or getattr(val, "layout", torch.strided) != torch.strided', "", 1), "no_sparse")
    with pytest.raises((NotImplementedError, RuntimeError)):
        mut_sparse(sparse_mask)
    with pytest.raises((NotImplementedError, RuntimeError)):
        mut_sparse(csr_mask)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
