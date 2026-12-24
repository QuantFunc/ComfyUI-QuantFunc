"""Pure-CPU unit, contract, and mutation tests for FLUX.2 and FLUX.3 ComfyUI modules:
  - qf_flux2_modelpatcher.py
  - qf_flux3_modelpatcher.py
  - configs/flux2/{qf_native.json, transformer/config.json}
  - configs/flux3/{qf_native.json, transformer/config.json}
"""
import ast
import ctypes
import fnmatch
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tokenize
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
    pkg_name = "qf_native_d2_testpkg"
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
q_f2 = importlib.import_module(f"{_PKG.__name__}.qf_flux2_modelpatcher")
q_f3 = importlib.import_module(f"{_PKG.__name__}.qf_flux3_modelpatcher")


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


def _flux2_bfl_tensors(prefix="", hidden=3072, guidance=False):
    out = {
        f"{prefix}img_in.weight": ("BF16", [hidden, 128]),
        f"{prefix}txt_in.weight": ("BF16", [hidden, 7680]),
        f"{prefix}time_in.in_layer.weight": ("BF16", [hidden, 256]),
        f"{prefix}double_stream_modulation_img.lin.weight": ("BF16", [6 * hidden, hidden]),
        f"{prefix}double_stream_modulation_txt.lin.weight": ("BF16", [6 * hidden, hidden]),
        f"{prefix}single_stream_modulation.lin.weight": ("BF16", [3 * hidden, hidden]),
        f"{prefix}double_blocks.0.img_attn.qkv.weight": ("I8", [3 * hidden, hidden]),
        f"{prefix}double_blocks.0.img_attn.norm.key_norm.scale": ("BF16", [128]),
        f"{prefix}single_blocks.0.linear1.weight": ("I8", [9 * hidden, hidden]),
    }
    if guidance:
        out[f"{prefix}guidance_in.in_layer.weight"] = ("BF16", [hidden, 256])
    return out


def _flux2_diffusers_tensors(prefix="", hidden=4096, quant_mod=False):
    mod_tail = "_qweight" if quant_mod else "weight"
    mod_dt = "I8" if quant_mod else "BF16"
    return {
        f"{prefix}x_embedder.weight": ("BF16", [hidden, 128]),
        f"{prefix}context_embedder.weight": ("BF16", [hidden, 12288]),
        f"{prefix}double_stream_modulation_img.linear.{mod_tail}": (mod_dt, [6 * hidden, hidden]),
        f"{prefix}double_stream_modulation_txt.linear.{mod_tail}": (mod_dt, [6 * hidden, hidden]),
        f"{prefix}single_stream_modulation.linear.{mod_tail}": (mod_dt, [3 * hidden, hidden]),
        f"{prefix}transformer_blocks.0.attn.to_out_0.weight": ("I8", [hidden, hidden]),
        f"{prefix}transformer_blocks.0.attn.to_add_out.weight": ("I8", [hidden, hidden]),
        f"{prefix}single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": ("I8", [9 * hidden, hidden]),
        f"{prefix}norm_out.linear.weight": ("BF16", [2 * hidden, hidden]),
    }


def _flux3_valid_tensors(prefix="", *, fused_qkv=False, flow_map=False):
    out = {
        f"{prefix}emb_in.image.weight": ("BF16", [3072, 128]),
        f"{prefix}emb_in.image_cond.weight": ("BF16", [3072, 128]),
        f"{prefix}txt_in.weight": ("BF16", [3072, 20480]),
        f"{prefix}content_mode_blocks.image.0.attn_out.weight": ("I8", [3072, 3072]),
        f"{prefix}content_mode_blocks.image_cond.0.attn_out.weight": ("I8", [3072, 3072]),
        f"{prefix}txt_mode_blocks.0.attn_out.weight": ("I8", [3072, 3072]),
        f"{prefix}single_stream_modulations.txt.lin.weight": ("BF16", [9216, 3072]),
        f"{prefix}single_blocks.0.attn_out.weight": ("I8", [3072, 3072]),
    }
    if fused_qkv:
        out[f"{prefix}single_blocks.0.qkv.weight"] = ("I8", [9216, 3072])
    else:
        out[f"{prefix}single_blocks.0.q_proj.weight"] = ("I8", [3072, 3072])
        out[f"{prefix}single_blocks.0.k_proj.weight"] = ("I8", [3072, 3072])
        out[f"{prefix}single_blocks.0.v_proj.weight"] = ("I8", [3072, 3072])
    if flow_map:
        out[f"{prefix}ref_time_in.in_layer.weight"] = ("BF16", [3072, 256])
    return out


class _FakeLib:
    def __init__(self, *, support_step_refs=True, arch_code=None):
        self.begin_calls = []
        self.step_calls = []
        self.step_refs_calls = []
        self.arch_code = arch_code
        if support_step_refs:
            self.qf_xfm_step_refs = self._qf_xfm_step_refs
        if arch_code is not None:
            self.qf_device_query_caps = self._qf_device_query_caps

    def _qf_device_query_caps(self, dev_id, caps_ptr):
        caps = caps_ptr._obj
        caps.device_id = int(dev_id)
        caps.arch_code = int(self.arch_code)
        return qfe.QF_OK

    def qf_version(self):
        return b"0.0.27"

    def qf_last_error(self):
        return b""

    def qf_xfm_session_begin(self, xfm, params_ptr, out_sess_ptr):
        bpx = params_ptr._obj
        opts = json.loads(bpx.options_json.decode("utf-8")) if bpx.options_json else {}
        self.begin_calls.append({
            "width": int(bpx.width),
            "height": int(bpx.height),
            "num_steps": int(bpx.num_steps),
            "cond_dtype": int(bpx.cond_dtype),
            "max_context_dims": tuple(int(v) for v in bpx.max_context_dims),
            "opts": opts,
        })
        out_sess_ptr._obj.value = 0x5678
        return qfe.QF_OK

    def qf_xfm_step(self, session, params_ptr):
        p = params_ptr._obj
        self.step_calls.append({
            "dims": tuple(int(v) for v in p.dims),
            "dtype": int(p.dtype),
            "context_ptr": int(p.context or 0),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "context_dtype": int(p.context_dtype),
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
            "dtype": int(p.dtype),
            "context_dims": tuple(int(v) for v in p.context_dims),
            "context_dtype": int(p.context_dtype),
            "num_refs": n,
            "ref_dims": ref_dims,
            "image_slots": slots,
            "cfg_context_key": int(p.cfg_context_key),
        })
        return qfe.QF_OK


class _FakeEngine:
    def __init__(self, *, support_step_refs=True, arch_code=None):
        self.lib = _FakeLib(support_step_refs=support_step_refs, arch_code=arch_code)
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


def _make_flux2_model(
    monkeypatch,
    *,
    support_step_refs=True,
    arch_code=None,
    guidance_embed=False,
    hidden_size=3072,
    manifest_override=None,
):
    eng = _FakeEngine(support_step_refs=support_step_refs, arch_code=arch_code)
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    manifest = dict(q_f2._load_flux2_manifest())
    if manifest_override:
        manifest.update(manifest_override)
    cfg = q_f2._Flux2Supported({
        "image_model": "flux2",
        "hidden_size": hidden_size,
        "guidance_embed": guidance_embed,
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
    })
    model = q_f2.QFFlux2Model(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


def _make_flux3_model(
    monkeypatch,
    *,
    support_step_refs=True,
    arch_code=None,
    flow_map=False,
):
    eng = _FakeEngine(support_step_refs=support_step_refs, arch_code=arch_code)
    monkeypatch.setattr(qfe, "load_lib", lambda device_id=None: eng.lib)
    manifest = dict(q_f3._load_flux3_manifest())
    cfg = q_f3._Flux3Supported({
        "image_model": "flux3",
        "hidden_size": 3072,
        "flow_map": flow_map,
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
    })
    model = q_f3.QFFlux3Model(cfg, eng, device=torch.device("cpu"))
    model.set_video_enhance(True)
    model.set_attn_backend("auto")
    return model, eng


def _matches_with_exclude(name, patterns, exclude=()):
    base = os.path.basename(name).lower()
    if not any(fnmatch.fnmatch(base, str(p).lower()) for p in patterns):
        return False
    return not any(fnmatch.fnmatch(base, str(ep).lower()) for ep in exclude)


# ── 1. Manifests, Configs & Filename Hints ───────────────────────────────────


def test_manifests_and_transformer_configs_schema():
    f2_mf = q_f2._load_flux2_manifest()
    assert f2_mf["family"] == "flux2"
    assert f2_mf["require_header_check"] is True
    assert f2_mf["target_text_len"] == 512
    assert f2_mf["default_guidance"] == pytest.approx(3.5)
    assert f2_mf["sampling_settings"]["shift"] == pytest.approx(2.02)
    assert len(f2_mf["all_tensor_hints"]) == 3
    assert ".to_add_out." not in f2_mf["exclude_tensor_hints"]
    assert "to_add_out." not in f2_mf["exclude_tensor_hints"]
    assert "time_in.in_layer.weight" not in f2_mf["exclude_tensor_hints"]
    for req_ex in ("vector_in.", ".img_mod.", ".txt_mod.", "single_blocks.0.modulation.", ".norm1.linear."):
        assert req_ex in f2_mf["exclude_tensor_hints"]

    f2_pats = f2_mf["file_hints"]["transformer1"]
    f2_ex = f2_mf["exclude_file_hints"]
    assert _matches_with_exclude("flux-2-klein-base-4b-nvfp4.safetensors", f2_pats, f2_ex)
    assert _matches_with_exclude("flux-2-klein-9b-int8-convrot.safetensors", f2_pats, f2_ex)
    assert _matches_with_exclude("flux2_dev_a8w4.safetensors", f2_pats, f2_ex)
    assert not _matches_with_exclude("flux1-krea-dev-v2-nvfp4.safetensors", f2_pats, f2_ex)
    assert not _matches_with_exclude("flux2-vae.safetensors", f2_pats, f2_ex)
    assert not _matches_with_exclude("flux2-klein-4b-lora-nvfp4.safetensors", f2_pats, f2_ex)
    assert not _matches_with_exclude("flux3-image-convrot.safetensors", f2_pats, f2_ex)

    f3_mf = q_f3._load_flux3_manifest()
    assert f3_mf["family"] == "flux3"
    assert f3_mf["require_header_check"] is True
    assert f3_mf["sampling_settings"]["shift"] == pytest.approx(1.93586)
    assert len(f3_mf["all_tensor_hints"]) == 3
    f3_pats = f3_mf["file_hints"]["transformer1"]
    f3_ex = f3_mf["exclude_file_hints"]
    assert _matches_with_exclude("flux3-image-klein-int8-convrot.safetensors", f3_pats, f3_ex)
    assert _matches_with_exclude("flux-3-distilled-a8w4.safetensors", f3_pats, f3_ex)
    assert not _matches_with_exclude("flux-2-klein-base-4b-nvfp4.safetensors", f3_pats, f3_ex)
    assert not _matches_with_exclude("flux3-vae-convrot.safetensors", f3_pats, f3_ex)
    assert not _matches_with_exclude("flux3-lora-nvfp4.safetensors", f3_pats, f3_ex)

    f2_cfg = json.loads(Path(_PLUGIN_DIR, "configs", "flux2", "transformer", "config.json").read_text(encoding="utf-8"))
    f3_cfg = json.loads(Path(_PLUGIN_DIR, "configs", "flux3", "transformer", "config.json").read_text(encoding="utf-8"))
    assert f2_cfg["in_channels"] == 128 and f2_cfg["theta"] == 2000 and f2_cfg["target_text_len"] == 512
    assert f3_cfg["in_channels"] == 128 and f3_cfg["theta"] == 10000 and f3_cfg["context_in_dim"] == 20480


# ── 2. Fail-Closed Checkpoint Validation & Legacy FLUX.1 Rejection ───────────


def test_flux2_checkpoint_validation_conjunctive_and_legacy_rejection(tmp_path, monkeypatch):
    manifest = q_f2._load_flux2_manifest()

    # Positive 1: BFL Klein 4B & Dev 32B (includes time_in.in_layer.weight)
    p_klein4 = _write_mini_safetensors(tmp_path / "flux2_klein_4b.safetensors", _flux2_bfl_tensors())
    _, probe4 = q_f2._require_flux2_checkpoint(str(p_klein4), manifest=manifest, latent_channels=128)
    assert probe4["hidden_size"] == 3072 and probe4["guidance_embed"] is False

    p_dev32 = _write_mini_safetensors(
        tmp_path / "flux2_dev_32b.safetensors",
        _flux2_bfl_tensors(prefix="model.diffusion_model.", hidden=6144, guidance=True),
    )
    _, probe32 = q_f2._require_flux2_checkpoint(str(p_dev32), manifest=manifest, latent_channels=128)
    assert probe32["hidden_size"] == 6144 and probe32["guidance_embed"] is True

    # Positive 2: Diffusers FLUX.2 with .to_add_out., to_out_0, and quantized modulation linear._qweight
    p_diff_q = _write_mini_safetensors(
        tmp_path / "flux2_diff_quant.safetensors",
        _flux2_diffusers_tensors(prefix="transformer.", hidden=4096, quant_mod=True),
    )
    _, probe_dq = q_f2._require_flux2_checkpoint(str(p_diff_q), manifest=manifest, latent_channels=128)
    assert probe_dq["hidden_size"] == 4096

    # Positive 3 & Mutation: BFL and Diffusers packed 4-bit modulation suffixes pass via SSOT
    packed_mod_paths = []
    for mod_tail in ("qw_i4_packed", "qw_fp4_packed"):
        t_bfl_pk = _flux2_bfl_tensors()
        for base in (
            "double_stream_modulation_img.lin",
            "double_stream_modulation_txt.lin",
            "single_stream_modulation.lin",
        ):
            _, shp = t_bfl_pk.pop(f"{base}.weight")
            t_bfl_pk[f"{base}.{mod_tail}"] = ("U8", [shp[0], shp[1] // 2])
        p_bfl_pk = _write_mini_safetensors(tmp_path / f"flux2_bfl_{mod_tail}.safetensors", t_bfl_pk)
        _, probe_bfl_pk = q_f2._require_flux2_checkpoint(str(p_bfl_pk), manifest=manifest, latent_channels=128)
        assert probe_bfl_pk["hidden_size"] == 3072
        packed_mod_paths.append(p_bfl_pk)

        t_diff_pk = _flux2_diffusers_tensors(prefix="transformer.", hidden=4096, quant_mod=False)
        for base in (
            "transformer.double_stream_modulation_img.linear",
            "transformer.double_stream_modulation_txt.linear",
            "transformer.single_stream_modulation.linear",
        ):
            _, shp = t_diff_pk.pop(f"{base}.weight")
            t_diff_pk[f"{base}.{mod_tail}"] = ("U8", [shp[0], shp[1] // 2])
        p_diff_pk = _write_mini_safetensors(tmp_path / f"flux2_diff_{mod_tail}.safetensors", t_diff_pk)
        _, probe_diff_pk = q_f2._require_flux2_checkpoint(str(p_diff_pk), manifest=manifest, latent_channels=128)
        assert probe_diff_pk["hidden_size"] == 4096
        packed_mod_paths.append(p_diff_pk)

    # Negative 6: Invalid modulation tensor tail rejected fail-closed
    t_bad_tail = _flux2_bfl_tensors()
    t_bad_tail.pop("single_stream_modulation.lin.weight")
    t_bad_tail["single_stream_modulation.lin.bogus_tail"] = ("U8", [9216, 1536])
    p_bad_tail = _write_mini_safetensors(tmp_path / "flux2_bad_mod_tail.safetensors", t_bad_tail)
    with pytest.raises(RuntimeError, match="missing required FLUX.2 global modulation"):
        q_f2._require_flux2_checkpoint(str(p_bad_tail), manifest=manifest, latent_channels=128)

    # Mutation: reverting _VALID_MOD_TAILS to pre-SSOT set MUST reject packed modulation checkpoints
    with monkeypatch.context() as mp:
        mp.setattr(q_f2, "_VALID_MOD_TAILS", ("weight", "qweight", "qweight_n64", "comfy_quant"))
        for p_pk in packed_mod_paths:
            with pytest.raises(RuntimeError, match="missing required FLUX.2 global modulation"):
                q_f2._require_flux2_checkpoint(str(p_pk), manifest=manifest, latent_channels=128)

    # Negative 1: BFL FLUX.1 with vector_in / .img_mod. / .txt_mod. / single_blocks.0.modulation.
    for bad_key in (
        "vector_in.in_layer.weight",
        "double_blocks.0.img_mod.lin.weight",
        "double_blocks.0.txt_mod.lin.weight",
        "single_blocks.0.modulation.lin.weight",
        "transformer_blocks.0.norm1.linear.weight",
        "single_transformer_blocks.0.norm.linear.weight",
        "time_text_embed.timestep_embedder.linear_1.weight",
    ):
        t_bad = _flux2_bfl_tensors()
        t_bad[bad_key] = ("BF16", [3072, 3072])
        p_bad = _write_mini_safetensors(tmp_path / f"flux1_{abs(hash(bad_key))}.safetensors", t_bad)
        with pytest.raises(RuntimeError, match="(?i)legacy"):
            q_f2._require_flux2_checkpoint(str(p_bad), manifest=manifest, latent_channels=128)

    # Negative 2: Single-key FLUX.1 (stripped vector_in) MUST raise containing "legacy"
    p_single_key = _write_mini_safetensors(
        tmp_path / "flux1_stripped.safetensors",
        {"double_blocks.0.img_attn.qkv.weight": ("BF16", [9216, 3072])},
    )
    with pytest.raises(RuntimeError, match="(?i)legacy"):
        q_f2._require_flux2_checkpoint(str(p_single_key), manifest=manifest, latent_channels=128)

    # Negative 3: Conjunctive AND — missing 1 of 3 global modulation anchors must fail
    t_partial = _flux2_bfl_tensors()
    t_partial.pop("single_stream_modulation.lin.weight")
    p_partial = _write_mini_safetensors(tmp_path / "flux2_partial_anchor.safetensors", t_partial)
    with pytest.raises(RuntimeError, match="missing required FLUX.2 global modulation"):
        q_f2._require_flux2_checkpoint(str(p_partial), manifest=manifest, latent_channels=128)

    # Negative 4: Mixed BFL + Diffusers layout in one checkpoint
    t_mixed = _flux2_bfl_tensors()
    t_mixed["transformer_blocks.0.attn.to_out.0.weight"] = ("I8", [3072, 3072])
    p_mixed = _write_mini_safetensors(tmp_path / "flux2_mixed_layout.safetensors", t_mixed)
    with pytest.raises(RuntimeError, match="mixed BFL and Diffusers"):
        q_f2._require_flux2_checkpoint(str(p_mixed), manifest=manifest, latent_channels=128)

    # Negative 5: Wrong latent channels (64 != 128)
    t_ch = _flux2_bfl_tensors()
    t_ch["img_in.weight"] = ("BF16", [3072, 64])
    p_ch = _write_mini_safetensors(tmp_path / "flux2_bad_ch.safetensors", t_ch)
    with pytest.raises(RuntimeError, match="latent_channels=128"):
        q_f2._require_flux2_checkpoint(str(p_ch), manifest=manifest, latent_channels=128)

    # matches() strict family discrimination
    assert q_f2.matches("Flux2Pipeline")
    assert q_f2.matches("Flux2KleinPipeline")
    assert q_f2.matches("", "Flux2Transformer2DModel")
    assert not q_f2.matches("FluxPipeline")
    assert not q_f2.matches("Flux3Pipeline")
    assert not q_f2.matches("", "FluxTransformer2DModel")


def test_flux3_checkpoint_validation_and_mixed_qkv_rejection(tmp_path):
    manifest = q_f3._load_flux3_manifest()

    p_base = _write_mini_safetensors(tmp_path / "flux3_base.safetensors", _flux3_valid_tensors())
    _, probe_base = q_f3._require_flux3_checkpoint(str(p_base), manifest=manifest, latent_channels=128)
    assert probe_base == {"hidden_size": 3072, "flow_map": False, "fused_qkv": False}

    p_dist = _write_mini_safetensors(
        tmp_path / "flux3_distilled.safetensors",
        _flux3_valid_tensors(prefix="model.diffusion_model.", fused_qkv=True, flow_map=True),
    )
    _, probe_dist = q_f3._require_flux3_checkpoint(str(p_dist), manifest=manifest, latent_channels=128)
    assert probe_dist == {"hidden_size": 3072, "flow_map": True, "fused_qkv": True}

    # Missing required anchor
    t_miss = _flux3_valid_tensors()
    t_miss.pop("txt_mode_blocks.0.attn_out.weight")
    p_miss = _write_mini_safetensors(tmp_path / "flux3_missing_anchor.safetensors", t_miss)
    with pytest.raises(RuntimeError, match="missing required FLUX.3 anchor"):
        q_f3._require_flux3_checkpoint(str(p_miss), manifest=manifest, latent_channels=128)

    # Mixed fused .qkv and split .q_proj inside same block
    t_mix = _flux3_valid_tensors(fused_qkv=True)
    t_mix["single_blocks.0.q_proj.weight"] = ("I8", [3072, 3072])
    p_mix = _write_mini_safetensors(tmp_path / "flux3_mixed_qkv.safetensors", t_mix)
    with pytest.raises(RuntimeError, match="mix fused .qkv and split"):
        q_f3._require_flux3_checkpoint(str(p_mix), manifest=manifest, latent_channels=128)

    # FLUX.2 checkpoint rejected on FLUX.3
    p_f2 = _write_mini_safetensors(tmp_path / "flux2_on_flux3.safetensors", _flux2_bfl_tensors())
    with pytest.raises(RuntimeError, match="excluded non-FLUX.3"):
        q_f3._require_flux3_checkpoint(str(p_f2), manifest=manifest, latent_channels=128)

    assert q_f3.matches("Flux3Pipeline")
    assert q_f3.matches("", "Flux3Transformer2DModel")
    assert not q_f3.matches("Flux2Pipeline")
    assert not q_f3.matches("FluxPipeline")


# ── 3. FLUX.2 Text Left-Padding Guard (M21) ──────────────────────────────────


def test_flux2_text_pad_guard(monkeypatch):
    model, _ = _make_flux2_model(monkeypatch)
    assert model._target_text_len == 512
    noise = torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16)

    # Branch 1: L < 512 -> left-pad with leading zeros, preserve trailing tokens
    ctx_short = torch.arange(77 * 8, dtype=torch.float32).reshape(1, 77, 8) + 1.0
    out_short = model.extra_conds(cross_attn=ctx_short, noise=noise)
    padded = out_short["c_crossattn"].cond
    assert tuple(padded.shape) == (1, 512, 8)
    assert torch.count_nonzero(padded[:, : 512 - 77, :]) == 0
    assert torch.equal(padded[:, 512 - 77 :, :], ctx_short)

    # Branch 2: L == 512 -> unchanged
    ctx_eq = torch.randn(1, 512, 8)
    out_eq = model.extra_conds(cross_attn=ctx_eq, noise=noise)
    assert torch.equal(out_eq["c_crossattn"].cond, ctx_eq)

    # Branch 3: L > 512 -> MUST NOT truncate!
    ctx_long = torch.randn(1, 640, 8)
    out_long = model.extra_conds(cross_attn=ctx_long, noise=noise)
    kept_long = out_long["c_crossattn"].cond
    assert tuple(kept_long.shape) == (1, 640, 8)
    assert torch.equal(kept_long, ctx_long)

    # Data-driven target_text_len from manifest (not hardcoded 512)
    model_custom, _ = _make_flux2_model(monkeypatch, manifest_override={"target_text_len": 128})
    out_custom = model_custom.extra_conds(cross_attn=ctx_short, noise=noise)
    assert tuple(out_custom["c_crossattn"].cond.shape) == (1, 128, 8)

    # M21 mutation verification: naive slicing / dropping guard would truncate L=640 to 512
    mutated_trunc = ctx_long[:, : model._target_text_len, :]
    assert mutated_trunc.shape[1] != kept_long.shape[1]


# ── 4. FLUX.3 No-512-Padding + Variable-Length Base CFG + sample_sigmas (M22)


def test_flux3_no_pad_and_sigmas(monkeypatch):
    model, eng = _make_flux3_model(monkeypatch, flow_map=True)
    noise = torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16)

    # Exact text length preserved (80 and 160, NEVER padded to 512)
    ctx_80 = torch.randn(1, 80, 32)
    ctx_160 = torch.randn(1, 160, 32)
    out_80 = model.extra_conds(cross_attn=ctx_80, noise=noise)
    out_160 = model.extra_conds(cross_attn=ctx_160, noise=noise)
    assert tuple(out_80["c_crossattn"].cond.shape) == (1, 80, 32)
    assert tuple(out_160["c_crossattn"].cond.shape) == (1, 160, 32)

    # Variable-length Base CFG calls with distinct uuids + sample_sigmas forwarded
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    t0 = torch.tensor([1.0], dtype=torch.float32)

    model._apply_model(
        x,
        t0,
        c_crossattn=out_160["c_crossattn"].cond,
        transformer_options={"sample_sigmas": sigmas, "uuids": ["pos-uuid"]},
    )
    model._apply_model(
        x,
        t0,
        c_crossattn=out_80["c_crossattn"].cond,
        transformer_options={"sample_sigmas": sigmas, "uuids": ["neg-uuid"]},
    )

    assert len(eng.lib.begin_calls) == 1
    assert eng.lib.begin_calls[0]["opts"]["sample_sigmas"] == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    assert eng.lib.begin_calls[0]["max_context_dims"] == (1, 160, 32)
    assert len(eng.lib.step_calls) == 2
    assert eng.lib.step_calls[0]["context_dims"] == (1, 160, 32)
    assert eng.lib.step_calls[1]["context_dims"] == (1, 80, 32)
    assert eng.lib.step_calls[0]["cfg_context_key"] != eng.lib.step_calls[1]["cfg_context_key"]

    # Negative: missing / malformed sample_sigmas fail closed
    model2, _ = _make_flux3_model(monkeypatch, flow_map=True)
    with pytest.raises(RuntimeError, match="sample_sigmas"):
        model2._apply_model(x, t0, c_crossattn=ctx_80, transformer_options={})
    with pytest.raises(RuntimeError, match="non-increasing"):
        q_f3._validate_sample_sigmas([0.5, 1.0], 2, 1024, "flux3")
    with pytest.raises(RuntimeError, match="bool"):
        q_f3._validate_sample_sigmas([True, False], 2, 1024, "flux3")
    with pytest.raises(RuntimeError, match="finite"):
        q_f3._validate_sample_sigmas([1.0, float("nan")], 2, 1024, "flux3")

    # M22 mutation check: padding to 512 would corrupt FLUX.3 context_dims
    assert eng.lib.step_calls[1]["context_dims"][1] != 512


# ── 5. SM75 BF16 Emulation Trap & Full-Chain FP32 IO (M23) ──────────────────


def test_sm75_bf16_emulation_trap_and_refs_fp32(monkeypatch):
    # A. Direct delegation to qfe.device_supports_native_bf16
    seen_calls = []
    with monkeypatch.context() as mp_a:
        mp_a.setattr(
            qfe,
            "device_supports_native_bf16",
            lambda dev, lib=None: (seen_calls.append((dev, lib)), False)[1],
            raising=False,
        )
        for maker in (_make_flux2_model, _make_flux3_model):
            model, eng = maker(mp_a)
            x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
            ctx = torch.randn(1, 16, 32, dtype=torch.bfloat16)
            ref = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
            sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
            model._apply_model(
                x,
                torch.tensor([1.0]),
                c_crossattn=ctx,
                ref_latents=[ref],
                transformer_options={"sample_sigmas": sigmas},
            )
            assert eng.lib.begin_calls[-1]["cond_dtype"] == qfe.QF_DTYPE_FP32
            assert eng.lib.step_refs_calls[-1]["dtype"] == qfe.QF_DTYPE_FP32
            assert eng.lib.step_refs_calls[-1]["context_dtype"] == qfe.QF_DTYPE_FP32
    assert len(seen_calls) >= 2

    # B. Single-source qfe.device_supports_native_bf16 caps arch_code 75 vs 89
    m75, eng75 = _make_flux2_model(monkeypatch, arch_code=75)
    m89, eng89 = _make_flux3_model(monkeypatch, arch_code=89)
    x_bf = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    assert m75._step_input_dtype(x_bf) == torch.float32
    assert m89._step_input_dtype(x_bf) == torch.bfloat16

    # C. M23: PyTorch 2.12 emulation trap on CUDA without caps
    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    emulation_kwargs = []

    def _trapped_is_bf16_supported(*, including_emulation=True):
        emulation_kwargs.append(including_emulation)
        return True if including_emulation else False

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _trapped_is_bf16_supported)
    assert q_f2._supports_native_bf16(_FakeCudaDevice(), lib=None) is False
    assert q_f3._supports_native_bf16(_FakeCudaDevice(), lib=None) is False
    assert emulation_kwargs == [False, False]

    # Older PyTorch raising TypeError on including_emulation -> fallback to qfe._gpu_sm
    def _old_is_bf16_supported():
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _old_is_bf16_supported)
    monkeypatch.setattr(qfe, "_gpu_sm", lambda idx=0: 75)
    assert q_f2._supports_native_bf16(_FakeCudaDevice(), lib=None) is False
    monkeypatch.setattr(qfe, "_gpu_sm", lambda idx=0: 86)
    assert q_f2._supports_native_bf16(_FakeCudaDevice(), lib=None) is True


# ── 6. _ENGINE_IGNORED_COND_KEYS (10+5), rope_options, guidance & reject_list


def test_ignored_cond_keys_and_rope_opts(monkeypatch):
    assert len(q_f2.QFFlux2Model._ENGINE_IGNORED_COND_KEYS) == 10
    assert len(q_f3.QFFlux3Model._ENGINE_IGNORED_COND_KEYS) == 5

    f2, eng2 = _make_flux2_model(monkeypatch, guidance_embed=True)
    f3, eng3 = _make_flux3_model(monkeypatch)
    noise = torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16)

    for key in q_f2.QFFlux2Model._ENGINE_IGNORED_COND_KEYS:
        with pytest.raises(RuntimeError, match=key):
            f2.extra_conds(**{key: torch.ones(1), "noise": noise})
    for key in q_f3.QFFlux3Model._ENGINE_IGNORED_COND_KEYS:
        with pytest.raises(RuntimeError, match=key):
            f3.extra_conds(**{key: torch.ones(1), "noise": noise})

    # Standard ComfyUI CLIPLoader(type="flux2") emits a 2D text attention_mask
    # without attention_mask_img_shape; Stock Flux.extra_conds ignores it, so
    # QFFlux2Model must accept it cleanly while still rejecting 3D spatial masks.
    out_am = f2.extra_conds(
        cross_attn=torch.zeros(1, 16, 7680, dtype=torch.bfloat16),
        attention_mask=torch.ones(1, 16, dtype=torch.int64),
        noise=noise,
    )
    assert "c_crossattn" in out_am
    with pytest.raises(RuntimeError, match="attention_mask"):
        f2.extra_conds(attention_mask=torch.ones(1, 4, 4), noise=noise)

    # FLUX.3 refuses reference_latents_method and guidance fail-closed
    with pytest.raises(RuntimeError, match="reference_latents_method"):
        f3.extra_conds(reference_latents_method="offset", noise=noise)
    with pytest.raises(RuntimeError, match="guidance"):
        f3.extra_conds(guidance=3.5, noise=noise)

    # Verify reject_list_completeness._compute has 0 uncovered keys for both Flux2 & Flux3
    rlc_path = Path(_TESTS_DIR) / "reject_list_completeness.py"
    rlc_spec = importlib.util.spec_from_file_location("_rlc_d2", rlc_path)
    rlc = importlib.util.module_from_spec(rlc_spec)
    rlc_spec.loader.exec_module(rlc)
    f2_row = rlc._Model(
        "Flux2",
        "qf_flux2_modelpatcher.py",
        {"attention_mask", "guidance", "reference_latents", "reference_latents_method", "denoise_mask"},
        ("concat_cond", "encode_adm"),
    )
    f3_row = rlc._Model(
        "Flux3",
        "qf_flux3_modelpatcher.py",
        {"reference_latents", "denoise_mask"},
        ("concat_cond", "encode_adm"),
    )
    res2 = rlc._compute(_COMFY_ROOT, f2_row)
    res3 = rlc._compute(_COMFY_ROOT, f3_row)
    assert res2 is not None and res2[3] == [], f"Flux2 uncovered keys: {res2}"
    assert res3 is not None and res3[3] == [], f"Flux3 uncovered keys: {res3}"

    # FLUX.2 guidance, rope_options, and all 4 ref_latents_methods forwarded to session_begin
    x = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    ctx = torch.randn(1, 512, 32, dtype=torch.bfloat16)
    ref = torch.randn(1, 128, 4, 4, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    rope = {"scale_x": 1.25, "scale_y": 0.75, "shift_x": 2.0, "shift_y": -1.0}

    for method in ("index", "index_timestep_zero", "offset", "uxo"):
        m_i, e_i = _make_flux2_model(monkeypatch, guidance_embed=True)
        conds = m_i.extra_conds(
            cross_attn=ctx,
            reference_latents=[ref],
            reference_latents_method=method,
            guidance=4.25,
            noise=noise,
        )
        m_i._apply_model(
            x,
            torch.tensor([1.0]),
            c_crossattn=conds["c_crossattn"].cond,
            ref_latents=conds["ref_latents"].cond,
            ref_latents_method=conds["ref_latents_method"].cond,
            guidance=conds["guidance"].cond,
            transformer_options={"sample_sigmas": sigmas, "rope_options": rope},
        )
        opts = e_i.lib.begin_calls[-1]["opts"]
        assert opts["ref_latents_method"] == method
        assert opts["guidance"] == pytest.approx(4.25)
        assert opts["rope_options"] == rope

    # Invalid guidance / rope_options / ref_latents_method fail closed
    with pytest.raises(RuntimeError, match="unsupported reference_latents_method"):
        f2.extra_conds(reference_latents_method="invalid_mode", noise=noise)
    with pytest.raises(RuntimeError, match="guidance"):
        f2.extra_conds(guidance=float("nan"), noise=noise)
    with pytest.raises(RuntimeError, match="unsupported rope_options key"):
        q_f2._validate_rope_options({"bad_key": 1.0}, 1e-3, 1e3, "flux2")
    with pytest.raises(RuntimeError, match="must be 0.0 or in"):
        q_f2._validate_rope_options({"scale_x": 1e-6}, 1e-3, 1e3, "flux2")

    # ControlNet and c_concat refused on both
    for m in (f2, f3):
        with pytest.raises(RuntimeError, match="ControlNet"):
            m._apply_model(x, torch.tensor([1.0]), c_crossattn=ctx, control=object(), transformer_options={"sample_sigmas": sigmas})
        with pytest.raises(RuntimeError, match="c_concat"):
            m._apply_model(x, torch.tensor([1.0]), c_concat=x, c_crossattn=ctx, transformer_options={"sample_sigmas": sigmas})


# ── 7. Multi-Reference (up to 10 refs) + refs_speedup Provenance ─────────────


def test_multi_refs_10_and_refs_speedup_provenance(monkeypatch):
    # FLUX.2: 3 refs above small-ref exemption (256x256 / 64 tokens) + condition selection via provenance
    f2, eng2 = _make_flux2_model(monkeypatch)
    assert f2._SUPPORTS_COND_SELECT is True
    g = torch.Generator().manual_seed(23)
    refs3 = [torch.randn(1, 128, 32, 32, dtype=torch.bfloat16) for _ in range(3)]
    for idx, r in enumerate(refs3):
        px = torch.full((1, 512, 512, 3), 0.2, dtype=torch.float32)
        px[:, :128, :128, :] = torch.rand((1, 128, 128, 3), generator=g, dtype=torch.float32)
        qf_cs.register_latent_provenance(r, px)
    conds2 = f2.extra_conds(
        cross_attn=torch.randn(1, 32, 16, dtype=torch.bfloat16),
        reference_latents=refs3,
        noise=torch.zeros(1, 128, 32, 32, dtype=torch.bfloat16),
    )
    assert hasattr(conds2["ref_latents"], "cond")
    f2.set_refs_speedup(True)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)
    f2._apply_model(
        torch.randn(1, 128, 32, 32, dtype=torch.bfloat16),
        torch.tensor([1.0]),
        c_crossattn=conds2["c_crossattn"].cond,
        ref_latents=conds2["ref_latents"].cond,
        ref_latents_method=conds2["ref_latents_method"].cond,
        transformer_options={"sample_sigmas": sigmas},
    )
    opts2 = eng2.lib.begin_calls[-1]["opts"]
    assert "step_ref_keep_masks" in opts2 and len(opts2["step_ref_keep_masks"]) == 3
    assert all(isinstance(m, dict) and m["orig_tokens"] == 1024 for m in opts2["step_ref_keep_masks"])
    assert eng2.lib.step_refs_calls[-1]["num_refs"] == 3
    assert eng2.lib.step_refs_calls[-1]["image_slots"] == [0, 0, 0]

    # Explicit prefix_sparse_tail_full schedule emits cond_select_schedule
    f2_sched, eng2_sched = _make_flux2_model(monkeypatch)
    conds2_s = f2_sched.extra_conds(
        cross_attn=torch.randn(1, 32, 16, dtype=torch.bfloat16),
        reference_latents=refs3,
        noise=torch.zeros(1, 128, 4, 4, dtype=torch.bfloat16),
    )
    att = qf_cs.CondSelectAttachment(
        config=qf_cs.ConditionSelectConfig(
            enabled=True,
            schedule_mode="prefix_sparse_tail_full",
            dense_tail_steps=2,
        ),
        auto_bind=True,
    )
    f2_sched._apply_model(
        torch.randn(1, 128, 4, 4, dtype=torch.bfloat16),
        torch.tensor([1.0]),
        c_crossattn=conds2_s["c_crossattn"].cond,
        ref_latents=conds2_s["ref_latents"].cond,
        ref_latents_method=conds2_s["ref_latents_method"].cond,
        transformer_options={"sample_sigmas": sigmas, "qf_cond_select": att},
    )
    assert eng2_sched.lib.begin_calls[-1]["opts"]["cond_select_schedule"] == {
        "mode": "prefix_sparse_tail_full",
        "dense_tail_steps": 2,
    }

    # FLUX.3: 10 reference latents above small-ref exemption (256x256 / 64 tokens) + refs_speedup provenance
    f3, eng3 = _make_flux3_model(monkeypatch)
    assert f3._SUPPORTS_COND_SELECT is True
    g3 = torch.Generator().manual_seed(31)
    refs10 = [torch.randn(1, 128, 32, 32, dtype=torch.bfloat16) for _ in range(10)]
    for r in refs10:
        px3 = torch.full((1, 512, 512, 3), 0.2, dtype=torch.float32)
        px3[:, :128, :128, :] = torch.rand((1, 128, 128, 3), generator=g3, dtype=torch.float32)
        qf_cs.register_latent_provenance(r, px3)
    conds3 = f3.extra_conds(
        cross_attn=torch.randn(1, 80, 16, dtype=torch.bfloat16),
        reference_latents=refs10,
        noise=torch.zeros(1, 128, 32, 32, dtype=torch.bfloat16),
    )
    f3.set_refs_speedup(True)
    f3._apply_model(
        torch.randn(1, 128, 32, 32, dtype=torch.bfloat16),
        torch.tensor([1.0]),
        c_crossattn=conds3["c_crossattn"].cond,
        ref_latents=conds3["ref_latents"].cond,
        transformer_options={"sample_sigmas": sigmas},
    )
    opts3 = eng3.lib.begin_calls[-1]["opts"]
    assert "step_ref_keep_masks" in opts3 and len(opts3["step_ref_keep_masks"]) == 10
    assert all(isinstance(m, dict) and m["orig_tokens"] == 1024 for m in opts3["step_ref_keep_masks"])
    assert eng3.lib.step_refs_calls[-1]["num_refs"] == 10
    assert eng3.lib.step_refs_calls[-1]["image_slots"] == [0] * 10

    # Ref count > QF_MAX_STEP_REFS and bad channel count rejected fail-closed
    with pytest.raises(RuntimeError, match="at most"):
        f3.extra_conds(reference_latents=[refs10[0]] * (qfe.QF_MAX_STEP_REFS + 1))
    with pytest.raises(RuntimeError, match="must match 128"):
        f2.extra_conds(reference_latents=[torch.randn(1, 16, 4, 4)])

    # Missing qf_xfm_step_refs symbol rejected fail-closed on both
    f2_noref, _ = _make_flux2_model(monkeypatch, support_step_refs=False)
    f3_noref, _ = _make_flux3_model(monkeypatch, support_step_refs=False)
    with pytest.raises(RuntimeError, match="qf_xfm_step_refs"):
        f2_noref.extra_conds(reference_latents=[refs3[0]])
    with pytest.raises(RuntimeError, match="qf_xfm_step_refs"):
        f3_noref.extra_conds(reference_latents=[refs10[0]])


def test_register_builders_probe_checkpoint_and_wire_supported_models(tmp_path, monkeypatch):
    captured = []

    def _fake_family_build(
        deps, path, create_cfg, supported_cls, unet_cfg, model_cls, log_line,
        pinned_memory=False, weight_bit_mode="auto",
    ):
        supported = supported_cls(unet_cfg)
        captured.append((create_cfg, supported, unet_cfg, model_cls))
        return lambda loras: ("built", loras)

    monkeypatch.setattr(qfmp, "family_build", _fake_family_build)

    p_f2 = _write_mini_safetensors(
        tmp_path / "flux2_dev_32b_a8w4.safetensors",
        _flux2_bfl_tensors(hidden=6144, guidance=True),
    )
    res2 = q_f2.register({})(str(p_f2))
    assert res2 == ("built", [])
    assert captured[-1][0]["model_arch"] == "flux2"
    assert captured[-1][2]["hidden_size"] == 6144
    assert captured[-1][2]["guidance_embed"] is True
    assert captured[-1][1].sampling_settings["shift"] == pytest.approx(2.02)
    assert captured[-1][3] is q_f2.QFFlux2Model

    p_f3 = _write_mini_safetensors(
        tmp_path / "flux3_distilled_convrot.safetensors",
        _flux3_valid_tensors(fused_qkv=True, flow_map=True),
    )
    res3 = q_f3.register({})(str(p_f3))
    assert res3 == ("built", [])
    assert captured[-1][0]["model_arch"] == "flux3"
    assert captured[-1][2]["hidden_size"] == 3072
    assert captured[-1][2]["flow_map"] is True
    assert captured[-1][1].sampling_settings["shift"] == pytest.approx(1.93586)
    assert captured[-1][3] is q_f3.QFFlux3Model


# ── 8. Static Gates & Direct OpSec Hygiene Check on All New Files ────────────


def test_comfy_static_gates_and_opsec_on_new_files():
    # A. no_hardcoded_values_test & substrate_reference_test
    for gate_name in ("no_hardcoded_values_test.py", "substrate_reference_test.py"):
        spec = importlib.util.spec_from_file_location(f"_gate_{gate_name}", Path(_TESTS_DIR, gate_name))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.main() == 0, f"{gate_name} failed"

    # B. Direct Tier-1 / Tier-2 / Tier-3 OpSec scan across all 7 newly created files (even untracked)
    opsec_spec = importlib.util.spec_from_file_location(
        "_opsec_d2", Path(_TESTS_DIR, "public_opsec_ip_hygiene_test.py")
    )
    opsec = importlib.util.module_from_spec(opsec_spec)
    opsec_spec.loader.exec_module(opsec)

    new_files = (
        "qf_flux2_modelpatcher.py",
        "qf_flux3_modelpatcher.py",
        "configs/flux2/qf_native.json",
        "configs/flux2/transformer/config.json",
        "configs/flux3/qf_native.json",
        "configs/flux3/transformer/config.json",
        "tests/flux2_flux3_modelpatcher_test.py",
    )
    for rel in new_files:
        p = Path(_PLUGIN_DIR, rel)
        assert p.is_file(), f"Missing new file {rel}"
        txt = p.read_text(encoding="utf-8")
        # Tier 1 structural + hash scan
        for lno, line in enumerate(txt.splitlines(), 1):
            assert not opsec.PERSONAL_PATH_RE.search(line), f"T1-path {rel}:{lno}"
            assert not opsec.PRIVATE_SRC_EXT_RE.search(line), f"T1-ext {rel}:{lno}"
            assert not opsec.DRAFT_PLACEHOLDER_RE.search(line), f"T1-draft {rel}:{lno}"
            assert not opsec.PRIVATE_GH_URL_RE.search(line), f"T1-gh {rel}:{lno}"
        t1_hits = opsec.scan_five_channels(
            txt,
            idents=opsec.T1_IDENTS,
            ngrams=opsec.T1_NGRAMS,
            cjk=opsec.T1_CJK,
            allow_underscore=frozenset(),
            mask_safetensors=False,
            check_substr=False,
            check_non_cpp=False,
        )
        assert t1_hits == [], f"T1-hash hits in {rel}: {t1_hits}"

        # Tier 2 scan on qf_native.json display/notes
        if rel.endswith("qf_native.json"):
            data = json.loads(txt)
            pub_txt = "\n".join(str(data.get(k, "")) for k in ("display", "notes"))
            t2_hits = opsec.scan_five_channels(
                pub_txt,
                idents=opsec.T2_IDENTS,
                ngrams=opsec.T2_NGRAMS,
                cjk=opsec.T2_CJK,
                allow_underscore=opsec.T2_ALLOW_UNDERSCORE_TOKENS,
                mask_safetensors=True,
                check_substr=True,
                substr_by_len=opsec.T2_SUBSTR_BY_LEN,
                check_non_cpp=True,
                check_cas_default_doc=True,
            )
            assert t2_hits == [], f"T2-scan hits in {rel}: {t2_hits}"

        # Tier 3 scan on Python docstrings, comments, raises
        if rel.endswith(".py"):
            segs = []
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline):
                if tok.type == tokenize.COMMENT:
                    segs.append((tok.start[0], "comment", tok.string))
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if (
                        node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)
                    ):
                        segs.append((node.body[0].value.lineno, "doc", node.body[0].value.value))
                elif isinstance(node, ast.Raise) and node.exc is not None:
                    if opsec._exc_name(node.exc) in opsec.DEFAULT_RAISE_EXC_NAMES:
                        for s in opsec._extract_string_exprs(node.exc, extract_fstrings=True):
                            segs.append((node.lineno, "raise", s))
            for lno, kind, seg in segs:
                t3_hits = opsec.scan_five_channels(
                    seg,
                    idents=opsec.T3_IDENTS,
                    ngrams=opsec.T3_NGRAMS,
                    cjk=opsec.T3_CJK,
                    allow_underscore=opsec.T3_ALLOW_UNDERSCORE_TOKENS,
                    mask_safetensors=False,
                    check_substr=True,
                    substr_by_len=opsec.T3_SUBSTR_BY_LEN,
                    check_non_cpp=True,
                    check_cas_default_doc=True,
                )
                assert t3_hits == [], f"T3-{kind} hits in {rel}:{lno}: {t3_hits}"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
