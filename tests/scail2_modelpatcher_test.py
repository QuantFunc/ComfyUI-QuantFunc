"""Pure-CPU unit, boundary, and mutation tests for QFScail2Model (v0.0.31 Track 4 Phase 1):
  - qf_scail2_modelpatcher.py & qf_internal/model_patchers/families/scail2.py
  - configs/scail2/{qf_native.json, transformer/config.json}
  - qf_internal/introspection/safetensors_header.py (6-anchor priority + R3 plaintext format fallback)
  - example_workflows/QuantFunc-SCAIL2-{CharacterReplacement,Animation}.json
"""
import ctypes
import glob
import importlib
import json
import os
import struct
import sys
import types
from pathlib import Path
from unittest import mock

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
    pkg_name = "qf_native_t4_scail2_testpkg"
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
q_allow = importlib.import_module(f"{_PKG.__name__}.qf_internal.runtime_policy.allowlists")
q_hdr = importlib.import_module(f"{_PKG.__name__}.qf_internal.introspection.safetensors_header")
q_sc2 = importlib.import_module(f"{_PKG.__name__}.qf_scail2_modelpatcher")


def _write_safetensors(path, tensors, metadata=None, payloads=None):
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = bytearray()
    payloads = payloads or {}
    for name, (dtype, shape) in tensors.items():
        data = payloads.get(name, b"")
        start = len(blob)
        blob.extend(data)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(blob)],
        }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(blob)
    return str(path)


def _scail2_tensors(
    *,
    prefix="",
    dim=5120,
    in_dim=20,
    mask_dim=28,
    out_dim=16,
    ffn_dim=13824,
    clip_dim=1280,
    weight_dtype="F16",
    k_img_suffix=".weight",
    include_mask=True,
    num_blocks=40,
    extra=None,
):
    out = {
        f"{prefix}patch_embedding.weight": ("F32", [dim, in_dim, 1, 2, 2]),
        f"{prefix}patch_embedding_pose.weight": ("F32", [dim, in_dim, 1, 2, 2]),
        f"{prefix}head.modulation": ("F16", [1, 2, dim]),
        f"{prefix}head.head.weight": ("F16", [out_dim * 4, dim]),
        f"{prefix}img_emb.proj.1.weight": ("F16", [clip_dim, clip_dim]),
    }
    if include_mask:
        out[f"{prefix}patch_embedding_mask.weight"] = ("F32", [dim, mask_dim, 1, 2, 2])
    for b in range(num_blocks):
        out[f"{prefix}blocks.{b}.self_attn.q.weight"] = (weight_dtype, [dim, dim])
        out[f"{prefix}blocks.{b}.cross_attn.k_img{k_img_suffix}"] = (weight_dtype, [dim, dim])
        out[f"{prefix}blocks.{b}.ffn.0.weight"] = (weight_dtype, [ffn_dim, dim])
    if extra:
        out.update(extra)
    return out


class _FakeLib:
    def __init__(self, version="0.0.31"):
        self._qf_engine_version = tuple(int(p) for p in version.split(".")) if version else None
        self.begin_calls = []
        self.step_calls = []

    def qf_version(self):
        if self._qf_engine_version is None:
            return b"invalid"
        return ".".join(str(x) for x in self._qf_engine_version).encode("utf-8")

    def qf_xfm_session_begin(self, xfm, params_ptr, out_sess_ptr):
        bpx = params_ptr._obj
        opts = json.loads(bpx.options_json.decode("utf-8")) if bpx.options_json else {}
        av_cond_values = {}
        _dtype_map = {
            int(qfe.QF_DTYPE_FP16): (torch.float16, 2),
            int(qfe.QF_DTYPE_BF16): (torch.bfloat16, 2),
            int(qfe.QF_DTYPE_FP32): (torch.float32, 4),
        }
        for c in opts.get("av_conds") or ():
            raw_ptr = c.get("latent_ptr", 0) or 0
            ptr = int(raw_ptr, 0) if isinstance(raw_ptr, str) else int(raw_ptr)
            dims = tuple(int(d) for d in (c.get("latent_dims") or ()))
            dt_info = _dtype_map.get(int(c.get("latent_dtype", -1)))
            if ptr and dims and dt_info is not None:
                tdtype, elem_sz = dt_info
                numel = 1
                for d in dims:
                    numel *= d
                raw = ctypes.string_at(ptr, numel * elem_sz)
                buf = torch.frombuffer(bytearray(raw), dtype=tdtype).reshape(dims).clone()
                av_cond_values[c["kind"]] = buf
        self.begin_calls.append({
            "width": int(bpx.width),
            "height": int(bpx.height),
            "num_steps": int(bpx.num_steps),
            "max_context_dims": tuple(int(v) for v in bpx.max_context_dims),
            "opts": opts,
            "av_cond_values": av_cond_values,
        })
        out_sess_ptr._obj.value = 0x5000 + len(self.begin_calls)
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
    def __init__(self, version="0.0.31"):
        self.lib = _FakeLib(version=version)
        self.xfm = ctypes.c_void_p(0x5CA1)
        self.current_session = None
        self.step_count = 0
        self.sampler_step_count = 0
        self.device_id = None
        self.end_calls = 0

    def end_session_if_open(self):
        if self.current_session is not None:
            self.end_calls += 1
            self.current_session = None
            return (True, True)
        return (False, True)

    def _begin_native_call(self, missing_msg=""):
        return self.xfm

    def _end_native_call(self):
        pass


class _FakeClipVisionOut:
    def __init__(self, tensor):
        self.penultimate_hidden_states = tensor


def _make_model(version="0.0.31"):
    manifest = q_sc2._load_scail2_manifest()
    unet_cfg = {
        "image_model": "wan2.1",
        "model_type": "scail2",
        "dim": 5120,
        "in_dim": 20,
        "mask_dim": 28,
        "out_dim": 16,
        "clip_dim": 1280,
        "disable_unet_model_creation": True,
        "_qf_manifest": manifest,
    }
    mc = q_sc2._Scail2Supported(unet_cfg)
    eng = _FakeEngine(version=version)
    model = q_sc2.QFScail2Model(mc, eng, device="cpu")
    model.set_video_enhance(True)
    model.set_attn_backend("int8")
    return model, eng


def test_manifest_config_and_matches():
    manifest = q_sc2._load_scail2_manifest()
    tcfg = q_sc2._load_scail2_transformer_config()
    assert manifest["family"] == "scail2"
    assert manifest["min_engine_version"] == "0.0.31"
    assert manifest["sampling_settings"]["shift"] == 5.0
    assert len(manifest["file_hints"]["transformer1"]) == 5
    assert tcfg["_class_name"] == "SCAIL2WanModel"
    assert tcfg["image_model"] == "scail2"
    assert tcfg["in_dim"] == 20 and tcfg["mask_dim"] == 28 and tcfg["out_dim"] == 16
    assert q_sc2.matches("QuantFuncScail2Pipeline")
    assert q_sc2.matches("", "SCAIL2WanModel")
    assert not q_sc2.matches("WanPipeline", "WanTransformer3DModel")
    assert q_hdr.canonical_family("scail-2") == "scail2"
    assert q_hdr.canonical_family("scail_2") == "scail2"


def test_file_hints_1to1_ablation_and_zero_cross_family_collision():
    presets = {}
    excludes = {}
    for fp in glob.glob(os.path.join(_PLUGIN_DIR, "configs", "*", "qf_native.json")):
        pname = os.path.basename(os.path.dirname(fp))
        mf = json.loads(Path(fp).read_text(encoding="utf-8"))
        presets[pname] = list((mf.get("file_hints") or {}).get("transformer1") or ())
        efh = mf.get("exclude_file_hints")
        excludes[pname] = list(efh.get("transformer1") or []) if isinstance(efh, dict) else list(efh or [])

    sc_pats = presets["scail2"]
    sc_excl = excludes["scail2"]
    witnesses = [
        ("*scail*2*convrot*", "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"),
        ("*scail*2*fp8*", "wan2.1_14B_SCAIL_2_fp8_scaled.safetensors"),
        ("*scail*2*fp16*", "wan2.1_14B_SCAIL_2_fp16.safetensors"),
        ("*scail*2*nvfp4*", "scail2_14b_nvfp4.safetensors"),
        ("*scail*2*quantfunc*", "scail2_14b_quantfunc_int4.safetensors"),
    ]
    assert sc_pats == [pat for pat, _ in witnesses]
    for pat, fname in witnesses:
        accepted = [
            pname
            for pname, pats in presets.items()
            if qf_fh.name_matches_hints(fname, pats, exclude=excludes[pname])
        ]
        assert accepted == ["scail2"], f"{fname} matched {accepted}"
        ablated = [x for x in sc_pats if x != pat]
        assert not qf_fh.name_matches_hints(fname, ablated, exclude=sc_excl), (
            f"Removing {pat!r} failed to reject {fname}"
        )

    for refused in (
        "wan2.1_14B_SCAIL_2_mxfp8.safetensors",
        "wan2.1_14B_SCAIL_2_nvfp4_mxpf8_mix.safetensors",
        "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
        "wan2.1_SCAIL_preview_fp16.safetensors",
        "scail2_vae_fp16.safetensors",
        "scail2_text_encoder_fp8.safetensors",
        "scail2_umt5_xxl_fp8.safetensors",
        "scail2_t5_fp16.safetensors",
        "scail2_clip_vision_h.safetensors",
    ):
        assert not qf_fh.name_matches_hints(refused, sc_pats, exclude=sc_excl), f"Should refuse {refused}"


def test_6_anchor_detection_and_rejections(tmp_path):
    for pfx in ("", "model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
        p = _write_safetensors(tmp_path / f"ok_{len(pfx)}.safetensors", _scail2_tensors(prefix=pfx))
        q_hdr.verify_checkpoint_header_for_family(p, "scail2", model_config="scail2", transformer_name="mystery.safetensors")
        info = q_sc2._require_scail2_checkpoint(p)
        assert info["variant"] == "14b" and info["in_dim"] == 20 and info["mask_dim"] == 28

    # SCAIL-Preview (missing patch_embedding_mask.weight) must fall through to Wan rejection.
    preview_p = _write_safetensors(tmp_path / "preview.safetensors", _scail2_tensors(include_mask=False))
    with pytest.raises(RuntimeError, match="Wan 2.1"):
        q_hdr.verify_checkpoint_header_for_family(preview_p, "scail2", transformer_name="mystery.safetensors")
    with pytest.raises(RuntimeError, match="patch_embedding_mask.weight"):
        q_sc2._require_scail2_checkpoint(preview_p)

    # Forbidden extension hint must fail closed.
    vace_p = _write_safetensors(
        tmp_path / "vace_mix.safetensors",
        _scail2_tensors(extra={"vace_blocks.0.weight": ("F16", [16, 16])}),
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(vace_p, "scail2", transformer_name="mystery.safetensors")

    # Malformed 1.3B / wrong mask_dim / wrong head shape must fail closed.
    for tag, kw in (
        ("bad_13b", {"dim": 1536}),
        ("bad_in", {"in_dim": 36}),
        ("bad_mask", {"mask_dim": 16}),
        ("bad_out", {"out_dim": 48}),
    ):
        bad_p = _write_safetensors(tmp_path / f"{tag}.safetensors", _scail2_tensors(**kw))
        with pytest.raises(RuntimeError, match="geometry"):
            q_hdr.verify_checkpoint_header_for_family(bad_p, "scail2", transformer_name="mystery.safetensors")

    # Only bias on k_img (no linear weight) must NOT match 6-anchor.
    bias_only_p = _write_safetensors(tmp_path / "bias_only.safetensors", _scail2_tensors(k_img_suffix=".bias"))
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(bias_only_p, "scail2", transformer_name="mystery.safetensors")

    # Truncated multi-block and single-block checkpoints (!= 40) must both be rejected.
    for bad_n in (1, 2):
        trunc_p = _write_safetensors(tmp_path / f"trunc_{bad_n}.safetensors", _scail2_tensors(num_blocks=bad_n))
        with pytest.raises(RuntimeError, match="block count"):
            q_sc2._require_scail2_checkpoint(trunc_p)
        with pytest.raises(RuntimeError, match="contiguous"):
            q_hdr.verify_checkpoint_header_for_family(trunc_p, "scail2", transformer_name="mystery.safetensors")

    # Non-contiguous 40 blocks (missing layer 13, jumping to layer 40) MUST be rejected on both preflight & loader!
    gap_tensors = _scail2_tensors(num_blocks=40)
    for k in [k for k in gap_tensors if k.startswith("blocks.13.")]:
        v = gap_tensors.pop(k)
        gap_tensors[k.replace("blocks.13.", "blocks.40.", 1)] = v
    gap_p = _write_safetensors(tmp_path / "gap_layer13.safetensors", gap_tensors)
    with pytest.raises(RuntimeError, match="contiguous"):
        q_hdr.verify_checkpoint_header_for_family(gap_p, "scail2", transformer_name="mystery.safetensors")
    with pytest.raises(RuntimeError, match="contiguous"):
        q_sc2._require_scail2_checkpoint(gap_p)

    # Wrong FFN input dim [13824, 123] MUST be rejected on both preflight & loader!
    bad_ffn_tensors = _scail2_tensors(num_blocks=40)
    bad_ffn_tensors["blocks.0.ffn.0.weight"] = ("F16", [13824, 123])
    bad_ffn_p = _write_safetensors(tmp_path / "bad_ffn_in.safetensors", bad_ffn_tensors)
    with pytest.raises(RuntimeError, match="geometry"):
        q_hdr.verify_checkpoint_header_for_family(bad_ffn_p, "scail2", transformer_name="mystery.safetensors")
    with pytest.raises(RuntimeError, match="ffn.0.weight"):
        q_sc2._require_scail2_checkpoint(bad_ffn_p)

    # Packed 4-bit FFN [13824, 2560] (.qweight I8/U8) passes both preflight & loader;
    # 32-bit packed I32/U32 [13824, 640] is allowed by valid_packed_linear_in_dims / detect_family_from_keys / _require_scail2_checkpoint;
    # malformed 8-bit packed I8/U8 [13824, 640] (at most 2 nibbles/byte -> 1280 weights) MUST be rejected on both entrypoints!
    for ok_dt in ("I8", "U8"):
        assert q_hdr.valid_packed_linear_in_dims("blocks.0.ffn.0.qweight", 5120, ok_dt) == (5120, 2560)
        packed_ffn_tensors = _scail2_tensors(
            weight_dtype="I8",
            k_img_suffix=".qweight",
            extra={"blocks.0.cross_attn.k_img.wscales": ("F16", [5120, 80])},
        )
        packed_ffn_tensors.pop("blocks.0.ffn.0.weight")
        packed_ffn_tensors["blocks.0.ffn.0.qweight"] = (ok_dt, [13824, 2560])
        packed_ffn_p = _write_safetensors(tmp_path / f"packed_ffn_ok_{ok_dt}_2560.safetensors", packed_ffn_tensors)
        q_hdr.verify_checkpoint_header_for_family(packed_ffn_p, "scail2", transformer_name="mystery.safetensors")
        assert q_sc2._require_scail2_checkpoint(packed_ffn_p)["ffn_dim"] == 13824

    for ok32_dt in ("I32", "U32"):
        assert q_hdr.valid_packed_linear_in_dims("blocks.0.ffn.0.qweight", 5120, ok32_dt) == (5120, 2560, 640)
        packed32 = _scail2_tensors(
            weight_dtype="I8",
            k_img_suffix=".qweight",
            extra={"blocks.0.cross_attn.k_img.wscales": ("F16", [5120, 80])},
        )
        packed32.pop("blocks.0.ffn.0.weight")
        packed32["blocks.0.ffn.0.qweight"] = (ok32_dt, [13824, 640])
        shapes32 = {k: v[1] for k, v in packed32.items()}
        dtypes32 = {k: v[0] for k, v in packed32.items()}
        assert q_hdr.detect_family_from_keys(list(packed32), tensor_shapes=shapes32, tensor_dtypes=dtypes32) == "scail2"
        # Canonical format check still fails closed on I32/U32 qweight dtype (not geometry)
        packed32_p = _write_safetensors(tmp_path / f"packed_ffn_ok_{ok32_dt}_640.safetensors", packed32)
        with pytest.raises(RuntimeError, match="unsupported qweight dtype"):
            q_sc2._require_scail2_checkpoint(packed32_p)

    for blk_i in (0, 1, 39):
        for bad_dt in ("I8", "U8"):
            bad_packed = _scail2_tensors(
                weight_dtype="I8",
                k_img_suffix=".qweight",
                extra={"blocks.0.cross_attn.k_img.wscales": ("F16", [5120, 80])},
            )
            bad_packed.pop(f"blocks.{blk_i}.ffn.0.weight")
            bad_packed[f"blocks.{blk_i}.ffn.0.qweight"] = (bad_dt, [13824, 640])
            bad_packed_p = _write_safetensors(
                tmp_path / f"bad_packed_ffn_b{blk_i}_{bad_dt}_640.safetensors", bad_packed
            )
            with pytest.raises(RuntimeError, match="geometry"):
                q_hdr.verify_checkpoint_header_for_family(bad_packed_p, "scail2", transformer_name="mystery.safetensors")
            with pytest.raises(RuntimeError, match=f"blocks.{blk_i}.ffn.0.qweight"):
                q_sc2._require_scail2_checkpoint(bad_packed_p)

    # _SCAIL2_FORBIDDEN_EXT_HINTS must match configs/scail2/qf_native.json exactly (including double_/single_blocks.).
    manifest = q_sc2._load_scail2_manifest()
    assert tuple(manifest["exclude_tensor_hints"]) == q_hdr._SCAIL2_FORBIDDEN_EXT_HINTS
    for bad_hint in ("double_blocks.0.img_attn.weight", "single_blocks.0.linear1.weight"):
        bh_p = _write_safetensors(tmp_path / f"bad_{bad_hint.split('.')[0]}.safetensors", _scail2_tensors(extra={bad_hint: ("F16", [16, 16])}))
        with pytest.raises(RuntimeError):
            q_hdr.verify_checkpoint_header_for_family(bh_p, "scail2", transformer_name="mystery.safetensors")

    # Mutation arm (M14): moving 6-anchor detection after _WAN21_EXCLUDED_HINTS rejects valid SCAIL-2.
    valid_keys = list(_scail2_tensors().keys())
    assert q_hdr.detect_family_from_keys(valid_keys) == "scail2"
    assert any(any(h in k for k in valid_keys) for h in q_hdr._WAN21_EXCLUDED_HINTS)


def _scail2_fp8_scaled_tensors(*, num_blocks=40, scale_shape=(), extra=None):
    base = _scail2_tensors(weight_dtype="F8_E4M3", num_blocks=num_blocks)
    scales = {
        f"{k[:-len('.weight')]}.scale_weight": ("F32", list(scale_shape))
        for k, (dt, _sh) in base.items()
        if dt == "F8_E4M3" and k.endswith(".weight")
    }
    base.update(scales)
    base["scaled_fp8"] = ("F8_E4M3", [2])
    base["blocks.0.cross_attn.o.weight"] = ("F16", [5120, 5120])
    if extra:
        base.update(extra)
    return base


def test_r3_plaintext_format_fallback_and_legacy_strictness(tmp_path):
    # 1. Standard plaintext FP16 & BF16 accepted for scail2 when #95 absent and filename unmatched.
    for dt in ("F16", "BF16"):
        p = _write_safetensors(tmp_path / f"mystery_{dt}.safetensors", _scail2_tensors(weight_dtype=dt))
        q_hdr.verify_checkpoint_header_for_family(p, "scail2", transformer_name="mystery.safetensors")
        assert q_sc2._require_scail2_checkpoint(p)["naming"] == "comfy"
        # Stray .scale_weight on pure FP16/BF16 must be rejected.
        stray_p = _write_safetensors(
            tmp_path / f"mystery_{dt}_stray.safetensors",
            _scail2_tensors(weight_dtype=dt, extra={"blocks.0.self_attn.q.scale_weight": ("F32", [])}),
        )
        with pytest.raises(RuntimeError):
            q_hdr.verify_checkpoint_header_for_family(stray_p, "scail2", transformer_name="mystery.safetensors")

    # 2. Scalar-scaled FP8 (E4M3) with [] or [1] per-weight .scale_weight and F16 cross_attn.o accepted.
    fp8_scaled = _scail2_fp8_scaled_tensors(scale_shape=())
    fp8_ok_p = _write_safetensors(tmp_path / "mystery_fp8_scaled.safetensors", fp8_scaled)
    q_hdr.verify_checkpoint_header_for_family(fp8_ok_p, "scail2", transformer_name="mystery.safetensors")
    assert q_sc2._require_scail2_checkpoint(fp8_ok_p)["variant"] == "14b"
    fp8_s1_p = _write_safetensors(tmp_path / "mystery_fp8_s1.safetensors", _scail2_fp8_scaled_tensors(scale_shape=(1,)))
    q_hdr.verify_checkpoint_header_for_family(fp8_s1_p, "scail2", transformer_name="mystery.safetensors")

    # Block-quantized FP8 (.scale_weight shape [5120, 40]) and stray .scale_weight on F16 weight MUST be rejected.
    fp8_block_p = _write_safetensors(
        tmp_path / "mystery_fp8_block.safetensors",
        _scail2_fp8_scaled_tensors(num_blocks=1, scale_shape=(5120, 40)),
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fp8_block_p, "scail2", transformer_name="mystery.safetensors")
    fp8_stray_p = _write_safetensors(
        tmp_path / "mystery_fp8_stray.safetensors",
        _scail2_fp8_scaled_tensors(num_blocks=1, extra={"blocks.0.cross_attn.o.scale_weight": ("F32", [])}),
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fp8_stray_p, "scail2", transformer_name="mystery.safetensors")

    # 3. Bare FP8 (missing .scale_weight) MUST be rejected.
    fp8_bare = _scail2_tensors(weight_dtype="F8_E4M3")
    fp8_bare_p = _write_safetensors(tmp_path / "mystery_fp8_bare.safetensors", fp8_bare)
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fp8_bare_p, "scail2", transformer_name="mystery.safetensors")
    with pytest.raises(RuntimeError):
        q_sc2._require_scail2_checkpoint(fp8_bare_p)

    # 4. E5M2 FP8 (even with .scale_weight) MUST be rejected.
    fp8_e5m2 = _scail2_tensors(
        weight_dtype="F8_E5M2",
        extra={
            "blocks.0.self_attn.q.scale_weight": ("F32", []),
            "blocks.0.cross_attn.k_img.scale_weight": ("F32", []),
            "blocks.0.ffn.0.scale_weight": ("F32", []),
        },
    )
    fp8_e5m2_p = _write_safetensors(tmp_path / "mystery_e5m2.safetensors", fp8_e5m2)
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fp8_e5m2_p, "scail2", transformer_name="mystery.safetensors")

    # 5. mxfp8 (.comfy_quant) and nvfp4_mxpf8_mix (_quantization_metadata) MUST be rejected.
    cq_bytes = json.dumps({"format": "mxfp8", "block_size": 32}).encode("utf-8")
    mxfp8_p = _write_safetensors(
        tmp_path / "mystery_mxfp8.safetensors",
        _scail2_tensors(
            weight_dtype="F8_E4M3",
            extra={
                "blocks.0.self_attn.q.weight_scale": ("U8", [5120, 160]),
                "blocks.0.self_attn.q.comfy_quant": ("U8", [len(cq_bytes)]),
                "blocks.0.self_attn.q.scale_weight": ("F32", []),
                "blocks.0.cross_attn.k_img.scale_weight": ("F32", []),
                "blocks.0.ffn.0.scale_weight": ("F32", []),
            },
        ),
        payloads={"blocks.0.self_attn.q.comfy_quant": cq_bytes},
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(mxfp8_p, "scail2", transformer_name="mystery.safetensors")

    mix_meta = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.self_attn.q": {"format": "mxfp8"}}})}
    mix_p = _write_safetensors(tmp_path / "mystery_mix.safetensors", fp8_scaled, metadata=mix_meta)
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(mix_p, "scail2", transformer_name="mystery.safetensors")

    # 6. Spoofed sealed metadata on dense FP16 (both valid-looking and empty model_id) MUST be rejected.
    for meta in (
        {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "scail2_spoof_01"},
        {"quantfunc_metadata_kv": "1", "quantfunc_model_id": ""},
        {"qf_sealed": "99"},
    ):
        sp_p = _write_safetensors(tmp_path / f"spoof_{abs(hash(str(meta)))}.safetensors", _scail2_tensors(), metadata=meta)
        with pytest.raises(RuntimeError):
            q_hdr.verify_checkpoint_header_for_family(sp_p, "scail2", transformer_name="mystery.safetensors")

    # 7. Canonical int8_convrot (.comfy_quant) & QuantFunc 4-bit packed checkpoint accepted.
    int8_cq = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")
    int8_p = _write_safetensors(
        tmp_path / "mystery_int8.safetensors",
        _scail2_tensors(
            weight_dtype="I8",
            extra={
                "blocks.0.self_attn.q.weight_scale": ("F32", [5120, 1]),
                "blocks.0.self_attn.q.comfy_quant": ("U8", [len(int8_cq)]),
            },
        ),
        payloads={"blocks.0.self_attn.q.comfy_quant": int8_cq},
    )
    q_hdr.verify_checkpoint_header_for_family(int8_p, "scail2", transformer_name="mystery.safetensors")

    # Packed 4-bit weights with scale tensors validate via the canonical packed path (not plaintext fallback).
    q4_tensors = _scail2_tensors(
        weight_dtype="I8",
        k_img_suffix=".qweight",
        extra={"blocks.0.cross_attn.k_img.wscales": ("F16", [5120, 80])},
    )
    q4_p = _write_safetensors(tmp_path / "mystery_q4.safetensors", q4_tensors)
    q_hdr.verify_checkpoint_header_for_family(q4_p, "scail2", transformer_name="mystery.safetensors")

    # 8. Authentic Tier-2 sealed opaque slab accepted.
    slab_p = _write_safetensors(
        tmp_path / "mystery_sealed.safetensors",
        {"__qf_opaque_slab__": ("U8", [64])},
        metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "scail2_sealed_14b"},
        payloads={"__qf_opaque_slab__": b"\x00" * 64},
    )
    probed = q_hdr.verify_checkpoint_header_for_family(slab_p, "scail2", transformer_name="mystery.safetensors")
    assert probed is not None and probed["is_sealed_envelope"] is True

    # 9. Cross-family & legacy Wan plaintext FP16/FP8 MUST remain strictly refused!
    fp16_sc2 = _write_safetensors(tmp_path / "sc2_fp16.safetensors", _scail2_tensors(weight_dtype="F16"))
    with pytest.raises(RuntimeError, match="expected 'wan'"):
        q_hdr.verify_checkpoint_header_for_family(fp16_sc2, "wan", transformer_name="mystery.safetensors")

    wan_fp16 = _write_safetensors(
        tmp_path / "wan_fp16.safetensors",
        {
            "patch_embedding.weight": ("F32", [5120, 16, 1, 2, 2]),
            "head.modulation": ("F16", [1, 2, 5120]),
            "head.head.weight": ("F16", [64, 5120]),
            "blocks.0.self_attn.q.weight": ("F16", [5120, 5120]),
        },
    )
    with pytest.raises(RuntimeError, match="unquantized/dense"):
        q_hdr.verify_checkpoint_header_for_family(wan_fp16, "wan", transformer_name="mystery.safetensors")

    wan_fp8 = _write_safetensors(
        tmp_path / "wan_fp8.safetensors",
        {
            "patch_embedding.weight": ("F32", [5120, 16, 1, 2, 2]),
            "head.modulation": ("F16", [1, 2, 5120]),
            "head.head.weight": ("F16", [64, 5120]),
            "blocks.0.self_attn.q.weight": ("F8_E4M3", [5120, 5120]),
            "blocks.0.self_attn.q.scale_weight": ("F32", []),
        },
    )
    with pytest.raises(RuntimeError, match="unsupported FP8"):
        q_hdr.verify_checkpoint_header_for_family(wan_fp8, "wan", transformer_name="mystery.safetensors")


def test_rope_options_and_version_gate():
    manifest = q_sc2._load_scail2_manifest()
    assert q_sc2._validate_scail2_rope_options({"scale_t": 1.0, "shift_x": 120.5}, manifest) == {
        "scale_t": 1.0,
        "shift_x": 120.5,
    }
    for bad in (
        {"scale_t": 0.0},
        {"scale_x": -1.0},
        {"scale_y": 0.0001},
        {"scale_y": 1001.0},
        {"scale_t": float("nan")},
        {"scale_t": True},
        {"unknown": 1.0},
    ):
        with pytest.raises(RuntimeError):
            q_sc2._validate_scail2_rope_options(bad, manifest)

    # Engine < 0.0.31 or legacy/unparseable rejected fail-closed; >= 0.0.31 accepted.
    q_sc2._assert_scail2_min_engine_version(_FakeLib("0.0.31"), manifest)
    for bad_ver in ("0.0.30", "0.0.0", None):
        with pytest.raises(RuntimeError, match="0.0.31"):
            q_sc2._assert_scail2_min_engine_version(_FakeLib(bad_ver), manifest)


def test_extra_conds_concat_inpaint_and_refusals():
    model, _eng = _make_model()
    assert isinstance(model, comfy.model_base.WAN21_SCAIL2)

    # scale_latent_inpaint holds anchor frames untouched.
    anchor = torch.randn(1, 16, 2, 8, 8)
    assert model.scale_latent_inpaint(1.0, torch.randn_like(anchor), anchor) is anchor

    # concat_cond emits 4ch zeros when no mask is provided, and 4ch history_mask = 1 - mask otherwise.
    noise = torch.zeros(1, 16, 4, 8, 8)
    cc_zero = model.concat_cond(noise=noise, device="cpu")
    assert tuple(cc_zero.shape) == (1, 4, 4, 8, 8) and float(cc_zero.abs().max()) == 0.0
    dm = torch.ones(1, 1, 4, 8, 8)
    dm[:, :, :2] = 0.0
    cc_hist = model.concat_cond(noise=noise, denoise_mask=dm, device="cpu")
    assert tuple(cc_hist.shape) == (1, 4, 4, 8, 8)
    assert torch.all(cc_hist[:, :, :2] == 1.0) and torch.all(cc_hist[:, :, 2:] == 0.0)

    # extra_conds carries SCAIL-2 multi-reference [additional..., primary], pose, masks, clip_fea, ref_mask_flag.
    ref0 = torch.randn(1, 16, 1, 8, 8)
    ref1 = torch.randn(1, 16, 1, 8, 8)
    pose = torch.randn(1, 16, 4, 4, 4)
    dmask = torch.zeros(1, 4, 28, 4, 4)
    rmask = torch.zeros(1, 6, 28, 8, 8)
    clip_h = torch.randn(1, 257, 1280)
    out = model.extra_conds(
        noise=noise,
        device="cpu",
        cross_attn=torch.randn(1, 12, 4096),
        reference_latents=[ref0, ref1],
        pose_video_latent=pose,
        driving_mask_28ch=dmask,
        ref_mask_28ch=rmask,
        ref_mask_flag=False,
        clip_vision_output=_FakeClipVisionOut(clip_h),
    )
    assert tuple(out["reference_latent"].cond.shape) == (1, 20, 2, 8, 8)
    assert tuple(out["pose_latents"].cond.shape) == (1, 20, 4, 4, 4)
    assert tuple(out["sam_latents"].cond.shape) == (1, 28, 4, 4, 4)
    assert tuple(out["ref_mask_latents"].cond.shape) == (1, 28, 6, 8, 8)
    assert out["ref_mask_flag"].cond is False
    assert tuple(out["clip_fea"].cond.shape) == (1, 257, 1280)

    # Non-bool ref_mask_flag & ignored legacy keys fail closed.
    with pytest.raises(RuntimeError, match="ref_mask_flag"):
        model.extra_conds(noise=noise, device="cpu", ref_mask_flag=0)
    for bad_key in ("vace_context", "time_dim_concat", "context_latents", "concat_latent_image", "concat_mask_index"):
        with pytest.raises(RuntimeError, match=bad_key):
            model.extra_conds(noise=noise, device="cpu", **{bad_key: torch.zeros(1)})


def test_apply_model_pose_toggle_strips_driving_mask_and_preserves_state():
    model, eng = _make_model()
    x = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
    cc = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    ref = torch.randn(1, 20, 1, 8, 8, dtype=torch.bfloat16)
    rmask = torch.zeros(1, 28, 5, 8, 8, dtype=torch.bfloat16)
    pose = torch.randn(1, 20, 4, 4, 4, dtype=torch.bfloat16)
    dmask = torch.zeros(1, 28, 4, 4, 4, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
    topts = {"sample_sigmas": sigmas, "uuids": ["cond"]}

    # Uses real qfe.validate_session_options (no mocking).
    # Step 0: pose + driving_mask present, ref_mask_flag=False preserved verbatim!
    model._apply_model(
        x, sigmas[0:1], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref, ref_mask_latents=rmask, pose_latents=pose, sam_latents=dmask,
        ref_mask_flag=False,
    )
    assert len(eng.lib.begin_calls) == 1
    opts0 = eng.lib.begin_calls[0]["opts"]
    assert opts0["ref_mask_flag"] is False
    assert [c["kind"] for c in opts0["av_conds"]] == ["ref_latent", "pose_latent", "ref_mask", "driving_mask"]
    assert eng.lib.step_calls[0]["step_index"] == 0
    key0 = eng.lib.step_calls[0]["cfg_context_key"]

    # Seed a real-shape bound CFG pair {(s0, s1, k0, k1): int(pair_key)} to verify reopen preserves CFG binding.
    model._sess_cfg_pairs = {(8, 8, 0, 1): 7}
    model._bound_cfg_pairs = {(8, 8, 0, 1): 7}

    # Step 1: pose_latents drops to None (pose_end < 1) while sam_latents is still supplied -> MUST strip driving_mask!
    model._apply_model(
        x, sigmas[1:2], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref, ref_mask_latents=rmask, pose_latents=None, sam_latents=dmask,
        ref_mask_flag=False,
    )
    assert len(eng.lib.begin_calls) == 2
    opts1 = eng.lib.begin_calls[1]["opts"]
    assert [c["kind"] for c in opts1["av_conds"]] == ["ref_latent", "ref_mask"]
    assert opts1["ref_mask_flag"] is False
    assert opts1.get("cfg_context_pairs") == [{"pair_key": 7, "seq0": 8, "seq1": 8, "key_b0": 0, "key_b1": 1}]
    assert eng.lib.step_calls[1]["step_index"] == 1
    assert model._step_i == 2
    assert eng.lib.step_calls[1]["cfg_context_key"] == key0
    assert model._bound_cfg_pairs == {(8, 8, 0, 1): 7}

    # Step 2: pose_latents returns -> driving_mask re-attached, step_index stays 2!
    model._apply_model(
        x, sigmas[2:3], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref, ref_mask_latents=rmask, pose_latents=pose, sam_latents=dmask,
        ref_mask_flag=False,
    )
    assert len(eng.lib.begin_calls) == 3
    opts2 = eng.lib.begin_calls[2]["opts"]
    assert [c["kind"] for c in opts2["av_conds"]] == ["ref_latent", "pose_latent", "ref_mask", "driving_mask"]
    assert eng.lib.step_calls[2]["step_index"] == 2
    assert model._step_i == 3


def test_bf16_fp32_noncontig_cond_reuse_tensor_swap_and_fp32_clip():
    model, eng = _make_model()
    x = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
    cc = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    # FP32 + non-contiguous conditioning tensors persisted across steps
    ref_a = torch.randn(1, 20, 1, 8, 8, dtype=torch.float32).transpose(-1, -2)
    ref_b = torch.randn(1, 20, 1, 8, 8, dtype=torch.float32).transpose(-1, -2)
    assert not ref_a.is_contiguous()
    clip_fp32 = torch.randn(1, 16, 1280, dtype=torch.float32)
    sigmas = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
    topts = {"sample_sigmas": sigmas, "uuids": ["cond"]}

    # Steps 0 & 1 reuse the exact same tensor objects -> ONLY 1 session opened; clip_vision_fea stays FP32
    model._apply_model(
        x, sigmas[0:1], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref_a, clip_fea=clip_fp32, ref_mask_flag=True,
    )
    model._apply_model(
        x, sigmas[1:2], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref_a, clip_fea=clip_fp32, ref_mask_flag=True,
    )
    assert len(eng.lib.begin_calls) == 1
    av0 = {c["kind"]: c for c in eng.lib.begin_calls[0]["opts"]["av_conds"]}
    assert av0["ref_latent"]["latent_dtype"] == qfe.QF_DTYPE_BF16
    assert av0["clip_vision_fea"]["latent_dtype"] == qfe.QF_DTYPE_FP32

    # Swapping to a different same-shape same-dtype tensor MUST reopen session while preserving step/CFG state
    model._sess_cfg_pairs = {(8, 8, 0, 1): 9}
    model._bound_cfg_pairs = {(8, 8, 0, 1): 9}
    model._apply_model(
        x, sigmas[2:3], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref_b, clip_fea=clip_fp32, ref_mask_flag=True,
    )
    assert len(eng.lib.begin_calls) == 2
    assert eng.lib.begin_calls[1]["opts"].get("cfg_context_pairs") == [
        {"pair_key": 9, "seq0": 8, "seq1": 8, "key_b0": 0, "key_b1": 1}
    ]
    assert eng.lib.step_calls[2]["step_index"] == 2
    assert model._bound_cfg_pairs == {(8, 8, 0, 1): 9}

    # torch.inference_mode() tensors do not track _version (must not raise RuntimeError)
    m_inf, e_inf = _make_model()
    with torch.inference_mode():
        xi = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
        cci = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
        ctxi = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
        ri_a = torch.randn(1, 20, 1, 8, 8, dtype=torch.float32)
        ri_b = torch.randn(1, 20, 1, 8, 8, dtype=torch.float32)
        ci = torch.randn(1, 16, 1280, dtype=torch.float32)
        si = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
        ti = {"sample_sigmas": si, "uuids": ["cond"]}
        assert ri_a.is_inference()
        m_inf._apply_model(xi, si[0:1], c_concat=cci, c_crossattn=ctxi, transformer_options=ti, reference_latent=ri_a, clip_fea=ci, ref_mask_flag=True)
        m_inf._apply_model(xi, si[1:2], c_concat=cci, c_crossattn=ctxi, transformer_options=ti, reference_latent=ri_a, clip_fea=ci, ref_mask_flag=True)
        assert len(e_inf.lib.begin_calls) == 1
        m_inf._apply_model(xi, si[2:3], c_concat=cci, c_crossattn=ctxi, transformer_options=ti, reference_latent=ri_b, clip_fea=ci, ref_mask_flag=True)
        assert len(e_inf.lib.begin_calls) == 2
        assert e_inf.lib.step_calls[2]["step_index"] == 2

    # torch.inference_mode() temp tensor id() reuse & in-place mutation MUST trigger reopen!
    m_reuse, e_reuse = _make_model()
    with torch.inference_mode():
        xr = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
        ccr = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
        ctxr = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
        sr = torch.tensor([1.0, 0.7, 0.3, 0.0], dtype=torch.float32)
        tr = {"sample_sigmas": sr, "uuids": ["cond"]}

        def _temp_ref(fill_val):
            return torch.full((1, 20, 1, 8, 8), fill_val, dtype=torch.float32)

        # Even if temporary inference tensors reuse identical Python id() across steps, different content MUST reopen!
        t_tmp0 = _temp_ref(1.0)
        m_reuse._apply_model(xr, sr[0:1], c_concat=ccr, c_crossattn=ctxr, transformer_options=tr, reference_latent=t_tmp0, ref_mask_flag=True)
        assert len(e_reuse.lib.begin_calls) == 1
        del t_tmp0
        t_tmp1 = _temp_ref(2.0)
        with mock.patch("builtins.id", return_value=0xDEADBEEF):
            m_reuse._apply_model(xr, sr[1:2], c_concat=ccr, c_crossattn=ctxr, transformer_options=tr, reference_latent=t_tmp1, ref_mask_flag=True)
        assert len(e_reuse.lib.begin_calls) == 2
        assert e_reuse.lib.step_calls[1]["step_index"] == 1

        # Same content on a fresh inference tensor (simulating CONDRegular.concat per step) -> ZERO extra reopen!
        t_tmp2 = _temp_ref(2.0)
        m_reuse._apply_model(xr, sr[2:3], c_concat=ccr, c_crossattn=ctxr, transformer_options=tr, reference_latent=t_tmp2, ref_mask_flag=True)
        assert len(e_reuse.lib.begin_calls) == 2

        # In-place mutation of an inference tensor (no _version bump) MUST trigger reopen!
        t_tmp2.fill_(3.0)
        m_reuse._apply_model(xr, sr[2:3], c_concat=ccr, c_crossattn=ctxr, transformer_options=tr, reference_latent=t_tmp2, ref_mask_flag=True)
        assert len(e_reuse.lib.begin_calls) == 3


def test_single_gpu_b2_and_2gpu_cfg_parallel_dispatch():
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    x2 = torch.zeros(2, 16, 4, 8, 8, dtype=torch.bfloat16)
    cc2 = torch.zeros(2, 4, 4, 8, 8, dtype=torch.bfloat16)
    ctx2 = torch.randn(2, 8, 4096, dtype=torch.bfloat16)
    topts = {"sample_sigmas": sigmas, "cond_or_uncond": [0, 1], "uuids": ["c0", "u0"]}

    ref1 = torch.randn(1, 20, 1, 8, 8, dtype=torch.bfloat16)
    pose1 = torch.randn(1, 20, 4, 4, 4, dtype=torch.bfloat16)
    rmask1 = torch.zeros(1, 28, 5, 8, 8, dtype=torch.bfloat16)
    dmask1 = torch.zeros(1, 28, 4, 4, 4, dtype=torch.bfloat16)
    clip1 = torch.randn(1, 16, 1280, dtype=torch.float32)

    def _concat_b2_conds():
        return {
            "reference_latent": torch.cat([ref1, ref1], dim=0),
            "pose_latents": torch.cat([pose1, pose1], dim=0),
            "ref_mask_latents": torch.cat([rmask1, rmask1], dim=0),
            "sam_latents": torch.cat([dmask1, dmask1], dim=0),
            "clip_fea": torch.cat([clip1, clip1], dim=0),
            "ref_mask_flag": False,
        }

    # 1. Single-GPU B=2 with ALL 5 visual conds at shape[0]==2 (real CFG > 1.0):
    #    Reduces to [1, ...] for session, opens 1 session across 2 steps with fresh CONDRegular.concat tensors,
    #    runs 2 steps/call, and skips redundant per-row _cond_bundle_matches_bound / torch.equal inside the batch loop!
    m1, e1 = _make_model()
    assert m1._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True, transformer_options=topts) is False
    with (
        mock.patch.object(m1, "_dispatch_cfg_parallel_b2", wraps=m1._dispatch_cfg_parallel_b2) as spy1,
        mock.patch.object(m1, "_cond_bundle_matches_bound", wraps=m1._cond_bundle_matches_bound) as spy_match,
    ):
        m1._apply_model(x2, torch.tensor([1.0, 1.0]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts, **_concat_b2_conds())
        assert spy_match.call_count == 0
        m1._apply_model(x2, torch.tensor([0.5, 0.5]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts, **_concat_b2_conds())
        assert spy_match.call_count == 1
    assert spy1.call_count == 2
    assert len(e1.lib.begin_calls) == 1
    assert all(c["latent_dims"][0] == 1 for c in e1.lib.begin_calls[0]["opts"]["av_conds"])
    assert len(e1.lib.begin_calls[0]["opts"]["av_conds"]) == 5
    assert len(e1.lib.step_calls) == 4

    # 1b. Mixed B=1 broadcast + B=2 conds on single-GPU B=2 works cleanly
    m1b, e1b = _make_model()
    m1b._apply_model(
        x2, torch.tensor([1.0, 1.0]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts,
        reference_latent=torch.cat([ref1, ref1], dim=0), clip_fea=clip1, ref_mask_flag=True,
    )
    assert len(e1b.lib.begin_calls) == 1 and len(e1b.lib.step_calls) == 2

    # 1c. Invalid batch dim (shape[0] == 3 when batch == 2) fails closed
    with pytest.raises(RuntimeError, match="reference_latent"):
        m1b._apply_model(
            x2, torch.tensor([0.5, 0.5]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts,
            reference_latent=torch.cat([ref1, ref1, ref1], dim=0),
        )

    # 1d. Non-uniform B=2 conds (row 0 != row 1 across ALL 5 visual conds) on single-GPU:
    #     runs per-row with preserved reopen and binds exact row-0 then row-1 tensor contents on every cond!
    ref_other = torch.full_like(ref1, 3.25)
    pose_other = torch.full_like(pose1, -2.5)
    dmask_other = torch.full_like(dmask1, 0.75)
    rmask_other = torch.full_like(rmask1, -0.5)
    clip_other = torch.full_like(clip1, 4.5)
    nonuniform_5_conds = {
        "reference_latent": torch.cat([ref1, ref_other], dim=0),
        "pose_latents": torch.cat([pose1, pose_other], dim=0),
        "sam_latents": torch.cat([dmask1, dmask_other], dim=0),
        "ref_mask_latents": torch.cat([rmask1, rmask_other], dim=0),
        "clip_fea": torch.cat([clip1, clip_other], dim=0),
        "ref_mask_flag": True,
    }
    expected_row0 = {
        "ref_latent": ref1.to(torch.bfloat16),
        "pose_latent": pose1.to(torch.bfloat16),
        "driving_mask": dmask1.to(torch.bfloat16),
        "ref_mask": rmask1.to(torch.bfloat16),
        "clip_vision_fea": clip1,
    }
    expected_row1 = {
        "ref_latent": ref_other.to(torch.bfloat16),
        "pose_latent": pose_other.to(torch.bfloat16),
        "driving_mask": dmask_other.to(torch.bfloat16),
        "ref_mask": rmask_other.to(torch.bfloat16),
        "clip_vision_fea": clip_other,
    }
    m1d, e1d = _make_model()
    m1d._apply_model(
        x2, torch.tensor([1.0, 1.0]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts,
        **nonuniform_5_conds,
    )
    assert len(e1d.lib.begin_calls) == 2
    assert len(e1d.lib.step_calls) == 2
    assert e1d.lib.step_calls[0]["step_index"] == 0 and e1d.lib.step_calls[1]["step_index"] == 0
    for kind in expected_row0:
        assert torch.equal(e1d.lib.begin_calls[0]["av_cond_values"][kind], expected_row0[kind])
        assert torch.equal(e1d.lib.begin_calls[1]["av_cond_values"][kind], expected_row1[kind])
        assert not torch.equal(expected_row0[kind], expected_row1[kind])

    # 2. 2-GPU cfg_parallel B=2 WITH ALL 5 visual conds (uniform rows):
    #    Validates row equality, reduces av_conds to [1, ...], dispatches in ONE _dispatch_cfg_parallel_b2 call
    m2, e2 = _make_model()
    m2.set_parallel_config({"strategy": "cfg_parallel", "devices": [0, 1]})
    assert m2._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True, transformer_options=topts) is True
    with (
        mock.patch.object(m2, "_prepare_step0_b2_cfg_pair", return_value=(None, False)),
        mock.patch.object(m2, "_dispatch_cfg_parallel_b2", return_value=True) as spy2,
    ):
        m2._apply_model(x2, torch.tensor([1.0, 1.0]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts, **_concat_b2_conds())
    assert spy2.call_count == 1
    assert len(e2.lib.begin_calls) == 1
    assert all(c["latent_dims"][0] == 1 for c in e2.lib.begin_calls[0]["opts"]["av_conds"])
    assert len(e2.lib.begin_calls[0]["opts"]["av_conds"]) == 5
    assert len(e2.lib.step_calls) == 0

    # 2b. 2-GPU cfg_parallel B=2 with NON-UNIFORM rows across ALL 5 visual conds:
    #     refuses shared B=2 dispatch, falls back per-row with exact row-0 then row-1 tensor contents!
    m2n, e2n = _make_model()
    m2n.set_parallel_config({"strategy": "cfg_parallel", "devices": [0, 1]})
    with mock.patch.object(m2n, "_dispatch_cfg_parallel_b2", wraps=m2n._dispatch_cfg_parallel_b2) as spy2n:
        m2n._apply_model(
            x2, torch.tensor([1.0, 1.0]), c_concat=cc2, c_crossattn=ctx2, transformer_options=topts,
            **nonuniform_5_conds,
        )
    assert spy2n.call_count == 0
    assert len(e2n.lib.begin_calls) == 2
    assert len(e2n.lib.step_calls) == 2
    for kind in expected_row0:
        assert torch.equal(e2n.lib.begin_calls[0]["av_cond_values"][kind], expected_row0[kind])
        assert torch.equal(e2n.lib.begin_calls[1]["av_cond_values"][kind], expected_row1[kind])


def test_multigpu_parallel_policy_boundaries():
    model, _eng = _make_model()

    model.set_parallel_config({"strategy": "auto", "devices": [0, 1]})
    assert model._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is True
    model.set_parallel_config({"strategy": "cfg_parallel", "devices": [0, 1]})
    assert model._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is True

    # 4-GPU Ulysses SP and 3-GPU StageSplit run B=1 per call (no B=2 CFG-parallel).
    model.set_parallel_config({"strategy": "auto", "devices": [0, 1, 2]})
    assert model._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is False
    model.set_parallel_config({"strategy": "auto", "devices": [0, 1, 2, 3]})
    assert model._can_cfg_parallel_b2(2, [1.0, 1.0], symmetric=True) is False

    # HybridCfgSp and odd-world cfg_parallel fail closed explicitly.
    model.set_parallel_config({"strategy": "hybrid_cfg_sp", "devices": [0, 1, 2, 3]})
    with pytest.raises(RuntimeError, match="hybrid_cfg_sp"):
        model._validate_parallel_policy(2)
    with pytest.raises(RuntimeError, match="hybrid_cfg_sp"):
        model._make_cfg_crossattn_cond(torch.randn(1, 4, 4096))

    model.set_parallel_config({"strategy": "cfg_parallel", "devices": [0, 1, 2]})
    with pytest.raises(RuntimeError, match="2 GPUs"):
        model._validate_parallel_policy(2)
    with pytest.raises(RuntimeError, match="2 GPUs"):
        model._make_cfg_crossattn_cond(torch.randn(1, 4, 4096))


def test_phase2_allowlist_ref_mask_flag_pending():
    assert "ref_mask_flag" in q_allow.SESSION_OPTIONS_ALLOWLIST
    assert "step_cache_diff_beta" in q_allow.SESSION_OPTIONS_ALLOWLIST
    assert len(q_allow.SESSION_OPTIONS_ALLOWLIST) == 50


def test_workflows_and_loader_layout_js():
    js_txt = (Path(_PLUGIN_DIR) / "web" / "quantfunc_loader_layout.js").read_text(encoding="utf-8")
    assert "QuantFuncScail2Loader: LAYOUT_7_BASE," in js_txt
    assert "QuantFuncScail2Loader: []," in js_txt

    for fname, want_rep in (
        ("QuantFunc-SCAIL2-CharacterReplacement.json", True),
        ("QuantFunc-SCAIL2-Animation.json", False),
    ):
        wf_path = Path(_PLUGIN_DIR) / "example_workflows" / fname
        doc = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in doc["nodes"]}
        link_ids = {lk[0] for lk in doc["links"]}
        assert len(link_ids) == len(doc["links"])

        for lk in doc["links"]:
            _lid, src_id, src_slot, dst_id, dst_slot, ltype = lk
            assert nodes_by_id[src_id]["outputs"][src_slot]["type"] == ltype
            assert nodes_by_id[dst_id]["inputs"][dst_slot]["type"] == ltype
            assert nodes_by_id[dst_id]["inputs"][dst_slot]["link"] == _lid

        loader = next(n for n in doc["nodes"] if n["type"] == "QuantFuncScail2Loader")
        assert loader["properties"]["qf_layout"] == 12
        assert loader["properties"]["qf_sol_version"] == 3
        assert len(loader["widgets_values"]) == 11
        assert loader["widgets_values_named"]["model_config"] == "scail2"

        fclip = next(n for n in doc["nodes"] if n["type"] == "QuantFuncFastCLIP")
        assert fclip["widgets_values_named"]["attention_backend"] == "int8"

        ks = next(n for n in doc["nodes"] if n["type"] == "KSampler")
        assert ks["widgets_values"][1] in ("fixed", "increment", "decrement", "randomize")

        scail = next(n for n in doc["nodes"] if n["type"] == "WanSCAILToVideo")
        assert scail["widgets_values_named"]["replacement_mode"] is want_rep
        assert scail["widgets_values"][4:9] == [1.0, 0.0, 1.0, 0, 5]
        assert scail["widgets_values"][-1] is want_rep
        assert len(scail["widgets_values"]) == 10

        cmask = next(n for n in doc["nodes"] if n["type"] == "SCAIL2ColoredMask")
        assert cmask["widgets_values_named"]["replacement_mode"] is want_rep

        note = next(n for n in doc["nodes"] if n["type"] == "MarkdownNote")
        assert note["widgets_values"][0] == note["widgets_values_named"]["text"]


def test_r4_scail2_block_scaled_weight_scale_rejected_and_unknown_apply_kwargs_refused(tmp_path):
    """Item #7: Reject non-scalar/FP8 .weight_scale spoofed plaintext & misspelled conditioning kwargs like pose_latent."""
    # 1a. Fake plaintext BF16 with 2D F32 [40, 40] block-scaled .weight_scale MUST be rejected
    fake_2d_ws = _write_safetensors(
        tmp_path / "fake_block_scaled_2d.safetensors",
        _scail2_tensors(
            weight_dtype="BF16",
            extra={"blocks.0.self_attn.q.weight_scale": ("F32", [40, 40])},
        ),
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fake_2d_ws, "scail2", transformer_name="mystery.safetensors")

    # 1b. Fake plaintext F8_E4M3 carrying .weight_scale (even scalar []) MUST be rejected
    fake_fp8_ws = _write_safetensors(
        tmp_path / "fake_fp8_weight_scale.safetensors",
        _scail2_tensors(
            weight_dtype="F8_E4M3",
            extra={
                "blocks.0.self_attn.q.scale_weight": ("F32", []),
                "blocks.0.cross_attn.k_img.scale_weight": ("F32", []),
                "blocks.0.ffn.0.scale_weight": ("F32", []),
                "blocks.0.self_attn.q.weight_scale": ("F32", []),
            },
        ),
    )
    with pytest.raises(RuntimeError):
        q_hdr.verify_checkpoint_header_for_family(fake_fp8_ws, "scail2", transformer_name="mystery.safetensors")

    # 2. _apply_model refuses misspelled/unknown conditioning kwarg (singular pose_latent), allows standard ComfyUI kwargs
    model, _eng = _make_model()
    x = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
    cc = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 8, 4096, dtype=torch.bfloat16)
    t = torch.tensor([0.5], dtype=torch.float32)

    with pytest.raises(RuntimeError, match="pose_latent"):
        model._apply_model(
            x, t, c_concat=cc, c_crossattn=ctx, transformer_options={"sample_sigmas": torch.tensor([0.5, 0.0])},
            pose_latent=torch.zeros(1, 20, 4, 4, 4, dtype=torch.bfloat16),
        )

    # Standard ComfyUI pass-through kwargs (e.g. y, c_crossattn_lens) alongside valid SCAIL-2 kwargs remain accepted
    out = model._apply_model(
        x, t, c_concat=cc, c_crossattn=ctx, transformer_options={"sample_sigmas": torch.tensor([0.5, 0.0])},
        y=None, c_crossattn_lens=[8],
    )
    assert tuple(out.shape) == (1, 16, 4, 8, 8)


def test_real_register_cfg_parallel_pair_to_reopen_with_preserved_state():
    """Part B #4: real _register_cfg_parallel_pair -> _reopen_with_preserved_state preserves cfg_context_pairs."""
    model, eng = _make_model()
    x = torch.zeros(1, 16, 4, 8, 8, dtype=torch.bfloat16)
    cc = torch.zeros(1, 4, 4, 8, 8, dtype=torch.bfloat16)
    ctx = torch.randn(1, 12, 4096, dtype=torch.bfloat16)
    ref_a = torch.randn(1, 20, 1, 8, 8, dtype=torch.bfloat16)
    ref_b = torch.randn(1, 20, 1, 8, 8, dtype=torch.bfloat16)
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    topts = {"sample_sigmas": sigmas, "uuids": ["cond"]}

    # Initial step opens session 1
    model._apply_model(
        x, sigmas[0:1], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref_a, ref_mask_flag=True,
    )
    assert len(eng.lib.begin_calls) == 1

    # Register a REAL CFG-parallel pair through session_mixin._register_cfg_parallel_pair
    reg = model._register_cfg_parallel_pair(
        12, 8, 100, 101, [0.1, 0.2], [0.3, 0.4], "d0", "d1", reset_existing=False, preserve_step_state=True
    )
    assert reg is not None
    pair_key, need_opt, _req_seq = reg
    assert need_opt is True
    assert model._sess_cfg_pairs == {(12, 8, 100, 101): int(pair_key)}
    # Clear pending staging slots to simulate an already-open session before cond swap triggers reopen
    model._clear_pending_cfg_state(clear_session_cfg=False)
    assert model._pending_cfg_begin_pairs is None

    # Step 1 swaps ref_a -> ref_b -> calls _reopen_with_preserved_state -> MUST reconstruct cfg_context_pairs!
    model._apply_model(
        x, sigmas[1:2], c_concat=cc, c_crossattn=ctx, transformer_options=topts,
        reference_latent=ref_b, ref_mask_flag=True,
    )
    assert len(eng.lib.begin_calls) == 2
    reopen_opts = eng.lib.begin_calls[1]["opts"]
    assert reopen_opts.get("cfg_context_pairs") == [
        {"pair_key": int(pair_key), "seq0": 12, "seq1": 8, "key_b0": 100, "key_b1": 101}
    ]
    assert reopen_opts.get("context_attention_biases") == [
        {"cfg_context_key": 100, "bias": [0.1, 0.2]},
        {"cfg_context_key": 101, "bias": [0.3, 0.4]},
    ]
    assert model._bound_cfg_pairs == {(12, 8, 100, 101): int(pair_key)}


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
