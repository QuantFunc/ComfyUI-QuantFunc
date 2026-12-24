#!/usr/bin/env python3
"""Canonical checkpoint header preflight tests + DoS/fail-closed/mutation kills.

Verifies that when transformer1 misses configs/*/qf_native.json filename wildcards:
  1. Renamed canonical community checkpoints (e.g. Cobijada_H3_Hybrid..., minimax_h3_hybrid_fl2va_ref2va_b25-49-int8)
     that match the target family's tensor-key signature AND carry supported canonical quant formats pass preflight.
  2. Wrong-family checkpoints (H3-Image on H3-AV, CogVideoX/LTX-1 without audio on LTX-2, etc.), VAEs,
     TextEncoders/CLIP, LoRAs, legacy architectures (Flux, Wan, SDXL, old Qwen), GPTQ/AWQ (.qzeros/.g_idx/I32),
     FP8 (plain, metadata, or mixed with .comfy_quant), zero/empty/negative/truncated .comfy_quant, GGUF, dense BF16,
     non-regular files (dir/FIFO), 10B oversized-header DoS claims, and corrupt headers fail closed cleanly.
  3. All branches of _validate_quant_entry, read_safetensors_header_safe, and _check_canonical_weight_format plus
     executable in-memory AST mutations kill regressions in audio discrimination, format checks, and _run_family_load.
"""
import ast
import copy
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import types
import unittest
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import read_logical_source  # noqa: E402

import qf_file_hints  # noqa: E402


def _write_st(path, header_dict, payloads=None):
    """Write a valid .safetensors file, optionally appending aligned tensor payload bytes for .comfy_quant tests."""
    payloads = payloads or {}
    hdr = {}
    blob = bytearray()
    for k, v in header_dict.items():
        if k == "__metadata__":
            hdr[k] = v
            continue
        entry = dict(v)
        if k in payloads:
            raw = payloads[k]
            begin = len(blob)
            blob.extend(raw)
            entry["dtype"] = "U8"
            entry["shape"] = [len(raw)]
            entry["data_offsets"] = [begin, len(blob)]
        hdr[k] = entry
    raw_hdr = json.dumps(hdr).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + bytes(blob))
    return str(path)


def _w(dtype="I8"):
    return {"dtype": dtype, "shape": [4, 4], "data_offsets": [0, 16]}


def _cq_stub(offsets=None, dtype="U8"):
    return {"dtype": dtype, "shape": [2], "data_offsets": [0, 2] if offsets is None else offsets}


def _family_tensor_keys(family, *, prefix=""):
    """Minimal stripped tensor key sets matching the native engine's family signatures for each of the 6 supported families."""
    raw = {
        "minimax-h3": [
            "token_refiner.blocks.0.attn.weight",
            "adaln_fold_basis.freqs",
            "blocks.0.attn.qkv_proj.weight",
            "blocks.0.adaln_proj.1.weight",
            "audio_patch_proj.proj.weight",
            "final_layer.audio_out.weight",
        ],
        "minimax-h3-image": [
            "token_refiner.blocks.0.attn.weight",
            "adaln_fold_basis.freqs",
            "blocks.0.attn.qkv_proj.weight",
            "blocks.0.adaln_proj.1.weight",
            "final_layer.linear.weight",
        ],
        "moss-image": [
            "shared_block_modulation.weight",
            "video_head_modulation.weight",
            "layers.0.proj.ffn_up_gate.weight",
        ],
        "ltx2": [
            "transformer_blocks.0.attn1.to_q.weight",
            "transformer_blocks.0.audio_attn1.to_q.weight",
            "adaln_single.emb.timestep_embedder.linear_1.weight",
        ],
        "krea2": [
            "txtfusion.projector.weight",
            "blocks.0.attn.wq.weight",
            "blocks.0.mlp.gate.weight",
        ],
        "qwenimage21": [
            "txt_in.text_norm.weight",
            "modulation.1.weight",
            "transformer_blocks.0.img_mlp.gate_up.weight",
        ],
        "flux2": [
            "double_stream_modulation_img.lin.weight",
            "double_stream_modulation_txt.lin.weight",
            "single_stream_modulation.lin.weight",
            "double_blocks.0.img_attn.qkv.weight",
        ],
        "flux3": [
            "txt_mode_blocks.0.linear1.weight",
            "single_stream_modulations.txt.lin.weight",
            "content_mode_blocks.image.0.linear1.weight",
        ],
        "qwen-image": [
            "img_in.weight",
            "txt_norm.weight",
            "txt_in.weight",
            "transformer_blocks.0.img_mod.1.weight",
            "transformer_blocks.0.attn.to_q.weight",
        ],
        "wan": [
            "head.modulation",
            "patch_embedding.weight",
            "blocks.0.self_attn.q.weight",
        ],
        "ideogram46": [
            "ref_latent_proj.weight",
            "reference_latent_indicator.weight",
            "embed_image_indicator.weight",
            "input_proj.weight",
            "joint_blocks.0.x_block.attn.qkv.weight",
        ],
        "zimage": [
            "cap_pad_token",
            "x_pad_token",
            "noise_refiner.0.attention.qkv.weight",
            "context_refiner.0.attention.qkv.weight",
            "layers.0.attention.qkv.weight",
        ],
        "fibo2": [
            "perceiver.latent_queries",
            "final_layer.linear.weight",
            "layers.0.attention.qkv.weight",
        ],
    }[family]
    return [f"{prefix}{k}" for k in raw]


def _make_canonical_ckpt(path, family, *, quant_kind="comfy_quant_payload", prefix="", fmt="int8_tensorwise",
                         weight_dtype="I8", extra_meta=None, linear_dtype=None):
    keys = _family_tensor_keys(family, prefix=prefix)
    hdr = {k: _w(weight_dtype) for k in keys}
    if family == "wan":
        hdr[f"{prefix}patch_embedding.weight"] = {"dtype": "F32", "shape": [5120, 16, 1, 2, 2], "data_offsets": [0, 16]}
    payloads = {}
    target_prefix = keys[-1][:-len(".weight")] if keys[-1].endswith(".weight") else keys[0]
    cq_meta = {"format": fmt, "convrot": True, "convrot_groupsize": 256}
    if linear_dtype is not None:
        cq_meta["linear_dtype"] = linear_dtype
    if quant_kind == "comfy_quant_payload":
        cq_key = f"{target_prefix}.comfy_quant"
        hdr[cq_key] = _cq_stub()
        payloads[cq_key] = json.dumps(cq_meta).encode("utf-8")
    elif quant_kind == "comfy_quant_header_only":
        hdr[f"{target_prefix}.comfy_quant"] = _cq_stub()
    elif quant_kind == "qmeta":
        meta_dict = {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {target_prefix: cq_meta}})}
        if extra_meta:
            meta_dict.update(extra_meta)
        hdr["__metadata__"] = meta_dict
    elif quant_kind == "qweight":
        hdr[f"{target_prefix}.qweight"] = _w("I8")
        hdr[f"{target_prefix}.wscales"] = _w("BF16")
    elif quant_kind == "qweight_n64":
        hdr[f"{target_prefix}.qweight_n64"] = _w("U8")
        hdr[f"{target_prefix}.wtscale"] = _w("BF16")
    elif quant_kind == "none":
        pass
    else:
        raise ValueError(quant_kind)
    return _write_st(path, hdr, payloads=payloads)


def _runtime_mixed_convrot_fmt():
    return "".join(("convrot_", "w4", "a4"))


class CheckpointHeaderPreflightTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_community_renamed_h3_canonical_checkpoints_pass_preflight(self):
        cases = [
            (
                "Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors",
                "qmeta",
                "model.diffusion_model.",
                "int8_tensorwise",
            ),
            (
                "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
                "comfy_quant_payload",
                "model.diffusion_model.",
                "int8_tensorwise",
            ),
            (
                "minimax_h3_hybrid_b20_49_custom_int8.safetensors",
                "qmeta",
                "diffusion_model.",
                "asym_w4a8_int8",
            ),
            (
                "community_h3_mixed_renamed.safetensors",
                "comfy_quant_payload",
                "transformer.",
                _runtime_mixed_convrot_fmt(),
            ),
            (
                "community_h3_int4_renamed.safetensors",
                "qweight",
                "model.",
                "int8_tensorwise",
            ),
            (
                "community_h3_int4_n64_renamed.safetensors",
                "qweight_n64",
                "",
                "nvfp4",
            ),
        ]
        h3_pats = json.loads(
            (PLUGIN_ROOT / "configs" / "minimax-h3-fl2va" / "qf_native.json").read_text(encoding="utf-8")
        )["file_hints"]["transformer1"]
        for fname, qk, pfx, fmt in cases:
            with self.subTest(fname=fname):
                self.assertFalse(qf_file_hints.name_matches_hints(fname, h3_pats))
                p = _make_canonical_ckpt(
                    self.tmp / fname, "minimax-h3", quant_kind=qk, prefix=pfx, fmt=fmt,
                    linear_dtype="int8" if fmt == _runtime_mixed_convrot_fmt() else None,
                )
                qf_file_hints.verify_checkpoint_header_for_family(
                    p, "minimax-h3", model_config="minimax-h3-fl2va", transformer_name=fname, expected_patterns=h3_pats,
                )

    def test_all_thirteen_families_and_wrapper_prefixes_pass_with_arbitrary_names(self):
        families = (
            ("minimax-h3", "minimax-h3-fl2va", "comfy_quant_payload", "int8_tensorwise"),
            ("minimax-h3-image", "minimax-h3-image-int4", "qweight", "nvfp4"),
            ("moss-image", "moss-image-int4", "qweight", "nvfp4"),
            ("ltx2", "ltx2-2.5-22b", "comfy_quant_payload", "int8_tensorwise"),
            ("krea2", "krea2-turbo-int4", "comfy_quant_header_only", "int8_tensorwise"),
            ("qwenimage21", "qwen-image-2.1-int4", "qmeta", "asym_w4a8_int8"),
            ("flux2", "flux2", "comfy_quant_payload", "int8_tensorwise"),
            ("flux3", "flux3", "comfy_quant_payload", "int8_tensorwise"),
            ("qwen-image", "qwen-image", "comfy_quant_payload", "int8_tensorwise"),
            ("wan", "wan-2.2", "comfy_quant_payload", "int8_tensorwise"),
            ("ideogram46", "ideogram-4.6-dev", "comfy_quant_payload", "int8_tensorwise"),
            ("zimage", "z-image", "comfy_quant_payload", "int8_tensorwise"),
            ("fibo2", "fibo2", "comfy_quant_payload", "int8_tensorwise"),
        )
        for fam, cfg, qk, fmt in families:
            for pfx in ("", "model.diffusion_model.", "diffusion_model.", "transformer.", "model."):
                with self.subTest(family=fam, prefix=pfx):
                    p = _make_canonical_ckpt(self.tmp / f"renamed_{fam}_{len(pfx)}.safetensors",
                                             fam, quant_kind=qk, prefix=pfx, fmt=fmt)
                    qf_file_hints.verify_checkpoint_header_for_family(
                        p, fam, model_config=cfg, transformer_name="arbitrary_community_name.safetensors",
                        expected_patterns=("*official*",),
                    )
        # Also test A8W4 & nvfp4 via qmeta / .comfy_quant and linear_dtype='int4'
        for qk, fmt, ld in (
            ("qmeta", "asym_w4a8", None),
            ("comfy_quant_payload", "nvfp4", None),
            ("comfy_quant_payload", _runtime_mixed_convrot_fmt(), "int4"),
        ):
            p_var = _make_canonical_ckpt(self.tmp / f"var_{qk}_{fmt}.safetensors", "minimax-h3",
                                         quant_kind=qk, fmt=fmt, linear_dtype=ld)
            qf_file_hints.verify_checkpoint_header_for_family(p_var, "minimax-h3", model_config="minimax-h3-fl2va")

    def test_wrong_family_vae_clip_lora_and_legacy_strictly_rejected(self):
        # 1. H3-Image vs H3-AV mutual exclusion
        p_h3_img = _make_canonical_ckpt(self.tmp / "h3_img_renamed.safetensors", "minimax-h3-image")
        with self.assertRaisesRegex(RuntimeError, "minimax-h3-image"):
            qf_file_hints.verify_checkpoint_header_for_family(p_h3_img, "minimax-h3", model_config="minimax-h3-fl2va")

        p_h3_av = _make_canonical_ckpt(self.tmp / "h3_av_renamed.safetensors", "minimax-h3")
        with self.assertRaisesRegex(RuntimeError, "minimax-h3"):
            qf_file_hints.verify_checkpoint_header_for_family(p_h3_av, "minimax-h3-image", model_config="minimax-h3-image-int4")

        # 2. Cross-family mismatches & CogVideoX/LTX-1 DiT without audio keys rejected by ltx2
        p_ltx = _make_canonical_ckpt(self.tmp / "ltx_renamed.safetensors", "ltx2")
        with self.assertRaisesRegex(RuntimeError, "ltx2"):
            qf_file_hints.verify_checkpoint_header_for_family(p_ltx, "minimax-h3", model_config="minimax-h3-fl2va")

        p_ltx1_no_audio = _write_st(self.tmp / "cogvideox_or_ltx1.safetensors", {
            "transformer_blocks.0.attn1.to_q.weight": _w("I8"),
            "transformer_blocks.0.attn1.to_q.comfy_quant": _cq_stub(),
            "adaln_single.emb.timestep_embedder.linear_1.weight": _w("BF16"),
            "patchify_proj.weight": _w("I8"),
        }, payloads={"transformer_blocks.0.attn1.to_q.comfy_quant": b'{"format":"int8_tensorwise"}'})
        with self.assertRaisesRegex(RuntimeError, "ltx2|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_ltx1_no_audio, "ltx2", model_config="ltx2-2.5-22b")

        # 3. VAE checkpoint (even with canonical .comfy_quant) strictly rejected
        p_vae = _write_st(self.tmp / "minimax_h3_vae.safetensors", {
            "encoder.down_blocks.0.conv.weight": _w("BF16"),
            "decoder.up_blocks.0.conv.weight": _w("I8"),
            "decoder.up_blocks.0.conv.comfy_quant": _cq_stub(),
            "post_quant_conv.weight": _w("BF16"),
        }, payloads={"decoder.up_blocks.0.conv.comfy_quant": b'{"format":"int8_tensorwise"}'})
        with self.assertRaisesRegex(RuntimeError, "VAE|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_vae, "minimax-h3", model_config="minimax-h3-fl2va")

        # 4. TextEncoder / CLIP / Qwen3VL (even with canonical int8 .comfy_quant) strictly rejected
        p_clip = _write_st(self.tmp / "text_encoder.safetensors", {
            "model.layers.0.self_attn.q_proj.weight": _w("I8"),
            "model.layers.0.self_attn.q_proj.comfy_quant": _cq_stub(),
            "model.embed_tokens.weight": _w("BF16"),
        }, payloads={"model.layers.0.self_attn.q_proj.comfy_quant": b'{"format":"int8_tensorwise"}'})
        with self.assertRaisesRegex(RuntimeError, "TextEncoder|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_clip, "minimax-h3", model_config="minimax-h3-fl2va")

        # 5. LoRA adapter (both `.lora_A.` and `model.lora_A.` / `lora_unet_` prefixes) strictly rejected
        for lora_name, lora_hdr in (
            ("renamed_adapter.safetensors", {
                "blocks.0.attn.qkv_proj.lora_A.weight": _w("BF16"),
                "blocks.0.attn.qkv_proj.lora_B.weight": _w("BF16"),
                "audio_patch_proj.proj.weight": _w("BF16"),
                "token_refiner.blocks.0.attn.weight": _w("BF16"),
            }),
            ("stripped_lora_prefix.safetensors", {
                "model.lora_A.weight": _w("BF16"),
                "token_refiner.blocks.0.attn.weight": _w("BF16"),
            }),
        ):
            p_lora = _write_st(self.tmp / lora_name, lora_hdr)
            with self.assertRaisesRegex(RuntimeError, "LoRA"):
                qf_file_hints.verify_checkpoint_header_for_family(p_lora, "minimax-h3", model_config="minimax-h3-fl2va")

        # 6. Legacy / foreign architectures strictly rejected (Flux, Wan, SDXL, old dual-stream Qwen)
        for bad_name, extra_key in (
            ("flux.safetensors", "double_blocks.0.img_attn.qkv.weight"),
            ("wan.safetensors", "blocks.0.self_attn.q.weight"),
            ("sdxl.safetensors", "input_blocks.0.0.weight"),
            ("old_qwen.safetensors", "transformer_blocks.0.img_mod.1.weight"),
        ):
            p_leg = _write_st(self.tmp / bad_name, {
                extra_key: _w("I8"),
                f"{extra_key.rsplit('.', 1)[0]}.comfy_quant": _cq_stub(),
            })
            with self.assertRaisesRegex(RuntimeError, "legacy"):
                qf_file_hints.verify_checkpoint_header_for_family(p_leg, "qwenimage21", model_config="qwen-image-2.1-int4")

    def test_security_dos_gptq_awq_comfy_quant_and_header_parser_fail_closed(self):
        h3_hdr = {k: _w("I8") for k in _family_tensor_keys("minimax-h3")}
        base_target = "blocks.0.attn.qkv_proj"

        # 1. GPTQ / AWQ bypasses MUST fail closed
        # 1a. .qweight I32 + .qzeros + .g_idx
        p_gptq = _write_st(self.tmp / "h3_gptq.safetensors", {
            **h3_hdr,
            f"{base_target}.qweight": _w("I32"),
            f"{base_target}.qzeros": _w("I32"),
            f"{base_target}.g_idx": _w("I32"),
            f"{base_target}.scales": _w("FP16"),
        })
        with self.assertRaisesRegex(RuntimeError, "GPTQ/AWQ"):
            qf_file_hints.verify_checkpoint_header_for_family(p_gptq, "minimax-h3")

        # 1b. .qweight I32 without .qzeros (still rejected as non-I8/U8 qweight)
        p_qw_i32 = _write_st(self.tmp / "h3_qw_i32.safetensors", {
            **h3_hdr,
            f"{base_target}.qweight": _w("I32"),
            f"{base_target}.wscales": _w("BF16"),
        })
        with self.assertRaisesRegex(RuntimeError, "qweight dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(p_qw_i32, "minimax-h3")

        # 1c. .qweight I8 without QuantFunc INT4 scale tensors
        p_qw_noscale = _write_st(self.tmp / "h3_qw_noscale.safetensors", {
            **h3_hdr,
            f"{base_target}.qweight": _w("I8"),
        })
        with self.assertRaisesRegex(RuntimeError, "QuantFunc INT4 scale"):
            qf_file_hints.verify_checkpoint_header_for_family(p_qw_noscale, "minimax-h3")

        # 2. .comfy_quant boundary & zero/empty/negative/truncated/mixed-FP8 attacks MUST fail closed
        # 2a. All-\x00 .comfy_quant + BF16 weight
        raw_hdr_z = json.dumps({
            **{k: _w("BF16") for k in _family_tensor_keys("minimax-h3")},
            "blocks.0.attn.qkv_proj.comfy_quant": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
        }).encode("utf-8")
        p_zero_bf16 = self.tmp / "h3_zero_cq_bf16.safetensors"
        p_zero_bf16.write_bytes(struct.pack("<Q", len(raw_hdr_z)) + raw_hdr_z + (b"\x00" * 8))
        with self.assertRaisesRegex(RuntimeError, "sibling weight dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(str(p_zero_bf16), "minimax-h3")

        # 2b. All-\x00 .comfy_quant + I8 sibling weight (still empty JSON -> rejected!)
        raw_hdr_zi8 = json.dumps({
            **h3_hdr,
            "blocks.0.attn.qkv_proj.comfy_quant": {"dtype": "U8", "shape": [8], "data_offsets": [0, 8]},
        }).encode("utf-8")
        p_zero_i8 = self.tmp / "h3_zero_cq_i8.safetensors"
        p_zero_i8.write_bytes(struct.pack("<Q", len(raw_hdr_zi8)) + raw_hdr_zi8 + (b"\x00" * 8))
        with self.assertRaisesRegex(RuntimeError, "empty or zero-filled"):
            qf_file_hints.verify_checkpoint_header_for_family(str(p_zero_i8), "minimax-h3")

        # 2c. Header-only stub [0, 0] + BF16 weight AND [0, 0] + I8 weight AND header-only missing sibling weight
        p_empty_stub_bf16 = _write_st(self.tmp / "h3_empty_cq_stub_bf16.safetensors", {
            **{k: _w("BF16") for k in _family_tensor_keys("minimax-h3")},
            "blocks.0.attn.qkv_proj.comfy_quant": _cq_stub(offsets=[0, 0]),
        })
        with self.assertRaisesRegex(RuntimeError, "sibling weight dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(p_empty_stub_bf16, "minimax-h3")

        p_empty_stub_i8 = _write_st(self.tmp / "h3_empty_cq_stub_i8.safetensors", {
            **h3_hdr,
            "blocks.0.attn.qkv_proj.comfy_quant": _cq_stub(offsets=[0, 0]),
        })
        with self.assertRaisesRegex(RuntimeError, "invalid .comfy_quant byte range"):
            qf_file_hints.verify_checkpoint_header_for_family(p_empty_stub_i8, "minimax-h3")

        p_missing_sib_stub = _write_st(self.tmp / "h3_missing_sib_stub.safetensors", {
            **h3_hdr,
            "blocks.0.mlp.orphan.comfy_quant": _cq_stub(offsets=[0, 4]),
        })
        with self.assertRaisesRegex(RuntimeError, "lacks quantized sibling"):
            qf_file_hints.verify_checkpoint_header_for_family(p_missing_sib_stub, "minimax-h3")

        # 2d. Non-empty file with truncated .comfy_quant payload
        raw_hdr_t = json.dumps({
            **h3_hdr,
            "blocks.0.attn.qkv_proj.comfy_quant": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]},
        }).encode("utf-8")
        p_trunc_cq = self.tmp / "h3_trunc_cq.safetensors"
        p_trunc_cq.write_bytes(struct.pack("<Q", len(raw_hdr_t)) + raw_hdr_t + b'{"format":"int8')
        with self.assertRaisesRegex(RuntimeError, "truncated .comfy_quant"):
            qf_file_hints.verify_checkpoint_header_for_family(str(p_trunc_cq), "minimax-h3")

        # 2e. Negative offsets [-50, -10] / reversed / bool offsets / oversized / non-U8 dtype / invalid UTF-8/JSON payload
        for bad_name, bad_entry in (
            ("h3_neg_cq.safetensors", _cq_stub(offsets=[-50, -10])),
            ("h3_rev_cq.safetensors", _cq_stub(offsets=[20, 10])),
            ("h3_bool_cq.safetensors", _cq_stub(offsets=[False, True])),
            ("h3_big_cq.safetensors", _cq_stub(offsets=[0, qf_file_hints._MAX_COMFY_QUANT_PAYLOAD_BYTES + 1])),
        ):
            p_bad_off = _write_st(self.tmp / bad_name, {**h3_hdr, "blocks.0.attn.qkv_proj.comfy_quant": bad_entry})
            with self.assertRaisesRegex(RuntimeError, "byte range|data_offsets"):
                qf_file_hints.verify_checkpoint_header_for_family(p_bad_off, "minimax-h3")

        p_bad_cq_dt = self.tmp / "h3_bad_cq_dtype.safetensors"
        hdr_bad_dt = json.dumps({**h3_hdr, "blocks.0.attn.qkv_proj.comfy_quant": _cq_stub(dtype="I8")}).encode("utf-8")
        p_bad_cq_dt.write_bytes(struct.pack("<Q", len(hdr_bad_dt)) + hdr_bad_dt + b"{}")
        with self.assertRaisesRegex(RuntimeError, "dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(str(p_bad_cq_dt), "minimax-h3")

        for bad_bytes in (b"\xff\xfe", b"{bad json"):
            raw_h = json.dumps({
                **h3_hdr,
                "blocks.0.attn.qkv_proj.comfy_quant": {"dtype": "U8", "shape": [len(bad_bytes)], "data_offsets": [0, len(bad_bytes)]},
            }).encode("utf-8")
            p_bad_pl = self.tmp / f"bad_cq_{len(bad_bytes)}.safetensors"
            p_bad_pl.write_bytes(struct.pack("<Q", len(raw_h)) + raw_h + bad_bytes)
            with self.assertRaisesRegex(RuntimeError, "invalid .comfy_quant JSON"):
                qf_file_hints.verify_checkpoint_header_for_family(str(p_bad_pl), "minimax-h3")

        # 2f. Mixed FP8 .weight alongside another layer's valid .comfy_quant MUST fail closed
        p_fp8_plus_cq = _write_st(self.tmp / "h3_fp8_plus_cq.safetensors", {
            **h3_hdr,
            "blocks.0.attn.qkv_proj.weight": _w("F8_E4M3"),
            "blocks.0.adaln_proj.1.comfy_quant": _cq_stub(),
        }, payloads={"blocks.0.adaln_proj.1.comfy_quant": b'{"format":"int8_tensorwise"}'})
        with self.assertRaisesRegex(RuntimeError, "FP8"):
            qf_file_hints.verify_checkpoint_header_for_family(p_fp8_plus_cq, "minimax-h3")

        # 3. 10-byte file claiming 128 MiB header MUST fail BEFORE allocating 128 MiB (verified with tracemalloc)
        p_dos = self.tmp / "dos_10b_claims_128mb.safetensors"
        p_dos.write_bytes(struct.pack("<Q", qf_file_hints._MAX_SAFETENSORS_HEADER_BYTES) + b"{}")
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with self.assertRaisesRegex(RuntimeError, "truncated"):
                qf_file_hints.verify_checkpoint_header_for_family(str(p_dos), "minimax-h3")
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak_bytes, 1024 * 1024)

        # 4. Non-regular files (directory, FIFO) rejected cleanly without blocking
        with self.assertRaisesRegex(RuntimeError, "not a regular file"):
            qf_file_hints.verify_checkpoint_header_for_family(str(self.tmp), "minimax-h3")
        if hasattr(os, "mkfifo"):
            fifo = self.tmp / "nonblock_fifo.safetensors"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(RuntimeError, "not a regular file"):
                qf_file_hints.verify_checkpoint_header_for_family(str(fifo), "minimax-h3")

    def test_unsupported_quant_formats_and_header_parser_edge_branches(self):
        # 1. Plain FP8, _quantization_metadata unsupported/malformed, .comfy_quant FP8, dense BF16, unknown I16
        p_fp8_raw = _make_canonical_ckpt(self.tmp / "h3_fp8_raw.safetensors", "minimax-h3",
                                         quant_kind="none", weight_dtype="F8_E4M3")
        with self.assertRaisesRegex(RuntimeError, "FP8"):
            qf_file_hints.verify_checkpoint_header_for_family(p_fp8_raw, "minimax-h3")

        for bad_fmt in ("float8_e4m3fn", "fp8_scaled", "gptq", "awq"):
            p_bad_qm = _make_canonical_ckpt(self.tmp / f"h3_{bad_fmt}.safetensors", "minimax-h3",
                                            quant_kind="qmeta", fmt=bad_fmt)
            with self.assertRaisesRegex(RuntimeError, bad_fmt):
                qf_file_hints.verify_checkpoint_header_for_family(p_bad_qm, "minimax-h3")

        p_cq_fp8 = _make_canonical_ckpt(self.tmp / "h3_cq_fp8.safetensors", "minimax-h3",
                                        quant_kind="comfy_quant_payload", fmt="float8_e4m3fn")
        with self.assertRaisesRegex(RuntimeError, "float8_e4m3fn"):
            qf_file_hints.verify_checkpoint_header_for_family(p_cq_fp8, "minimax-h3")

        p_bad_ld = _make_canonical_ckpt(self.tmp / "h3_bad_ld.safetensors", "minimax-h3",
                                        quant_kind="comfy_quant_payload", fmt=_runtime_mixed_convrot_fmt(),
                                        linear_dtype="fp8")
        with self.assertRaisesRegex(RuntimeError, "linear_dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(p_bad_ld, "minimax-h3")

        p_bf16 = _make_canonical_ckpt(self.tmp / "h3_bf16.safetensors", "minimax-h3",
                                      quant_kind="none", weight_dtype="BF16")
        with self.assertRaisesRegex(RuntimeError, "unquantized/dense"):
            qf_file_hints.verify_checkpoint_header_for_family(p_bf16, "minimax-h3")

        p_i16 = _make_canonical_ckpt(self.tmp / "h3_i16.safetensors", "minimax-h3",
                                     quant_kind="none", weight_dtype="I16")
        with self.assertRaisesRegex(RuntimeError, "lacks canonical"):
            qf_file_hints.verify_checkpoint_header_for_family(p_i16, "minimax-h3")

        # 2. _validate_quant_entry & __metadata__ edge errors + empty tensors
        with self.assertRaises(ValueError):
            qf_file_hints._validate_quant_entry("not-a-dict", "unit")
        with self.assertRaises(ValueError):
            qf_file_hints._validate_quant_entry({}, "unit")

        h3_hdr = {k: _w("I8") for k in _family_tensor_keys("minimax-h3")}
        for bad_name, meta_val in (
            ("bad_meta_type.safetensors", ["not", "a", "dict"]),
            ("bad_qm_json.safetensors", {"_quantization_metadata": "{bad"}),
            ("empty_qm_layers.safetensors", {"_quantization_metadata": json.dumps({"layers": {}})}),
        ):
            p_bm = _write_st(self.tmp / bad_name, {"__metadata__": meta_val, **h3_hdr})
            with self.assertRaises(RuntimeError):
                qf_file_hints.verify_checkpoint_header_for_family(p_bm, "minimax-h3")

        p_notensors = _write_st(self.tmp / "notensors.safetensors", {"__metadata__": {}})
        with self.assertRaisesRegex(RuntimeError, "no tensors"):
            qf_file_hints.verify_checkpoint_header_for_family(p_notensors, "minimax-h3")

        # 3. Direct read_safetensors_header_safe edge cases
        with self.assertRaises(ValueError):
            qf_file_hints.read_safetensors_header_safe(None)
        with self.assertRaises(ValueError):
            qf_file_hints.read_safetensors_header_safe("")
        with self.assertRaises(FileNotFoundError):
            qf_file_hints.read_safetensors_header_safe(str(self.tmp / "nonexistent.safetensors"))

        p_gguf = self.tmp / "h3.gguf"
        p_gguf.write_bytes(b"GGUF\x03\x00\x00\x00extra_payload_bytes")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            qf_file_hints.read_safetensors_header_safe(str(p_gguf))

        p_small = self.tmp / "small.safetensors"
        p_small.write_bytes(b"\x01\x02")
        with self.assertRaisesRegex(ValueError, "too small"):
            qf_file_hints.read_safetensors_header_safe(str(p_small))

        p_zero = self.tmp / "zero.safetensors"
        p_zero.write_bytes(struct.pack("<Q", 0))
        with self.assertRaisesRegex(ValueError, "length is 0"):
            qf_file_hints.read_safetensors_header_safe(str(p_zero))

        p_big = self.tmp / "oversize.safetensors"
        p_big.write_bytes(struct.pack("<Q", qf_file_hints._MAX_SAFETENSORS_HEADER_BYTES + 1) + b"{}")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            qf_file_hints.read_safetensors_header_safe(str(p_big))

        for bad_hdr in (b"\xff\xfe", b"{bad json", b"[]"):
            p_bh = self.tmp / f"bad_hdr_{len(bad_hdr)}.safetensors"
            p_bh.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr)
            with self.assertRaises(ValueError):
                qf_file_hints.read_safetensors_header_safe(str(p_bh))

        # Valid symlink to regular safetensors passes
        if hasattr(os, "symlink"):
            target = _make_canonical_ckpt(self.tmp / "real_target.safetensors", "minimax-h3")
            link = self.tmp / "community_alias.safetensors"
            os.symlink(target, link)
            qf_file_hints.verify_checkpoint_header_for_family(str(link), "minimax-h3")

    def test_mutations_audio_guard_format_check_and_run_family_load_wiring(self):
        # Mutation 1: Dropping H3 audio check admits H3-Image on minimax-h3 loader -> RED
        src = read_logical_source(PLUGIN_ROOT, "qf_file_hints.py")
        tree = ast.parse(src)
        fn_ast = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "detect_family_from_keys")
        mut_audio = copy.deepcopy(fn_ast)
        replaced = 0
        for node in ast.walk(mut_audio):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "has_h3_audio" for t in node.targets):
                node.value = ast.Constant(value=True)
                replaced += 1
        self.assertEqual(replaced, 1)
        ns_mut = dict(qf_file_hints.__dict__)
        ast.fix_missing_locations(mut_audio)
        exec(compile(ast.Module(body=[mut_audio], type_ignores=[]), "mut_audio", "exec"), ns_mut)

        p_h3_img = _make_canonical_ckpt(self.tmp / "mut_img.safetensors", "minimax-h3-image")
        hdr, _, _ = qf_file_hints.read_safetensors_header_safe(p_h3_img)
        keys = [qf_file_hints._strip_ckpt_prefix(k) for k in hdr if k != "__metadata__"]
        self.assertEqual(qf_file_hints.detect_family_from_keys(keys), "minimax-h3-image")
        self.assertEqual(ns_mut["detect_family_from_keys"](keys), "minimax-h3")
        with mock.patch.object(qf_file_hints, "detect_family_from_keys", ns_mut["detect_family_from_keys"]):
            with self.assertRaises(AssertionError):
                with self.assertRaises(RuntimeError):
                    qf_file_hints.verify_checkpoint_header_for_family(p_h3_img, "minimax-h3")

        # Mutation 2: Bypassing _check_canonical_weight_format admits dense BF16 -> RED
        p_bf16 = _make_canonical_ckpt(self.tmp / "mut_bf16.safetensors", "minimax-h3",
                                      quant_kind="none", weight_dtype="BF16")
        with mock.patch.object(qf_file_hints, "_check_canonical_weight_format", lambda *a, **k: None):
            with self.assertRaises(AssertionError):
                with self.assertRaises(RuntimeError):
                    qf_file_hints.verify_checkpoint_header_for_family(p_bf16, "minimax-h3")

        # Integration & Mutation 3 (unconditional, never skipped): Real _run_family_load admits Cobijada & b25-49-int8
        init_tree = ast.parse(read_logical_source(PLUGIN_ROOT, "__init__.py"))
        rfl_ast = next(n for n in ast.walk(init_tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_family_load")
        p_cob = _make_canonical_ckpt(
            self.tmp / "Cobijada_H3_Hybrid_Uncensored_pruned_hybrid_int8_convrot_pruned.safetensors",
            "minimax-h3", quant_kind="qmeta", prefix="model.diffusion_model.", fmt="int8_tensorwise",
        )
        p_b25 = _make_canonical_ckpt(
            self.tmp / "minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors",
            "minimax-h3", quant_kind="comfy_quant_payload", prefix="", fmt="int8_tensorwise",
        )
        h3_manifest = json.loads(
            (PLUGIN_ROOT / "configs" / "minimax-h3-fl2va" / "qf_native.json").read_text(encoding="utf-8")
        )
        built = []
        fake_loader_sig = types.SimpleNamespace(set=lambda v: "tok", reset=lambda t: None)
        import logging as _logging
        import qf_multigpu as _qmg_mod
        util_stub = types.SimpleNamespace(
            _loader_sig=lambda *a: a,
            _family_preset=lambda fam: "minimax-h3-fl2va",
            _shipped_presets=lambda fam: ["minimax-h3-fl2va"],
            _load_model_config=lambda cfg: ("/bundle", h3_manifest),
            _resolve_transformer=lambda name: name,
            _log=_logging.getLogger("qf_preflight_test"),
            qfmp=types.SimpleNamespace(LOADER_SIG=fake_loader_sig),
        )
        env_rfl = {
            "_util": util_stub,
            "_qmg": _qmg_mod,
            "_loader_sig": util_stub._loader_sig,
            "_family_preset": util_stub._family_preset,
            "_shipped_presets": util_stub._shipped_presets,
            "_load_model_config": util_stub._load_model_config,
            "_FAMILY_BUILDERS": {"minimax-h3": lambda **kw: (built.append(kw), "ok-patcher")[1]},
            "_resolve_transformer": util_stub._resolve_transformer,
            "qfmp": util_stub.qfmp,
        }
        pkg_stub = types.ModuleType("_qf_preflight_pkg")
        pkg_stub.__path__ = [str(PLUGIN_ROOT)]
        nodes_stub = types.ModuleType("_qf_preflight_pkg.nodes")
        nodes_stub.__path__ = []
        intro_stub = types.ModuleType("_qf_preflight_pkg.introspection")
        intro_stub.__path__ = []
        sys.modules["_qf_preflight_pkg"] = pkg_stub
        sys.modules["_qf_preflight_pkg.nodes"] = nodes_stub
        sys.modules["_qf_preflight_pkg.introspection"] = intro_stub
        sys.modules["_qf_preflight_pkg.introspection.safetensors_header"] = qf_file_hints
        sys.modules["_qf_preflight_pkg.qf_file_hints"] = qf_file_hints
        env_rfl["__package__"] = "_qf_preflight_pkg.nodes"
        env_rfl["__name__"] = "_qf_preflight_pkg.nodes.loaders"
        try:
            exec(compile(ast.Module(body=[copy.deepcopy(rfl_ast)], type_ignores=[]), "rfl_prod", "exec"), env_rfl)
            self.assertEqual(env_rfl["_run_family_load"]("minimax-h3", p_cob, None, True), "ok-patcher")
            self.assertEqual(env_rfl["_run_family_load"]("minimax-h3", p_b25, None, True), "ok-patcher")
            self.assertEqual([b["transformer1_path"] for b in built], [p_cob, p_b25])

            mut_rfl = copy.deepcopy(rfl_ast)
            for node in ast.walk(mut_rfl):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "verify_checkpoint_header_for_family":
                    node.func.id = "_disabled_header_check"
            env_mut = dict(env_rfl)
            env_mut["_disabled_header_check"] = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("filename rejected"))
            exec(compile(ast.Module(body=[mut_rfl], type_ignores=[]), "rfl_mut", "exec"), env_mut)
            with self.assertRaises(RuntimeError):
                env_mut["_run_family_load"]("minimax-h3", p_cob, None, True)
        finally:
            for k in (
                "_qf_preflight_pkg.introspection.safetensors_header",
                "_qf_preflight_pkg.introspection",
                "_qf_preflight_pkg.nodes",
                "_qf_preflight_pkg.qf_file_hints",
                "_qf_preflight_pkg",
            ):
                sys.modules.pop(k, None)

    def test_v027_new_family_discriminators_and_convrot_groupsize_rules(self):
        # 1) Diffusers FLUX.2 carrying .to_add_out. MUST still detect as flux2 (not hijacked by qwen-image)
        p_fl2_diff = _write_st(self.tmp / "flux2_diffusers.safetensors", {
            "double_stream_modulation_img.linear.weight": _w("BF16"),
            "double_stream_modulation_txt.linear.weight": _w("BF16"),
            "single_stream_modulation.linear.weight": _w("BF16"),
            "transformer_blocks.0.attn.to_add_out.weight": _w("I8"),
            "transformer_blocks.0.attn.to_add_out.comfy_quant": _cq_stub(),
        }, payloads={"transformer_blocks.0.attn.to_add_out.comfy_quant": b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'})
        qf_file_hints.verify_checkpoint_header_for_family(p_fl2_diff, "flux2", model_config="flux2")

        # 2) Wan 2.1 CLIP-I2V, Wan 2.1 VACE, Ideogram 4.0, Lumina-2.0 strictly rejected fail-closed
        p_wan21_clip = _write_st(self.tmp / "wan21_clip.safetensors", {
            "head.modulation": _w("BF16"),
            "patch_embedding.weight": {"dtype": "F32", "shape": [5120, 36, 1, 2, 2], "data_offsets": [0, 16]},
            "img_emb.proj.0.weight": _w("BF16"),
            "blocks.0.self_attn.q.weight": _w("I8"),
            "blocks.0.self_attn.q.comfy_quant": _cq_stub(),
        }, payloads={"blocks.0.self_attn.q.comfy_quant": b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'})
        with self.assertRaisesRegex(RuntimeError, "Wan 2.1|legacy|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_wan21_clip, "wan", model_config="wan-2.2")

        p_wan21_vace = _write_st(self.tmp / "wan21_vace.safetensors", {
            "head.modulation": _w("BF16"),
            "patch_embedding.weight": {"dtype": "F32", "shape": [5120, 16, 1, 2, 2], "data_offsets": [0, 16]},
            "vace_blocks.0.self_attn.q.weight": _w("I8"),
            "vace_blocks.0.self_attn.q.comfy_quant": _cq_stub(),
        }, payloads={"vace_blocks.0.self_attn.q.comfy_quant": b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'})
        with self.assertRaisesRegex(RuntimeError, "Wan 2.1|legacy|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_wan21_vace, "wan", model_config="wan-2.2")

        p_ideo40 = _write_st(self.tmp / "ideogram_40.safetensors", {
            "joint_blocks.0.x_block.attn.qkv.weight": _w("I8"),
            "joint_blocks.0.x_block.attn.qkv.comfy_quant": _cq_stub(),
        }, payloads={"joint_blocks.0.x_block.attn.qkv.comfy_quant": b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'})
        with self.assertRaisesRegex(RuntimeError, "Ideogram|legacy|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_ideo40, "ideogram46", model_config="ideogram-4.6-dev")

        p_lumina2 = _write_st(self.tmp / "lumina2.safetensors", {
            "cap_pad_token": _w("BF16"),
            "x_pad_token": _w("BF16"),
            "layers.0.attention.qkv.weight": _w("I8"),
            "layers.0.attention.qkv.comfy_quant": _cq_stub(),
        }, payloads={"layers.0.attention.qkv.comfy_quant": b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'})
        with self.assertRaisesRegex(RuntimeError, "Lumina|legacy|target family"):
            qf_file_hints.verify_checkpoint_header_for_family(p_lumina2, "zimage", model_config="z-image")

        # 3) FIBO 2.0 omitted convrot_groupsize (defaults 256) passes; explicit 64 / bool / None rejected
        p_fibo_omitted = _write_st(self.tmp / "fibo2_omitted_gs.safetensors", {
            "perceiver.latent_queries": _w("BF16"),
            "final_layer.linear.weight": _w("BF16"),
            "layers.0.attention.qkv.weight": _w("I8"),
            "layers.0.attention.qkv.comfy_quant": _cq_stub(),
        }, payloads={"layers.0.attention.qkv.comfy_quant": b'{"format":"int8_tensorwise","convrot":true}'})
        qf_file_hints.verify_checkpoint_header_for_family(p_fibo_omitted, "fibo2", model_config="fibo2")

        for bad_name, bad_gs in (("gs64", 64), ("gs_bool", True), ("gs_none", None)):
            pl = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": bad_gs}).encode()
            p_bad = _write_st(self.tmp / f"fibo2_{bad_name}.safetensors", {
                "perceiver.latent_queries": _w("BF16"),
                "final_layer.linear.weight": _w("BF16"),
                "layers.0.attention.qkv.weight": _w("I8"),
                "layers.0.attention.qkv.comfy_quant": _cq_stub(),
            }, payloads={"layers.0.attention.qkv.comfy_quant": pl})
            with self.assertRaisesRegex(RuntimeError, "convrot_groupsize"):
                qf_file_hints.verify_checkpoint_header_for_family(p_bad, "fibo2", model_config="fibo2")

    def test_diffusers_qwen_image_and_qwenimage21_with_time_text_embed_pass_while_flux1_fails_closed(self):
        cq_pl = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
        # 1) Realistic Diffusers Qwen-Image 60L / Layered header with time_text_embed.* MUST pass preflight
        p_qi60 = _write_st(self.tmp / "qwen_image_diffusers_time_text_embed.safetensors", {
            "img_in.weight": _w("BF16"),
            "txt_norm.weight": _w("BF16"),
            "txt_in.weight": _w("BF16"),
            "time_text_embed.timestep_embedder.linear_1.weight": _w("BF16"),
            "time_text_embed.addition_t_embedding.weight": _w("BF16"),
            "transformer_blocks.0.img_mod.1.weight": _w("BF16"),
            "transformer_blocks.0.txt_mod.1.weight": _w("BF16"),
            "transformer_blocks.0.attn.add_q_proj.weight": _w("BF16"),
            "transformer_blocks.0.attn.to_q.weight": _w("I8"),
            "transformer_blocks.0.attn.to_q.comfy_quant": _cq_stub(),
        }, payloads={"transformer_blocks.0.attn.to_q.comfy_quant": cq_pl})
        qf_file_hints.verify_checkpoint_header_for_family(p_qi60, "qwen-image", model_config="qwen-image")

        # 2) Realistic Diffusers Qwen-Image-2.1 header with time_text_embed.* MUST pass preflight
        p_qi21 = _write_st(self.tmp / "qwen_image_21_diffusers_time_text_embed.safetensors", {
            "txt_in.text_norm.weight": _w("BF16"),
            "modulation.1.weight": _w("BF16"),
            "time_text_embed.timestep_embedder.linear_1.weight": _w("BF16"),
            "transformer_blocks.0.img_mlp.gate_up.weight": _w("I8"),
            "transformer_blocks.0.img_mlp.gate_up.comfy_quant": _cq_stub(),
        }, payloads={"transformer_blocks.0.img_mlp.gate_up.comfy_quant": cq_pl})
        qf_file_hints.verify_checkpoint_header_for_family(p_qi21, "qwenimage21", model_config="qwen-image-2.1-int4")

        # 3) Negative: Legacy FLUX.1 checkpoints (time_text_embed.* without Qwen-Image/FLUX.2 anchors,
        #    Diffusers FLUX.1 norm1.linear, and poisoned FLUX.1+Qwen keys) MUST still fail closed
        for bad_name, bad_hdr in (
            ("flux1_time_text_embed_only.safetensors", {
                "time_text_embed.timestep_embedder.linear_1.weight": _w("BF16"),
                "transformer_blocks.0.attn.to_q.weight": _w("I8"),
                "transformer_blocks.0.attn.to_q.comfy_quant": _cq_stub(),
            }),
            ("flux1_diffusers.safetensors", {
                "time_text_embed.timestep_embedder.linear_1.weight": _w("BF16"),
                "transformer_blocks.0.norm1.linear.weight": _w("BF16"),
                "single_transformer_blocks.0.norm.linear.weight": _w("BF16"),
                "transformer_blocks.0.attn.to_q.weight": _w("I8"),
                "transformer_blocks.0.attn.to_q.comfy_quant": _cq_stub(),
            }),
            ("flux1_poisoned_with_qwen_keys.safetensors", {
                "double_blocks.0.img_mod.lin.weight": _w("BF16"),
                "vector_in.in_layer.weight": _w("BF16"),
                "img_in.weight": _w("BF16"),
                "txt_norm.weight": _w("BF16"),
                "txt_in.weight": _w("BF16"),
                "time_text_embed.timestep_embedder.linear_1.weight": _w("BF16"),
                "transformer_blocks.0.attn.to_q.weight": _w("I8"),
                "transformer_blocks.0.attn.to_q.comfy_quant": _cq_stub(),
            }),
        ):
            with self.subTest(legacy_flux1=bad_name):
                p_bad = _write_st(self.tmp / bad_name, bad_hdr, payloads={
                    "transformer_blocks.0.attn.to_q.comfy_quant": cq_pl,
                })
                with self.assertRaisesRegex(RuntimeError, "legacy FLUX.1"):
                    qf_file_hints.verify_checkpoint_header_for_family(p_bad, "qwen-image", model_config="qwen-image")

    def test_wan21_extensions_dim1536_and_ming_image_strictly_rejected(self):
        cq_pl = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
        # 1) All 9 Wan 2.1 / unsupported extension prefixes MUST fail closed
        for ext_pfx in (
            "control_adapter.",
            "casual_audio_encoder.",
            "audio_proj.",
            "face_adapter.",
            "patch_embedding_pose.",
            "patch_embedding_mask.",
            "patch_embedding_global.",
            "lq_proj_in.",
            "ref_conv.",
        ):
            with self.subTest(wan_ext=ext_pfx):
                p_ext = _write_st(self.tmp / f"wan_ext_{ext_pfx.strip('.')}.safetensors", {
                    "head.modulation": _w("BF16"),
                    "patch_embedding.weight": {"dtype": "F32", "shape": [5120, 16, 1, 2, 2], "data_offsets": [0, 16]},
                    f"{ext_pfx}weight": _w("BF16"),
                    "blocks.0.self_attn.q.weight": _w("I8"),
                    "blocks.0.self_attn.q.comfy_quant": _cq_stub(),
                }, payloads={"blocks.0.self_attn.q.comfy_quant": cq_pl})
                with self.assertRaisesRegex(RuntimeError, "Wan 2.1|legacy|target family"):
                    qf_file_hints.verify_checkpoint_header_for_family(p_ext, "wan", model_config="wan-2.2")

        # 2) Wan 2.1 1.3B (dim=1536) rejected via patch_embedding.weight AND via blocks.0.self_attn.q.weight fallback
        p_w13_pe = _write_st(self.tmp / "wan21_13b_pe.safetensors", {
            "head.modulation": _w("BF16"),
            "patch_embedding.weight": {"dtype": "F32", "shape": [1536, 16, 1, 2, 2], "data_offsets": [0, 16]},
            "blocks.0.self_attn.q.weight": _w("I8"),
            "blocks.0.self_attn.q.comfy_quant": _cq_stub(),
        }, payloads={"blocks.0.self_attn.q.comfy_quant": cq_pl})
        with self.assertRaisesRegex(RuntimeError, "dim=1536"):
            qf_file_hints.verify_checkpoint_header_for_family(p_w13_pe, "wan", model_config="wan-2.2")

        p_w13_blk = _write_st(self.tmp / "wan21_13b_blk.safetensors", {
            "head.modulation": _w("BF16"),
            "blocks.0.self_attn.q.weight": {"dtype": "I8", "shape": [1536, 1536], "data_offsets": [0, 16]},
            "blocks.0.self_attn.q.comfy_quant": _cq_stub(),
        }, payloads={"blocks.0.self_attn.q.comfy_quant": cq_pl})
        with self.assertRaisesRegex(RuntimeError, "dim=1536"):
            qf_file_hints.verify_checkpoint_header_for_family(p_w13_blk, "wan", model_config="wan-2.2")

        # Positive: Wan 2.2 TI2V-5B (dim=3072) and A14B (dim=5120) pass preflight
        for ok_dim in (3072, 5120):
            p_w22 = _write_st(self.tmp / f"wan22_dim_{ok_dim}.safetensors", {
                "head.modulation": _w("BF16"),
                "patch_embedding.weight": {"dtype": "F32", "shape": [ok_dim, 16, 1, 2, 2], "data_offsets": [0, 16]},
                "blocks.0.self_attn.q.weight": _w("I8"),
                "blocks.0.self_attn.q.comfy_quant": _cq_stub(),
            }, payloads={"blocks.0.self_attn.q.comfy_quant": cq_pl})
            qf_file_hints.verify_checkpoint_header_for_family(p_w22, "wan", model_config="wan-2.2")

        # 3) MingImage (__ming_image__.weight) rejected fail-closed even when Z-Image anchors are present
        p_ming = _write_st(self.tmp / "ming_image.safetensors", {
            "cap_pad_token": _w("BF16"),
            "x_pad_token": _w("BF16"),
            "noise_refiner.0.attention.qkv.weight": _w("BF16"),
            "context_refiner.0.attention.qkv.weight": _w("BF16"),
            "__ming_image__.weight": _w("BF16"),
            "layers.0.attention.qkv.weight": _w("I8"),
            "layers.0.attention.qkv.comfy_quant": _cq_stub(),
        }, payloads={"layers.0.attention.qkv.comfy_quant": cq_pl})
        with self.assertRaisesRegex(RuntimeError, "MingImage|Lumina|unsupported"):
            qf_file_hints.verify_checkpoint_header_for_family(p_ming, "zimage", model_config="z-image")

    def test_v3_4bit_formats_packed_suffixes_and_managed_kv_preflight(self):
        v3_int4_fmt = bytes.fromhex("773461345f62666c79325f73796d37").decode("ascii")
        v3_nvfp4_fmt = bytes.fromhex("773461345f6e766670345f68323536").decode("ascii")

        # 1. Positive: renamed live-shape managed-kv 4-bit checkpoints (H3 and MOSS)
        for fname, expect_fam, mcfg, tensors in (
            ("renamed_h3_i4.safetensors", "minimax-h3", "minimax-h3-fl2va", {
                "adaln_t_table": _w("F32"),
                "audio_patch_proj.weight": _w("BF16"),
                "blocks.0.attn.qkv_proj.weight": _w("U8"),
                "blocks.0.attn.qkv_proj.weight_scale": _w("F32"),
                "blocks.0.attn.qkv_proj.input_scale": _w("F32"),
                "blocks.0.attn.qkv_proj.weight_scale_2": _w("I8"),
            }),
            ("renamed_h3_fp4.safetensors", "minimax-h3", "minimax-h3-fl2va", {
                "adaln_t_table": _w("F32"),
                "audio_patch_proj.weight": _w("BF16"),
                "blocks.0.attn.qkv_proj.weight": _w("U8"),
                "blocks.0.attn.qkv_proj.weight_scale": _w("F8_E4M3"),
                "blocks.0.attn.qkv_proj.weight_scale_2": _w("F32"),
                "blocks.0.attn.qkv_proj.input_scale": _w("F32"),
            }),
            ("renamed_moss_i4.safetensors", "moss-image", "moss-image", {
                "shared_block_modulation.weight": _w("BF16"),
                "layers.0.proj.ffn_up_gate.weight": _w("U8"),
                "layers.0.proj.ffn_up_gate.weight_scale": _w("F32"),
                "layers.0.proj.ffn_up_gate.input_scale": _w("F32"),
                "layers.0.proj.ffn_up_gate.weight_scale_2": _w("I8"),
            }),
            ("renamed_moss_fp4.safetensors", "moss-image", "moss-image", {
                "shared_block_modulation.weight": _w("BF16"),
                "layers.0.proj.ffn_up_gate.weight": _w("U8"),
                "layers.0.proj.ffn_up_gate.weight_scale": _w("F8_E4M3"),
                "layers.0.proj.ffn_up_gate.weight_scale_2": _w("F32"),
                "layers.0.proj.ffn_up_gate.input_scale": _w("F32"),
            }),
        ):
            hdr = dict(tensors)
            hdr["__metadata__"] = {
                "quantfunc_metadata_kv": "1",
                "quantfunc_model_id": "e383a1f1-10f8-44b4-a86f-a713ebc41f94",
            }
            p = _write_st(self.tmp / fname, hdr)
            qf_file_hints.verify_checkpoint_header_for_family(p, expect_fam, model_config=mcfg)

        # 2. Positive: unsealed v3 packed 4-bit checkpoints and hashed format descriptors
        p_v3_i4 = _write_st(self.tmp / "unsealed_v3_i4.safetensors", {
            "__metadata__": {
                "_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.qkv_proj": {"format": v3_int4_fmt}}}),
            },
            "adaln_t_table": _w("F32"),
            "audio_patch_proj.weight": _w("BF16"),
            "blocks.0.attn.qkv_proj.qw_i4_packed": _w("U8"),
            "blocks.0.attn.qkv_proj.sw_i4": _w("F32"),
        })
        qf_file_hints.verify_checkpoint_header_for_family(p_v3_i4, "minimax-h3", model_config="minimax-h3-fl2va")

        p_v3_fp4 = _write_st(self.tmp / "unsealed_v3_fp4.safetensors", {
            "__metadata__": {
                "_quantization_metadata": json.dumps({"layers": {"blocks.0.self_attn.q": {"format": v3_nvfp4_fmt}}}),
            },
            "head.modulation": _w("BF16"),
            "blocks.0.self_attn.q.qw_fp4_packed": {"dtype": "U8", "shape": [5120, 2560], "data_offsets": [0, 16]},
            "blocks.0.self_attn.q.wscales_ue4m3_u8": _w("U8"),
        })
        qf_file_hints.verify_checkpoint_header_for_family(p_v3_fp4, "wan", model_config="wan-2.2")

        # 3. Negative: spoofed managed-kv on dense weights, missing model id, missing scale, or GPTQ rejected
        p_spoof_dense = _write_st(self.tmp / "spoof_dense.safetensors", {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "fake-id"},
            "shared_block_modulation.weight": _w("BF16"),
            "layers.0.proj.ffn_up_gate.weight": _w("BF16"),
            "layers.0.proj.ffn_up_gate.weight_scale": _w("F32"),
        })
        with self.assertRaisesRegex(RuntimeError, "unquantized/dense"):
            qf_file_hints.verify_checkpoint_header_for_family(p_spoof_dense, "moss-image")

        p_no_id = _write_st(self.tmp / "kv_no_id.safetensors", {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": ""},
            "shared_block_modulation.weight": _w("BF16"),
            "layers.0.proj.ffn_up_gate.weight": _w("U8"),
            "layers.0.proj.ffn_up_gate.weight_scale": _w("F32"),
        })
        with self.assertRaisesRegex(RuntimeError, "lacks canonical"):
            qf_file_hints.verify_checkpoint_header_for_family(p_no_id, "moss-image")

        p_kv_noscale = _write_st(self.tmp / "kv_noscale.safetensors", {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "e383a1f1"},
            "shared_block_modulation.weight": _w("BF16"),
            "layers.0.proj.ffn_up_gate.weight": _w("U8"),
        })
        with self.assertRaisesRegex(RuntimeError, "lacks canonical"):
            qf_file_hints.verify_checkpoint_header_for_family(p_kv_noscale, "moss-image")

        p_kv_gptq = _write_st(self.tmp / "kv_gptq.safetensors", {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "e383a1f1"},
            "shared_block_modulation.weight": _w("BF16"),
            "layers.0.proj.ffn_up_gate.weight": _w("U8"),
            "layers.0.proj.ffn_up_gate.weight_scale": _w("F32"),
            "layers.0.proj.ffn_up_gate.qzeros": _w("I32"),
        })
        with self.assertRaisesRegex(RuntimeError, "GPTQ/AWQ"):
            qf_file_hints.verify_checkpoint_header_for_family(p_kv_gptq, "moss-image")

        # Mutation: disabling managed-kv validator rejects renamed live-shape 4-bit checkpoint
        p_h3_kv = self.tmp / "renamed_h3_i4.safetensors"
        with mock.patch.object(qf_file_hints, "has_valid_managed_kv_quant", lambda *a, **k: False):
            with self.assertRaisesRegex(RuntimeError, "lacks canonical"):
                qf_file_hints.verify_checkpoint_header_for_family(str(p_h3_kv), "minimax-h3")

        p_v3_noscale = _write_st(self.tmp / "v3_noscale.safetensors", {
            "adaln_t_table": _w("F32"),
            "audio_patch_proj.weight": _w("BF16"),
            "blocks.0.attn.qkv_proj.qw_i4_packed": _w("U8"),
        })
        with self.assertRaisesRegex(RuntimeError, "scale tensors"):
            qf_file_hints.verify_checkpoint_header_for_family(p_v3_noscale, "minimax-h3")

        p_v3_i32 = _write_st(self.tmp / "v3_i32.safetensors", {
            "adaln_t_table": _w("F32"),
            "audio_patch_proj.weight": _w("BF16"),
            "blocks.0.attn.qkv_proj.qw_fp4_packed": _w("I32"),
            "blocks.0.attn.qkv_proj.wscales_ue4m3": _w("F8_E4M3"),
        })
        with self.assertRaisesRegex(RuntimeError, "unsupported qweight dtype"):
            qf_file_hints.verify_checkpoint_header_for_family(p_v3_i32, "minimax-h3")

        # 4. Negative: Wan 2.1 dim=1536 packed 4-bit still rejected
        p_w13_v3 = _write_st(self.tmp / "wan21_13b_v3.safetensors", {
            "head.modulation": _w("BF16"),
            "blocks.0.self_attn.q.qw_i4_packed": {"dtype": "U8", "shape": [1536, 768], "data_offsets": [0, 16]},
            "blocks.0.self_attn.q.sw_i4": _w("F32"),
        })
        with self.assertRaisesRegex(RuntimeError, "dim=1536"):
            qf_file_hints.verify_checkpoint_header_for_family(p_w13_v3, "wan", model_config="wan-2.2")

        # 5. Mutation: clearing v3 format hash table rejects v3 metadata
        with mock.patch.object(qf_file_hints, "_V3_QUANT_FMT_HASHES", frozenset()):
            with self.assertRaisesRegex(RuntimeError, "unsupported quant format"):
                qf_file_hints.verify_checkpoint_header_for_family(p_v3_i4, "minimax-h3")

        # 6. Mutation: reverting packed 4-bit suffix tuple rejects unsealed v3 packed checkpoint
        p_v3_packed_only = _write_st(self.tmp / "v3_packed_only.safetensors", {
            "adaln_t_table": _w("F32"),
            "audio_patch_proj.weight": _w("BF16"),
            "blocks.0.attn.qkv_proj.qw_i4_packed": _w("U8"),
            "blocks.0.attn.qkv_proj.sw_i4": _w("F32"),
        })
        qf_file_hints.verify_checkpoint_header_for_family(p_v3_packed_only, "minimax-h3")
        with mock.patch.object(qf_file_hints, "_PACKED_4BIT_WEIGHT_SUFFIXES", (".qweight", ".qweight_n64")):
            with self.assertRaisesRegex(RuntimeError, "unquantized/dense|lacks canonical"):
                qf_file_hints.verify_checkpoint_header_for_family(p_v3_packed_only, "minimax-h3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
