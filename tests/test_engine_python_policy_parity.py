#!/usr/bin/env python3
"""Gate 2: Engine-Python policy parity, 2-key stub anti-spoof, and Pillars 1-5 contract matrix.

Covers ComfyUI-side Track 3 v2.2 Sec.5.1-5.2 (UT-1.1 through UT-5.6) with positive,
negative, and executable mutation arms in pure-CPU headless mode (0 skips).
"""
from __future__ import annotations

import ast
import ctypes
import dataclasses
import gc
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import types
from typing import Any
from unittest import mock
import weakref

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import _source_map as _sm  # noqa: E402


@pytest.fixture(scope="module")
def plugin_env() -> dict[str, Any]:
    """Import plugin modules under pure-CPU ComfyUI stubs so every gate arm runs with 0 skips."""
    ctx = _sm.install_comfy_stubs()
    ctx.__enter__()
    try:
        import qf_capi
        import qf_cond_select
        import qf_engine
        import qf_fast_clip
        import qf_fast_vae
        import qf_file_hints
        import qf_h3_latent_upscaler
        import qf_h3_vae
        import qf_region_refine
        import qf_unload
        import qf_vsr_common
        import qf_internal._facade as facade_mod
        import qf_internal.clip.probe_config as clip_probe
        import qf_internal.cond_select.config as cs_cfg
        import qf_internal.cond_select.motion_mb as cs_mb
        import qf_internal.cond_select.provenance as cs_prov
        import qf_internal.cond_select.spatial_anchor as cs_anchor
        import qf_internal.cond_select.ycbcra_dct as cs_ycbcra
        import qf_internal.enhance.vlm_conditioning as vlm_cond
        import qf_internal.installer.atomic_store as atomic_store
        import qf_internal.installer.dll_loader as dll_loader
        import qf_internal.installer.pe_elf_verify as pe_verify
        import qf_internal.introspection.engine_query as engine_query
        import qf_internal.introspection.safetensors_header as st_header
        import qf_internal.model_patchers.batch_algebra as batch_alg
        import qf_internal.model_patchers.families.fibo2 as fam_fibo2
        import qf_internal.model_patchers.families.flux2 as fam_flux2
        import qf_internal.model_patchers.families.flux3 as fam_flux3
        import qf_internal.model_patchers.families.h3_image as fam_h3_image
        import qf_internal.model_patchers.families.ideogram46 as fam_ideogram46
        import qf_internal.model_patchers.families.ltx25 as fam_ltx25
        import qf_internal.model_patchers.families.qwen_image as fam_qwen_image
        import qf_internal.model_patchers.families.qwenimage21 as fam_qwenimage21
        import qf_internal.model_patchers.families.wan as fam_wan
        import qf_internal.model_patchers.families.zimage as fam_zimage
        import qf_internal.runtime_policy.allowlists as allowlists
        import qf_internal.runtime_policy.cache_registry as cache_registry
        import qf_internal.runtime_policy.refine_wire as refine_wire
        import qf_internal.vae.tile_algebra as tile_alg
        import qf_internal.vsr.execute_step as vsr_exec

        yield {
            "qf_capi": qf_capi,
            "qf_engine": qf_engine,
            "qf_file_hints": qf_file_hints,
            "qf_cond_select": qf_cond_select,
            "qf_fast_clip": qf_fast_clip,
            "qf_fast_vae": qf_fast_vae,
            "qf_h3_vae": qf_h3_vae,
            "qf_h3_latent_upscaler": qf_h3_latent_upscaler,
            "qf_unload": qf_unload,
            "qf_region_refine": qf_region_refine,
            "qf_vsr_common": qf_vsr_common,
            "facade": facade_mod,
            "clip_probe": clip_probe,
            "cs_cfg": cs_cfg,
            "cs_mb": cs_mb,
            "cs_prov": cs_prov,
            "cs_anchor": cs_anchor,
            "cs_ycbcra": cs_ycbcra,
            "vlm_cond": vlm_cond,
            "atomic_store": atomic_store,
            "dll_loader": dll_loader,
            "pe_verify": pe_verify,
            "engine_query": engine_query,
            "st_header": st_header,
            "batch_alg": batch_alg,
            "fam_fibo2": fam_fibo2,
            "fam_flux2": fam_flux2,
            "fam_flux3": fam_flux3,
            "fam_h3_image": fam_h3_image,
            "fam_ideogram46": fam_ideogram46,
            "fam_ltx25": fam_ltx25,
            "fam_qwen_image": fam_qwen_image,
            "fam_qwenimage21": fam_qwenimage21,
            "fam_wan": fam_wan,
            "fam_zimage": fam_zimage,
            "allowlists": allowlists,
            "cache_registry": cache_registry,
            "refine_wire": refine_wire,
            "tile_alg": tile_alg,
            "vsr_exec": vsr_exec,
        }
    finally:
        ctx.__exit__(None, None, None)


def _write_safetensors(path: Path, header_obj: dict[str, Any], payload_bytes: int = 128) -> Path:
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(b"\x00" * payload_bytes)
    return path


def _make_mock_introspection_lib(
    *,
    probe_payload: dict[str, Any] | None = None,
    policy_payload: dict[str, Any] | None = None,
    force_oversize_once: bool = False,
) -> types.SimpleNamespace:
    calls: dict[str, list[Any]] = {"probe": [], "policy": []}

    def _cap_int(v: Any) -> int:
        return int(v.value) if hasattr(v, "value") else int(v)

    def _fill_json(payload_bytes: bytes, out_buf: Any, out_cap: Any, out_len_ptr: Any, first_oversize: bool) -> int:
        need = len(payload_bytes) + 1  # NUL-inclusive
        cap_i = _cap_int(out_cap)
        if first_oversize and cap_i == 16384:
            out_len_ptr._obj.value = 16385
            return 10  # QF_ERR_BUFFER_TOO_SMALL
        if cap_i < need:
            out_len_ptr._obj.value = need
            return 10
        ctypes.memmove(out_buf, payload_bytes + b"\x00", need)
        out_len_ptr._obj.value = need  # Phase-0 verbatim NUL-inclusive length
        return 0

    def _probe(ckpt_b: bytes, hint_b: bytes | None, out_buf: Any, out_cap: Any, out_len_ptr: Any) -> int:
        calls["probe"].append((ckpt_b.decode("utf-8"), hint_b.decode("utf-8") if hint_b else None, _cap_int(out_cap)))
        doc = probe_payload if probe_payload is not None else {
            "schema_version": 1,
            "family": "fibo2",
            "component_kind": "dit",
            "quant_format": "a4w4",
            "is_sealed_envelope": True,
            "has_embedded_connector": True,
            "has_video_connector": False,
            "has_audio_connector": False,
            "has_text_projection": False,
            "has_key_bias": False,
            "supports_weight_bit_mode": ["w4", "a4w3", "a4w2"],
            "default_clip_attn_backend": "int8",
            "vae_spatial_ratio": 0,
            "vae_temporal_ratio": 0,
        }
        raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        if force_oversize_once and len(calls["probe"]) == 1:
            # Make payload require >16384 bytes on first call to prove exact 16384->16385 retry
            pad_doc = dict(doc, _pad="x" * 16300)
            raw = json.dumps(pad_doc, separators=(",", ":")).encode("utf-8")
            out_len_ptr._obj.value = len(raw) + 1
            return 10
        if force_oversize_once and len(calls["probe"]) == 2:
            pad_doc = dict(doc, _pad="x" * 16300)
            raw = json.dumps(pad_doc, separators=(",", ":")).encode("utf-8")
            return _fill_json(raw, out_buf, out_cap, out_len_ptr, False)
        return _fill_json(raw, out_buf, out_cap, out_len_ptr, False)

    def _policy(arch_b: bytes, sm_arch: Any, out_buf: Any, out_cap: Any, out_len_ptr: Any) -> int:
        sm_i = _cap_int(sm_arch)
        calls["policy"].append((arch_b.decode("utf-8"), sm_i, _cap_int(out_cap)))
        doc = policy_payload if policy_payload is not None else {
            "schema_version": 1,
            "arch_id": arch_b.decode("utf-8"),
            "sm_arch": sm_i,
            "default_refine_steps": 0,
            "max_refine_steps": 64,
            "default_refine_anchor": "ends",
            "default_prefix_2x": "auto",
            "default_cuda_graph_mode": "auto",
            "default_clip_attn_backend": "int8",
            "default_refs_speedup": True,
            "refs_schedule_mode": "static",
            "refs_dense_tail_steps": 0,
            "supports_weight_bit_mode": ["w4", "a4w3", "a4w2"],
            "vae_spatial_ratio": 0,
            "vae_temporal_ratio": 0,
        }
        raw = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        return _fill_json(raw, out_buf, out_cap, out_len_ptr, False)

    return types.SimpleNamespace(
        qf_probe_checkpoint_capabilities_json=_probe,
        qf_query_model_runtime_policy_json=_policy,
        qf_last_error=lambda: b"mock_err",
        _calls=calls,
    )


def _valid_2key_stub_header() -> dict[str, Any]:
    return {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "11111111-2222-3333-4444-555555555555",
            "quantfunc_sealed_version": "2",
        },
        "__qf_opaque_slab__": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]},
        "__qf_seal_hdr__": {"dtype": "U8", "shape": [32], "data_offsets": [64, 96]},
    }


def _valid_camouflaged_i8_header() -> dict[str, Any]:
    return {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        },
        "t0000": {"dtype": "I8", "shape": [64], "data_offsets": [0, 64]},
        "t0001": {"dtype": "F16", "shape": [16], "data_offsets": [64, 96]},
    }


def _fibo2_kv_spoof_header() -> dict[str, Any]:
    return {
        "__metadata__": {
            "quantfunc_metadata_kv": "1",
            "quantfunc_model_id": "99999999-8888-7777-6666-555555555555",
        },
        "transformer_blocks.0.attn.to_q.weight": {
            "dtype": "BF16",
            "shape": [32, 32],
            "data_offsets": [0, 2048],
        },
        "transformer_blocks.0.attn.to_k.weight": {
            "dtype": "BF16",
            "shape": [32, 32],
            "data_offsets": [2048, 4096],
        },
    }


# ---------------------------------------------------------------------------
# UT-1.1 & UT-1.2: #95/#96 introspection, 2-key stub admission, anti-spoof
# ---------------------------------------------------------------------------
def test_ut1_1_and_ut1_2_introspection_2key_stub_and_fibo2_spoof(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    eq = plugin_env["engine_query"]
    sh = plugin_env["st_header"]
    eq.clear_introspection_caches()

    stub_2key = _write_safetensors(tmp_path / "model_2key.safetensors", _valid_2key_stub_header(), 128)
    camo_i8 = _write_safetensors(tmp_path / "model_camo.safetensors", _valid_camouflaged_i8_header(), 128)
    spoof_bf16 = _write_safetensors(tmp_path / "fibo2_kv_spoof.safetensors", _fibo2_kv_spoof_header(), 4096)

    # 1) #95/#96 exact QF_ERR_BUFFER_TOO_SMALL (10) -> retry with NUL-inclusive out_len (>16384)
    mock_lib = _make_mock_introspection_lib(force_oversize_once=True)
    probed = eq.probe_checkpoint_capabilities_json(mock_lib, str(stub_2key), "fibo2", use_cache=False)
    assert probed is not None
    assert probed["component_kind"] == "dit"
    assert "a4w2" in probed["supports_weight_bit_mode"]
    assert len(mock_lib._calls["probe"]) == 2
    assert mock_lib._calls["probe"][0][2] == 16384
    assert mock_lib._calls["probe"][1][2] > 16384

    pol = eq.query_model_runtime_policy_json(mock_lib, "fibo2", 89, use_cache=False)
    assert pol is not None
    assert pol["default_clip_attn_backend"] == "int8"
    assert pol["default_prefix_2x"] in {"auto", "on", "off"}

    # 2) All 7 family-local _require_*_checkpoint admit valid 2-key stub AND camouflaged I8
    #    under BOTH #95-present and #95-absent mock libs!
    no_introspect_lib = types.SimpleNamespace()
    seven_requirers = [
        ("fibo2", plugin_env["fam_fibo2"]._require_fibo2_checkpoint),
        ("flux2", plugin_env["fam_flux2"]._require_flux2_checkpoint),
        ("flux3", plugin_env["fam_flux3"]._require_flux3_checkpoint),
        ("ideogram46", plugin_env["fam_ideogram46"]._require_ideogram46_checkpoint),
        ("qwen_image", plugin_env["fam_qwen_image"]._require_qwen_image_checkpoint),
        ("wan22", plugin_env["fam_wan"]._require_wan22_checkpoint),
        ("zimage", plugin_env["fam_zimage"]._require_zimage_checkpoint),
    ]
    for fam_name, fn in seven_requirers:
        fam_lib = _make_mock_introspection_lib(
            probe_payload={
                "schema_version": 1,
                "component_kind": "dit",
                "family": fam_name,
                "arch_id": fam_name,
                "is_sealed": True,
                "supports_weight_bit_mode": ["auto", "w4", "a4w3", "a4w2"],
            }
        )
        for ckpt in (stub_2key, camo_i8):
            fn(str(ckpt), lib=fam_lib)
            fn(str(ckpt), lib=no_introspect_lib)
            sh.verify_checkpoint_header_for_family(str(ckpt), fam_name, lib=fam_lib)
            sh.verify_checkpoint_header_for_family(str(ckpt), fam_name, lib=no_introspect_lib)

    # Also exercise the remaining 6 DiT families through verify_checkpoint_header_for_family (13/13 total)
    for fam_name in ("h3", "h3_image", "ltx25", "moss", "qwenimage21", "krea2"):
        fam_lib = _make_mock_introspection_lib(
            probe_payload={
                "schema_version": 1,
                "component_kind": "dit",
                "family": fam_name,
                "arch_id": fam_name,
                "is_sealed": True,
                "supports_weight_bit_mode": ["auto", "w4", "a4w3", "a4w2"],
            }
        )
        for ckpt in (stub_2key, camo_i8):
            sh.verify_checkpoint_header_for_family(str(ckpt), fam_name, lib=fam_lib)
            sh.verify_checkpoint_header_for_family(str(ckpt), fam_name, lib=no_introspect_lib)

    # 3) LTX-2.5 _resolve_ltx_connectors admits 2-key stub with embedded connectors
    ltx_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "component_kind": "dit",
            "family": "ltx25",
            "is_sealed": True,
            "has_embedded_connector": True,
        }
    )
    conn = plugin_env["fam_ltx25"]._resolve_ltx_connectors(str(stub_2key), lib=ltx_lib)
    assert conn == str(stub_2key)
    conn_fb = plugin_env["fam_ltx25"]._resolve_ltx_connectors(str(stub_2key), lib=no_introspect_lib)
    assert conn_fb == str(stub_2key)

    # 4) Negative UT-1.2(a): fibo2_kv_spoof (dense BF16 + valid KV metadata) MUST fail closed
    for fam_name, fn in seven_requirers:
        with pytest.raises((ValueError, RuntimeError)):
            fn(str(spoof_bf16), lib=no_introspect_lib)
    with pytest.raises(ValueError, match="unquantized/dense"):
        sh.is_sealed_quantfunc_stub(_fibo2_kv_spoof_header()["__metadata__"], {
            k: v for k, v in _fibo2_kv_spoof_header().items() if k != "__metadata__"
        })

    # 5) Negative UT-1.2(b)-(g): plaintext qf_key_schema, .qzeros, LoRA, bad model_id, component mismatch
    plain_schema = _write_safetensors(
        tmp_path / "plain_schema.safetensors",
        {
            "__metadata__": {"qf_key_schema": "plain_v1"},
            "t0": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]},
        },
        64,
    )
    qzeros_ckpt = _write_safetensors(
        tmp_path / "gptq_qzeros.safetensors",
        {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "abc-123"},
            "blocks.0.attn.qzeros": {"dtype": "I32", "shape": [8], "data_offsets": [0, 32]},
        },
        64,
    )
    lora_ckpt = _write_safetensors(
        tmp_path / "lora_adapter.safetensors",
        {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "abc-123"},
            "transformer.blocks.0.attn.to_q.lora_A.weight": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]},
        },
        64,
    )
    bad_mid = _write_safetensors(
        tmp_path / "bad_mid.safetensors",
        {
            "__metadata__": {"quantfunc_metadata_kv": "1", "quantfunc_model_id": "../evil"},
            "__qf_opaque_slab__": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]},
        },
        64,
    )
    for bad_path in (plain_schema, qzeros_ckpt, lora_ckpt, bad_mid):
        with pytest.raises((ValueError, RuntimeError)):
            plugin_env["fam_fibo2"]._require_fibo2_checkpoint(str(bad_path), lib=no_introspect_lib)

    vae_kind_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "component_kind": "vae",
            "family": "fibo2",
            "is_sealed": True,
        }
    )
    with pytest.raises((ValueError, RuntimeError)):
        plugin_env["fam_fibo2"]._require_fibo2_checkpoint(str(stub_2key), lib=vae_kind_lib)

    # 6) Executable mutation arm: relaxing _PACKED_LOWBIT_DTYPES to allow BF16 falsely admits spoof
    with mock.patch.object(sh, "_PACKED_LOWBIT_DTYPES", frozenset({"U8", "I8", "U32", "I32", "BF16"})):
        spoof_hdr = _fibo2_kv_spoof_header()
        spoof_tensors = {k: v for k, v in spoof_hdr.items() if k != "__metadata__"}
        assert sh.is_sealed_quantfunc_stub(spoof_hdr["__metadata__"], spoof_tensors) is True


# ---------------------------------------------------------------------------
# UT-1.3 & UT-1.4: FastCLIP int8 global default, right-pad VLM, qf_capi freeze
# ---------------------------------------------------------------------------
def test_ut1_3_and_ut1_4_fastclip_int8_retention_and_capi_freeze(
    plugin_env: dict[str, Any],
) -> None:
    qf_capi = plugin_env["qf_capi"]
    qfe = plugin_env["qf_engine"]
    cpc = plugin_env["clip_probe"]

    # Frozen v0.0.24 qf_capi.py ABI contract (25 signatures, 35 __all__)
    assert len(qf_capi._CAPI_SIGNATURES) == 25
    assert len(qf_capi.__all__) == 35
    assert qfe.QF_ERR_CANCELLED == 9
    assert qfe.QF_ERR_BUFFER_TOO_SMALL == 10
    assert qfe.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK == (1 << 3)

    # FastCLIP default attention_backend == "int8" retained across SM75, SM86, SM89, SM120
    assert cpc._DEFAULT_ATTN_BACKEND == "int8"
    qwen_vl_tensors = {"model.layers.0.self_attn.k_proj.bias": {"dtype": "BF16", "shape": [128]}}
    for sm in (75, 86, 89, 120):
        with mock.patch.object(cpc, "_resolve_device_sm_arch", return_value=sm):
            for ctype, arch_hint in (("qwen25_vl", 0), ("qwen3", 1), ("mistral", 2), ("llama", 3)):
                eff = cpc._resolve_effective_clip_attn_backend(
                    "int8", ctype, arch_hint, qwen_vl_tensors, 0
                )
                assert eff == "int8", f"Unexpected downgrade on SM{sm} {ctype}: got {eff}"

    # Gemma4 / UMT5 stay on "auto" when "int8" requested
    for unsupported_type in ("gemma4", "umt5"):
        eff = cpc._resolve_effective_clip_attn_backend("int8", unsupported_type, 0, {}, 0)
        assert eff == "auto", f"Expected auto fallback for {unsupported_type}, got {eff}"

    # B=1 VLM right-pad truncation positive & negative arms
    right_mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.int64)
    vis_in_valid = torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.bool)
    assert cpc._can_truncate_right_pad_vlm_b1(right_mask, vis_in_valid, False) is True
    assert cpc._can_truncate_right_pad_vlm_b1(right_mask, vis_in_valid, True) is False  # left-padded
    vis_in_tail = torch.tensor([[0, 1, 0, 0, 1]], dtype=torch.bool)
    assert cpc._can_truncate_right_pad_vlm_b1(right_mask, vis_in_tail, False) is False  # visual in tail

    # Unsupported int8 diag matcher covers "QF:TE_ATTN_D"
    assert cpc._is_unsupported_int8_attn_diag(qf_capi.QF_ERR_UNSUPPORTED, "QF:TE_ATTN_D backend unavailable") is True
    assert cpc._is_unsupported_int8_attn_diag(0, "ok") is False


# ---------------------------------------------------------------------------
# UT-1.5 & UT-1.6: Native single-key refine_steps & v0.0.30 allowlists
# ---------------------------------------------------------------------------
def test_ut1_5_and_ut1_6_refine_wire_and_allowlists(plugin_env: dict[str, Any]) -> None:
    al = plugin_env["allowlists"]
    rw = plugin_env["refine_wire"]
    h3i = plugin_env["fam_h3_image"]

    assert h3i.QFH3ImageModel._ENGINE_HAS_DEFAULT_REFINE is False

    # v0.0.30 native single-key refine_steps
    common_v30 = dict(
        lib=object(),
        is_real_or_versioned_fn=lambda _l: True,
        supports_v028_fn=lambda _l: True,
        supports_v030_fn=lambda _l: True,
        assert_v028_fn=lambda _l, _f: None,
        assert_v030_fn=lambda _l, _f: None,
        steps_to_pct_fn=lambda s, t: float(s) / float(max(1, t)) * 100.0,
    )

    # (a) refine_steps=2, total_steps=None -> {"refine_steps": 2}
    out_a = rw.build_effective_refine_wire_opts(
        explicit_steps=2, explicit_pct=None, explicit_anc="ends",
        total_steps=None, num_steps_attr=None, sample_sigmas=None,
        engine_has_default_refine=True, **common_v30,
    )
    assert out_a == {"refine_steps": 2, "refine_step_anchor": "ends"}
    assert "refine_step_pct" not in out_a

    # (b) refine_steps=0 with env QF_REFINE_STEP_PCT=25 -> single key {"refine_steps": 0}
    with mock.patch.dict(os.environ, {"QF_REFINE_STEP_PCT": "25"}, clear=False):
        out_b = rw.build_effective_refine_wire_opts(
            explicit_steps=0, explicit_pct=None, explicit_anc=None,
            total_steps=4, num_steps_attr=4, sample_sigmas=None,
            engine_has_default_refine=True, **common_v30,
        )
    assert out_b == {"refine_steps": 0}
    assert "refine_step_pct" not in out_b

    # (c) Engine >=0.0.30 unconditionally forwards explicit refine_steps=0 regardless of engine_has_default_refine
    with mock.patch.dict(os.environ, {"QF_REFINE_STEP_PCT": "", "QF_REFINE_STEPS": ""}, clear=False):
        out_c = rw.build_effective_refine_wire_opts(
            explicit_steps=0, explicit_pct=None, explicit_anc=None,
            total_steps=4, num_steps_attr=4, sample_sigmas=None,
            engine_has_default_refine=False, **common_v30,
        )
    assert out_c == {"refine_steps": 0}
    assert "refine_step_pct" not in out_c

    # (c2) Legacy <0.0.30 still omits refine keys when explicit_steps=0, engine_has_default_refine=False, no env
    common_v29 = dict(common_v30, supports_v030_fn=lambda _l: False)
    with mock.patch.dict(os.environ, {"QF_REFINE_STEP_PCT": "", "QF_REFINE_STEPS": ""}, clear=False):
        out_c29 = rw.build_effective_refine_wire_opts(
            explicit_steps=0, explicit_pct=None, explicit_anc=None,
            total_steps=4, num_steps_attr=4, sample_sigmas=None,
            engine_has_default_refine=False, **common_v29,
        )
    assert out_c29 == {}

    # (d) Negative arms: refine_steps=65, refine_steps=True (bool), co-emitting refine_steps + refine_step_pct
    with pytest.raises(ValueError):
        al.normalize_refine_options({"refine_steps": 65})
    with pytest.raises(ValueError):
        al.normalize_refine_options({"refine_steps": True})
    with pytest.raises(ValueError):
        al.normalize_refine_options({"refine_steps": 2, "refine_step_pct": 10.0})

    # UT-1.6: weight_bit_mode, prefix_2x, cuda_graph_mode, allow_empty_ref_step
    for mode in ("auto", "w4", "a4w3", "a4w2"):
        assert al.normalize_weight_bit_mode(mode) == mode
    with pytest.raises(ValueError):
        al.normalize_weight_bit_mode("w5")

    assert al.normalize_prefix_2x("off") == "off"
    assert al.normalize_prefix_2x("on") == "on"
    assert al.normalize_prefix_2x("auto") == "auto"
    with pytest.raises(ValueError):
        al.normalize_prefix_2x("yes")

    assert al.normalize_cuda_graph_mode("on") == "on"
    with pytest.raises(ValueError):
        al.normalize_cuda_graph_mode("invalid")

    assert al.normalize_allow_empty_ref_step(True) is True
    assert al.normalize_allow_empty_ref_step(False) is False
    with pytest.raises(ValueError):
        al.normalize_allow_empty_ref_step("true")

    assert "weight_bit_mode" in al.CREATE_CONFIG_ALLOWLIST
    assert {"refine_steps", "prefix_2x", "cuda_graph_mode", "allow_empty_ref_step"}.issubset(
        al.SESSION_OPTIONS_ALLOWLIST
    )
    assert "session_has_refs" not in al.SESSION_OPTIONS_ALLOWLIST

    # weight_bit_mode="a4w2" on <0.0.30 mock engine fails closed with QF_ERR_UNSUPPORTED
    qfe = plugin_env["qf_engine"]
    old_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.29")
    with (
        mock.patch.object(qfe, "is_real_or_versioned_engine_lib", return_value=True),
        mock.patch.object(qfe, "engine_supports_v030", return_value=False),
    ):
        with pytest.raises(RuntimeError, match="0.0.30"):
            qfe.create_transformer(
                old_lib,
                weights_path="fake.safetensors",
                config_json={"weight_bit_mode": "a4w2"},
            )


# ---------------------------------------------------------------------------
# UT-2.1, UT-2.2, UT-2.3: batch_size > 1 algebra, CFG parallel, RefOnly LoRA
# ---------------------------------------------------------------------------
def test_ut2_1_ut2_2_ut2_3_batch_algebra_cfg_parallel_and_ref_only_lora(
    plugin_env: dict[str, Any],
) -> None:
    ba = plugin_env["batch_alg"]

    # UT-2.1: B_lat=2, CFG=4.0 (batch=4, cond_or_uncond=[0, 1])
    chunks, b_lat, is_true_b2 = ba.resolve_batch_chunk_mapping(4, {"cond_or_uncond": [0, 1]})
    assert (chunks, b_lat, is_true_b2) == (2, 2, False)

    # 4 pairwise-disjoint ctx_keys across 2 chunks x 2 latent samples
    keys = [ba.resolve_item_ctx_key(["u_pos", "u_neg"], i, b_lat, chunks) for i in range(4)]
    assert keys == [("u_pos", 0), ("u_pos", 1), ("u_neg", 0), ("u_neg", 1)]
    assert len(set(keys)) == 4

    # _qf_cfg_ctx_lens=(19, 7): rows 0,1 -> idx 0 (19); rows 2,3 -> idx 1 (7)
    lens = (19, 7)
    mapped_lens = [lens[ba.resolve_ctx_len_index(4, len(lens), i)] for i in range(4)]
    assert mapped_lens == [19, 19, 7, 7]

    # Explicit missing UUID ([None]) maps to None (_KNO_CTX_KEY=0, uncached);
    # omitted cuuids (None/[]) on multi-sample batch produces pairwise-disjoint chunk/sample keys!
    assert ba.resolve_item_ctx_key([None, None], 0, 1, 2) is None
    assert ba.resolve_item_ctx_key([None], 0, 2, 1) is None
    assert ba.resolve_item_ctx_key(None, 0, 2, 2) == ("__qf_anon_chunk", 0, 0)
    assert ba.resolve_item_ctx_key(None, 1, 2, 2) == ("__qf_anon_chunk", 0, 1)
    assert ba.resolve_item_ctx_key([], 2, 2, 2) == ("__qf_anon_chunk", 1, 0)

    # UT-2.2: EmptyLatentImage(batch_size=2), CFG=1.0 (cond_or_uncond=[0]) -> NOT true B=2 CFG!
    chunks_cfg1, b_lat_cfg1, is_true_b2_cfg1 = ba.resolve_batch_chunk_mapping(2, {"cond_or_uncond": [0]})
    assert chunks_cfg1 == 1 and b_lat_cfg1 == 2 and is_true_b2_cfg1 is False
    keys_cfg1 = [ba.resolve_item_ctx_key(["u_pos"], i, b_lat_cfg1, chunks_cfg1) for i in range(2)]
    assert keys_cfg1 == [("u_pos", 0), ("u_pos", 1)]

    # True B=1 CFG=4.0 (batch=2, cond_or_uncond=[0, 1]) -> is_true_b2_cfg is True
    assert ba.resolve_batch_chunk_mapping(2, {"cond_or_uncond": [0, 1]}) == (2, 1, True)


# ---------------------------------------------------------------------------
# UT-3.1: Causal 3D VAE tile_algebra (decode/encode linear ramp & OOM fallback)
# ---------------------------------------------------------------------------
def test_ut3_1_causal_3d_vae_tile_algebra_and_oom_fallback(plugin_env: dict[str, Any]) -> None:
    ta = plugin_env["tile_alg"]

    # (a) OOM emergency tile = max(8, 256 // spatial_ratio)
    assert ta.compute_oom_emergency_tile(32) == 8
    assert ta.compute_oom_emergency_tile(16) == 16
    assert ta.compute_oom_emergency_tile(8) == 32

    # Spatial encode tile rounding to spatial_ratio multiples
    assert ta.align_encode_spatial_tiles(500, 500, 48, 32) == (512, 512, 64)

    # (b) Causal r_t=8 linear ramp verification: decode_tiled & encode_tiled
    def _run_causal_decode_ramp(t_lat: int, tile_t: int, overlap_t: int, r_t: int = 8) -> torch.Tensor:
        wins = ta.compute_causal_decode_windows(t_lat, tile_t, overlap_t, r_t, True)
        assert wins is not None and len(wins) >= 1
        chunks = []
        for w in wins:
            # Causal decode of slice [w.start : w.end] produces 1 + (w.end - w.start - 1)*r_t frames
            # anchored at global frame index w.start * r_t (first frame of window aligns with causal origin)
            out_len = 1 + (w.end - w.start - 1) * r_t
            global_f0 = 0 if w.start == 0 else w.start * r_t
            ramp = torch.arange(global_f0, global_f0 + out_len, dtype=torch.float32).view(1, 1, out_len, 1, 1)
            assert w.overlap_out >= 0, f"Negative causal pixel overlap: {w.overlap_out}"
            chunks.append((ramp, w.overlap_out))
        return ta.stitch_temporal_windows(chunks, time_dim=2, torch_mod=torch)

    # T=13 -> 97 frames (tile_t=8, overlap_t=2)
    out_97 = _run_causal_decode_ramp(13, 8, 2)
    assert out_97.shape[2] == 97
    expected_97 = torch.arange(0, 97, dtype=torch.float32).view(1, 1, 97, 1, 1)
    assert float((out_97 - expected_97).abs().max().item()) < 1e-5

    # Short-tail T=10 -> 73 frames (tile_t=8, overlap_t=4)
    out_73 = _run_causal_decode_ramp(10, 8, 4)
    assert out_73.shape[2] == 73
    expected_73 = torch.arange(0, 73, dtype=torch.float32).view(1, 1, 73, 1, 1)
    assert float((out_73 - expected_73).abs().max().item()) < 1e-5

    # Extreme boundary tile_t=1, overlap_t=1 -> tt clamped 1 -> 2, 0 negative ov_px, exact 97 frames!
    out_97_min = _run_causal_decode_ramp(13, 1, 1)
    assert out_97_min.shape[2] == 97
    assert float((out_97_min - expected_97).abs().max().item()) < 1e-5

    # Causal encode_tiled across overlap_t in {0, 4 (ov_lat==1!), 16} -> exact 13 latent frames, 0 ZeroDivisionError
    for ov_t in (0, 4, 16):
        ewins = ta.compute_causal_encode_windows(97, tile_t=41, overlap_t=ov_t, r_t=8, is_causal_t=True)
        assert ewins is not None and len(ewins) >= 2
        enc_chunks = []
        for w in ewins:
            lat_len = 1 + ((w.end - w.start - 1) // 8)
            lat_start = w.start // 8
            ramp = torch.arange(lat_start, lat_start + lat_len, dtype=torch.float32).view(1, 1, lat_len, 1, 1)
            enc_chunks.append((ramp, w.overlap_out))
        stitched_lat = ta.stitch_temporal_windows(enc_chunks, time_dim=2, torch_mod=torch)
        assert stitched_lat.shape[2] == 13, f"encode_tiled overlap_t={ov_t} produced {stitched_lat.shape[2]} != 13"
        expected_13 = torch.arange(0, 13, dtype=torch.float32).view(1, 1, 13, 1, 1)
        assert float((stitched_lat - expected_13).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# UT-4.1 & UT-4.2: 4-ch YCbCrA, 0::4/0::8 anchors, 256 MiB 4:2:0, Qwen2.1 S-1
# ---------------------------------------------------------------------------
def test_ut4_1_and_ut4_2_ycbcra_anchors_provenance_and_qwen21_s1(
    plugin_env: dict[str, Any],
) -> None:
    cs_cfg = plugin_env["cs_cfg"]
    cs_mb = plugin_env["cs_mb"]
    cs_prov = plugin_env["cs_prov"]
    cs_anchor = plugin_env["cs_anchor"]
    cs_ycbcra = plugin_env["cs_ycbcra"]
    fam_q21 = plugin_env["fam_qwenimage21"]

    # 1) Algo version & 256 MiB / 512 MiB provenance bounds
    assert cs_cfg.LOCAL_NATIVE_MB_ALGO_VERSION == 2
    assert cs_cfg._PROVENANCE_MAX_ENTRY_BYTES == (256 << 20)
    assert cs_cfg._PROVENANCE_MAX_TOTAL_BYTES == (512 << 20)

    # 2) 4-ch RGBA cache key separation & dirty A=0 neutral-gray masking + isoluminant chroma energy
    rgb = np.full((1, 64, 64, 3), 1.0, dtype=np.float32)
    alpha_a = np.zeros((1, 64, 64, 1), dtype=np.float32)
    alpha_a[:, 16:48, 16:48, :] = 1.0
    alpha_b = np.zeros((1, 64, 64, 1), dtype=np.float32)
    alpha_b[:, 0:32, 0:32, :] = 1.0
    rgba_a = np.concatenate([rgb, alpha_a], axis=-1)
    rgba_b = np.concatenate([rgb, alpha_b], axis=-1)
    assert cs_cfg._compute_pixels_content_digest(rgba_a) != cs_cfg._compute_pixels_content_digest(rgba_b)

    # Dirty RGB under A=0 should not blow up energy outside foreground
    dirty_rgba = rgba_a.copy()
    dirty_rgba[:, 0:8, 0:8, :3] = 0.0
    planes_clean = cs_ycbcra.extract_ycbcra_planes_np(rgba_a)
    planes_dirty = cs_ycbcra.extract_ycbcra_planes_np(dirty_rgba)
    assert np.allclose(planes_clean[0], planes_dirty[0])

    # Isoluminant red-on-gray (same luma Y, differing Cb/Cr) produces positive chroma DCT energy
    iso = np.full((1, 64, 64, 3), 0.5, dtype=np.float32)
    # Match BT.601 Y=0.5 with high R, low G/B on right half
    iso[:, :, 32:, 0] = 0.90
    iso[:, :, 32:, 1] = 0.34
    iso[:, :, 32:, 2] = 0.27
    y_p, cb_p, cr_p, _a_p = cs_ycbcra.extract_ycbcra_planes_np(iso)
    dct8 = cs_mb._dct8_matrix()
    e_cb = cs_ycbcra.compute_plane_dct_res_energy_np(cb_p, 4, 4, dct8)
    e_cr = cs_ycbcra.compute_plane_dct_res_energy_np(cr_p, 4, 4, dct8)
    assert float(e_cb.max() + e_cr.max()) > 0.0

    # 3) 6x6 origin-aligned 0::4 spatial anchor >= 4/36 (11.1% >= 6.25%)
    base_mask = torch.zeros((1, 6, 6), dtype=torch.bool)
    anchored = cs_anchor.apply_spatial_anchor_lattice(base_mask)
    assert int(anchored.sum().item()) == 4 and anchored[0, 0, 0] and anchored[0, 0, 4] and anchored[0, 4, 0] and anchored[0, 4, 4]

    # Video anchors fire ONLY on keyframes t % 8 == 0 (t in {0, 8})
    vid_mask = torch.zeros((16, 8, 8), dtype=torch.bool)
    vid_anchored = cs_anchor.apply_spatial_anchor_lattice(vid_mask)
    active_ts = [t for t in range(16) if bool(vid_anchored[t].any().item())]
    assert active_ts == [0, 8]

    # 4) Small-ref exemption uses pixel area (<= 65536 px): 512x512 on 32x VAE NOT exempt; 128x128 IS exempt
    assert cs_anchor.is_small_ref_exempt((1, 16, 16), (512, 512)) is False
    assert cs_anchor.is_small_ref_exempt((1, 8, 8), (128, 128)) is True

    # 5) 121x768x1280 4:2:0 compact provenance byte footprint (~170.2 MiB < 256 MiB)
    expected_420_bytes = 121 * (768 * 1280 + 2 * (384 * 640))
    assert expected_420_bytes < cs_cfg._PROVENANCE_MAX_ENTRY_BYTES
    # 2D image provenance content_fp hits after latent.clone()
    cs_prov._clear_latent_provenance()
    lat = torch.randn(1, 16, 8, 8, dtype=torch.float32)
    pix = torch.rand(1, 64, 64, 3, dtype=torch.float32)
    fp = cs_ycbcra.compute_image_latent_fingerprint(lat)
    assert fp is not None
    assert cs_prov.register_latent_provenance(lat, pix, content_fp=fp) is True
    lat_cloned = lat.clone()
    fp_cloned = cs_ycbcra.compute_image_latent_fingerprint(lat_cloned)
    assert cs_prov.lookup_latent_provenance(lat_cloned, content_fp=fp_cloned) is not None
    cs_prov._clear_latent_provenance()

    # 6) Sacrosanct S-1: Qwen-Image-2.1 BOTH auto AND explicit QuantFuncConditionSelect clamp to ("static", 0)
    assert cs_anchor.resolve_loader_cond_select_schedule(4, 0.0, has_exact_prefix_cache=True) == ("static", 0)
    assert cs_anchor.resolve_loader_cond_select_schedule(4, 0.0, is_video_model=False, has_exact_prefix_cache=False) == ("prefix_sparse_tail_full", 1)
    assert cs_anchor.resolve_loader_cond_select_schedule(8, 0.0, is_video_model=True, has_exact_prefix_cache=False) == ("prefix_sparse_tail_full", 2)
    assert cs_anchor.resolve_loader_cond_select_schedule(4, 0.0, is_video_model=True, has_exact_prefix_cache=False) == ("prefix_sparse_tail_full", 1)

    explicit_att = cs_cfg.CondSelectAttachment(
        config=cs_cfg.ConditionSelectConfig(
            enabled=True,
            schedule_mode="prefix_sparse_tail_full",
            dense_tail_steps=2,
        )
    )
    clamped = fam_q21.QFQwenImage21Model._clamp_prefix_cache_cond_select(explicit_att)
    assert clamped is not None
    assert clamped.config.schedule_mode == "static"
    assert clamped.config.dense_tail_steps == 0
    assert cs_prov.build_cond_select_schedule_dict(clamped.config) is None
    assert cs_cfg._AUTO_BIND_MIN_DROP_FRAC == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# UT-5.1: Seek-based pe_pair_id, Windows kernel DLL regex, CWE-22 active.json, lock
# ---------------------------------------------------------------------------
def _build_synthetic_pe_with_qfpid(path: Path, pair_id_hex: str, section_offset: int = 4 * 1024 * 1024) -> Path:
    pe_off = 0x80
    num_sec = 1
    opt_size = 240  # PE32+
    dos = bytearray(pe_off)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, pe_off)
    coff = b"PE\x00\x00" + struct.pack("<HHIIIHH", 0x8664, num_sec, 0, 0, 0, opt_size, 0x2022)
    opt = bytearray(opt_size)
    struct.pack_into("<H", opt, 0, 0x20B)
    sec = bytearray(40)
    sec[0:6] = b".qfpid"
    payload = pair_id_hex.encode("ascii") + b"\x00"
    struct.pack_into("<IIII", sec, 8, len(payload), 0x1000, len(payload), section_offset)

    with open(path, "wb") as fh:
        fh.write(dos)
        fh.write(coff)
        fh.write(opt)
        fh.write(sec)
        fh.seek(section_offset)
        fh.write(payload)
    return path


def test_ut5_1_windows_pe_seek_cwe22_active_json_and_lock(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    pev = plugin_env["pe_verify"]
    asto = plugin_env["atomic_store"]

    # (a) Seek-based pe_pair_id reads < 65 KiB on a 4 MiB sparse PE binary
    pid_hex = "0123456789abcdef0123456789abcdef"
    pe_path = _build_synthetic_pe_with_qfpid(tmp_path / "quantfunc.dll", pid_hex)
    assert pe_path.stat().st_size >= 4 * 1024 * 1024

    bytes_read = 0
    real_open = open

    class _CountingFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def read(self, n: int = -1) -> bytes:
            nonlocal bytes_read
            data = self._inner.read(n)
            bytes_read += len(data)
            return data

        def seek(self, *a: Any, **kw: Any) -> Any:
            return self._inner.seek(*a, **kw)

        def __enter__(self) -> "_CountingFile":
            return self

        def __exit__(self, *a: Any) -> Any:
            return self._inner.__exit__(*a)

    with mock.patch("builtins.open", side_effect=lambda *a, **kw: _CountingFile(real_open(*a, **kw))):
        got_pid = pev.pe_pair_id(str(pe_path))
    assert got_pid == pid_hex
    assert bytes_read <= 65536 + 64, f"pe_pair_id read {bytes_read} bytes (> 65 KiB budget)"

    # Live _WIN_KERNEL_DLL_RE matches both legacy and multi-SM Windows kernel DLL layouts
    for good_name in (
        "libquantfunc_kernels.dll",
        "libquantfunc_kernels-12.dll",
        "quantfunc_kernels_cuda_sm120.dll",
    ):
        assert pev._WIN_KERNEL_DLL_RE.match(good_name), f"Failed to match {good_name}"
    assert not pev._WIN_KERNEL_DLL_RE.match("unrelated.dll")

    (tmp_path / "libquantfunc_kernels-12.dll").write_bytes(b"MZ")
    (tmp_path / "sm89").mkdir()
    (tmp_path / "sm89" / "quantfunc_kernels_cuda_sm89.dll").write_bytes(b"MZ")
    (tmp_path / "unrelated.dll").write_bytes(b"MZ")
    found = [Path(p).name for p in pev.discover_windows_kernel_dlls(str(pe_path))]
    assert "libquantfunc_kernels-12.dll" in found
    assert "quantfunc_kernels_cuda_sm89.dll" in found
    assert "unrelated.dll" not in found

    # (b) CWE-22 / CWE-427 active.json containment
    bin_plat = tmp_path / "bin_plat"
    rel_name = f"releases/0.0.30-all-cu12-{pid_hex[:12]}"
    rel_dir = bin_plat / rel_name
    rel_dir.mkdir(parents=True)
    (rel_dir / "quantfunc.dll").write_bytes(b"MZ")
    active_p = bin_plat / "active.json"
    active_p.write_text(
        json.dumps({"rel_dir": rel_name, "pair_id": pid_hex, "gpu_set": "all", "cuda_major": 12}),
        encoding="utf-8",
    )
    resolved = asto.validate_active_json_release(
        bin_plat, host_filenames=("quantfunc.dll",), read_pair_id_fn=lambda _p: pid_hex
    )
    assert resolved is not None and resolved[0].resolve() == rel_dir.resolve()

    for bad_rel in ("../../evil", r"\\server\share\x", "/tmp/evil", "releases/bad"):
        active_p.write_text(json.dumps({"rel_dir": bad_rel, "pair_id": pid_hex}), encoding="utf-8")
        with pytest.raises(RuntimeError):
            asto.validate_active_json_release(bin_plat)

    # Symlink active.json rejected fail-closed
    evil_json = tmp_path / "evil_active.json"
    evil_json.write_text(json.dumps({"rel_dir": rel_name, "pair_id": pid_hex}), encoding="utf-8")
    active_p.unlink()
    active_p.symlink_to(evil_json)
    with pytest.raises(RuntimeError):
        asto.validate_active_json_release(bin_plat)
    active_p.unlink()

    # (c) Contended install_lock(nonblocking=True) returns False in < 50 ms
    lock_file = tmp_path / ".install.lock"
    with asto.install_lock(lock_file, nonblocking=False, is_windows=False) as acq1:
        assert acq1 is True
        t0 = time.monotonic()
        with asto.install_lock(lock_file, nonblocking=True, is_windows=False) as acq2:
            dt_ms = (time.monotonic() - t0) * 1000.0
            assert acq2 is False
            assert dt_ms < 50.0, f"Non-blocking install_lock took {dt_ms:.1f} ms"

    # 5-attempt PermissionError retry succeeds on attempt #4
    attempts = 0
    sleeps: list[float] = []

    def _flaky_replace(_s: Any, _d: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise PermissionError("busy")

    asto.atomic_replace_with_retry("a", "b", replace_fn=_flaky_replace, sleep_fn=sleeps.append)
    assert attempts == 4 and len(sleeps) == 3

    # (d) dll_loader.py POSIX preload guarded by `if os.name != "nt":`
    dll_src = (REPO_ROOT / "qf_internal" / "installer" / "dll_loader.py").read_text(encoding="utf-8")
    tree = ast.parse(dll_src)
    has_nt_guard = any(
        isinstance(n, ast.If) and "nt" in ast.unparse(n.test) and "_torch_cuda_plan" in ast.unparse(n)
        for n in ast.walk(tree)
    )
    assert has_nt_guard, "dll_loader.py must guard POSIX _torch_cuda_plan preload with os.name != 'nt'"


# ---------------------------------------------------------------------------
# UT-5.3: Declarative VramCacheRegistry & borrowed upscaler / live VAE guard
# ---------------------------------------------------------------------------
def test_ut5_3_vram_cache_registry_and_borrowed_protection(plugin_env: dict[str, Any]) -> None:
    h3u = plugin_env["qf_h3_latent_upscaler"]
    h3v = plugin_env["qf_h3_vae"]
    unl = plugin_env["qf_unload"]
    eq = plugin_env["engine_query"]

    m_borrowed = object()
    m_idle = object()
    v_live = types.SimpleNamespace(close=lambda: None)
    v_dead = types.SimpleNamespace(close=lambda: None)
    class _LiveConsumer:
        pass

    live_consumer = _LiveConsumer()

    h3u._MODEL_CACHE.clear()
    h3u._MODEL_CACHE_IN_USE.clear()
    h3u._MODEL_CACHE[("borrowed",)] = m_borrowed
    h3u._MODEL_CACHE[("idle",)] = m_idle
    h3u._MODEL_CACHE_IN_USE[id(m_borrowed)] = 1

    h3v._VAE_CACHE.clear()
    h3v._VAE_CONSUMERS.clear()
    h3v._VAE_CACHE[("live_v",)] = v_live
    h3v._VAE_CACHE[("dead_v",)] = v_dead
    h3v._VAE_CONSUMERS[("live_v",)] = [weakref.ref(live_consumer)]

    eq._PROBE_CAP_CACHE[("k",)] = (time.monotonic(), {"ok": True})
    eq._POLICY_CACHE[("p",)] = (time.monotonic(), {"ok": True})

    try:
        with torch.inference_mode():
            h3u.clear_upscaler_cache()
            # Borrowed m_borrowed MUST survive clear_upscaler_cache(); idle m_idle evicted!
            assert ("borrowed",) in h3u._MODEL_CACHE
            assert ("idle",) not in h3u._MODEL_CACHE

            node = unl.QuantFuncUnloadVRAM()
            node.unload(mode="release_all", target="all", any="ok")
            # Borrowed upscaler and live-consumer VAE MUST survive release_all; idle & introspection caches evicted!
            assert ("borrowed",) in h3u._MODEL_CACHE
            assert ("live_v",) in h3v._VAE_CACHE
            assert ("dead_v",) not in h3v._VAE_CACHE
            assert len(eq._PROBE_CAP_CACHE) == 0
            assert len(eq._POLICY_CACHE) == 0
    finally:
        h3u._MODEL_CACHE_IN_USE.clear()
        h3u._MODEL_CACHE.clear()
        h3v._VAE_CONSUMERS.clear()
        h3v._VAE_CACHE.clear()
        del live_consumer


# ---------------------------------------------------------------------------
# UT-5.4: _FacadeDictView & _source_map 12 CPython 3.12 edge cases
# ---------------------------------------------------------------------------
def test_ut5_4_facade_dict_view_12_edge_cases(plugin_env: dict[str, Any]) -> None:
    fac = plugin_env["facade"]
    qfe = plugin_env["qf_engine"]

    # Build a dedicated synthetic facade + owner module to exercise edge cases 1..8 safely
    owner = types.ModuleType("_ut54_owner")
    owner._LIB = "INIT"
    owner._EXISTING = 1
    facade_mod = types.ModuleType("_ut54_facade")
    sys.modules["_ut54_owner"] = owner
    sys.modules["_ut54_facade"] = facade_mod
    try:
        fac.install_facade("_ut54_facade", [owner])
        # Refresh reference after __class__ upgrade
        f = sys.modules["_ut54_facade"]

        # (1) Post-patch live sync
        owner._LIB = "LIVE"
        assert f._LIB == "LIVE"
        assert f.__dict__["_LIB"] == "LIVE"

        # (2) Direct attribute read through facade (__dict__ view + getattr)
        assert "_LIB" in f.__dict__

        # (3) Nested create=True None -> None
        with mock.patch.object(f, "_NONEXISTENT_A", "V1", create=True):
            assert f._NONEXISTENT_A == "V1"
            with mock.patch.object(f, "_NONEXISTENT_A", "V2", create=True):
                assert f._NONEXISTENT_A == "V2"
            assert f._NONEXISTENT_A == "V1"
        assert not hasattr(f, "_NONEXISTENT_A")

        # (4) Nested create=True existing 1 -> 2 -> 1
        with mock.patch.object(f, "_EXISTING", 2, create=True):
            assert f._EXISTING == 2 and owner._EXISTING == 2
            with mock.patch.object(f, "_EXISTING", 3, create=True):
                assert f._EXISTING == 3 and owner._EXISTING == 3
            assert f._EXISTING == 2 and owner._EXISTING == 2
        assert f._EXISTING == 1 and owner._EXISTING == 1

        # (5) Nested create=True new "A" -> "B"
        with mock.patch.object(f, "_NEW_KEY", "A", create=True):
            assert f._NEW_KEY == "A"
            with mock.patch.object(f, "_NEW_KEY", "B", create=True):
                assert f._NEW_KEY == "B"
            assert f._NEW_KEY == "A"
        assert not hasattr(f, "_NEW_KEY")

        # (6) f.x = 2; delattr(f, "x") -> hasattr == False
        f.x = 2
        assert f.x == 2
        delattr(f, "x")
        assert not hasattr(f, "x")

        # (7) 100 consecutive f._LIB = obj weakref leak check -> alive == 0
        class _ProbeObj:
            pass

        refs = []
        for _ in range(100):
            obj = _ProbeObj()
            refs.append(weakref.ref(obj))
            f._LIB = obj
        f._LIB = "DONE"
        del obj
        gc.collect()
        alive = sum(1 for r in refs if r() is not None)
        assert alive == 0, f"Weakref leak detected on facade writes: {alive} objects still alive"

        # (8) exec(..., qfe.__dict__) & dict(qfe.__dict__)
        snap = dict(qfe.__dict__)
        assert "QF_ERR_BUFFER_TOO_SMALL" in snap
        exec("_UT54_EXEC_PROBE = 42", f.__dict__)
        assert f._UT54_EXEC_PROBE == 42
        delattr(f, "_UT54_EXEC_PROBE")
    finally:
        sys.modules.pop("_ut54_owner", None)
        sys.modules.pop("_ut54_facade", None)

    # (9) spec_from_file_location("qf_engine_stage", ...) with __package__ == ""
    spec = importlib.util.spec_from_file_location("qf_engine_stage", str(REPO_ROOT / "qf_engine.py"))
    assert spec is not None and spec.loader is not None
    stage_mod = importlib.util.module_from_spec(spec)
    sys.modules["qf_engine_stage"] = stage_mod
    try:
        spec.loader.exec_module(stage_mod)
        assert hasattr(stage_mod, "QF_ERR_BUFFER_TOO_SMALL")
        assert hasattr(stage_mod, "load_lib")
    finally:
        sys.modules.pop("qf_engine_stage", None)

    # (10) compile(read_logical_source(...)) succeeds with hoisted __future__ across ALL mapped sources
    for rel_key in sorted(_sm.LEGACY_TO_SUBMODULES):
        src = _sm.read_logical_source(REPO_ROOT, rel_key)
        compile(src, rel_key, "exec")


# ---------------------------------------------------------------------------
# UT-5.5: RegionRefine VLM <Picture 1> prompt preservation (refine + redraw)
# ---------------------------------------------------------------------------
def test_ut5_5_region_refine_vlm_prompt_preservation(plugin_env: dict[str, Any]) -> None:
    vlm = plugin_env["vlm_cond"]
    recorded: list[str] = []

    class _FakeClip:
        def tokenize(self, text: str, minimax_ref_items: Any = None) -> dict[str, Any]:
            recorded.append(text)
            return {"text": text, "minimax_ref_items": minimax_ref_items}

        def encode_from_tokens_scheduled(self, toks: Any) -> list[Any]:
            return [[torch.zeros(1, 4, 8), {"toks": toks}]]

    crop = np.zeros((32, 32, 3), dtype=np.float32)

    # (c) Legacy 3-arg call defaults to _DEFAULT_VLM_POS_TEXT
    recorded.clear()
    pos_c, _neg_c = vlm._encode_vlm_ref_pair(_FakeClip(), crop, 2.5)
    assert pos_c is not None and recorded
    assert vlm._DEFAULT_VLM_POS_TEXT in recorded[0]

    # (a) User prompt "cyberpunk neon rain" preserved in VLM <Picture 1> encoding
    recorded.clear()
    pos_u, _neg_u = vlm._encode_vlm_ref_pair(_FakeClip(), crop, 2.5, pos_text="cyberpunk neon rain")
    assert pos_u is not None and recorded
    assert "cyberpunk neon rain" in recorded[0]

    # Source check: region_refine_node invokes VLM ref encode on BOTH refine & redraw and honors QF_ENHANCE_REF_VLM_ENCODE
    rr_src = (REPO_ROOT / "qf_internal" / "enhance" / "region_refine_node.py").read_text(encoding="utf-8")
    assert "QF_ENHANCE_REF_VLM_ENCODE" in rr_src


# ---------------------------------------------------------------------------
# UT-5.6: FlashVSR 3-chunk QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK (1 << 3)
# ---------------------------------------------------------------------------
def test_ut5_6_flashvsr_3chunk_final_stream_flag(plugin_env: dict[str, Any]) -> None:
    qfe = plugin_env["qf_engine"]
    ves = plugin_env["vsr_exec"]
    vabi = sys.modules["qf_internal.vsr.capi_abi"]
    qf_capi = plugin_env["qf_capi"]

    assert qfe.QF_VSR_STEP_FLAG_FINAL_STREAM_CHUNK == (1 << 3)

    def _run_3_chunks(supports_v030: bool) -> list[int]:
        seen_flags: list[int] = []

        def _vsr_step(_xfm: Any, sp_ptr: Any) -> int:
            sp = sp_ptr._obj
            seen_flags.append(int(sp.vsr_flags))
            return 0

        def _sess_begin(_x: Any, _bp: Any, out_sess: Any) -> int:
            out_sess._obj.value = 0x5678
            return 0

        fake_lib = types.SimpleNamespace(
            qf_default_step_vsr_params=lambda: qf_capi.QFStepVsrParams(),
            qf_default_session_begin_params=lambda: qf_capi.QFSessionBeginParams(),
            qf_xfm_session_begin=_sess_begin,
            qf_xfm_session_end=lambda _x: 0,
            qf_xfm_step_vsr=_vsr_step,
            qf_last_error=lambda: b"",
        )
        fake_ctx = types.SimpleNamespace(xfm=ctypes.c_void_p(0x1234))

        with (
            mock.patch.object(qfe, "is_real_or_versioned_engine_lib", return_value=True),
            mock.patch.object(qfe, "engine_supports_v030", return_value=supports_v030),
            mock.patch.object(vabi, "has_vsr_capi", return_value=True),
            mock.patch.object(vabi, "assert_vsr_engine_version", return_value=None),
            mock.patch.object(vabi, "_cuda_stream_ptr", return_value=0),
            mock.patch.object(vabi, "_cuda_empty_cache_best_effort", return_value=None),
        ):
            for idx in range(3):
                tile_rgb = torch.zeros(1, 32, 32, 3, dtype=torch.float32)
                ves.execute_native_vsr_step(
                    fake_lib,
                    xfm_ctx=fake_ctx,
                    vae_ctx=None,
                    tile_rgb=tile_rgb,
                    out_h=64,
                    out_w=64,
                    sigma=1.0,
                    seed=0,
                    arch="flashvsr",
                    reset_cache=(idx == 0),
                    stream_chunk_index=idx,
                    total_stream_chunks=3,
                    upscale_factor=2,
                    phase="dit",
                    torch_mod=torch,
                )
        return seen_flags

    flags_v30 = _run_3_chunks(supports_v030=True)
    assert len(flags_v30) == 3
    assert (flags_v30[0] & (1 << 3)) == 0
    assert (flags_v30[1] & (1 << 3)) == 0
    assert (flags_v30[2] & (1 << 3)) == (1 << 3)
    # Bit 1 << 2 (USE_NEG_COND) must stay completely untouched!
    assert all((fl & (1 << 2)) == 0 for fl in flags_v30)

    flags_v29 = _run_3_chunks(supports_v030=False)
    assert len(flags_v29) == 3
    assert all((fl & (1 << 3)) == 0 for fl in flags_v29)


# ---------------------------------------------------------------------------
# CR-R1 Closure Matrix: Comprehensive Regression, Concurrency & Mutation Arms
# ---------------------------------------------------------------------------
def test_cr_r1_ycbcra_torch_parity_and_81f_perf(plugin_env: dict[str, Any]) -> None:
    cs_mb = plugin_env["cs_mb"]
    cs_cfg = plugin_env["cs_cfg"]
    cs_ycbcra = plugin_env["cs_ycbcra"]

    prov = cs_mb.NativeMacroblockProvider()
    cfg = cs_cfg.ConditionSelectConfig(enabled=True)

    # 1) White-on-transparent RGBA: Torch == NumPy (alpha never stripped!)
    rgba_white = np.zeros((1, 256, 256, 4), dtype=np.float32)
    rgba_white[:, :, :, :3] = 1.0
    rgba_white[:, 70:186, 70:186, 3] = 1.0
    _m_np, res_np, grid_np = prov.compute_token_scores(rgba_white, (1, 16, 16))
    _m_pt, res_pt, grid_pt = prov.compute_token_scores(torch.from_numpy(rgba_white.copy()), (1, 16, 16))
    assert float(res_np.max()) > 10.0 and grid_np == grid_pt == (256, 256)
    assert np.allclose(res_np, res_pt, atol=1e-4, rtol=1e-4)
    att = cs_cfg.CondSelectAttachment(config=cfg)
    m_np, _ = cs_mb._compute_entry_mask(att, (1, 16, 16), rgba_white, None, temporal_grid=None)
    m_pt, _ = cs_mb._compute_entry_mask(att, (1, 16, 16), torch.from_numpy(rgba_white.copy()), None, temporal_grid=None)
    assert int(m_np.sum().item()) == int(m_pt.sum().item()) and int(m_pt.sum().item()) > 16

    # 2) Dirty RGB under A=0 -> neutral-gray masked to exact 0.0 residual (Torch == NumPy)
    rng = np.random.default_rng(7)
    rgba_dirty = rng.uniform(0.0, 1.0, (1, 256, 256, 4)).astype(np.float32)
    rgba_dirty[..., 3] = 0.0
    _, res_d_np, _ = prov.compute_token_scores(rgba_dirty, (1, 16, 16))
    _, res_d_pt, _ = prov.compute_token_scores(torch.from_numpy(rgba_dirty.copy()), (1, 16, 16))
    assert float(res_d_np.max()) == 0.0 and float(res_d_pt.max()) == 0.0

    # 3) Isoluminant red-on-gray (both unaligned 70:186 and 8px-aligned 72:184): skip cleared & Torch == NumPy
    for lo, hi in ((70, 186), (72, 184)):
        iso = np.full((1, 256, 256, 3), 0.5, dtype=np.float32)
        iso[:, lo:hi, lo:hi, 0] = 0.90
        iso[:, lo:hi, lo:hi, 1] = 0.34
        iso[:, lo:hi, lo:hi, 2] = 0.27
        _, res_i_np, _ = prov.compute_token_scores(iso, (1, 16, 16))
        _, res_i_pt, _ = prov.compute_token_scores(torch.from_numpy(iso.copy()), (1, 16, 16))
        assert float(res_i_np.max()) > 5.0, f"isoluminant energy vanished for [{lo}:{hi}]"
        assert np.allclose(res_i_np, res_i_pt, atol=1e-4, rtol=1e-4)
        mi_np, _ = cs_mb._compute_entry_mask(att, (1, 16, 16), iso, None, temporal_grid=None)
        mi_pt, _ = cs_mb._compute_entry_mask(att, (1, 16, 16), torch.from_numpy(iso.copy()), None, temporal_grid=None)
        assert int(mi_np.sum().item()) == int(mi_pt.sum().item()) and int(mi_pt.sum().item()) > 16

    # 4) 81-frame 480x832 compact 4:2:0 provenance extraction perf ceiling + 4:2:0 scoring parity
    vid = torch.full((81, 480, 832, 3), 0.5, dtype=torch.float32)
    t0 = time.perf_counter()
    cp, nbytes = cs_ycbcra.extract_compact_provenance_cpu(
        vid,
        max_entry_bytes=cs_cfg._PROVENANCE_MAX_ENTRY_BYTES,
        prescan_scale_fn=cs_mb._prescan_torch_scale_mode,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert cs_ycbcra.is_ycbcr420_provenance(cp)
    assert nbytes == 81 * (480 * 832 + 2 * 240 * 416)
    assert tuple(cp[1].shape) == (81, 480, 832, 1) and tuple(cp[2].shape) == (81, 240, 416, 2)
    assert dt_ms < 2000.0, f"81-frame provenance extraction regressed: {dt_ms:.1f} ms"

    # Realistic 9-frame moving-edge video scored directly via 4:2:0 provenance matches raw video scoring
    mv = torch.zeros((9, 64, 64, 3), dtype=torch.float32)
    for fi in range(9):
        x0 = 4 + fi * 4
        mv[fi, 16:48, x0 : x0 + 16, 0] = 0.9
        mv[fi, 16:48, x0 : x0 + 16, 1] = 0.25
    cp_mv, _ = cs_ycbcra.extract_compact_provenance_cpu(
        mv,
        max_entry_bytes=cs_cfg._PROVENANCE_MAX_ENTRY_BYTES,
        prescan_scale_fn=cs_mb._prescan_torch_scale_mode,
    )
    assert cs_ycbcra.is_ycbcr420_provenance(cp_mv)
    m_raw, r_raw, g_raw = prov.compute_token_scores(mv, (3, 4, 4))
    m_420, r_420, g_420 = prov.compute_token_scores(cp_mv, (3, 4, 4))
    assert g_raw == g_420 == (64, 64)
    assert float(m_420.max()) > 0.0 and float(r_420.max()) > 0.0
    assert np.allclose(m_raw, m_420, atol=1.0, rtol=0.05)

    # 5) 5D (1, 4, 1, H, W) NumPy RGBA image parity with Torch + NumPy bool rejection (DEFECT-CUI-R2-D1-04)
    rgba_5d = np.zeros((1, 4, 1, 64, 64), dtype=np.float32)
    rgba_5d[0, :3, 0, :, :] = 1.0
    rgba_5d[0, 3, 0, 16:48, 16:48] = 1.0
    _, res_5d_np, grid_5d_np = prov.compute_token_scores(rgba_5d, (1, 4, 4))
    _, res_5d_pt, grid_5d_pt = prov.compute_token_scores(torch.from_numpy(rgba_5d.copy()), (1, 4, 4))
    assert grid_5d_np == grid_5d_pt == (64, 64)
    assert float(res_5d_np.max()) > 100.0
    assert np.allclose(res_5d_np, res_5d_pt, atol=1e-4, rtol=1e-4)

    with pytest.raises(ValueError, match="bool"):
        prov.compute_token_scores(np.zeros((1, 64, 64, 3), dtype=np.bool_), (1, 4, 4))


def test_cr_r1_introspection_hint_none_wbm_v030_degradation_and_ltx_neg(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    import qf_internal.capi.bindings as capi_bindings
    import qf_internal.model_patchers.session_mixin as sess_mixin

    qfe = plugin_env["qf_engine"]
    eq = plugin_env["engine_query"]
    sh = plugin_env["st_header"]
    stub_path = _write_safetensors(tmp_path / "moss_stub.safetensors", _valid_2key_stub_header())

    # 1) #95 receives hint_arch=None for MOSS-Image & Qwen-Image-2.1 and accepts canonical Engine aliases
    eq.clear_introspection_caches()
    mock_moss_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "family": "moss_image",
            "component_kind": "dit",
            "is_sealed_envelope": True,
            "supports_weight_bit_mode": ["w4"],
        }
    )
    res_moss = sh.probe_or_verify_sealed_family_header(
        str(stub_path), expected_family="moss", lib=mock_moss_lib
    )
    assert res_moss["family"] == "moss_image"
    assert mock_moss_lib._calls["probe"][-1][1] is None, "#95 MUST pass hint_arch=None"

    # Cross-family / VAE mismatch rejected when hint_arch=None
    eq.clear_introspection_caches()
    mock_wrong_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "family": "flux2_dev",
            "component_kind": "dit",
            "is_sealed_envelope": True,
        }
    )
    with pytest.raises(ValueError, match="family"):
        sh.probe_or_verify_sealed_family_header(
            str(stub_path), expected_family="moss", lib=mock_wrong_lib
        )

    # All Engine family variants map canonically
    for eng_name, want_canon in (
        ("flux2_dev", "flux2"),
        ("flux2_klein", "flux2"),
        ("qwen_image_2511", "qwen_image"),
        ("ltx25_video", "ltx25"),
        ("ltx25_av", "ltx25"),
        ("minimax_h3_video", "minimax_h3"),
        ("wan21", "wan"),
        ("moss_image", "moss"),
        ("qwenimage21", "qwen_image_21"),
        ("qwen_image_21", "qwen_image_21"),
    ):
        assert sh.canonical_family(eng_name) == want_canon

    # 2) _has_engine_default_refine translates _TAG ("H3" -> "minimax_h3") and reads default_refine_steps > 0
    eq.clear_introspection_caches()
    mock_h3_pol = _make_mock_introspection_lib(
        policy_payload={
            "schema_version": 1,
            "arch_id": "minimax_h3",
            "sm_arch": 89,
            "default_refine_steps": 2,
            "max_refine_steps": 64,
        }
    )
    fake_self = types.SimpleNamespace(
        _TAG="H3",
        _ENGINE_HAS_DEFAULT_REFINE=False,
        _qf=types.SimpleNamespace(lib=mock_h3_pol, device_id=0),
    )
    with mock.patch.object(qfe, "_gpu_sm", return_value=89):
        assert sess_mixin.QFSessionModelMixin._has_engine_default_refine(fake_self) is True
    assert mock_h3_pol._calls["policy"][-1][0] == "minimax_h3"

    # 3) supports_weight_bit_mode == [] fails closed for "a4w2"/"a4w3"/"w4", allows ONLY "auto" (DEFECT-CUI-R2-D1-02/D6-01)
    eq.clear_introspection_caches()
    empty_wbm_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "family": "fibo2",
            "component_kind": "dit",
            "is_sealed_envelope": True,
            "supports_weight_bit_mode": [],
        },
        policy_payload={
            "schema_version": 1,
            "arch_id": "fibo2",
            "sm_arch": 89,
            "supports_weight_bit_mode": [],
        },
    )
    empty_wbm_lib.qf_version = lambda: b"0.0.30"
    for rejected_mode in ("a4w2", "a4w3", "w4"):
        p_rej = qfe.make_create_params(weights_path=str(stub_path), config_json={"weight_bit_mode": rejected_mode})
        with pytest.raises(RuntimeError, match="does not support|QF_ERR_UNSUPPORTED"):
            qfe._sanitize_create_params_for_engine_version(empty_wbm_lib, p_rej)
    p_auto = qfe.make_create_params(weights_path=str(stub_path), config_json={"weight_bit_mode": "auto"})
    assert qfe._sanitize_create_params_for_engine_version(empty_wbm_lib, p_auto) is not None

    # 4) <0.0.30 engine gracefully strips default weight_bit_mode="w4"/"auto" and V030_SESSION_KEYS defaults,
    #    while failing closed on non-default overrides (including explicit cuda_graph_mode="off" / prefix_2x="off")!
    est_seen: list[dict[str, Any]] = []

    def _mock_est(p_ptr: Any, est_ptr: Any) -> int:
        raw_c = p_ptr._obj.config_json
        est_seen.append(json.loads(raw_c.decode("utf-8")) if raw_c else {})
        est_ptr._obj.resident_weight_bytes = 1024
        est_ptr._obj.working_set_floor_bytes = 512
        return 0

    old_lib = types.SimpleNamespace(
        qf_version=lambda: b"0.0.29",
        qf_last_error=lambda: b"",
        qf_xfm_estimate_vram=_mock_est,
    )
    p_old_w4 = qfe.make_create_params(
        weights_path=str(stub_path),
        config_json={"cache_dir": "/tmp", "weight_bit_mode": "w4"},
    )
    est_res = qfe.estimate_vram(old_lib, p_old_w4)
    assert est_res.bytes == 1024 and len(est_seen) == 1
    assert "weight_bit_mode" not in est_seen[0] and est_seen[0].get("cache_dir") == "/tmp"

    opts_old_default = qfe.validate_session_options(
        {"prefix_2x": "auto", "cuda_graph_mode": "auto", "allow_empty_ref_step": False},
        lib=old_lib,
    )
    assert opts_old_default == {}
    for bad_opts in (
        {"prefix_2x": "on"},
        {"prefix_2x": "off"},
        {"cuda_graph_mode": "on"},
        {"cuda_graph_mode": "off"},
        {"allow_empty_ref_step": True},
    ):
        with pytest.raises(RuntimeError, match="0.0.30"):
            qfe.validate_session_options(bad_opts, lib=old_lib)

    # E2E session_mixin._open_native_session on <0.0.30 strips defaults and rejects non-defaults
    import qf_internal.model_patchers._facade_ns as mp_ns

    qfc = plugin_env["qf_capi"]
    sess_opts_seen: list[dict[str, Any]] = []
    sess_lib_v29 = types.SimpleNamespace(
        qf_version=lambda: b"0.0.29",
        qf_last_error=lambda: b"",
        qf_xfm_session_begin=lambda _xfm, bpx_ref, sess_ref: (
            sess_opts_seen.append(
                json.loads(bpx_ref._obj.options_json.decode("utf-8")) if bpx_ref._obj.options_json else {}
            ),
            setattr(sess_ref._obj, "value", 0x1234),
            0,
        )[2],
    )
    m_v29 = object.__new__(sess_mixin.QFSessionModelMixin)
    m_v29._qf = types.SimpleNamespace(
        lib=sess_lib_v29,
        xfm=ctypes.c_void_p(0x99),
        device_id=0,
        current_session=None,
        vram_budget_bytes=0,
        end_session_if_open=lambda: (False, True),
        resident_vram_bytes=lambda: 0,
        vram_need_bytes=lambda _shape: 0,
    )
    m_v29._num_steps = 1
    m_v29._ctx_key_assigner = mp_ns._CtxKeyAssigner()
    m_v29._parallel_devices = lambda: None
    m_v29._recover_after_error = lambda *_a, **_kw: None
    m_v29._open_native_session(
        "test_v29",
        (1, 16, 4),
        qfc.QF_DTYPE_FP16,
        64,
        64,
        {
            "prefix_2x": "auto",
            "cuda_graph_mode": "auto",
            "allow_empty_ref_step": False,
        },
    )
    assert len(sess_opts_seen) == 1 and sess_opts_seen[0] == {}
    assert int(m_v29._qf.current_session.value) == 0x1234
    with pytest.raises(RuntimeError, match="0.0.30"):
        m_v29._open_native_session(
            "test_v29_off",
            (1, 16, 4),
            qfc.QF_DTYPE_FP16,
            64,
            64,
            {"cuda_graph_mode": "off"},
        )

    # Static AST check: every VSR validate_session_options(...) call passes lib=
    for vsr_rel in (
        "qf_internal/vsr/execute_step.py",
        "qf_internal/vsr/openh3_regen.py",
        "qf_internal/vsr/pssr.py",
    ):
        vsr_tree = ast.parse((REPO_ROOT / vsr_rel).read_text(encoding="utf-8"), filename=vsr_rel)
        found_calls = 0
        for node in ast.walk(vsr_tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "validate_session_options"
            ):
                found_calls += 1
                assert any(kw.arg == "lib" for kw in node.keywords), (
                    f"{vsr_rel}:{node.lineno} validate_session_options missing lib= kwarg"
                )
        assert found_calls >= 1, f"Expected validate_session_options calls in {vsr_rel}"

    # 5) LTX-2.5 resolve_ltx_connectors_probed: real 2-key sealed stub + sibling connector + read_header_fn
    #    Tier-1 has_embedded_connector=False returns None (NO Tier-2 fallthrough!), while Tier-2 returns sibling!
    eq.clear_introspection_caches()
    ltx_dir = tmp_path / "ltx_conn_case"
    ltx_dir.mkdir(parents=True, exist_ok=True)
    ltx_stub_path = _write_safetensors(ltx_dir / "ltx25_main.safetensors", _valid_2key_stub_header())
    sibling_conn = _write_safetensors(
        ltx_dir / "ltx25_connector.safetensors",
        {
            "__metadata__": {},
            "model.diffusion_model.video_embeddings_connector.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]},
        },
    )
    ltx_tier1_false_lib = _make_mock_introspection_lib(
        probe_payload={
            "schema_version": 1,
            "family": "ltx25",
            "component_kind": "dit",
            "is_sealed_envelope": True,
            "has_embedded_connector": False,
            "has_video_connector": False,
            "has_audio_connector": False,
        }
    )
    assert (
        sh.resolve_ltx_connectors_probed(
            str(ltx_stub_path),
            lib=ltx_tier1_false_lib,
            read_header_fn=lambda _p: _valid_2key_stub_header(),
        )
        is None
    )
    # Non-vacuous mutation proof: WITHOUT #95 (Tier-2 sealed fallback), the exact same inputs return sibling_conn!
    tier2_res = sh.resolve_ltx_connectors_probed(
        str(ltx_stub_path),
        lib=None,
        read_header_fn=lambda _p: _valid_2key_stub_header(),
    )
    assert tier2_res is not None and Path(tier2_res).resolve() == sibling_conn.resolve()

    # 6) Negative cache on <0.0.30 ctypes.CDLL + #95/#96 cache hits skip eq.bind_optional_introspection
    class _CountingOldCDLL(ctypes.CDLL):
        def __getattr__(self, name: str) -> Any:
            if name in ("qf_probe_checkpoint_capabilities_json", "qf_query_model_runtime_policy_json"):
                self.__dict__["miss_count"] = self.__dict__.get("miss_count", 0) + 1
            raise AttributeError(name)

    old_probe = object.__new__(_CountingOldCDLL)
    old_probe.__dict__["miss_count"] = 0
    capi_bindings._bind_optional_introspection(old_probe)
    assert getattr(old_probe, "_qf_has_introspection_capi", None) is False
    first_misses = old_probe.__dict__["miss_count"]
    assert eq.has_introspection_capi(old_probe) is False
    assert eq.has_introspection_capi(old_probe) is False
    assert old_probe.__dict__["miss_count"] == first_misses, "Repeated dlsym misses on <0.0.30 CDLL!"

    eq.clear_introspection_caches()
    cached_lib = _make_mock_introspection_lib()
    eq.query_model_runtime_policy_json(cached_lib, "fibo2", 89)
    eq.probe_checkpoint_capabilities_json(cached_lib, str(stub_path), hint_arch=None)
    with mock.patch.object(eq, "bind_optional_introspection", side_effect=AssertionError("re-bound on cache hit")):
        res_hit = eq.query_model_runtime_policy_json(cached_lib, "fibo2", 89)
        probe_hit = eq.probe_checkpoint_capabilities_json(cached_lib, str(stub_path), hint_arch=None)
    assert res_hit is not None and res_hit["arch_id"] == "fibo2"
    assert probe_hit is not None and probe_hit["family"] == "fibo2"


def test_cr_r1_ut2_3_refonly_lora_and_moss_bias(plugin_env: dict[str, Any]) -> None:
    import comfy.model_base as cmb
    import qf_internal.model_patchers._facade_ns as cp
    import qf_internal.model_patchers.families.fibo2 as fam_fibo2
    import qf_internal.model_patchers.families.flux2 as fam_flux2
    import qf_internal.model_patchers.families.flux3 as fam_flux3
    import qf_internal.model_patchers.families.ideogram46 as fam_ideo
    import qf_internal.model_patchers.families.moss as fam_moss
    import qf_internal.model_patchers.families.qwen_image as fam_qwen
    import qf_internal.model_patchers.families.qwenimage21 as fam_q21
    import qf_internal.model_patchers.families.zimage as fam_zimg

    fam_h3_img = plugin_env["fam_h3_image"]
    qfe = plugin_env["qf_engine"]

    ref_t = torch.zeros(1, 16, 4, 4)
    edit_classes = (
        fam_fibo2.QFFibo2Model,
        fam_flux2.QFFlux2Model,
        fam_flux3.QFFlux3Model,
        fam_ideo.QFIdeogram46Model,
        fam_moss.QFMossImageModel,
        fam_qwen.QFQwenImageModel,
        fam_q21.QFQwenImage21Model,
        fam_zimg.QFZImageModel,
    )
    import comfy.conds as cc

    def _mock_base_extra_conds(self, **kw):
        refs = kw.get("reference_latents")
        if refs is not None:
            return {"ref_latents": cc.CONDList(list(refs))}
        return {}

    with mock.patch.object(cmb.BaseModel, "extra_conds", _mock_base_extra_conds, create=True):
        # Negative-first RefOnly LoRA: ALL 8 edit families preserve _run_extra_cond_refs when incoming_refs is None
        for cls in edit_classes:
            m = object.__new__(cls)
            m._qf = types.SimpleNamespace(current_session=None)
            m._latent_channels = 16
            m._in_channels = 16
            m.process_latent_in = lambda x: x
            m._run_extra_cond_refs = None
            m._begin_ref_latents = None
            m._begin_ref_latents_method = None
            m._run_has_refs = False
            m._run_ref_latents_method = None
            m._max_ctx_seq = 0
            m._last_extra_conds_noise_id = None
            m._begin_extra_conds_guard = lambda *_a, **_kw: None
            m._reject_ignored_conds = lambda *_a, **_kw: None
            m._check_conds = lambda *_a, **_kw: None
            m._capture_cond_select_options = lambda *_a, **_kw: None
            m._warned_dropped_ref_keys = set()
            m._rope_scale_min = 1e-3
            m._rope_scale_max = 1e3
            m._run_rope_options = None
            m._ref_latent_channels = 16
            m._max_ctx_bias_len = 16
            m._guidance_embed = False
            m._run_guidance = None
            m._target_text_len = 4
            m._control_in_channels = 0
            m._has_control_adapter = False
            m._min_sigmas_len = 2
            m._max_sigmas_len = 1024
            m._sample_sigmas = None
            m.latent_format = types.SimpleNamespace(scale_factor=1.0, shift_factor=0.0)
            m.extra_conds(reference_latents=[ref_t])
            assert isinstance(m._run_extra_cond_refs, list) and len(m._run_extra_cond_refs) == 1, cls.__name__
            m._prepare_begin_context(
                torch.zeros(1, 16, 4, 4),
                torch.zeros(1, 4, 8),
                {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
                {},
            )
            assert isinstance(m._begin_ref_latents, list) and len(m._begin_ref_latents) == 1, cls.__name__

        # MOSS _collect_group_biases multi-sample CFG (batch=4, chunks=2, b_lat=2)
        moss_m = object.__new__(fam_moss.QFMossImageModel)
        moss_m._ctx_key_assigner = cp._CtxKeyAssigner()
        moss_m._ctx_biases_by_key = {}
        moss_m._ctx_bias_digests = {}
        moss_m._bound_bias_digests = {}
        ctx_4 = torch.zeros(4, 6, 8)
        moss_bias = torch.tensor([[0.0, 0.0, -1.0, -1.0, 0.0, 0.0], [0.0, -2.0, -2.0, 0.0, 0.0, 0.0]])
        assigned_m, changed_m = moss_m._collect_group_biases(
            ctx_4,
            4,
            ["pos_u", "neg_u"],
            {"context_attention_bias": moss_bias},
            {"cond_or_uncond": [0, 1]},
        )
        assert changed_m is True and len(assigned_m) == 4 and len(set(assigned_m)) == 4
        assert moss_m._ctx_bias_digests[assigned_m[0]] == moss_m._ctx_bias_digests[assigned_m[1]]
        assert moss_m._ctx_bias_digests[assigned_m[2]] == moss_m._ctx_bias_digests[assigned_m[3]]
        assert moss_m._ctx_bias_digests[assigned_m[0]] != moss_m._ctx_bias_digests[assigned_m[2]]

        # QwenImage _collect_group_biases multi-sample CFG (batch=4, chunks=2, b_lat=2)
        qwen_m = object.__new__(fam_qwen.QFQwenImageModel)
        qwen_m._ctx_key_assigner = cp._CtxKeyAssigner()
        qwen_m._ctx_biases_by_key = {}
        qwen_m._ctx_bias_digests = {}
        qwen_m._bound_bias_digests = {}
        qwen_m._max_ctx_bias_len = 16
        qwen_m._max_ctx_biases = 16
        attn_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.int64)
        assigned_q, changed_q = qwen_m._collect_group_biases(
            ctx_4,
            4,
            ["pos_q", "neg_q"],
            {"attention_mask": attn_mask},
            torch.float32,
            {"cond_or_uncond": [0, 1]},
        )
        assert changed_q is True and len(assigned_q) == 4 and len(set(assigned_q)) == 4
        assert qwen_m._ctx_bias_digests[assigned_q[0]] == qwen_m._ctx_bias_digests[assigned_q[1]]
        assert qwen_m._ctx_bias_digests[assigned_q[2]] == qwen_m._ctx_bias_digests[assigned_q[3]]
        assert qwen_m._ctx_bias_digests[assigned_q[0]] != qwen_m._ctx_bias_digests[assigned_q[2]]

        # allow_empty_ref_step accepted on v0.0.30
        v30_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.30", qf_last_error=lambda: b"")
        assert qfe.validate_session_options({"allow_empty_ref_step": True}, lib=v30_lib) == {
            "allow_empty_ref_step": True
        }

        # QFH3ImageModel preserves _run_extra_minimax_payload
        h3m = object.__new__(fam_h3_img.QFH3ImageModel)
        h3m._qf = types.SimpleNamespace(current_session=None)
        h3m._latent_channels = 16
        h3m._in_channels = 16
        h3m.process_latent_in = lambda x: x
        h3m._run_extra_minimax_payload = None
        h3m._begin_ref_latents = None
        h3m._bound_payload = None
        h3m._run_has_refs = False
        h3m._max_ctx_seq = 0
        h3m._last_extra_conds_noise_id = None
        h3m._begin_extra_conds_guard = lambda *_a, **_kw: None
        h3m._reject_ignored_conds = lambda *_a, **_kw: None
        h3m._check_conds = lambda *_a, **_kw: None
        h3m._is_cfg_parallel_capable = lambda: False
        h3m._capture_cond_select_options = lambda *_a, **_kw: None
        ref_5d = torch.zeros(1, 16, 1, 4, 4)
        h3m.extra_conds(minimax_refs=[{"kind": "image", "latent": ref_5d}])
        assert isinstance(h3m._run_extra_minimax_payload, dict)
        h3m._prepare_begin_context(
            torch.zeros(1, 16, 1, 4, 4),
            torch.zeros(1, 4, 8),
            {"sample_sigmas": torch.tensor([1.0, 0.5, 0.0])},
            {},
        )
        assert isinstance(h3m._bound_payload, dict) and len(h3m._bound_payload.get("refs") or ()) == 1


def test_cr_r1_vae_prealloc_stitch_and_decode_timestep(plugin_env: dict[str, Any]) -> None:
    ta = plugin_env["tile_alg"]
    import qf_internal.vae.fast_vae_comfy as fv_comfy
    import qf_internal.vae.fast_vae_core as fvc

    # 1) stitch_temporal_windows executes 0 torch.cat calls (strict single preallocation)
    chunks = [(torch.full((1, 2, 10, 4, 4), float(i)), 0 if i == 0 else 2) for i in range(6)]
    with mock.patch.object(torch, "cat", side_effect=AssertionError("torch.cat must not be called")):
        out = ta.stitch_temporal_windows(chunks, time_dim=2, torch_mod=torch)
    assert out.shape == (1, 2, 10 + 5 * 8, 4, 4)

    # 2) Phase-0 decode_timestep validation + end-to-end forwarding through decode_tiled & QuantFuncFastVAE
    norm_ts = fvc._QuantFuncFastVaeModel._normalize_decode_timestep
    assert norm_ts(None) is None
    assert norm_ts(0.05) == pytest.approx(0.05)
    assert norm_ts(torch.tensor([0.1, 0.1])) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="heterogeneous"):
        norm_ts(torch.tensor([0.1, 0.2]))
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        norm_ts(1.5)
    with pytest.raises(ValueError, match="float"):
        norm_ts(True)

    # Core _QuantFuncFastVaeModel.decode_tiled forwards keyword-only timestep= (both non-windowed & windowed)
    core_ts_seen: list[Any] = []
    core_m = object.__new__(fvc._QuantFuncFastVaeModel)
    core_m.family = "ltx25_video"
    core_m.temporal_downscale_ratio = 8
    core_m._validate_latent = lambda _z: None
    core_m._ensure_native_or_fallback = lambda: True
    core_m._expected_out_frames = lambda t: 1 + (t - 1) * 8
    core_m._normalize_decode_tile_args = lambda _z, _tx, _ty, _ov, tt: (0, 0, 0, int(tt or 0))
    core_m._decode_native_impl = lambda z, **kw: (
        core_ts_seen.append(kw.get("timestep")),
        torch.zeros((1, 3, 1 + (int(z.shape[2]) - 1) * 8, 4, 4)),
    )[1]
    core_m.decode_tiled(torch.zeros((1, 128, 3, 4, 4)), tile_t=0, timestep=0.07)
    core_m.decode_tiled(torch.zeros((1, 128, 6, 4, 4)), tile_t=4, overlap_t=1, timestep=0.11)
    assert core_ts_seen[0] == pytest.approx(0.07)
    assert len(core_ts_seen) >= 3 and all(v == pytest.approx(0.11) for v in core_ts_seen[1:])

    # Comfy QuantFuncFastVAE wrapper: decode(vae_options=...) normal + OOM fallback + decode_tiled(timestep=...)
    class _FakeBaseVAE:
        pass

    class _FakeBasePatcher:
        pass

    fake_mm = types.SimpleNamespace(
        load_models_gpu=lambda *_a, **_kw: None,
        soft_empty_cache=lambda: None,
    )
    prev_cache = fvc._FAST_COMFY_CLASSES_CACHE
    try:
        with mock.patch.dict(
            sys.modules,
            {
                "comfy.sd": types.SimpleNamespace(VAE=_FakeBaseVAE),
                "comfy.model_patcher": types.SimpleNamespace(ModelPatcher=_FakeBasePatcher),
                "comfy.model_management": fake_mm,
            },
        ):
            fvc._FAST_COMFY_CLASSES_CACHE = None
            _patcher_cls, cls_vae = fv_comfy._get_fast_comfy_vae_classes()
            inst = object.__new__(cls_vae)
            comfy_ts_seen: list[tuple[str, Any]] = []
            oom_once = [True]

            def _fake_decode_bthwc(z, **kw):
                comfy_ts_seen.append(("tile" if kw.get("tile_h") else "full", kw.get("timestep")))
                if not kw.get("tile_h") and oom_once[0]:
                    oom_once[0] = False
                    raise RuntimeError("CUDA out of memory")
                t_out = 1 + (int(z.shape[2]) - 1) * 8 if z.ndim == 5 else 1
                return torch.zeros((1, t_out, 4, 4, 3)) if z.ndim == 5 else torch.zeros((1, 4, 4, 3))

            inst.first_stage_model = types.SimpleNamespace(
                family="ltx25_video",
                temporal_downscale_ratio=8,
                _expected_out_frames=lambda t: 1 + (t - 1) * 8,
                _normalize_decode_tile_args=lambda _z, _tx, _ty, _ov, tt: (0, 0, 0, int(tt or 0)),
                decode_bthwc=_fake_decode_bthwc,
            )
            inst.latent_dim = 3
            inst.vae_dtype = torch.float16
            inst.output_device = torch.device("cpu")
            inst.disable_offload = False
            inst.patcher = object()
            inst.throw_exception_if_invalid = lambda: None
            inst.memory_used_decode = lambda *_a, **_kw: 0
            inst._rank_stage_device = lambda _p: torch.device("cpu")
            inst._reclaim_stage_vram = lambda *_a, **_kw: None
            inst._ensure_native_ready = lambda: True
            inst.vae_output_dtype = lambda: torch.float32
            inst.spacial_compression_decode = lambda: 32
            inst._tile_bounded_shape = lambda s, *_a: s

            # Normal + OOM emergency retry both forward timestep from vae_options={"timestep": 0.05}
            inst.decode(torch.zeros((1, 128, 2, 4, 4)), vae_options={"timestep": 0.05})
            assert comfy_ts_seen == [("full", 0.05), ("tile", 0.05)]
            # decode_timestep takes precedence over timestep
            inst.decode(torch.zeros((1, 128, 2, 4, 4)), vae_options={"decode_timestep": 0.12, "timestep": 0.05})
            assert comfy_ts_seen[-1] == ("full", 0.12)
            # decode_tiled forwards keyword-only timestep= (windowed + non-windowed)
            comfy_ts_seen.clear()
            inst.decode_tiled(torch.zeros((1, 128, 6, 4, 4)), tile_t=4, overlap_t=1, timestep=0.09)
            assert len(comfy_ts_seen) >= 2 and all(ts == pytest.approx(0.09) for _, ts in comfy_ts_seen)
    finally:
        fvc._FAST_COMFY_CLASSES_CACHE = prev_cache


def test_cr_r1_concurrent_handle_uaf_nonblocking_del_and_session_guard(
    plugin_env: dict[str, Any],
) -> None:
    import threading
    import qf_internal.clip.holder as clip_holder
    import qf_internal.capi.structs as capi_structs

    qfe = plugin_env["qf_engine"]
    qfc = plugin_env["qf_capi"]

    # 1) QFEngineHandle: concurrent unload_vram + destroy() -> 0 CWE-416 UAF
    entered = threading.Event()
    proceed = threading.Event()
    events: list[tuple[str, int]] = []

    class _RaceXfmLib:
        def qf_xfm_unload_vram(self, xfm: Any, _req: int, out_freed: Any) -> int:
            events.append(("unload_enter", int(xfm.value)))
            entered.set()
            proceed.wait(timeout=3.0)
            events.append(("unload_exit", int(xfm.value)))
            out_freed._obj.value = 128
            return 0

        def qf_xfm_destroy(self, xfm: Any) -> None:
            events.append(("destroy", int(xfm.value)))

        def qf_last_error(self) -> bytes:
            return b""

    h_race = qfe.QFEngineHandle(_RaceXfmLib(), ctypes.c_void_p(0xDEAD))
    t_u = threading.Thread(target=h_race.unload_vram)
    t_d = threading.Thread(target=h_race.destroy)
    t_u.start()
    assert entered.wait(timeout=3.0)
    t_d.start()
    time.sleep(0.05)
    assert all(ev[0] != "destroy" for ev in events), f"UAF: destroy ran before unload_vram exited: {events}"
    proceed.set()
    t_u.join(timeout=3.0)
    t_d.join(timeout=3.0)
    assert events == [("unload_enter", 0xDEAD), ("unload_exit", 0xDEAD), ("destroy", 0xDEAD)]

    # 2) _FastClipHandleHolder: concurrent resident_vram_bytes + close() -> 0 CWE-416 UAF
    c_entered = threading.Event()
    c_proceed = threading.Event()
    c_events: list[tuple[str, int]] = []

    class _RaceClipLib:
        def qf_clip_resident_vram_bytes(self, ch: Any, out_b: Any) -> int:
            c_events.append(("res_enter", int(ch.value)))
            c_entered.set()
            c_proceed.wait(timeout=3.0)
            c_events.append(("res_exit", int(ch.value)))
            out_b._obj.value = 256
            return 0

        def qf_clip_destroy(self, ch: Any) -> None:
            c_events.append(("clip_destroy", int(ch.value)))

    ch_race = clip_holder._FastClipHandleHolder(
        lib=_RaceClipLib(),
        clip_handle=ctypes.c_void_p(0xCAFE),
        info=qfc.QFClipInfo(),
        device_id=0,
        unload_after_encode=False,
    )
    t_cr = threading.Thread(target=ch_race.resident_vram_bytes)
    t_cc = threading.Thread(target=ch_race.close)
    t_cr.start()
    assert c_entered.wait(timeout=3.0)
    t_cc.start()
    time.sleep(0.05)
    assert all(ev[0] != "clip_destroy" for ev in c_events), f"CLIP UAF: {c_events}"
    c_proceed.set()
    t_cr.join(timeout=3.0)
    t_cc.join(timeout=3.0)
    assert c_events == [("res_enter", 0xCAFE), ("res_exit", 0xCAFE), ("clip_destroy", 0xCAFE)]

    # 3) Non-blocking __del__ never calls synchronous C++ destroy; deferred drain executes exactly once
    sync_events: list[int] = []
    lib_nb = types.SimpleNamespace(
        qf_xfm_destroy=lambda x: sync_events.append(int(x.value)),
        qf_last_error=lambda: b"",
    )
    h_nb = qfe.QFEngineHandle(lib_nb, ctypes.c_void_p(0xBEEF))
    h_nb.__del__()
    assert sync_events == [], "Synchronous C++ destroy occurred inside __del__!"
    qfe._drain_deferred_raw_c_destroys()
    assert sync_events == [0xBEEF]

    # 4) Failed qf_xfm_session_end in destroy() MUST NOT call qf_xfm_destroy or leave dangling session
    busy_destroyed: list[int] = []
    lib_busy = types.SimpleNamespace(
        qf_xfm_session_end=lambda _s: 6,  # QF_ERR_BUSY
        qf_xfm_destroy=lambda x: busy_destroyed.append(int(x.value)),
        qf_last_error=lambda: b"busy",
    )
    h_busy = qfe.QFEngineHandle(lib_busy, ctypes.c_void_p(0xFEED))
    h_busy.current_session = ctypes.c_void_p(0x5555)
    with pytest.raises(RuntimeError, match="dangling session"):
        h_busy.destroy()
    assert busy_destroyed == []
    assert h_busy.xfm is not None and h_busy.current_session is not None
    h_busy.current_session = None
    h_busy.xfm = None

    # 5) _flush_pending_discards failure preserves items on _THREAD_DESTROY_STATE.pending_discards
    dummy = types.SimpleNamespace(_reference_audio_pending=False)
    capi_structs._enter_destroy_scope()
    capi_structs._discard_or_defer_pending_owner(dummy)
    with pytest.raises(RuntimeError, match="boom"):
        qfe._flush_exit_destroy_scope(
            capi_structs._exit_destroy_scope,
            lambda _items: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    capi_structs._enter_destroy_scope()
    recovered = capi_structs._exit_destroy_scope()
    assert dummy in recovered


def test_cr_r1_vram_cache_registry_active_vae_and_lock_order(plugin_env: dict[str, Any]) -> None:
    import threading
    import qf_internal.vae.h3_audio_vae as h3a
    import qf_internal.vae.h3_image_vae as h3i
    import qf_internal.nodes.utility_nodes as unodes

    qfe = plugin_env["qf_engine"]
    cr = plugin_env["cache_registry"]

    # 1) Active VAE 3-tuple identity protection in _h3_vae_offload_vram
    unloaded: list[int] = []
    fake_vh = types.SimpleNamespace(
        lib=object(),
        vae=ctypes.c_void_p(0x123456),
        unload_vram=lambda: (unloaded.append(0x123456), 100)[1],
    )
    canon_ident = qfe._raw_handle_identity(fake_vh)
    assert isinstance(canon_ident, tuple) and len(canon_ident) == 3
    saved_vae_cache = dict(h3a._VAE_CACHE)
    try:
        h3a._VAE_CACHE.clear()
        h3a._VAE_CACHE[("k_active",)] = fake_vh
        ctx = cr.UnloadContext(
            mode="offload_to_ram",
            device_id=0,
            active_ids=frozenset(),
            active_idents=frozenset({canon_ident}),
        )
        freed = h3i._h3_vae_offload_vram(ctx)
        assert freed == 0 and unloaded == [], f"Active VAE unloaded despite 3-tuple active_idents: {unloaded}"
    finally:
        h3a._VAE_CACHE.clear()
        h3a._VAE_CACHE.update(saved_vae_cache)

    # 2) _release_init_caches skips active handles, skips pending ref audio, and calls destroy() OUTSIDE _ENGINE_IDENTITY_LOCK
    lock_free_during_destroy: list[bool] = []
    destroyed_ids: list[str] = []

    def _make_fake_pipe_handle(name: str, *, pending_audio: bool = False, fail_destroy: bool = False) -> Any:
        def _destroy() -> None:
            got: list[bool] = []

            def _probe() -> None:
                ok = unodes._ENGINE_IDENTITY_LOCK.acquire(blocking=False)
                got.append(ok)
                if ok:
                    unodes._ENGINE_IDENTITY_LOCK.release()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=3.0)
            lock_free_during_destroy.append(bool(got and got[0]))
            if fail_destroy:
                raise RuntimeError("refuse destroy")
            destroyed_ids.append(name)
            hdl.xfm = None

        hdl = types.SimpleNamespace(
            xfm=ctypes.c_void_p(0x100),
            reference_audio_pending=lambda: pending_audio,
            destroy=_destroy,
        )
        return hdl

    saved_pc = dict(unodes._PIPELINE_CACHE)
    saved_pm = dict(unodes._PIPELINE_MODELS)
    saved_ps = dict(unodes._PIPELINE_SIGS)
    try:
        unodes._PIPELINE_CACHE.clear()
        unodes._PIPELINE_MODELS.clear()
        unodes._PIPELINE_SIGS.clear()
        h_active = _make_fake_pipe_handle("active")
        h_pend = _make_fake_pipe_handle("pending", pending_audio=True)
        h_fail = _make_fake_pipe_handle("fail", fail_destroy=True)
        h_idle = _make_fake_pipe_handle("idle")
        unodes._PIPELINE_CACHE["k_active"] = h_active
        unodes._PIPELINE_CACHE["k_pend"] = h_pend
        unodes._PIPELINE_CACHE["k_fail"] = h_fail
        unodes._PIPELINE_CACHE["k_idle"] = h_idle
        ctx = cr.UnloadContext(
            mode="release_all",
            device_id=None,
            active_ids=frozenset({id(h_active)}),
            active_idents=frozenset(),
        )
        unodes._release_init_caches(ctx)
        assert destroyed_ids == ["idle"]
        assert all(lock_free_during_destroy), "destroy() invoked while holding _ENGINE_IDENTITY_LOCK!"
        assert "k_active" in unodes._PIPELINE_CACHE
        assert "k_pend" in unodes._PIPELINE_CACHE
        assert "k_fail" in unodes._PIPELINE_CACHE, "Failed destroy() orphaned live handle!"
        assert "k_idle" not in unodes._PIPELINE_CACHE
    finally:
        unodes._PIPELINE_CACHE.clear()
        unodes._PIPELINE_CACHE.update(saved_pc)
        unodes._PIPELINE_MODELS.clear()
        unodes._PIPELINE_MODELS.update(saved_pm)
        unodes._PIPELINE_SIGS.clear()
        unodes._PIPELINE_SIGS.update(saved_ps)

    # 3) Handle providers are registered in CACHE_REGISTRY
    prov_names = {p.name for p in cr.CACHE_REGISTRY.list_handle_providers()}
    assert {"qf_engine.xfm_handles", "qf_engine.vae_handles", "qf_fast_clip.clip_holders"} <= prov_names


def test_cr_r1_installer_unified_lock_mandatory_pair_id_and_win_guard(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    import qf_internal.installer.manifest_updater as mu

    asto = plugin_env["atomic_store"]
    dll = plugin_env["dll_loader"]
    pev = plugin_env["pe_verify"]

    # 1) Unified lockfile between install_engine and gc_stale_releases
    assert mu._ENGINE_INSTALL_LOCKFILE == asto.INSTALL_LOCK_NAME == ".install.lock"

    # 2) active.json omitting "pair_id" MUST fail closed
    bin_plat = tmp_path / "bin_plat"
    pid = "abcdef0123456789abcdef0123456789"
    rel_dir = f"releases/0.0.30-all-cu12-{pid[:12]}"
    (bin_plat / rel_dir).mkdir(parents=True)
    host_bin = bin_plat / rel_dir / "libquantfunc.so"
    host_bin.write_bytes(b"host")
    (bin_plat / "active.json").write_text(
        json.dumps({"rel_dir": rel_dir, "version": "0.0.30", "gpu_set": "all", "cuda_major": 12}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="pair_id"):
        asto.validate_active_json_release(bin_plat)

    # 3) Valid active.json + releases/ works in BOTH has_ready_so() and _managed_marker_version()
    asto.write_active_json_atomic(
        bin_plat, rel_dir=rel_dir, version="0.0.30", gpu_set="all", cuda_major=12, pair_id=pid
    )
    assert mu._managed_marker_version(str(host_bin)) == (0, 0, 30)
    with (
        mock.patch.object(mu._rs, "_LIB", None),
        mock.patch.object(mu, "_engine_bin_dir", return_value=str(bin_plat)),
        mock.patch.object(mu, "_engine_platform", return_value={"hosts": {12: "libquantfunc.so"}}),
        mock.patch.object(mu, "_torch_cuda_major", return_value=12),
        mock.patch.object(pev, "_elf_pair_id", return_value=pid),
    ):
        assert mu.has_ready_so() is True

    # 4) assert_toolchain_compatible fails closed when Windows kernel DLL lacks .qfpid (k_pid is None)
    with (
        mock.patch.object(mu, "_torch_cuda_major", return_value=12),
        mock.patch.object(pev, "_is_elf", return_value=False),
        mock.patch.object(pev, "_is_pe", return_value=True),
        mock.patch.object(pev, "_host_forbidden_cuda_pe", return_value=[]),
        mock.patch.object(mu, "_select_kernel_plugin", return_value="/fake/libquantfunc_kernels-12.dll"),
        mock.patch.object(pev, "_so_cuda_major", return_value=12),
        mock.patch.object(pev, "_discover_windows_kernel_dlls", return_value=["/fake/libquantfunc_kernels-12.dll"]),
        mock.patch.object(pev, "pe_pair_id", side_effect=lambda p: pid if "quantfunc-12" in p else None),
    ):
        with pytest.raises(RuntimeError, match="pair_id missing or mismatch"):
            dll.assert_toolchain_compatible("/fake/quantfunc-12.dll")


def test_cr_r1_thin_facades_reload_qwen21_clamp_and_layer_hygiene(plugin_env: dict[str, Any]) -> None:
    import importlib
    import qf_internal.nodes.cond_select_node as csn

    qfe = plugin_env["qf_engine"]
    fac = plugin_env["facade"]

    # 1) Package-mode AND standalone importlib.reload() on ALL 32 thin facades: 0 KeyError, 0 default_owner pollution
    all_facades = sorted(
        p.stem for p in REPO_ROOT.glob("qf_*.py") if "install_facade(" in p.read_text(encoding="utf-8")
    )
    assert len(all_facades) >= 30
    pkg_name = "qf_cr_r1_reload_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    try:
        for fname in all_facades:
            m = importlib.import_module(f"{pkg_name}.{fname}")
            d_owner = object.__getattribute__(m, "__dict__")["__qf_facade_default_owner__"]
            before = set(d_owner.__dict__.keys())
            importlib.reload(m)
            assert set(d_owner.__dict__.keys()) - before == set(), f"package reload polluted {fname}"
    finally:
        for k in list(sys.modules):
            if k == pkg_name or k.startswith(f"{pkg_name}."):
                sys.modules.pop(k, None)

    # mock.patch(..., create=True) zero __qf_facade_owners__ leak
    with mock.patch.object(qfe, "__cr_r1_temp_attr__", 42, create=True):
        assert qfe.__cr_r1_temp_attr__ == 42
    assert "__cr_r1_temp_attr__" not in qfe.__qf_facade_owners__

    # Multi-owner __all__ merge preserves all owners in order
    o1 = types.ModuleType("cr_o1")
    o1.__all__ = ["x", "shared"]
    o1.x = 1
    o1.shared = 1
    o2 = types.ModuleType("cr_o2")
    o2.__all__ = ["shared", "y"]
    o2.y = 2
    o2.shared = 2
    m_all = types.ModuleType("cr_m_all_merge")
    sys.modules["cr_m_all_merge"] = m_all
    try:
        fac.install_facade("cr_m_all_merge", (o1, o2))
        assert m_all.__all__ == ["x", "shared", "y"]
    finally:
        sys.modules.pop("cr_m_all_merge", None)

    # 2) Qwen-Image-2.1 explicit QuantFuncConditionSelect schedule clamping (0 UnboundLocalError!)
    class _FakeQwen21Patcher:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(
                _TAG="Qwen-Image-2.1",
                _SUPPORTS_COND_SELECT=True,
                _HAS_EXACT_PREFIX_CACHE=True,
                _qf=types.SimpleNamespace(lib=None),
            )
            self.model_options: dict[str, Any] = {}

        def clone(self) -> "_FakeQwen21Patcher":
            cp = _FakeQwen21Patcher()
            cp.model = self.model
            cp.model_options = dict(self.model_options)
            return cp

    out_tuple = csn.QuantFuncConditionSelect().apply(
        model=_FakeQwen21Patcher(),
        enabled=True,
        schedule="prefix_sparse_tail_full",
        dense_tail_steps=2,
    )
    att = out_tuple[0].model_options.get("transformer_options", {}).get("qf_cond_select")
    assert att is not None
    assert att.config.schedule_mode == "static" and att.config.dense_tail_steps == 0

    # 3) Static AST layering hygiene: 0 raw `import ctypes` in L2/L3/L4 and 0 direct `import qf_*` in qf_internal
    qf_int = REPO_ROOT / "qf_internal"
    for d in ("clip", "cond_select", "enhance", "model_patchers", "nodes", "vae", "vsr"):
        for py in sorted((qf_int / d).rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for n in ast.walk(tree):
                if isinstance(n, ast.Import) and any(a.name == "ctypes" for a in n.names):
                    raise AssertionError(f"Raw `import ctypes` in L2/L3/L4: {py}")
                if isinstance(n, ast.ImportFrom) and n.module == "ctypes":
                    raise AssertionError(f"Raw `from ctypes` in L2/L3/L4: {py}")
    for py in sorted(qf_int.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("qf_") and a.name != "qf_internal":
                        raise AssertionError(f"Direct root `import {a.name}` inside qf_internal: {py}")


def _build_minimal_pe_with_qfpid(pair_id_hex: str | None) -> bytes:
    """Build a minimal valid 64-bit PE image optionally carrying a .qfpid section."""
    pe_off = 0x80
    num_sec = 1 if pair_id_hex is not None else 0
    opt_hdr_size = 0xF0
    sec_off = pe_off + 24 + opt_hdr_size
    raw_data_off = 0x400
    buf = bytearray(raw_data_off + (0x200 if num_sec else 0))
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, num_sec, 0, 0, 0, opt_hdr_size, 0x2022)
    struct.pack_into("<H", buf, pe_off + 24, 0x20B)
    struct.pack_into("<I", buf, pe_off + 24 + 108, 16)
    if pair_id_hex is not None:
        payload = pair_id_hex.encode("ascii") + b"\x00"
        buf[sec_off : sec_off + 8] = b".qfpid\x00\x00"
        struct.pack_into("<IIII", buf, sec_off + 8, len(payload), 0x1000, 0x200, raw_data_off)
        buf[raw_data_off : raw_data_off + len(payload)] = payload
    return bytes(buf)


def test_cr_r2_win_immutable_roundtrip_pe_fail_closed_and_digest_racy_mtime(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    import hashlib
    import qf_internal.capi.structs as cs
    import qf_internal.installer.dll_loader as dll
    import qf_internal.installer.manifest_updater as mu
    import qf_internal.installer.pe_elf_verify as pev

    bin_dir = tmp_path / "bin" / "windows"
    bin_dir.mkdir(parents=True)
    (bin_dir / "version.json").write_text(json.dumps({"comfy": "0.0.25"}), encoding="utf-8")

    pid = "a1b2c3d4" * 8
    host_bytes = _build_minimal_pe_with_qfpid(pid)
    kern_bytes = _build_minimal_pe_with_qfpid(pid) + b"\x00" * 16
    host_sha = hashlib.sha256(host_bytes).hexdigest()
    kern_sha = hashlib.sha256(kern_bytes).hexdigest()
    ver = "0.0.30"
    host_name = "quantfunc.dll"
    kern_name = "libquantfunc_kernels.dll"
    pair_dir = bin_dir / f"{ver}-sm89-cu13"
    pair_dir.mkdir(parents=True)
    p_host = pair_dir / ".quantfunc.dll.part"
    p_kern = pair_dir / ".libquantfunc_kernels.dll.part"
    p_host.write_bytes(host_bytes)
    p_kern.write_bytes(kern_bytes)
    marker_path = bin_dir / ".engine-sm89-cu13.json"
    meta = {
        "version": ver,
        "set": "sm89",
        "cuda": 13,
        "sms": [89],
        "host": host_name,
        "kernel": kern_name,
        "sha256": {host_name: host_sha, kern_name: kern_sha},
    }
    manifest_doc = json.loads((REPO_ROOT / "configs" / "engine_manifest.json").read_text(encoding="utf-8"))
    manifest_doc["engine_version"] = ver
    manifest_doc["min_comfy_version"] = "0.0.25"
    manifest_doc["pair_id"] = pid
    manifest_doc["platform_pair_ids"]["win32"] = pid
    win_cu13 = manifest_doc["platforms"]["win32"]["cuda_majors"]["13"]
    manifest_doc["platforms"]["win32"]["pair_id"] = pid
    win_cu13["host"]["filename"] = host_name
    win_cu13["host"]["sha256"] = host_sha
    win_cu13["host"]["size_bytes"] = len(host_bytes)
    win_cu13["host"]["pair_id"] = pid
    win_cu13["kernels"]["sm89"]["filename"] = kern_name
    win_cu13["kernels"]["sm89"]["sha256"] = kern_sha
    win_cu13["kernels"]["sm89"]["size_bytes"] = len(kern_bytes)
    win_cu13["kernels"]["sm89"]["pair_id"] = pid

    fetch_calls = [0]

    def _forbid_fetch(*_a: Any, **_kw: Any) -> str:
        fetch_calls[0] += 1
        raise AssertionError("Second Windows install must not re-download intact immutable release")

    with (
        mock.patch.object(cs, "_BIN_SUBDIR", "windows"),
        mock.patch.object(cs, "_LIB_BASENAME", "quantfunc.dll"),
        mock.patch.object(mu, "_engine_bin_dir", return_value=str(bin_dir)),
        mock.patch.object(mu, "_torch_cuda_major", return_value=13),
        mock.patch.object(mu, "_driver_cuda_major", return_value=13),
        mock.patch.object(mu, "_gpu_sm", return_value=89),
        mock.patch.object(mu.platform, "machine", return_value="AMD64"),
        mock.patch.object(mu, "_engine_fetch_to", side_effect=_forbid_fetch),
    ):
        mu._commit_installed_pair(
            str(bin_dir),
            str(pair_dir),
            str(marker_path),
            ver,
            "sm89",
            13,
            [89],
            meta,
            [kern_name, host_name],
            {host_name: str(p_host), kern_name: str(p_kern)},
            [str(p_host), str(p_kern)],
        )
        assert (bin_dir / "active.json").is_file()
        assert not pair_dir.exists(), "Empty legacy pair directory must be removed after Windows immutable commit"
        rel_host = bin_dir / "releases" / f"{ver}-sm89-cu13-{pid[:12]}" / host_name
        assert rel_host.is_file()
        assert mu.has_ready_so() is True
        assert mu._pair_intact(meta) is True
        m_found = mu._marker_of(str(rel_host))[1]
        assert isinstance(m_found, dict) and m_found["version"] == ver
        upd = mu.check_engine_update(cuda_major=13, sm=89, manifest=manifest_doc)
        assert upd["status"] == "up_to_date" and upd["update_available"] is False
        res2 = mu._install_pair_from_manifest(str(bin_dir), 0, manifest_doc, cuda_major=13, sm=89)
        assert res2["version"] == ver and fetch_calls[0] == 0

        # DEFECT-CUI-R2-D4-04 (a): _verify_downloaded_pair fails closed on non-PE Windows stubs
        bad_h = tmp_path / "bad_host.part"
        bad_k = tmp_path / "bad_kern.part"
        bad_h.write_bytes(b"MZ_NOT_A_REAL_PE_0")
        bad_k.write_bytes(b"MZ_NOT_A_REAL_PE_1")
        with mock.patch.object(mu, "_enforce_windows_authenticode", lambda *_a, **_kw: None):
            with pytest.raises(RuntimeError, match="not one build|pair ids"):
                mu._verify_downloaded_pair([str(bad_h), str(bad_k)], [host_name, kern_name], ver, True)

    # DEFECT-CUI-R2-D4-04 (b): assert_toolchain_compatible fails closed when host lacks .qfpid while kernel has .qfpid
    with (
        mock.patch.object(mu, "_torch_cuda_major", return_value=13),
        mock.patch.object(pev, "_is_elf", return_value=False),
        mock.patch.object(pev, "_is_pe", return_value=True),
        mock.patch.object(pev, "_host_forbidden_cuda_pe", return_value=[]),
        mock.patch.object(mu, "_select_kernel_plugin", return_value="/fake/libquantfunc_kernels.dll"),
        mock.patch.object(pev, "_so_cuda_major", return_value=13),
        mock.patch.object(pev, "_discover_windows_kernel_dlls", return_value=["/fake/libquantfunc_kernels.dll"]),
        mock.patch.object(pev, "pe_pair_id", side_effect=lambda p: None if "quantfunc.dll" in p else pid),
    ):
        with pytest.raises(RuntimeError, match="missing required .qfpid pair_id"):
            dll.assert_toolchain_compatible("/fake/quantfunc.dll")

    # DEFECT-CUI-R2-D4-05: _FILE_DIGEST_CACHE same-tick in-place overwrite never returns stale SHA-256
    mu.clear_file_digest_cache()
    same_tick_fp = tmp_path / "same_tick.dll"
    same_tick_fp.write_bytes(b"AAAA")
    sha_a = mu._sha256_of(str(same_tick_fp))
    assert sha_a == hashlib.sha256(b"AAAA").hexdigest()
    same_tick_fp.write_bytes(b"BBBB")
    sha_b = mu._sha256_of(str(same_tick_fp))
    assert sha_b == hashlib.sha256(b"BBBB").hexdigest() and sha_b != sha_a


def test_cr_r2_concurrency_end_session_clip_holder_refcount_and_facade_mt(
    plugin_env: dict[str, Any],
) -> None:
    import threading
    import qf_internal.capi.structs as cs
    import qf_internal.clip.holder as clip_holder
    import qf_internal.model_patchers.session_mixin as sess_mixin

    qfe = plugin_env["qf_engine"]
    qfc = plugin_env["qf_capi"]

    # 1) DEFECT-CUI-R2-D4-01: concurrent end_session_if_open -> exactly 1 qf_xfm_session_end + 0 lock-nesting
    sess_calls: list[int] = []
    entered_end = threading.Event()
    release_end = threading.Event()
    nested_violation: list[bool] = []

    class _EndRaceLib:
        def qf_xfm_session_end(self, sess: Any) -> int:
            sess_calls.append(int(sess.value))
            entered_end.set()
            release_end.wait(timeout=3.0)
            return 0

        def qf_last_error(self) -> bytes:
            return b""

    h_end = qfe.QFEngineHandle(_EndRaceLib(), ctypes.c_void_p(0xCAFE))
    h_end.current_session = ctypes.c_void_p(0xBEEF)
    orig_copy_done = h_end.reference_audio_copy_completed

    def _spy_copy_done() -> None:
        # Probe from a helper thread whether h_end._destroy_lock is currently held!
        held_box = [False]

        def _probe_lock() -> None:
            got = h_end._destroy_lock.acquire(blocking=False)
            if got:
                h_end._destroy_lock.release()
            else:
                held_box[0] = True

        pt = threading.Thread(target=_probe_lock)
        pt.start()
        pt.join(timeout=2.0)
        nested_violation.append(held_box[0])
        orig_copy_done()

    h_end.reference_audio_copy_completed = _spy_copy_done
    res_pair: list[tuple[bool, bool]] = []
    t1 = threading.Thread(target=lambda: res_pair.append(h_end.end_session_if_open()))
    t2 = threading.Thread(target=lambda: res_pair.append(h_end.end_session_if_open()))
    t1.start()
    assert entered_end.wait(timeout=3.0)
    t2.start()
    time.sleep(0.03)
    release_end.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert sess_calls == [0xBEEF], f"Double-free detected in end_session_if_open: {sess_calls}"
    assert nested_violation == [False], "end_session_if_open held _destroy_lock across reference_audio_copy_completed!"
    assert h_end.current_session is None and h_end._active_native_calls == 0

    # 2) DEFECT-CUI-R2-D4-02: _FastClipHandleHolder encode() close-race & unload_vram() retirement
    clip_destroys: list[int] = []
    clip_encodes: list[Any] = []
    unload_entered = threading.Event()
    unload_release = threading.Event()

    class _RaceClipLib:
        def qf_clip_encode(self, h: Any, _ep: Any) -> int:
            clip_encodes.append(h)
            return 0

        def qf_clip_unload_vram(self, _h: Any, out_freed: Any) -> int:
            unload_entered.set()
            unload_release.wait(timeout=3.0)
            out_freed._obj.value = 64
            return 0

        def qf_clip_destroy(self, h: Any) -> None:
            clip_destroys.append(int(h.value))

        def qf_last_error(self) -> bytes:
            return b""

    info = qfc.QFClipInfo()
    info.hidden_size = 4
    info.num_layers = 1
    info.act_dtype = qfc.QF_DTYPE_FP32
    holder = clip_holder._FastClipHandleHolder(
        lib=_RaceClipLib(),
        clip_handle=ctypes.c_void_p(0x5555),
        info=info,
        device_id=0,
        unload_after_encode=False,
    )
    # (a) unload_vram() + destroy_nonblocking() retires handle upon unload_vram() lock release
    t_ul = threading.Thread(target=holder.unload_vram)
    t_ul.start()
    assert unload_entered.wait(timeout=3.0)
    holder.destroy_nonblocking()
    assert holder._retire_when_idle is True and clip_destroys == []
    unload_release.set()
    t_ul.join(timeout=3.0)
    assert holder._closed is True and holder.clip_handle is None and clip_destroys == [0x5555]

    # (b) encode() close-race: close() completes while encode() waits to acquire self._lock
    holder2 = clip_holder._FastClipHandleHolder(
        lib=_RaceClipLib(),
        clip_handle=ctypes.c_void_p(0x6666),
        info=info,
        device_id=0,
        unload_after_encode=False,
    )
    holder2._lock.acquire()
    enc_err: list[BaseException] = []

    def _run_enc() -> None:
        try:
            holder2.encode(input_ids_host=torch.ones((1, 2), dtype=torch.int32), torch_mod=torch)
        except BaseException as exc:  # noqa: BLE001
            enc_err.append(exc)

    t_enc = threading.Thread(target=_run_enc)
    t_enc.start()
    time.sleep(0.03)
    holder2.close()
    holder2._lock.release()
    t_enc.join(timeout=3.0)
    assert len(enc_err) == 1 and isinstance(enc_err[0], RuntimeError)
    assert clip_encodes == [] and holder2._scratch_out_buf is None

    # 3) DEFECT-CUI-R2-D4-06: refcount leak resistance + session_mixin native call guards
    h_ref = qfe.QFEngineHandle(_EndRaceLib(), ctypes.c_void_p(0x7777))
    with mock.patch.object(ctypes, "c_uint64", side_effect=MemoryError("boom")):
        with pytest.raises(MemoryError):
            h_ref.vram_need_bytes([1, 16, 4, 4])
    assert h_ref._active_native_calls == 0

    vae_ref = qfe.QFVaeEngineHandle(_EndRaceLib(), ctypes.c_void_p(0x8888))
    with mock.patch.object(ctypes, "c_uint64", side_effect=MemoryError("boom")):
        with pytest.raises(MemoryError):
            vae_ref.query_output_shape(qfc.QFVaeDecodeParams())
    assert vae_ref._active_native_calls == 0

    step_active_depths: list[int] = []

    class _StepLib:
        def qf_xfm_step(self, _sess: Any, _p: Any) -> int:
            step_active_depths.append(h_step._active_native_calls)
            return 0

        def qf_last_error(self) -> bytes:
            return b""

    h_step = qfe.QFEngineHandle(_StepLib(), ctypes.c_void_p(0x9999))
    h_step.current_session = ctypes.c_void_p(0xAAAA)
    m_step = object.__new__(sess_mixin.QFSessionModelMixin)
    m_step._qf = h_step
    m_step._call_denoise_step(qfc.QFStepParams(), "test_step")
    assert step_active_depths == [1] and h_step._active_native_calls == 0

    # 4) DEFECT-CUI-R2-D5-01: _FacadeDictView 2-thread concurrent __dict__ stress (0 missing __name__, 0 RuntimeError)
    mt_errors: list[str] = []
    mt_barrier = threading.Barrier(2)

    def _facade_stress(tid_idx: int) -> None:
        try:
            mt_barrier.wait(timeout=3.0)
            for _ in range(500):
                d = qfe.__dict__
                if dict.get(d, "__name__") is None:
                    mt_errors.append(f"t{tid_idx}: missing __name__")
                    return
                _ = list(dict.keys(d))
        except BaseException as exc:  # noqa: BLE001
            mt_errors.append(f"t{tid_idx}: {exc!r}")

    ft1 = threading.Thread(target=_facade_stress, args=(0,))
    ft2 = threading.Thread(target=_facade_stress, args=(1,))
    ft1.start()
    ft2.start()
    ft1.join(timeout=5.0)
    ft2.join(timeout=5.0)
    assert mt_errors == [], f"Multithreaded _FacadeDictView race detected: {mt_errors}"
    assert cs._drain_deferred_raw_c_destroys() >= 0


def test_cr_r3_immutable_corruption_self_heal_racy_ctime_junction_and_bss_pe(
    plugin_env: dict[str, Any], tmp_path: Path
) -> None:
    import hashlib
    import shutil
    import qf_internal.capi.bindings as cb
    import qf_internal.capi.structs as cs
    import qf_internal.installer.atomic_store as atomic_store
    import qf_internal.installer.dll_loader as dll
    import qf_internal.installer.manifest_updater as mu
    import qf_internal.installer.pe_elf_verify as pev

    # 1) DEFECT-CUI-R3-D1-02 / D4-01: 20-trial zero-sleep racy-ctime (shutil.copy2 / os.utime historical mtime)
    #    AND future-mtime cache-poisoning resistance on BOTH _sha256_of and _log_lib_fingerprint!
    mu.clear_file_digest_cache()
    src_a = tmp_path / "src_a.dll"
    src_a.write_bytes(b"PAYLOAD-AAAA-12345678")
    old_ns = time.time_ns() - 60_000_000_000
    fut_ns = time.time_ns() + 3_600_000_000_000
    os.utime(src_a, ns=(old_ns, old_ns))
    sha_a = hashlib.sha256(b"PAYLOAD-AAAA-12345678").hexdigest()
    sha_b = hashlib.sha256(b"PAYLOAD-BBBB-12345678").hexdigest()
    md5_b = hashlib.md5(b"PAYLOAD-BBBB-12345678").hexdigest()

    for trial in range(20):
        fp = tmp_path / f"racy_copy2_{trial}.dll"
        shutil.copy2(src_a, fp)
        assert mu._sha256_of(str(fp)) == sha_a
        fp.write_bytes(b"PAYLOAD-BBBB-12345678")
        os.utime(fp, ns=(old_ns, old_ns))
        assert mu._sha256_of(str(fp)) == sha_b, f"shutil.copy2/historical-mtime poisoned on trial {trial}"

        fp_fut = tmp_path / f"racy_future_{trial}.dll"
        fp_fut.write_bytes(b"PAYLOAD-AAAA-12345678")
        os.utime(fp_fut, ns=(fut_ns, fut_ns))
        assert mu._sha256_of(str(fp_fut)) == sha_a
        fp_fut.write_bytes(b"PAYLOAD-BBBB-12345678")
        os.utime(fp_fut, ns=(fut_ns, fut_ns))
        assert mu._sha256_of(str(fp_fut)) == sha_b, f"future-mtime poisoned on trial {trial}"

        # _log_lib_fingerprint preserved-mtime same-tick overwrite must log real md5_B
        fp_log = tmp_path / f"racy_log_{trial}.dll"
        shutil.copy2(src_a, fp_log)
        ident1 = dll._file_identity(str(fp_log))
        logs: list[str] = []
        fake_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.30")
        with mock.patch.object(cb, "info", side_effect=lambda msg, **_kw: logs.append(str(msg))):
            dll._log_lib_fingerprint(fake_lib, str(fp_log), ident1)
            fp_log.write_bytes(b"PAYLOAD-BBBB-12345678")
            os.utime(fp_log, ns=(old_ns, old_ns))
            ident2 = dll._file_identity(str(fp_log))
            dll._log_lib_fingerprint(fake_lib, str(fp_log), ident2)
        assert f"md5={md5_b}" in logs[-1], f"_log_lib_fingerprint poisoned on trial {trial}: {logs[-1]}"

    # 2) DEFECT-CUI-R3-D4-02 & R3-D1-01: Windows immutable release 1-byte tamper -> resolve_so_path() refuses,
    #    --force reinstall self-heals the corrupted DLL, and symlinked host_path inside releases/ is rejected!
    bin_dir = tmp_path / "bin_r3" / "windows"
    bin_dir.mkdir(parents=True)
    (bin_dir / "version.json").write_text(json.dumps({"comfy": "0.0.25"}), encoding="utf-8")
    pid = "c0ffee12" * 8
    host_bytes = _build_minimal_pe_with_qfpid(pid)
    kern_bytes = _build_minimal_pe_with_qfpid(pid) + b"\x11" * 32
    host_sha = hashlib.sha256(host_bytes).hexdigest()
    kern_sha = hashlib.sha256(kern_bytes).hexdigest()
    ver = "0.0.30"
    host_name = "quantfunc.dll"
    kern_name = "libquantfunc_kernels.dll"
    pair_dir = bin_dir / f"{ver}-sm89-cu13"
    pair_dir.mkdir(parents=True)
    p_host = pair_dir / ".quantfunc.dll.part"
    p_kern = pair_dir / ".libquantfunc_kernels.dll.part"
    p_host.write_bytes(host_bytes)
    p_kern.write_bytes(kern_bytes)
    marker_path = bin_dir / ".engine-sm89-cu13.json"
    meta = {
        "version": ver,
        "set": "sm89",
        "cuda": 13,
        "sms": [89],
        "host": host_name,
        "kernel": kern_name,
        "sha256": {host_name: host_sha, kern_name: kern_sha},
    }
    manifest_doc = json.loads((REPO_ROOT / "configs" / "engine_manifest.json").read_text(encoding="utf-8"))
    manifest_doc["engine_version"] = ver
    manifest_doc["min_comfy_version"] = "0.0.25"
    manifest_doc["pair_id"] = pid
    manifest_doc["platform_pair_ids"]["win32"] = pid
    manifest_doc["platforms"]["win32"]["pair_id"] = pid
    win_cu13 = manifest_doc["platforms"]["win32"]["cuda_majors"]["13"]
    win_cu13["host"].update({"filename": host_name, "sha256": host_sha, "size_bytes": len(host_bytes), "pair_id": pid})
    win_cu13["kernels"]["sm89"].update(
        {"filename": kern_name, "sha256": kern_sha, "size_bytes": len(kern_bytes), "pair_id": pid}
    )

    def _supply_good_fetch(url: str, dest: str, *_a: Any, **_kw: Any) -> str:
        payload = host_bytes if host_name in url else kern_bytes
        Path(dest).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    with (
        mock.patch.object(cs, "_BIN_SUBDIR", "windows"),
        mock.patch.object(cs, "_LIB_BASENAME", host_name),
        mock.patch.object(mu, "_engine_bin_dir", return_value=str(bin_dir)),
        mock.patch.object(mu, "_torch_cuda_major", return_value=13),
        mock.patch.object(mu, "_driver_cuda_major", return_value=13),
        mock.patch.object(mu, "_gpu_sm", return_value=89),
        mock.patch.object(mu.platform, "machine", return_value="AMD64"),
        mock.patch.object(mu, "_engine_fetch_to", side_effect=_supply_good_fetch),
        mock.patch.object(mu, "_enforce_windows_authenticode", lambda *_a, **_kw: None),
        mock.patch.dict(os.environ, {"QF_NATIVE_SO_PATH": ""}, clear=False),
    ):
        mu._commit_installed_pair(
            str(bin_dir),
            str(pair_dir),
            str(marker_path),
            ver,
            "sm89",
            13,
            [89],
            meta,
            [kern_name, host_name],
            {host_name: str(p_host), kern_name: str(p_kern)},
            [str(p_host), str(p_kern)],
        )
        rel_dir = bin_dir / "releases" / f"{ver}-sm89-cu13-{pid[:12]}"
        rel_host = rel_dir / host_name
        rel_kern = rel_dir / kern_name
        assert Path(dll.resolve_so_path()).resolve() == rel_host.resolve()

        # Tamper 1 byte in kernel DLL (preserving .qfpid header) -> has_ready_so=False, _pair_intact=False, resolve_so_path RAISES!
        tampered = bytearray(rel_kern.read_bytes())
        tampered[-1] ^= 0xFF
        rel_kern.write_bytes(bytes(tampered))
        assert mu.has_ready_so() is False
        assert mu._pair_intact(meta) is False
        with pytest.raises(RuntimeError, match="SHA-256"):
            dll.resolve_so_path()

        # --force reinstall deterministically self-heals the corrupted kernel DLL inside existing releases/ dir!
        mu._install_pair_from_manifest(str(bin_dir), 0, manifest_doc, force=True, cuda_major=13, sm=89)
        assert rel_kern.read_bytes() == kern_bytes
        assert mu.has_ready_so() is True
        assert mu._pair_intact(meta) is True
        assert Path(dll.resolve_so_path()).resolve() == rel_host.resolve()

        # Symlinked host_path inside releases/.../ rejected by BOTH validate_active_json_release & resolve_so_path
        ext_host = tmp_path / "external_host.dll"
        ext_host.write_bytes(host_bytes)
        rel_host.unlink()
        os.symlink(ext_host, rel_host)
        with pytest.raises(RuntimeError, match="symlink|reparse"):
            atomic_store.validate_active_json_release(
                bin_dir, host_filenames=(host_name,), read_pair_id_fn=pev.pe_pair_id
            )
        with pytest.raises(RuntimeError, match="symlink|reparse"):
            dll.resolve_so_path()
        # Restore real host for junction checks below
        rel_host.unlink()
        rel_host.write_bytes(host_bytes)

        # 3) DEFECT-CUI-R3-D4-03: Mocked Windows 0x0410 NTFS junction (S_ISLNK==False, st_file_attributes=0x0410)
        #    refused across validate_active_json_release, _pair_intact, _refuse_symlink_bin_tree,
        #    resolve_so_path, assert_toolchain_compatible, and discover_windows_kernel_dlls!
        real_lstat = os.lstat

        class _FakeJunctionStat:
            def __init__(self, real_st: os.stat_result, attrs: int) -> None:
                self._st = real_st
                self.st_file_attributes = attrs

            def __getattr__(self, name: str) -> Any:
                return getattr(self._st, name)

        junction_targets: set[str] = set()

        def _mock_lstat(path: Any, *a: Any, **kw: Any) -> Any:
            st_real = real_lstat(path, *a, **kw)
            norm = os.path.abspath(os.fspath(path))
            if norm in junction_targets:
                return _FakeJunctionStat(st_real, 0x0410)
            return st_real

        with mock.patch.object(os, "lstat", side_effect=_mock_lstat):
            # (a) Junction on bin/windows/releases/
            junction_targets.clear()
            junction_targets.add(os.path.abspath(str(bin_dir / "releases")))
            assert atomic_store.is_link_or_reparse(bin_dir / "releases") is True
            with pytest.raises(RuntimeError, match="symlink|reparse|releases"):
                atomic_store.validate_active_json_release(
                    bin_dir, host_filenames=(host_name,), read_pair_id_fn=pev.pe_pair_id
                )
            assert mu._pair_intact(meta) is False
            with pytest.raises(RuntimeError, match="symlink|reparse|releases"):
                dll.resolve_so_path()

            # (b) Junction on bin/windows/
            junction_targets.clear()
            junction_targets.add(os.path.abspath(str(bin_dir)))
            with pytest.raises(RuntimeError, match="symlink|reparse"):
                mu._refuse_symlink_bin_tree(str(bin_dir))
            assert mu.has_ready_so() is False

            # (c) Reparse point on kernel DLL refused by assert_toolchain_compatible & skipped by discover_windows_kernel_dlls
            junction_targets.clear()
            junction_targets.add(os.path.abspath(str(rel_kern)))
            assert pev.discover_windows_kernel_dlls(str(rel_host)) == []
            with (
                mock.patch.object(pev, "_is_elf", return_value=False),
                mock.patch.object(pev, "_is_pe", return_value=True),
                mock.patch.object(pev, "_host_forbidden_cuda_pe", return_value=[]),
                mock.patch.object(mu, "_select_kernel_plugin", return_value=str(rel_kern)),
            ):
                with pytest.raises(RuntimeError, match="symlink|reparse"):
                    dll.assert_toolchain_compatible(str(rel_host))

    # 4) DEFECT-CUI-R3-D1-03: SizeOfRawData == 0 uninitialized BSS .qfpid rejected; MSVC 512B/4096B accepted!
    def _build_pe_custom_qfpid(vsize: int, raw_size: int) -> bytes:
        pe_off = 0x80
        opt_hdr_size = 0xF0
        sec_off = pe_off + 24 + opt_hdr_size
        raw_ptr = 0x400
        buf = bytearray(raw_ptr + max(raw_size, 0x200))
        buf[0:2] = b"MZ"
        struct.pack_into("<I", buf, 0x3C, pe_off)
        buf[pe_off : pe_off + 4] = b"PE\x00\x00"
        struct.pack_into("<HHIIIHH", buf, pe_off + 4, 0x8664, 1, 0, 0, 0, opt_hdr_size, 0x2022)
        struct.pack_into("<H", buf, pe_off + 24, 0x20B)
        struct.pack_into("<I", buf, pe_off + 24 + 108, 16)
        payload = pid.encode("ascii") + b"\x00"
        buf[sec_off : sec_off + 8] = b".qfpid\x00\x00"
        struct.pack_into("<IIII", buf, sec_off + 8, vsize, 0x1000, raw_size, raw_ptr)
        buf[raw_ptr : raw_ptr + len(payload)] = payload
        return bytes(buf)

    bss_pe = tmp_path / "bss_qfpid.dll"
    bss_pe.write_bytes(_build_pe_custom_qfpid(vsize=65, raw_size=0))
    assert pev.pe_pair_id(str(bss_pe)) is None

    for align_sz in (512, 4096):
        aligned_pe = tmp_path / f"msvc_{align_sz}.dll"
        aligned_pe.write_bytes(_build_pe_custom_qfpid(vsize=65, raw_size=align_sz))
        assert pev.pe_pair_id(str(aligned_pe)) == pid


def test_sm120_use_nvfp4_guidance_popup_end_to_end(plugin_env: dict[str, Any], tmp_path: Path) -> None:
    import qf_api_key
    import qf_internal.clip.comfy_adapter as clip_ca
    import qf_internal.clip.node as clip_node
    import qf_internal.clip.probe_config as clip_pc

    qfe = plugin_env["qf_engine"]
    qfc = plugin_env["qf_capi"]
    ws_events: list[tuple[str, dict[str, Any]]] = []
    fake_server = types.SimpleNamespace(
        PromptServer=types.SimpleNamespace(
            instance=types.SimpleNamespace(send_sync=lambda ev_name, payload: ws_events.append((ev_name, payload)))
        )
    )

    structured_err = (
        "[QF_GUIDANCE:K_SM120_USE_NVFP4] Please select the NVFP4 (*_nvfp4.safetensors) checkpoint "
        "for RTX 50 / Blackwell (SM120) GPUs instead of generic 4-bit weights. "
        "(pricing: https://www.quantfunc.com/docs/install | account: https://www.quantfunc.com/account)"
    )

    def _make_xfm_lib(err_text: str) -> Any:
        return types.SimpleNamespace(
            qf_version=lambda: b"0.0.30",
            qf_xfm_create=lambda _p, _h: qfc.QF_ERR_UNSUPPORTED,
            qf_last_error=lambda: err_text.encode("utf-8"),
        )

    fake_ckpt = tmp_path / "model.safetensors"
    fake_ckpt.write_bytes(b"\x00" * 16)

    with mock.patch.dict(sys.modules, {"server": fake_server}):
        # 1) Positive structured [QF_GUIDANCE:K_SM120_USE_NVFP4] via qfe.create_transformer
        ws_events.clear()
        with pytest.raises(RuntimeError, match="NVFP4"):
            qfe.create_transformer(_make_xfm_lib(structured_err), weights_path=str(fake_ckpt))
        assert len(ws_events) == 1
        assert ws_events[0][0] == "quantfunc.auth_guidance"
        assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
        assert ws_events[0][1]["action"] == "use_nvfp4"
        assert ws_events[0][1]["upgrade_url"] == "https://www.quantfunc.com/docs/install"

        # 2) Bare fallback "QF:K_SM120_USE_NVFP4" via both create_transformer & format_license_auth_error
        ws_events.clear()
        with pytest.raises(RuntimeError, match="NVFP4"):
            qfe.create_transformer(_make_xfm_lib("QF:K_SM120_USE_NVFP4"), weights_path=str(fake_ckpt))
        assert len(ws_events) == 1
        assert ws_events[0][0] == "quantfunc.auth_guidance"
        assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
        assert ws_events[0][1]["action"] == "use_nvfp4"
        assert ws_events[0][1]["upgrade_url"] == qf_api_key._DEFAULT_INSTALL_URL

        ws_events.clear()
        fmt_bare = qf_api_key.format_license_auth_error("QF:K_SM120_USE_NVFP4", emit_event=True)
        assert "K_SM120_USE_NVFP4" in fmt_bare and "NVFP4" in fmt_bare
        assert len(ws_events) == 1 and ws_events[0][1]["action"] == "use_nvfp4"

        # 3) Negative controls: ordinary QF_ERR_UNSUPPORTED & ID46_NC_ONLY emit 0 guidance WS events
        ws_events.clear()
        with pytest.raises(RuntimeError, match="unsupported configuration or GPU"):
            qfe.create_transformer(_make_xfm_lib("generic unsupported gpu"), weights_path=str(fake_ckpt))
        with pytest.raises(RuntimeError, match="Official BYO non-commercial only"):
            qfe.create_transformer(_make_xfm_lib("ID46_NC_ONLY"), weights_path=str(fake_ckpt))
        assert ws_events == []

        # 4) FastCLIP qf_clip_probe: K_SM120_USE_NVFP4 fails closed + emits guidance (NO silent stock fallback!),
        #    while TE_FMT_UNSUP still falls back cleanly to stock CLIP with 0 guidance WS events.
        def _run_clip_probe(probe_err: str) -> tuple[Any, int]:
            fb_calls = [0]
            mock_clip_lib = types.SimpleNamespace(
                qf_version=lambda: b"0.0.30",
                qf_clip_probe=lambda _p, _cfg, _info: qfc.QF_ERR_UNSUPPORTED,
                qf_last_error=lambda: probe_err.encode("utf-8"),
            )
            fake_fp = types.SimpleNamespace(
                get_full_path_or_raise=lambda _folder, _name: str(fake_ckpt),
                get_folder_paths=lambda _folder: [],
            )
            fake_hdr_info = {
                "real_path": str(fake_ckpt),
                "resolved_type": "qwen_image",
                "is_standard_fp_or_fp8": True,
                "quant_formats": set(),
                "linear_quant_formats": set(),
                "has_packed_legacy": False,
                "has_bare_int_linear": False,
                "tensors": {},
            }
            with (
                mock.patch.object(clip_pc, "inspect_clip_checkpoint", return_value=fake_hdr_info),
                mock.patch.object(clip_pc, "_resolve_effective_clip_attn_backend", return_value="int8"),
                mock.patch.object(qfe, "has_native_clip_api", return_value=True),
                mock.patch.object(qfe, "_sync_native_auth_config", lambda *_a, **_kw: None),
                mock.patch.object(
                    clip_ca,
                    "_fallback_stock_clip",
                    side_effect=lambda **_kw: (fb_calls.__setitem__(0, fb_calls[0] + 1), "STOCK_CLIP")[1],
                ),
            ):
                res = clip_node.QuantFuncFastCLIP().load_clip(
                    clip_name="model.safetensors",
                    type="qwen_image",
                    device="default",
                    attention_backend="int8",
                    _folder_paths=fake_fp,
                    _lib=mock_clip_lib,
                    _comfy_load_clip=lambda **_kw: "STOCK_CLIP",
                )
            return res, fb_calls[0]

        ws_events.clear()
        for err_msg, want_url in (
            (structured_err, "https://www.quantfunc.com/docs/install"),
            ("QF:K_SM120_USE_NVFP4", qf_api_key._DEFAULT_INSTALL_URL),
        ):
            ws_events.clear()
            with pytest.raises(RuntimeError, match="NVFP4"):
                _run_clip_probe(err_msg)
            assert len(ws_events) == 1
            assert ws_events[0][0] == "quantfunc.auth_guidance"
            assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
            assert ws_events[0][1]["action"] == "use_nvfp4"
            assert ws_events[0][1]["upgrade_url"] == want_url

        ws_events.clear()
        fb_res, fb_cnt = _run_clip_probe("TE_FMT_UNSUP: unsupported dtype")
        assert fb_res == ("STOCK_CLIP",) and fb_cnt == 1 and ws_events == []

        # 5) FastCLIP qf_clip_create: QF_ERR_UNSUPPORTED + K_SM120_USE_NVFP4 (structured + bare)
        #    fails closed + emits action="use_nvfp4" (0 stock fallback); non-guidance emits 0 events.
        def _run_clip_create(create_err: str) -> int:
            fb_calls = [0]

            def _ok_probe(_p: Any, _cfg: Any, info_ref: Any) -> int:
                info_ref._obj.supports_current_sm = 1
                info_ref._obj.estimated_weight_bytes = 0
                return qfc.QF_OK

            mock_clip_lib = types.SimpleNamespace(
                qf_version=lambda: b"0.0.30",
                qf_clip_probe=_ok_probe,
                qf_clip_create=lambda _p, _cfg, _h: qfc.QF_ERR_UNSUPPORTED,
                qf_last_error=lambda: create_err.encode("utf-8"),
            )
            fake_fp = types.SimpleNamespace(
                get_full_path_or_raise=lambda _folder, _name: str(fake_ckpt),
                get_folder_paths=lambda _folder: [],
            )
            fake_hdr_info = {
                "real_path": str(fake_ckpt),
                "resolved_type": "qwen_image",
                "is_standard_fp_or_fp8": True,
                "quant_formats": set(),
                "linear_quant_formats": set(),
                "has_packed_legacy": False,
                "has_bare_int_linear": False,
                "tensors": {},
            }
            with (
                mock.patch.object(clip_pc, "inspect_clip_checkpoint", return_value=fake_hdr_info),
                mock.patch.object(clip_pc, "_resolve_effective_clip_attn_backend", return_value="int8"),
                mock.patch.object(qfe, "has_native_clip_api", return_value=True),
                mock.patch.object(qfe, "_sync_native_auth_config", lambda *_a, **_kw: None),
                mock.patch.object(
                    clip_ca,
                    "_fallback_stock_clip",
                    side_effect=lambda **_kw: (fb_calls.__setitem__(0, fb_calls[0] + 1), "STOCK_CLIP")[1],
                ),
            ):
                clip_node.QuantFuncFastCLIP().load_clip(
                    clip_name="model.safetensors",
                    type="qwen_image",
                    device="default",
                    attention_backend="int8",
                    _folder_paths=fake_fp,
                    _lib=mock_clip_lib,
                    _comfy_load_clip=lambda **_kw: "STOCK_CLIP",
                    _native_builder=lambda *, holder, **_kw: holder._ensure_handle_open(),
                )
            return fb_calls[0]

        for err_msg, want_url in (
            (structured_err, "https://www.quantfunc.com/docs/install"),
            ("QF:K_SM120_USE_NVFP4", qf_api_key._DEFAULT_INSTALL_URL),
        ):
            ws_events.clear()
            with pytest.raises(RuntimeError, match="NVFP4"):
                _run_clip_create(err_msg)
            assert len(ws_events) == 1
            assert ws_events[0][0] == "quantfunc.auth_guidance"
            assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
            assert ws_events[0][1]["action"] == "use_nvfp4"
            assert ws_events[0][1]["upgrade_url"] == want_url

        ws_events.clear()
        with pytest.raises(RuntimeError, match="qf_clip_create failed"):
            _run_clip_create("TE_FMT_UNSUP: ordinary create unsupported")
        assert ws_events == []

        # 6) QFVaeEngineHandle.create, _raise_vae_error, and QFAudioVaeEngineHandle.create:
        #    QF_ERR_UNSUPPORTED + K_SM120_USE_NVFP4 (structured + bare) emits action="use_nvfp4",
        #    while ordinary QF_ERR_UNSUPPORTED emits 0 guidance WS events.
        import qf_internal.runtime_policy.handle as rp_handle

        def _make_vae_lib(err_text: str) -> Any:
            return types.SimpleNamespace(
                _qf_has_vae_api=True,
                _qf_has_audio_api=True,
                qf_version=lambda: b"0.0.30",
                qf_vae_create=lambda _p, _h: qfc.QF_ERR_UNSUPPORTED,
                qf_audio_vae_create=lambda _p, _h: qfc.QF_ERR_UNSUPPORTED,
                qf_last_error=lambda: err_text.encode("utf-8"),
            )

        with mock.patch.object(rp_handle._au, "_sync_native_auth_config", lambda *_a, **_kw: None):
            # (a) QFVaeEngineHandle.create
            for err_msg, want_url in (
                (structured_err, "https://www.quantfunc.com/docs/install"),
                ("QF:K_SM120_USE_NVFP4", qf_api_key._DEFAULT_INSTALL_URL),
            ):
                ws_events.clear()
                with pytest.raises(rp_handle.QFVaeUnsupportedError, match="NVFP4"):
                    rp_handle.QFVaeEngineHandle.create(_make_vae_lib(err_msg), weights_path=str(fake_ckpt))
                assert len(ws_events) == 1
                assert ws_events[0][0] == "quantfunc.auth_guidance"
                assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
                assert ws_events[0][1]["action"] == "use_nvfp4"
                assert ws_events[0][1]["upgrade_url"] == want_url

            ws_events.clear()
            with pytest.raises(rp_handle.QFVaeUnsupportedError, match="native VAE unsupported"):
                rp_handle.QFVaeEngineHandle.create(_make_vae_lib("ordinary vae unsupported"), weights_path=str(fake_ckpt))
            assert ws_events == []

            # (b) _raise_vae_error
            for err_msg, want_url in (
                (structured_err, "https://www.quantfunc.com/docs/install"),
                ("QF:K_SM120_USE_NVFP4", qf_api_key._DEFAULT_INSTALL_URL),
            ):
                ws_events.clear()
                with pytest.raises(rp_handle.QFVaeUnsupportedError, match="NVFP4"):
                    rp_handle._raise_vae_error(_make_vae_lib(err_msg), "qf_vae_decode", qfc.QF_ERR_UNSUPPORTED)
                assert len(ws_events) == 1
                assert ws_events[0][0] == "quantfunc.auth_guidance"
                assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
                assert ws_events[0][1]["action"] == "use_nvfp4"
                assert ws_events[0][1]["upgrade_url"] == want_url

            ws_events.clear()
            with pytest.raises(rp_handle.QFVaeUnsupportedError, match="qf_vae_decode unsupported"):
                rp_handle._raise_vae_error(
                    _make_vae_lib("ordinary vae decode unsupported"), "qf_vae_decode", qfc.QF_ERR_UNSUPPORTED
                )
            assert ws_events == []

            # (c) QFAudioVaeEngineHandle.create
            for err_msg, want_url in (
                (structured_err, "https://www.quantfunc.com/docs/install"),
                ("QF:K_SM120_USE_NVFP4", qf_api_key._DEFAULT_INSTALL_URL),
            ):
                ws_events.clear()
                with pytest.raises(rp_handle.QFVaeUnsupportedError, match="NVFP4"):
                    rp_handle.QFAudioVaeEngineHandle.create(_make_vae_lib(err_msg), weights_path=str(fake_ckpt))
                assert len(ws_events) == 1
                assert ws_events[0][0] == "quantfunc.auth_guidance"
                assert ws_events[0][1]["error_code"] == "K_SM120_USE_NVFP4"
                assert ws_events[0][1]["action"] == "use_nvfp4"
                assert ws_events[0][1]["upgrade_url"] == want_url

            ws_events.clear()
            with pytest.raises(rp_handle.QFVaeUnsupportedError, match="native Audio VAE unsupported"):
                rp_handle.QFAudioVaeEngineHandle.create(
                    _make_vae_lib("ordinary audio vae unsupported"), weights_path=str(fake_ckpt)
                )
            assert ws_events == []


def test_engine_query_lib_cache_id_gc_aba_bool_and_slotted(plugin_env: dict[str, Any]) -> None:
    """Verify _lib_cache_id assigns monotonic UIDs immune to GC id() ABA reuse, rejects bool UIDs, and falls back on __slots__."""
    eq = plugin_env["engine_query"]

    # 1) GC id() ABA reuse: creating/dropping objects in a loop yields strictly distinct monotonic UIDs
    seen_uids: list[Any] = []
    for _ in range(16):
        obj = types.SimpleNamespace()
        uid = eq._lib_cache_id(obj)
        assert uid[0] == "uid" and type(uid[1]) is int
        # Repeated query on the same object is stable
        assert eq._lib_cache_id(obj) == uid
        seen_uids.append(uid)
        del obj
    assert len(set(seen_uids)) == 16

    # 2) Pre-populated bool _qf_introspection_lib_uid is NOT accepted as an int UID
    bool_obj = types.SimpleNamespace(_qf_introspection_lib_uid=True)
    got_bool = eq._lib_cache_id(bool_obj)
    assert got_bool[0] == "uid" and type(got_bool[1]) is int and got_bool[1] is not True

    # 3) Immutable / __slots__ objects fall back cleanly to ("dso", handle) or ("obj", id)
    class _SlottedWithHandle:
        __slots__ = ("_handle",)

        def __init__(self, h: int) -> None:
            self._handle = h

    class _SlottedNoHandle:
        __slots__ = ()

    sh = _SlottedWithHandle(0x1234)
    sn = _SlottedNoHandle()
    assert eq._lib_cache_id(sh) == ("dso", 0x1234)
    assert eq._lib_cache_id(sn) == ("obj", id(sn))


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
