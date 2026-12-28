"""Unit and mutation test suite for ComfyUI v0.0.31 R4o (Track B1+B2 Phase 1):
- U10: V1 (136 B) untouched + V2 QFClipEncodeParamsV2 (200 B) ABI & byref(base) interop
- U22/U23/U24 (M8): 4-tier deepstack_visual_indexes plumb, #95 3-state warmup gate,
  native Engine C++ Vision Tower + transparent PyTorch fallback (Auth/Busy never fallback)
- U27/U28 (M10): Phase 1 preload coordination helpers (fast stat cold estimate, atomic
  reservation reconciliation excluding own prior reserve, api_key_hash error isolation,
  sealed safetensors fast detector) + Stage-1 Step-2 observable Upscaler preload & epoch discard
- U30 (M12): Continuous dimensionless proportional co-residency (0 GB cliffs), WDDM DXGI
  min(cuda_free, dxgi_dedicated_avail), valid 32G (12,0)/(0,12)/(0,0) counterexample,
  working_set_floor_bytes fix, and static 0-GB-cliff gate.
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import json
import os
from pathlib import Path
import struct
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTS_DIR = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


@contextlib.contextmanager
def _ensure_comfy_stubs():
    try:
        import comfy.conds  # noqa: F401, PLC0415
        yield
        return
    except ImportError:
        pass
    from _source_map import install_comfy_stubs  # noqa: PLC0415

    with install_comfy_stubs():
        import comfy.model_patcher as _mp  # noqa: PLC0415

        had_hm = hasattr(_mp.ModelPatcher, "hook_mode")
        if not had_hm:
            _mp.ModelPatcher.hook_mode = None
        try:
            yield
        finally:
            if not had_hm and hasattr(_mp.ModelPatcher, "hook_mode"):
                delattr(_mp.ModelPatcher, "hook_mode")


def _compile_mutated_fn(fn, old_src: str, new_src: str, *, count: int = 1):
    src = textwrap.dedent(inspect.getsource(fn))
    assert old_src in src, f"mutation anchor not found in {fn.__name__}: {old_src!r}"
    mut_src = src.replace(old_src, new_src, count) if count >= 0 else src.replace(old_src, new_src)
    ns = dict(fn.__globals__)
    exec(compile(mut_src, f"<mutated:{fn.__name__}>", "exec"), ns)  # noqa: S102
    return ns[fn.__name__]


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(data)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(data))
    return path


# ── U10: Frozen V1 (136 B) + V2 QFClipEncodeParamsV2 (200 B) ABI & byref(base) ──


def test_u10_capi_clip_v1_136b_untouched_and_v2_200b_exact_offsets() -> None:
    import qf_capi

    assert qf_capi.QF_CLIP_FLAG_VISION_ENCODE == (1 << 7)
    assert qf_capi.QF_CLIP_FLAG_KNOWN_MASK == 0xFF
    assert len(qf_capi._OPTIONAL_CLIP_CAPI_SIGNATURES) == 9
    assert len(qf_capi.QFClipEncodeParams._fields_) == 21
    assert ctypes.sizeof(qf_capi.QFClipEncodeParams) == 136
    assert ctypes.sizeof(qf_capi.QFClipEncodeParamsV2) == 200

    expected_offsets = {
        "base": 0,
        "vision_patches_ptr": 136,
        "vision_patches_bytes": 144,
        "vision_patches_count": 152,
        "vision_patches_dtype": 156,
        "vision_patches_is_host": 160,
        "num_vision_grids": 164,
        "vision_grid_thw_host": 168,
        "vision_out_deepstack_dev": 176,
        "vision_out_deepstack_bytes_each": 184,
        "vision_out_num_deepstack": 192,
        "vision_flags": 196,
    }
    for fname, off in expected_offsets.items():
        assert getattr(qf_capi.QFClipEncodeParamsV2, fname).offset == off

    # byref(v2.base) preserves exact address and full 200-byte layout while matching LP_QFClipEncodeParams!
    v2 = qf_capi.QFClipEncodeParamsV2()
    v2.base.struct_size = ctypes.sizeof(qf_capi.QFClipEncodeParamsV2)
    v2.base.flags = qf_capi.QF_CLIP_FLAG_VISION_ENCODE
    v2.vision_patches_count = 1024
    v2.vision_patches_dtype = qf_capi.QF_DTYPE_FP32
    v2.vision_patches_is_host = 1
    v2.num_vision_grids = 1
    v2.vision_out_num_deepstack = 3
    v2.vision_flags = 0
    assert ctypes.addressof(v2.base) == ctypes.addressof(v2)
    cast_back = ctypes.cast(ctypes.byref(v2.base), ctypes.POINTER(qf_capi.QFClipEncodeParamsV2)).contents
    assert cast_back.base.struct_size == 200
    assert cast_back.base.flags == qf_capi.QF_CLIP_FLAG_VISION_ENCODE
    assert cast_back.vision_patches_count == 1024
    assert cast_back.vision_out_num_deepstack == 3


# ── U22 / U23 / U24 (M8): 4-Tier deepstack Plumb, #95 3-State Gate, Native Vision Tower & Fallback ──


def test_u22_u24_four_tier_deepstack_visual_indexes_resolution_and_m8_mutation(tmp_path: Path) -> None:
    import qf_capi
    from qf_internal.clip import probe_config as pc

    q3vl_3merger_tensors = {
        "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
        "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]},
        "visual.deepstack_merger_list.0.norm.weight": {"dtype": "BF16", "shape": [4608]},
        "visual.deepstack_merger_list.1.norm.weight": {"dtype": "BF16", "shape": [4608]},
        "visual.deepstack_merger_list.2.norm.weight": {"dtype": "BF16", "shape": [4608]},
    }
    ckpt = tmp_path / "qwen3vl.safetensors"
    ckpt.write_bytes(b"")
    sib_cfg = tmp_path / "config.json"

    # Tier 4 fallback: single-file Qwen3-VL with 3 mergers and no metadata/sibling/wrapped -> (8, 16, 24)
    idxs4, src4 = pc._resolve_deepstack_visual_indexes(
        metadata={}, real_path=str(ckpt), tensors=q3vl_3merger_tensors, arch_hint=qf_capi.QF_CLIP_ARCH_QWEN3
    )
    assert idxs4 == (8, 16, 24) and src4 == "default_qwen3_vl"
    raw4 = pc._build_clip_config_json("minimax", q3vl_3merger_tensors, qf_capi.QF_CLIP_ARCH_QWEN3, real_path=str(ckpt))
    assert raw4 is not None
    assert json.loads(raw4.decode("utf-8")) == {
        "rope_theta": 5000000.0,
        "vision_config": {"deepstack_visual_indexes": [8, 16, 24]},
    }

    # Tier 3 (wrapped.visual) overrides Tier 4 (e.g. Qwen3-VL 4B [5, 11, 17])!
    idxs3, src3 = pc._resolve_deepstack_visual_indexes(
        metadata={},
        real_path=str(ckpt),
        wrapped_indexes=[5, 11, 17],
        tensors=q3vl_3merger_tensors,
        arch_hint=qf_capi.QF_CLIP_ARCH_QWEN3,
    )
    assert idxs3 == (5, 11, 17) and src3 == "wrapped_visual"

    # Tier 2 (sibling config.json) beats Tier 3 and Tier 4!
    sib_cfg.write_text(json.dumps({"vision_config": {"deepstack_visual_indexes": [4, 10, 18]}}), encoding="utf-8")
    idxs2, src2 = pc._resolve_deepstack_visual_indexes(
        metadata={},
        real_path=str(ckpt),
        wrapped_indexes=[5, 11, 17],
        tensors=q3vl_3merger_tensors,
        arch_hint=qf_capi.QF_CLIP_ARCH_QWEN3,
    )
    assert idxs2 == (4, 10, 18) and src2 == "sibling_config"

    # Tier 1 (safetensors __metadata__) beats Tier 2, Tier 3, and Tier 4!
    meta1 = {"vision_config": json.dumps({"deepstack_visual_indexes": [2, 9, 20]})}
    idxs1, src1 = pc._resolve_deepstack_visual_indexes(
        metadata=meta1,
        real_path=str(ckpt),
        wrapped_indexes=[5, 11, 17],
        tensors=q3vl_3merger_tensors,
        arch_hint=qf_capi.QF_CLIP_ARCH_QWEN3,
    )
    assert idxs1 == (2, 9, 20) and src1 == "metadata"

    # Negative: malformed deepstack indexes rejected fail-closed!
    for bad in ([], [1, 2, 3, 4], [8, 8, 16], [16, 8, 24], [-1, 8, 16], [8, 16, 128], [True, 8, 16], "8,16,24"):
        assert pc._normalize_deepstack_indexes(bad) is None

    # Mutation M8 (probe_config): dropping tier-4 Qwen3-VL fallback omits vision_config on single-file Qwen3-VL!
    mut_res = _compile_mutated_fn(
        pc._resolve_deepstack_visual_indexes,
        'return lim.qwen3_vl_deepstack_indexes, "default_qwen3_vl"',
        'return None, ""',
    )
    sib_cfg.unlink()
    with pytest.raises(AssertionError):
        m_idxs, _m_src = mut_res(
            metadata={}, real_path=str(ckpt), tensors=q3vl_3merger_tensors, arch_hint=qf_capi.QF_CLIP_ARCH_QWEN3
        )
        assert m_idxs == (8, 16, 24)


def test_u22_u23_u24_hash95_three_state_warmup_gate_and_m8_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    from qf_internal.runtime_policy import cuda_warmup as cw

    monkeypatch.delenv("QF_NATIVE_VISION_TOWER", raising=False)
    monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

    # Exact 3-state separation:
    # (1) native is True -> "skip"
    assert cw.classify_torch_vision_warmup_action({"vision_tower_native_supported": True}) == "skip"
    # (2) requires_config is True + caller deepstack -> "skip"
    assert (
        cw.classify_torch_vision_warmup_action(
            {"vision_tower_native_supported": False, "vision_tower_requires_config": True},
            has_caller_deepstack_indexes=True,
        )
        == "skip"
    )
    # (3) requires_config is True WITHOUT caller deepstack -> "defer" (NOT "run"!)
    assert (
        cw.classify_torch_vision_warmup_action(
            {"vision_tower_native_supported": False, "vision_tower_requires_config": True},
            has_caller_deepstack_indexes=False,
        )
        == "defer"
    )
    # (4) explicit False and req_cfg is not True -> "run"
    assert cw.classify_torch_vision_warmup_action({"vision_tower_native_supported": False}) == "run"
    # (5) missing key (None / empty dict / old engine) -> "defer" (NEVER conflated with False!)
    assert cw.classify_torch_vision_warmup_action({}) == "defer"
    assert cw.classify_torch_vision_warmup_action(None) == "defer"
    assert cw.classify_torch_vision_warmup_action({"vision_tower_native_supported": None}) == "defer"

    # End-to-end schedule_async_torch_cuda_warmup respects 3-state gate:
    t_96 = SimpleNamespace(
        float16="fp16",
        float32="fp32",
        bfloat16="bf16",
        device=lambda k, i: (k, i),
        zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
        matmul=lambda a, b: a,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            is_current_stream_capturing=lambda: False,
            mem_get_info=lambda _d: (80 << 30, 96 << 30),
            get_device_capability=lambda _d: (12, 0),
            empty_cache=lambda: None,
        ),
    )
    try:
        assert cw.schedule_async_torch_cuda_warmup(0, t_96, vision_cap={"vision_tower_native_supported": True}) is False
        assert cw.schedule_async_torch_cuda_warmup(0, t_96, vision_cap={}) is False  # missing -> defer!
        assert cw.schedule_async_torch_cuda_warmup(0, t_96, vision_cap={"vision_tower_native_supported": False}) is True
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        # QF_NATIVE_VISION_TOWER=0 forces "run" even when #95 says native=True!
        monkeypatch.setenv("QF_NATIVE_VISION_TOWER", "0")
        assert cw.classify_torch_vision_warmup_action({"vision_tower_native_supported": True}) == "run"
        assert cw.schedule_async_torch_cuda_warmup(0, t_96, vision_cap={"vision_tower_native_supported": True}) is True
    finally:
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        monkeypatch.delenv("QF_NATIVE_VISION_TOWER", raising=False)

    # Mutation M8 (3-state): conflating missing key None with False turns missing-key defer test RED!
    mut_cls = _compile_mutated_fn(
        cw.classify_torch_vision_warmup_action,
        "if native is False and req_cfg is not True:",
        "if not native and req_cfg is not True:",
    )
    with pytest.raises(AssertionError):
        assert mut_cls({}) == "defer"


def test_u22_u23_native_vision_tower_adapter_encode_fallback_and_auth_no_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests native C++ Vision Tower in comfy_adapter:
    - Tier-3 wrapped.visual.deepstack_visual_indexes upgrades lazy cfg_snapshot BEFORE open
    - #95 native=True skips _BgVisionPrefetcher & schedule_async_torch_cuda_warmup
    - preprocess_embed sends exact V2 (200 B, is_host=1, int32 grid, K_req=3) with 0 PyTorch vision load
    - Vision cache hit on Run 2 skips 2nd native call
    - QF_ERR_UNSUPPORTED falls back cleanly to PyTorch + 1x lazy warmup
    - QF_ERR_AUTH and QF_ERR_BUSY raise immediately with 0 PyTorch fallback!
    """
    with _ensure_comfy_stubs():
        import qf_capi
        from qf_internal.clip import comfy_adapter as ca
        from qf_internal.clip import holder as hl
        from qf_internal.runtime_policy import _engine_facade as qfe

        monkeypatch.delenv("QF_NATIVE_VISION_TOWER", raising=False)
        monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)

        ckpt = _write_safetensors(
            tmp_path / "q3vl_test.safetensors",
            {
                "visual.patch_embed.proj.weight": ("BF16", [1152, 3, 2, 16, 16], b"\x00" * 64),
                "visual.deepstack_merger_list.0.norm.weight": ("BF16", [4], b"\x00" * 8),
                "visual.deepstack_merger_list.1.norm.weight": ("BF16", [4], b"\x00" * 8),
                "visual.deepstack_merger_list.2.norm.weight": ("BF16", [4], b"\x00" * 8),
            },
        )
        hdr_info = {
            "resolved_type": "minimax",
            "metadata": {},
            "tensors": {
                "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [8]},
                "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [4]},
                "visual.deepstack_merger_list.0.norm.weight": {"dtype": "BF16", "shape": [4]},
                "visual.deepstack_merger_list.1.norm.weight": {"dtype": "BF16", "shape": [4]},
                "visual.deepstack_merger_list.2.norm.weight": {"dtype": "BF16", "shape": [4]},
            },
        }

        class _FakeVisual(nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 16
                self.spatial_merge_size = 2
                self.temporal_patch_size = 2
                self.deepstack_visual_indexes = [5, 11, 17]
                self.deepstack_merger_list = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
                self.w = nn.Parameter(torch.empty(4, device="meta"), requires_grad=False)

        class _FakeWrapped(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_layers = 4
                self.dtype = torch.float32
                self.visual = _FakeVisual()
                self.py_pre_calls = 0

            def preprocess_embed(self, embed, device=None):
                self.py_pre_calls += 1
                return torch.full((4, 8), 9.0), {"grid": torch.tensor([[1, 4, 4]]), "deepstack": [torch.ones(4, 8)] * 3}

            def forward(self, *args, **kwargs):
                return torch.zeros(1, 4, 8), None

        def _build_fixture(encode_status: int, cap_dict: dict[str, object]):
            seen_v2: list[dict[str, object]] = []
            seen_create_cfg: list[bytes | None] = []
            wu_calls = [0]

            class _FakeLib:
                def qf_clip_create(self, _p, cfg_ptr, out_h):
                    seen_create_cfg.append(cfg_ptr._obj.config_json_utf8)
                    out_h._obj.value = 0x7001
                    return qf_capi.QF_OK

                def qf_clip_destroy(self, _h):
                    return None

                def qf_clip_get_stats(self, _h, buf, cap, out_len):
                    payload = json.dumps(
                        {
                            "vision_tower_native_supported": True,
                            "vision_spatial_merge_size": 2,
                            "vision_num_deepstack": 3,
                        }
                    ).encode("utf-8") + b"\x00"
                    out_len._obj.value = len(payload)
                    if buf and cap >= len(payload):
                        ctypes.memmove(buf, payload, len(payload))
                    return qf_capi.QF_OK

                def qf_clip_encode(self, _h, params_ptr):
                    v2 = ctypes.cast(params_ptr, ctypes.POINTER(qf_capi.QFClipEncodeParamsV2)).contents
                    grid_ptr = ctypes.cast(v2.vision_grid_thw_host, ctypes.POINTER(ctypes.c_int32))
                    grid_vals = [grid_ptr[i] for i in range(int(v2.num_vision_grids) * 3)]
                    seen_v2.append(
                        {
                            "struct_size": int(v2.base.struct_size),
                            "flags": int(v2.base.flags),
                            "count": int(v2.vision_patches_count),
                            "dtype": int(v2.vision_patches_dtype),
                            "is_host": int(v2.vision_patches_is_host),
                            "num_grids": int(v2.num_vision_grids),
                            "grid": grid_vals,
                            "num_ds": int(v2.vision_out_num_deepstack),
                            "vision_flags": int(v2.vision_flags),
                        }
                    )
                    if encode_status != qf_capi.QF_OK:
                        return encode_status
                    n_tok = (grid_vals[1] // 2) * (grid_vals[2] // 2) * grid_vals[0]
                    # Fill out_hidden with 3.0 and deepstack[k] with float(k+1)
                    out_arr = (ctypes.c_float * (n_tok * 8)).from_address(int(v2.base.out_hidden_dev))
                    for i in range(n_tok * 8):
                        out_arr[i] = 3.0
                    for k in range(int(v2.vision_out_num_deepstack)):
                        ds_addr = int(v2.vision_out_deepstack_dev[k])
                        ds_arr = (ctypes.c_float * (n_tok * 8)).from_address(ds_addr)
                        for i in range(n_tok * 8):
                            ds_arr[i] = float(k + 1)
                    return qf_capi.QF_OK

                def qf_clip_unload_vram(self, _h, out_f):
                    out_f._obj.value = 0
                    return qf_capi.QF_OK

                def qf_clip_resident_vram_bytes(self, _h, out_b):
                    out_b._obj.value = 0
                    return qf_capi.QF_OK

                def qf_last_error(self):
                    return b"fake_error_detail"

            info = qf_capi.QFClipInfo(
                struct_size=ctypes.sizeof(qf_capi.QFClipInfo),
                hidden_size=8,
                num_layers=4,
                act_dtype=qf_capi.QF_DTYPE_FP32,
                has_vision_tower=1,
                supports_current_sm=1,
                estimated_weight_bytes=1 << 30,
            )
            cfg_snap = {
                "attn_backend": "auto",
                "sparse_attn": "off",
                "enable_cuda_graph": "auto",
                "arch_hint": qf_capi.QF_CLIP_ARCH_QWEN3,
                "config_json_bytes": json.dumps(
                    {"rope_theta": 5000000.0, "vision_config": {"deepstack_visual_indexes": [8, 16, 24]}}
                ).encode("utf-8"),
                "vision_config": {"deepstack_visual_indexes": [8, 16, 24]},
                "deepstack_source": "default_qwen3_vl",
                "resolved_type": "minimax",
            }
            from qf_internal.clip import probe_config as _pc  # noqa: PLC0415

            holder = hl._FastClipHandleHolder(
                lib=_FakeLib(),
                clip_handle=None,
                info=info,
                device_id=0,
                unload_after_encode=False,
                attn_mode=qf_capi.QF_CLIP_ATTN_AUTO,
                sparse_mode=qf_capi.QF_CLIP_SPARSE_OFF,
                graph_mode=0,
                vram_budget_mb=0,
                real_path=str(ckpt),
                cfg_snapshot=cfg_snap,
                ckpt_stat4=_pc._clip_stat4_regular(str(ckpt)),
                lazy_open=True,
            )

            wrapped = _FakeWrapped()
            sub = SimpleNamespace(transformer=wrapped)

            class _FakeCondStage(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.qwen3vl = nn.Module()
                    self.qwen3vl.transformer = wrapped

            cond_stage = _FakeCondStage()
            fake_patcher = SimpleNamespace(
                model=cond_stage,
                load_device=torch.device("cpu"),
                offload_device=torch.device("cpu"),
                hook_mode=None,
            )
            fake_clip = SimpleNamespace(cond_stage_model=cond_stage, patcher=fake_patcher)

            with (
                mock.patch.object(qfe, "probe_checkpoint_capabilities_json", return_value=cap_dict),
                mock.patch.object(qfe, "schedule_async_torch_cuda_warmup", side_effect=lambda *_a, **_kw: wu_calls.__setitem__(0, wu_calls[0] + 1) or True),
                mock.patch.object(ca, "_find_clip_submodules", return_value=[cond_stage.qwen3vl]),
            ):
                ca._attach_fast_clip_adapters(
                    fake_clip,
                    holder,
                    aux_sd={},
                    torch_mod=torch,
                    real_path=str(ckpt),
                    hdr_info=hdr_info,
                    aux_dtype=torch.float32,
                )
            return fake_clip, holder, wrapped, seen_v2, seen_create_cfg, wu_calls

        # (1) Positive: #95 native=True -> 0 warmup, Tier-3 [5,11,17] injected BEFORE lazy open,
        #     preprocess_embed runs native V2 (200 B, is_host=1, K_req=3), 0 PyTorch preprocess calls!
        clip_ok, h_ok, w_ok, v2_ok, create_cfg_ok, wu_ok = _build_fixture(
            qf_capi.QF_OK, {"vision_tower_native_supported": True, "vision_tower_requires_config": False}
        )
        assert wu_ok[0] == 0, "#95 native=True MUST NOT schedule PyTorch CUDA warmup!"
        assert h_ok.clip_handle is None, "lazy handle must remain closed until first encode"
        assert h_ok._cfg_snapshot["vision_config"] == {"deepstack_visual_indexes": [5, 11, 17]}
        assert h_ok._cfg_snapshot["deepstack_source"] == "wrapped_visual"

        img = torch.full((1, 64, 64, 3), 0.75, dtype=torch.float32)
        with mock.patch.object(qfe, "_sync_native_auth_config"):
            merged, extra = clip_ok.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                {"type": "image", "data": img}, torch.device("cpu")
            )
            # Run 2 same image hits vision cache (0 extra native call)!
            merged2, extra2 = clip_ok.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                {"type": "image", "data": img}, torch.device("cpu")
            )
        assert w_ok.py_pre_calls == 0
        assert len(v2_ok) == 1
        assert v2_ok[0]["struct_size"] == 200
        assert v2_ok[0]["flags"] == qf_capi.QF_CLIP_FLAG_VISION_ENCODE
        assert v2_ok[0]["is_host"] == 1
        assert v2_ok[0]["num_grids"] == 1
        assert v2_ok[0]["grid"] == [1, 4, 4]
        assert v2_ok[0]["count"] == 16
        assert v2_ok[0]["num_ds"] == 3
        assert tuple(merged.shape) == (4, 8) and float(merged.mean().item()) == pytest.approx(3.0)
        assert len(extra["deepstack"]) == 3
        assert float(extra["deepstack"][0].mean().item()) == pytest.approx(1.0)
        assert float(extra["deepstack"][2].mean().item()) == pytest.approx(3.0)
        assert torch.equal(merged, merged2)
        assert len(create_cfg_ok) == 1 and json.loads(create_cfg_ok[0].decode("utf-8"))["vision_config"] == {
            "deepstack_visual_indexes": [5, 11, 17]
        }
        h_ok.close()

        # (2) Negative: QF_ERR_UNSUPPORTED -> transparent PyTorch fallback + 1x lazy warmup!
        clip_u, h_u, w_u, v2_u, _cc_u, wu_u = _build_fixture(
            qf_capi.QF_ERR_UNSUPPORTED, {}  # missing #95 -> defer!
        )
        assert wu_u[0] == 0, "missing #95 key must defer warmup (NOT run eagerly!)"
        with (
            mock.patch.object(qfe, "_sync_native_auth_config"),
            mock.patch.object(qfe, "schedule_async_torch_cuda_warmup", side_effect=lambda *_a, **_kw: wu_u.__setitem__(0, wu_u[0] + 1) or True),
            mock.patch.object(ca, "_read_small_aux_tensors", return_value=({}, {})),
        ):
            m_fb, _e_fb = clip_u.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                {"type": "image", "data": img}, torch.device("cpu")
            )
            # 2nd image with different data goes straight to PyTorch without retrying native!
            m_fb2, _ = clip_u.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                {"type": "image", "data": img * 0.5}, torch.device("cpu")
            )
        assert len(v2_u) == 1
        assert w_u.py_pre_calls == 2
        assert wu_u[0] == 1, "runtime QF_ERR_UNSUPPORTED must trigger 1x lazy PyTorch warmup"
        assert float(m_fb.mean().item()) == pytest.approx(9.0)
        assert float(m_fb2.mean().item()) == pytest.approx(9.0)
        h_u.close()

        # (3) Negative security: QF_ERR_AUTH and QF_ERR_BUSY MUST raise immediately with 0 PyTorch fallback!
        for err_st in (qf_capi.QF_ERR_AUTH, qf_capi.QF_ERR_BUSY):
            clip_e, h_e, w_e, _v2_e, _cc_e, _wu_e = _build_fixture(
                err_st, {"vision_tower_native_supported": True}
            )
            with mock.patch.object(qfe, "_sync_native_auth_config"):
                with pytest.raises(RuntimeError):
                    clip_e.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                        {"type": "image", "data": img}, torch.device("cpu")
                    )
            assert w_e.py_pre_calls == 0, f"status {err_st} MUST NOT fall back to PyTorch!"
            h_e.close()


# ── U27 / U28 (M10): Phase 1 Preload Coordination Helpers & Stage-1 Step-2 Upscaler Preload ──


def test_u27_u28_phase1_preload_helpers_reconcile_isolation_and_m10_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qf_internal.introspection import telemetry as tel
    from qf_internal.runtime_policy import cuda_warmup as cw

    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
    monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    # 1. fast_estimate_cold_bytes_from_weights_path: 1.15 * st_size; missing/empty/dir -> None
    f_ok = tmp_path / "model.safetensors"
    with open(f_ok, "wb") as fh:
        fh.truncate(10 << 30)
    assert cw.fast_estimate_cold_bytes_from_weights_path(str(f_ok)) == int(round((10 << 30) * 1.15))
    assert cw.fast_estimate_cold_bytes_from_weights_path(None) is None
    assert cw.fast_estimate_cold_bytes_from_weights_path(str(tmp_path / "missing.safetensors")) is None
    assert cw.fast_estimate_cold_bytes_from_weights_path(str(tmp_path)) is None
    f_empty = tmp_path / "empty.safetensors"
    f_empty.write_bytes(b"")
    assert cw.fast_estimate_cold_bytes_from_weights_path(str(f_empty)) is None

    # 2. bg_preload_env_disabled honors BOTH QF_ASYNC_PRELOAD and per-component env vars!
    assert cw.bg_preload_env_disabled(component="dit") is False
    assert cw.bg_preload_env_disabled(component="upscaler") is False
    monkeypatch.setenv("QF_ASYNC_PRELOAD", "0")
    assert cw.bg_preload_env_disabled(component="dit") is True
    assert cw.bg_preload_env_disabled(component="upscaler") is True
    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
    monkeypatch.setenv("QF_BG_UPSCALER_PRELOAD", "maybe")
    assert cw.bg_preload_env_disabled(component="upscaler") is True
    assert cw.bg_preload_env_disabled(component="dit") is False
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)

    # 3. Cross-key error isolation via api_key_isolation_hash + bg_preload_should_re_raise_error!
    assert cw.api_key_isolation_hash(None) == ""
    h_a = cw.api_key_isolation_hash("key_alpha")
    h_b = cw.api_key_isolation_hash("key_beta")
    assert len(h_a) == 64 and h_a != h_b
    flight_auth_err = {"error": RuntimeError("QF_ERR_AUTH"), "error_epoch": 3, "api_key_hash": h_a}
    assert cw.bg_preload_should_re_raise_error(flight_auth_err, consumer_api_key="key_alpha", current_session_epoch=3) is True
    assert cw.bg_preload_should_re_raise_error(flight_auth_err, consumer_api_key="key_beta", current_session_epoch=3) is False
    assert cw.bg_preload_should_re_raise_error(flight_auth_err, consumer_api_key=None, current_session_epoch=3) is False
    assert cw.bg_preload_should_re_raise_error(flight_auth_err, consumer_api_key="key_alpha", current_session_epoch=4) is False

    # 4. Atomic reservation reconciliation excludes own prior reserve (M10)!
    #    48G GPU, 44G free (live_used=4G): alpha*48G = 42.24G.
    #    Flight reserved fast_est=22G; exact_cold=20G; enc_reserve=10G:
    #    Excluding own 22G -> 4+20+10=34G <= 42.24G -> True!
    #    Double-counting own 22G -> 4+22+20+10=56G > 42.24G -> False (M10 RED)!
    monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (44 << 30, 48 << 30))
    monkeypatch.setattr(
        tel,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
    )
    res_map = {0: 22 << 30}
    fl = {"reserved_bytes": 22 << 30}
    assert cw.reconcile_bg_preload_reservation_locked(
        res_map, fl, exact_cold_bytes=20 << 30, dev_id=0, enc_reserve_bytes=10 << 30
    ) is True
    assert fl["reserved_bytes"] == (20 << 30) and res_map[0] == (20 << 30)

    mut_rec = _compile_mutated_fn(
        cw.reconcile_bg_preload_reservation_locked,
        "other_reserved = max(0, cur_total - prior_res)",
        "other_reserved = cur_total",
    )
    res_map_m = {0: 22 << 30}
    fl_m = {"reserved_bytes": 22 << 30}
    with pytest.raises(AssertionError):
        assert mut_rec(res_map_m, fl_m, exact_cold_bytes=20 << 30, dev_id=0, enc_reserve_bytes=10 << 30) is True

    # 5. Fast sealed safetensors header detector (0 C-API / 0 HTTP calls)
    unsealed_p = _write_safetensors(tmp_path / "plain.safetensors", {"w": ("BF16", [4], b"\x00" * 8)}, metadata={"fmt": "plain"})
    assert cw.is_sealed_safetensors_header_fast(unsealed_p) is False
    sealed_p = _write_safetensors(
        tmp_path / "sealed.safetensors",
        {"__qf_opaque_slab__": ("U8", [32], b"\x00" * 32)},
        metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "minimax_h3_vae"},
    )
    assert cw.is_sealed_safetensors_header_fast(sealed_p) is True
    assert cw.is_sealed_safetensors_header_fast(tmp_path / "nonexistent.safetensors") is False


def test_u27_u28_stage1_upscaler_step2_gating_epoch_discard_and_m10_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qf_h3_progressive_sampler as prog
    from qf_internal.introspection import telemetry as tel
    from qf_internal.runtime_policy import _engine_facade as qfe
    from qf_internal.runtime_policy import cuda_warmup as cw
    from qf_internal.vsr import h3_upscaler as h3u

    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    t_nocap = SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, is_current_stream_capturing=lambda: False)
    )
    t_cap = SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: True, is_current_stream_capturing=lambda: True)
    )

    # Graph mode ("auto" / "on"): blocks Step 0 & Step 1 (capture window!) and total_steps < 4; admits step>=2, total>=4!
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=0, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=1, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=3, graph_mode="auto", torch_mod=t_nocap) is False
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is True
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_cap) is False

    # Stream-capture exception fails closed -> blocks preload; zero nonexistent #97 graph_capturing reads!
    t_cap_err = SimpleNamespace(
        cuda=SimpleNamespace(
            is_initialized=lambda: True,
            is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("cuda cap probe err")),
        )
    )
    assert prog.should_trigger_stage1_upscaler_preload(
        step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_cap_err
    ) is False
    prog_src = (_REPO_ROOT / "qf_h3_progressive_sampler.py").read_text(encoding="utf-8")
    assert '"graph_capturing"' not in prog_src
    assert '"cuda_graph_capturing"' not in prog_src

    # Non-graph mode ("off"): blocks Step 0, triggers at Step 1!
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=0, total_steps=2, graph_mode="off", torch_mod=t_nocap) is False
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=1, total_steps=2, graph_mode="off", torch_mod=t_nocap) is True

    # Env kill switches
    monkeypatch.setenv("QF_BG_UPSCALER_PRELOAD", "0")
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
    monkeypatch.setenv("QF_ASYNC_PRELOAD", "0")
    assert prog.should_trigger_stage1_upscaler_preload(step_idx=2, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False
    monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)

    # Mutation M10 (Step-1 capture window): triggering at step_idx >= 1 under graph mode MUST turn RED!
    mut_trig = _compile_mutated_fn(
        prog.should_trigger_stage1_upscaler_preload,
        "return int(total_steps) >= 4 and int(step_idx) >= 2",
        "return int(total_steps) >= 4 and int(step_idx) >= 1",
    )
    with pytest.raises(AssertionError):
        assert mut_trig(step_idx=1, total_steps=4, graph_mode="auto", torch_mod=t_nocap) is False

    # Background upscaler preload + unload-epoch late-result discard!
    ckpt_up = tmp_path / "upscaler.safetensors"
    ckpt_up.write_bytes(b"u" * 64)
    monkeypatch.setattr(
        tel,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
    )
    # 24G low-VRAM rejected (0 threads spawned)
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(20 << 30, 24 << 30)):
        assert h3u.start_bg_upscaler_preload(str(ckpt_up), dev_id=0, qfe_mod=qfe, torch_mod=torch) is False

    # 96G admitted; unload epoch mid-create forces late-result discard with invalidate=True!
    entered = threading.Event()
    release = threading.Event()
    released_calls: list[tuple[object, bool]] = []
    fake_entry = SimpleNamespace(tag="up_late")

    def _slow_borrow():
        entered.set()
        release.wait(timeout=5.0)
        return fake_entry

    with (
        mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(80 << 30, 96 << 30)),
        mock.patch.object(h3u, "_release_native_upscaler", side_effect=lambda e, *, invalidate=False, poison=False: released_calls.append((e, bool(invalidate)))),
    ):
        assert h3u.start_bg_upscaler_preload(
            str(ckpt_up), dev_id=0, qfe_mod=qfe, torch_mod=torch, _borrow_fn=_slow_borrow
        ) is True
        assert entered.wait(timeout=5.0)
        # Unload bumps epoch while create is blocked -> cancel joins after release -> late result invalidated!
        t_c = threading.Thread(target=lambda: h3u.cancel_bg_upscaler_preload(device_id=0, wait=True, timeout_s=5.0))
        t_c.start()
        time.sleep(0.03)
        release.set()
        t_c.join(timeout=5.0)
    assert released_calls == [(fake_entry, True)], f"late preload result must be invalidated on epoch bump, got {released_calls}"


# ── U30 / M12: Continuous Proportional Co-Residency, 32G (12,0)/(0,12)/(0,0), WDDM DXGI, 0 GB Cliffs ──


def test_u30_m12_continuous_co_residency_32g_counterexample_wddm_dxgi_and_zero_gb_cliffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qf_internal.introspection import telemetry as tel
    from qf_internal.runtime_policy import _engine_facade as qfe
    from qf_internal.runtime_policy import cuda_warmup as cw
    from qf_internal.vsr import h3_upscaler as h3u

    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)
    healthy_ram = {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30}
    monkeypatch.setattr(tel, "_read_host_ram_readonly", lambda: healthy_ram)

    # 1. Standalone 700 MiB upscaler (unknown_next_stage=True):
    #    6G..24G MUST return False; 32G/48G/96G idle MUST return True!
    cand_700 = 700 << 20
    for tier_g in (6, 8, 12, 16, 20, 24):
        free_b = int(tier_g * 0.9 * (1 << 30))
        t_stub = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d, fb=free_b, tg=tier_g: (fb, tg << 30)))
        assert cw.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_stub) is False, f"{tier_g}G must reject"
    for tier_g in (32, 48, 96):
        free_b = int(tier_g * 0.875 * (1 << 30))
        t_stub = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d, fb=free_b, tg=tier_g: (fb, tg << 30)))
        assert cw.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_stub) is True, f"{tier_g}G idle must admit"

    # 2. Exact U30 / M12 valid counterexample: total=32G, free=28G, cand=700 MiB, unknown_next_stage=True:
    #    (known=12G, pending=0) -> False; (known=0, pending=12G) -> False; (known=0, pending=0) -> True!
    t_32 = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (28 << 30, 32 << 30)))
    assert cw.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=12 << 30, pending_inflight_reserve_bytes=0,
        unknown_next_stage=True, torch_mod=t_32
    ) is False
    assert cw.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=12 << 30,
        unknown_next_stage=True, torch_mod=t_32
    ) is False
    assert cw.can_admit_co_residency(
        0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=0,
        unknown_next_stage=True, torch_mod=t_32
    ) is True

    # Mutation M12 (a) & (b): dropping known_active OR pending_inflight flips (12G,0) / (0,12G) to True (RED)!
    mut_known = _compile_mutated_fn(
        cw.can_admit_co_residency,
        "known_active = max(0, int(known_active_reserve_bytes or 0))",
        "known_active = 0",
    )
    with pytest.raises(AssertionError):
        assert mut_known(
            0, candidate_bytes=cand_700, known_active_reserve_bytes=12 << 30, pending_inflight_reserve_bytes=0,
            unknown_next_stage=True, torch_mod=t_32
        ) is False

    mut_pend = _compile_mutated_fn(
        cw.can_admit_co_residency,
        "pending_inflight = max(0, int(pending_inflight_reserve_bytes or 0))",
        "pending_inflight = 0",
    )
    with pytest.raises(AssertionError):
        assert mut_pend(
            0, candidate_bytes=cand_700, known_active_reserve_bytes=0, pending_inflight_reserve_bytes=12 << 30,
            unknown_next_stage=True, torch_mod=t_32
        ) is False

    # 3. WDDM DXGI alignment: min(cuda_free=28G, dxgi_dedicated_avail=8G) -> eff_free=8G -> False!
    monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
    with (
        mock.patch.object(tel, "has_vram_telemetry_capi", return_value=True),
        mock.patch.object(
            tel,
            "get_vram_telemetry",
            return_value={"devices": [{"device_id": 0, "dxgi_dedicated_avail_bytes": 8 << 30, "is_wddm": True}]},
        ),
    ):
        eff_f, eff_t = cw.query_effective_cuda_vram(0, t_32)
        assert eff_f == (8 << 30) and eff_t == (32 << 30)
        assert cw.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_32) is False

        # Mutation M12 (c): ignoring DXGI cap flips WDDM 8G dedicated avail to True (RED)!
        mut_dxgi = _compile_mutated_fn(
            cw.query_effective_cuda_vram,
            "if dxgi_cap is not None:\n        phys_free_b = min(phys_free_b, dxgi_cap)",
            "if False:\n        pass",
        )
        with mock.patch.object(cw, "query_effective_cuda_vram", mut_dxgi):
            with pytest.raises(AssertionError):
                assert cw.can_admit_co_residency(0, candidate_bytes=cand_700, unknown_next_stage=True, torch_mod=t_32) is False
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)

    # 4. h3_upscaler reads working_set_floor_bytes (not legacy working_set_bytes)
    eng_wsf = SimpleNamespace(
        vram_budget_bytes=0,
        capacity_bytes=12 << 30,
        resident_vram_bytes=lambda non_blocking=True: 12 << 30,
        cold_vram_need_bytes=lambda: SimpleNamespace(bytes=12 << 30, working_set_floor_bytes=20 << 30),
    )
    p_wsf = SimpleNamespace(model=SimpleNamespace(_qf=eng_wsf, _qf_peak_activation_bytes=0))
    # 48G total, 22G free (live_used=26G): 26 + 20 = 46G > 0.88*48G (42.24G) -> False (proves working_set_floor_bytes read!)
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(22 << 30, 48 << 30)):
        assert h3u.should_keep_upscaler_resident(dev_id=0, keep_patchers=(p_wsf,), qfe_mod=qfe) is False

    # 5. Static 0-GB-cliff check across Track B1+B2 ComfyUI policy modules!
    assert not hasattr(cw, "large_vram_policy_limits")
    assert not hasattr(qfe, "large_vram_policy_limits")
    for rel in (
        "qf_internal/runtime_policy/cuda_warmup.py",
        "qf_internal/clip/comfy_adapter.py",
        "qf_internal/vsr/h3_upscaler.py",
    ):
        src_text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        for forbidden in ("30 << 30", "26 << 30", "48 << 30", "32 << 30", "16 << 30", "large_vram_policy_limits"):
            assert forbidden not in src_text, f"hardcoded GB cliff {forbidden!r} leaked in {rel}"


def test_phase2_u25_u26_sealed_vae_defer_auth_error_propagation_and_m9_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U25/U26 + M9: Phase 2 sealed VAE cold deferral, fatal/auth error propagation (0 duplicate estimate), & M9 mutations."""
    with _ensure_comfy_stubs():
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.vae import fast_vae_comfy as fvc_comfy
        from qf_internal.vae import h3_audio_vae as h3a
        from qf_internal.vae import h3_image_vae as h3i

        sealed_p = _write_safetensors(
            tmp_path / "phase2_sealed_vae.safetensors",
            {"__qf_opaque_slab__": ("U8", [32], b"\x00" * 32)},
            metadata={"quantfunc_metadata_kv": "1", "quantfunc_model_id": "minimax_h3_vae"},
        )
        plain_p = _write_safetensors(
            tmp_path / "phase2_plain_vae.safetensors",
            {"decoder.conv_in.weight": ("BF16", [4], b"\x00" * 8)},
            metadata={"fmt": "plain"},
        )
        if h3a._VAE_ESTIMATE_CACHE is not None:
            h3a._VAE_ESTIMATE_CACHE.clear()

        est_calls = [0]

        def _fake_est(_lib, _params, **_kw):
            est_calls[0] += 1
            return qfe.ColdNeed(512 << 20, None, 256 << 20, 128 << 20, 0)

        fake_lib = SimpleNamespace(qf_vae_estimate_vram=lambda *_a: 0)
        monkeypatch.setattr(qfe, "has_native_vae_api", lambda _l: True)
        monkeypatch.setattr(qfe, "make_vae_create_params", lambda **_kw: SimpleNamespace())
        monkeypatch.setattr(qfe, "estimate_vae_vram", _fake_est)

        # 1. Cold sealed VAE skips network/C-API estimate when allow_network_estimate=False; plain VAE still estimates!
        h_sealed = h3i.QFLazyVaeEngine(
            lib=fake_lib, weights_path=str(sealed_p), device_id=0, create_cfg={}, is_audio=False
        )
        cold_s = h_sealed.cold_vram_need_bytes(allow_network_estimate=False)
        assert cold_s.bytes is None and est_calls[0] == 0

        h_plain = h3i.QFLazyVaeEngine(
            lib=fake_lib, weights_path=str(plain_p), device_id=0, create_cfg={}, is_audio=False
        )
        cold_p = h_plain.cold_vram_need_bytes(allow_network_estimate=False)
        assert cold_p.bytes == (512 << 20) and est_calls[0] == 1

        # 2. h3_image_vae.py, fast_vae_comfy.py, AND fast_vae_core.py pass allow_network_estimate=False
        from qf_internal.vae import fast_vae_core as fvc_core

        h3i_src = (_REPO_ROOT / "qf_internal" / "vae" / "h3_image_vae.py").read_text(encoding="utf-8")
        fvc_src = (_REPO_ROOT / "qf_internal" / "vae" / "fast_vae_comfy.py").read_text(encoding="utf-8")
        fvc_core_src = (_REPO_ROOT / "qf_internal" / "vae" / "fast_vae_core.py").read_text(encoding="utf-8")
        assert h3i_src.count("allow_network_estimate=False") >= 2
        assert "allow_network_estimate=False" in fvc_src
        assert fvc_core_src.count("allow_network_estimate=False") >= 2
        assert fvc_comfy is not None

        # Behavioral verification on fast_vae_core._QuantFuncFastVaeModel:
        # both memory_required() and _stage_vram_needed_bytes() pass allow_network_estimate=False (0 sealed estimates!)
        fvm = fvc_core._QuantFuncFastVaeModel.__new__(fvc_core._QuantFuncFastVaeModel)
        fvm._qf = h_sealed
        fvm._qf_cold_fallback_bytes = 256 << 20
        fvm._qf_patchers = ()
        fvm.compute_dtype = torch.float16
        fvm.family = "flux_2d"
        fvm.spatial_downscale_ratio = 8
        fvm.temporal_downscale_ratio = 1
        est_before_fvc = est_calls[0]
        assert fvm.memory_required((1, 16, 32, 32)) == (256 << 20)
        assert fvm._stage_vram_needed_bytes((1, 16, 32, 32), torch.device("cpu"), is_encode=False) > 0
        assert est_calls[0] == est_before_fvc, "fast_vae_core must NOT trigger network estimate for sealed cold VAE"
        # Legacy zero-arg cold_vram_need_bytes stub still works cleanly via TypeError fallback
        fvm._qf = SimpleNamespace(
            capacity_bytes=0,
            vram_budget_bytes=0,
            resident_vram_bytes=lambda: 0,
            cold_vram_need_bytes=lambda: qfe.ColdNeed(512 << 20, None, 256 << 20, 64 << 20, 0),
        )
        assert fvm.memory_required((1, 16, 32, 32)) == (64 << 20)
        assert fvm._stage_vram_needed_bytes((1, 16, 32, 32), torch.device("cpu"), is_encode=False) > 0

        # 3. _estimate_vae_vram_cached propagates _AuthRuntimeError and fatal RuntimeError directly (0 ColdNeed(None) fallback!)
        auth_calls = [0]

        def _raise_auth(_lib, _params, **_kw):
            auth_calls[0] += 1
            raise qfe._AuthRuntimeError("QF_ERR_AUTH: expired key")

        monkeypatch.setattr(qfe, "estimate_vae_vram", _raise_auth)
        if h3a._VAE_ESTIMATE_CACHE is not None:
            h3a._VAE_ESTIMATE_CACHE.clear()
        with pytest.raises(qfe._AuthRuntimeError, match="QF_ERR_AUTH"):
            h3i._estimate_vae_vram_cached(fake_lib, str(sealed_p), 0, {}, is_audio=False)
        assert auth_calls[0] == 1

        # Inside ensure(), auth error fails fast BEFORE QFVaeEngineHandle.create() -> strictly 1 estimate call (0 duplicate!)
        create_calls = [0]
        monkeypatch.setattr(
            qfe.QFVaeEngineHandle,
            "create",
            classmethod(lambda cls, *_a, **_kw: create_calls.__setitem__(0, create_calls[0] + 1)),
        )
        auth_calls[0] = 0
        with pytest.raises(qfe._AuthRuntimeError, match="QF_ERR_AUTH"):
            h_sealed.ensure()
        assert auth_calls[0] == 1 and create_calls[0] == 0

        # Fatal RuntimeError also propagates directly
        monkeypatch.setattr(
            qfe,
            "estimate_vae_vram",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("fatal engine state")),
        )
        with pytest.raises(RuntimeError, match="fatal engine state"):
            h3i._estimate_vae_vram_cached(fake_lib, str(sealed_p), 0, {}, is_audio=False)

        # 4. Mutation M9 (a): swallowing _AuthRuntimeError back into ColdNeed(None) turns propagation assertion RED!
        mut_est = _compile_mutated_fn(
            h3i._estimate_vae_vram_cached,
            "except _fatal_types:\n        raise",
            "except ():\n        raise",
        )
        monkeypatch.setattr(qfe, "estimate_vae_vram", _raise_auth)
        with pytest.raises(pytest.fail.Exception):
            with pytest.raises(qfe._AuthRuntimeError):
                mut_est(fake_lib, str(sealed_p), 0, {}, is_audio=False)

        # 5. Mutation M9 (b): disabling sealed fast check in cold_vram_need_bytes triggers estimate on cold sealed load (RED)!
        monkeypatch.setattr(qfe, "estimate_vae_vram", _fake_est)
        est_calls[0] = 0
        mut_cold = _compile_mutated_fn(
            h3i.QFLazyVaeEngine.cold_vram_need_bytes,
            "if not allow_network_estimate:",
            "if False:",
        )
        with pytest.raises(AssertionError):
            c_mut = mut_cold(h_sealed, allow_network_estimate=False)
            assert c_mut.bytes is None and est_calls[0] == 0


def test_phase2_u27_u28_lazy_engine_zero_main_est_reconcile_key_isolation_and_m10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U27/U28 + M10: Phase 2 QFLazyEngine zero main-thread _estimate_cold, worker reconcile abort, key isolation, QF_ASYNC_PRELOAD."""
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (44 << 30, 48 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )

        wp = tmp_path / "phase2_dit10.safetensors"
        with open(wp, "wb") as fh:
            fh.truncate(10 << 30)

        # 1. Main-thread start_bg_preload() makes ZERO _estimate_cold() calls; explicit api_key IS admitted!
        est_calls = [0]
        started_threads: list[threading.Thread] = []
        orig_start = threading.Thread.start

        def _capture_start(th_self):
            if getattr(th_self, "name", "") == "qf-bg-dit-preload":
                started_threads.append(th_self)
                # Main-thread admission has finished; _estimate_cold must NOT have run on main thread!
                assert est_calls[0] == 0, "main-thread start_bg_preload must never call _estimate_cold()"
            return orig_start(th_self)

        eng_key = le.QFLazyEngine(
            lambda: (SimpleNamespace(xfm=1, lib=None, capacity_bytes=10 << 30), ("ck", "k1")),
            api_key="paid_key_alpha",
            estimate_cold=lambda: (est_calls.__setitem__(0, est_calls[0] + 1), SimpleNamespace(bytes=10 << 30))[1],
            recipe_key=("p2_r4o", "zero_main_est"),
            device_id=0,
            weights_path=str(wp),
        )
        with mock.patch.object(threading.Thread, "start", _capture_start):
            assert eng_key.start_bg_preload() is True
        assert len(started_threads) == 1
        started_threads[0].join(timeout=5.0)
        assert est_calls[0] == 1
        assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) == 0
        eng_key.cancel_bg_preload(wait=True)
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        # 2. Worker aborts safely with 0 _factory() calls & 0 leaked reservation when exact_cold fails reconcile!
        fac_aborted = [0]
        eng_reconcile_fail = le.QFLazyEngine(
            lambda: (fac_aborted.__setitem__(0, fac_aborted[0] + 1), (None, None))[1],
            api_key="paid_key_alpha",
            estimate_cold=lambda: SimpleNamespace(bytes=45 << 30),  # 4G+45G=49G > 0.88*48G -> reconcile False!
            recipe_key=("p2_r4o", "reconcile_abort"),
            device_id=0,
            weights_path=str(wp),
        )
        assert eng_reconcile_fail.start_bg_preload() is True
        fl_rec = eng_reconcile_fail._preload_flight
        assert fl_rec is not None and fl_rec["done_ev"].wait(timeout=5.0)
        fl_rec["thread"].join(timeout=5.0)
        assert fac_aborted[0] == 0
        assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) == 0

        # 3. Cross-consumer api_key error isolation in real QFLazyEngine.ensure()!
        auth_err = RuntimeError("QF_ERR_AUTH: alpha key invalid")
        shared_flight = {
            "fkey": ("p2_r4o", "shared_err"),
            "dev_id": 0,
            "reserved_bytes": 0,
            "api_key_hash": cw.api_key_isolation_hash("key_alpha"),
            "cancel_ev": threading.Event(),
            "done_ev": threading.Event(),
            "start_done": threading.Event(),
            "started": True,
            "thread": None,
            "result": None,
            "adopted": False,
            "owner": lambda: None,
            "error": auth_err,
            "error_epoch": le._session_key_epoch(),
            "settled": True,
            "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH,
        }
        shared_flight["done_ev"].set()
        shared_flight["start_done"].set()

        # Same consumer key_alpha -> re-raises bg error without invoking _factory()
        alpha_fac = [0]
        eng_alpha = le.QFLazyEngine(
            lambda: (alpha_fac.__setitem__(0, alpha_fac[0] + 1), (SimpleNamespace(xfm=1), "ck"))[1],
            api_key="key_alpha",
            device_id=0,
            weights_path=str(wp),
        )
        eng_alpha._preload_flight = shared_flight
        with pytest.raises(RuntimeError, match="QF_ERR_AUTH: alpha key invalid"):
            eng_alpha.ensure()
        assert alpha_fac[0] == 0

        # Different consumer key_beta -> does NOT re-raise key_alpha's error; runs own _factory() cleanly!
        beta_fac = [0]
        beta_applied_keys: list[str] = []

        class _BetaReal(le.qfe.QFEngineHandle):
            def __init__(self):
                self.xfm = ctypes.c_void_p(0x2222)
                self.lib = None
                self.capacity_bytes = 10 << 30
                self.host_weight_bytes = 10 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"

            def set_api_key(self, api_key):
                beta_applied_keys.append(str(api_key))
                self.applied_api_key = api_key

        beta_real = _BetaReal()
        eng_beta = le.QFLazyEngine(
            lambda: (beta_fac.__setitem__(0, beta_fac[0] + 1), (beta_real, "ck_beta"))[1],
            api_key="key_beta",
            device_id=0,
            weights_path=str(wp),
        )
        eng_beta._preload_flight = shared_flight
        assert eng_beta.ensure() is beta_real
        assert beta_fac[0] == 1 and beta_applied_keys == ["key_beta"]

        # 4. QF_ASYNC_PRELOAD=0 disables start_bg_preload() globally
        monkeypatch.setenv("QF_ASYNC_PRELOAD", "0")
        eng_dis = le.QFLazyEngine(
            lambda: (None, None),
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("p2_r4o", "env_off"),
            device_id=0,
            weights_path=str(wp),
        )
        assert eng_dis.start_bg_preload() is False
        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)

        # 5. Mutation M10: restoring `if self._api_key is not None: return False, 0` blocks paid preload (RED)!
        mut_can = _compile_mutated_fn(
            le.QFLazyEngine._can_start_bg_preload,
            "if self._is_multi_gpu or self._destroyed or self._real is not None:",
            "if self._is_multi_gpu or self._destroyed or self._real is not None or self._api_key is not None:",
        )
        eng_paid_m = le.QFLazyEngine(
            lambda: (None, None),
            api_key="paid_key_m10",
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("p2_r4o", "m10"),
            device_id=0,
            weights_path=str(wp),
        )
        assert eng_paid_m._can_start_bg_preload()[0] is True
        with pytest.raises(AssertionError):
            assert mut_can(eng_paid_m)[0] is True


def test_phase2_node_load_clip_deepstack_plumb_and_cfg_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seat A DEFECT #2(d): Behavioral QuantFuncFastCLIP.load_clip test verifying deepstack_visual_indexes -> config_json_utf8 & cfg_snapshot."""
    with _ensure_comfy_stubs():
        import qf_capi
        from qf_internal.clip import node as clip_node
        from qf_internal.clip import probe_config as pc
        from qf_internal.runtime_policy import _engine_facade as qfe

        # Build a minimal quantized Qwen3-VL safetensors checkpoint with q_norm + 3 deepstack mergers
        tensors_q3vl = {
            "model.embed_tokens.weight": ("BF16", [16, 64], b"\x00" * (16 * 64 * 2)),
            "model.layers.0.self_attn.q_proj.qweight": ("I32", [8, 8], b"\x00" * (8 * 8 * 4)),
            "model.layers.0.self_attn.q_proj.scales": ("BF16", [8, 1], b"\x00" * (8 * 2)),
            "model.layers.0.self_attn.q_norm.weight": ("BF16", [16], b"\x00" * (16 * 2)),
            "visual.patch_embed.proj.weight": ("BF16", [64, 3, 2, 16, 16], b"\x00" * 64),
            "visual.blocks.0.attn.qkv.weight": ("BF16", [192, 64], b"\x00" * 64),
            "visual.deepstack_merger_list.0.linear_fc1.weight": ("BF16", [64, 64], b"\x00" * 64),
            "visual.deepstack_merger_list.1.linear_fc1.weight": ("BF16", [64, 64], b"\x00" * 64),
            "visual.deepstack_merger_list.2.linear_fc1.weight": ("BF16", [64, 64], b"\x00" * 64),
        }
        ckpt_default = _write_safetensors(
            tmp_path / "qwen3_vl_node_default.safetensors", tensors_q3vl, metadata={"format": "pt"}
        )

        captured_cfgs: list[dict[str, object]] = []
        captured_holders: list[object] = []

        def _fake_probe(_path_b, cfg_ptr, info_ptr):
            cfg_obj = cfg_ptr._obj
            raw_json = cfg_obj.config_json_utf8.decode("utf-8") if cfg_obj.config_json_utf8 else "{}"
            captured_cfgs.append(json.loads(raw_json))
            info = info_ptr._obj
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.weight_fmt = qf_capi.QF_CLIP_FMT_INT8_CONVROT
            info.hidden_size = 64
            info.num_layers = 1
            info.num_q_heads = 4
            info.num_kv_heads = 2
            info.head_dim = 16
            info.vocab_size = 16
            info.act_dtype = qf_capi.QF_DTYPE_BF16
            info.has_vision_tower = 1
            info.supports_current_sm = 1
            info.estimated_weight_bytes = 128 << 20
            return qf_capi.QF_OK

        fake_lib = SimpleNamespace(qf_clip_probe=_fake_probe, qf_last_error=lambda: b"")
        fp_stub = SimpleNamespace(
            get_full_path_or_raise=lambda _folder, name: str(tmp_path / name),
            get_folder_paths=lambda _folder: [],
        )

        def _fake_builder(*, real_path, hdr_info, holder, embedding_directory, device_id):
            captured_holders.append(holder)
            return SimpleNamespace(holder=holder, real_path=real_path)

        monkeypatch.setattr(qfe, "has_native_clip_api", lambda _l: True)
        monkeypatch.setattr(qfe, "_sync_native_auth_config", lambda *_a, **_kw: True)
        monkeypatch.setattr(pc, "_resolve_effective_clip_attn_backend", lambda attn, *_a, **_kw: "auto")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

        loader = clip_node.QuantFuncFastCLIP()
        # Case 1: no sibling config.json -> tier-4 fallback (8, 16, 24) plumbed into config_json_utf8 & cfg_snapshot
        (out_default,) = loader.load_clip(
            ckpt_default.name,
            type="minimax",
            device="default",
            _folder_paths=fp_stub,
            _lib=fake_lib,
            _native_builder=_fake_builder,
        )
        assert out_default.holder is captured_holders[-1]
        assert captured_cfgs[-1]["vision_config"]["deepstack_visual_indexes"] == [8, 16, 24]
        snap1 = captured_holders[-1]._cfg_snapshot
        assert snap1["vision_config"] == {"deepstack_visual_indexes": [8, 16, 24]}
        assert snap1["deepstack_source"] == "default_qwen3_vl"

        # Case 2: sibling config.json overrides to [2, 5, 8] -> plumbed into config_json_utf8 & cfg_snapshot
        sib_dir = tmp_path / "with_sibling"
        sib_dir.mkdir()
        (sib_dir / "config.json").write_text(
            json.dumps({"vision_config": {"deepstack_visual_indexes": [2, 5, 8]}}), encoding="utf-8"
        )
        ckpt_sib = _write_safetensors(sib_dir / "qwen3_vl_sib.safetensors", tensors_q3vl, metadata={"format": "pt"})
        fp_sib = SimpleNamespace(
            get_full_path_or_raise=lambda _folder, name: str(sib_dir / name),
            get_folder_paths=lambda _folder: [],
        )
        (out_sib,) = loader.load_clip(
            ckpt_sib.name,
            type="minimax",
            device="default",
            _folder_paths=fp_sib,
            _lib=fake_lib,
            _native_builder=_fake_builder,
        )
        assert out_sib.holder is captured_holders[-1]
        assert captured_cfgs[-1]["vision_config"]["deepstack_visual_indexes"] == [2, 5, 8]
        snap2 = captured_holders[-1]._cfg_snapshot
        assert snap2["vision_config"] == {"deepstack_visual_indexes": [2, 5, 8]}
        assert snap2["deepstack_source"] == "sibling_config"


def test_universal_cudnn_1d_2d_3d_warmup_worker_ops_cancel_and_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Universal PyTorch cuDNN 1D/2D/3D warmup covers fp32 + dt conv1d/conv_transpose1d/conv2d (<64 KiB),
    cancellation, missing-op degradation, fp32 dedup, and compiled mutations."""
    from qf_internal.runtime_policy import cuda_warmup as cw

    monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)

    def _run_worker(
        *,
        sm_cap: tuple[int, int] = (12, 0),
        bf16_attr: object = "bf16",
        fp16_attr: object = "fp16",
        cancel_after: str | None = None,
        omit_op: str | None = None,
        sched_fn=cw.schedule_async_torch_cuda_warmup,
    ) -> tuple[list[tuple], bool]:
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        op_log: list[tuple] = []

        class _FakeStream:
            def __init__(self, device=None):
                op_log.append(("stream_init", device))

            def synchronize(self):
                op_log.append(("stream_sync", True))

        @contextlib.contextmanager
        def _cm(val):
            yield val

        def _maybe_cancel(tag: str) -> None:
            if cancel_after == tag:
                with cw._TORCH_WARMUP_LOCK:  # noqa: SLF001
                    st = cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
                    if st is not None:
                        st["cancel_ev"].set()

        def _matmul(a, b):
            op_log.append(("matmul", a.shape, a.dtype))
            return a

        def _conv3d(x, w):
            op_log.append(("conv3d", x.shape, w.shape, x.dtype))
            return x

        def _sdpa(q, k, v):
            op_log.append(("sdpa", q.shape, q.dtype))
            return q

        def _pad(x, pad_spec, *, mode="constant"):
            op_log.append(("pad", x.shape, tuple(pad_spec), mode, x.dtype))
            return SimpleNamespace(
                shape=(x.shape[0], x.shape[1], x.shape[2] + int(pad_spec[0]) + int(pad_spec[1])),
                device=x.device,
                dtype=x.dtype,
            )

        def _conv1d(x, w, *, stride=1, padding=0, dilation=1, groups=1):
            op_log.append(("conv1d", x.shape, w.shape, x.dtype, stride, padding, dilation, groups))
            _maybe_cancel("conv1d")
            return x

        def _conv_transpose1d(x, w, *, stride=1, padding=0, groups=1):
            op_log.append(("conv_transpose1d", x.shape, w.shape, x.dtype, stride, padding, groups))
            _maybe_cancel("conv_transpose1d")
            return x

        def _conv2d(x, w):
            op_log.append(("conv2d", x.shape, w.shape, x.dtype))
            _maybe_cancel("conv2d")
            return x

        def _sin(x):
            op_log.append(("sin", x.shape, x.dtype))
            return x

        def _exp(x):
            op_log.append(("exp", x.shape, x.dtype))
            return x

        nn_f = SimpleNamespace(
            conv3d=None if omit_op == "conv3d" else _conv3d,
            scaled_dot_product_attention=None if omit_op == "sdpa" else _sdpa,
            pad=None if omit_op == "pad" else _pad,
            conv1d=None if omit_op == "conv1d" else _conv1d,
            conv_transpose1d=None if omit_op == "conv_transpose1d" else _conv_transpose1d,
            conv2d=None if omit_op == "conv2d" else _conv2d,
        )
        fake_torch = SimpleNamespace(
            bfloat16=bf16_attr,
            float16=fp16_attr,
            float32="fp32",
            device=lambda kind, idx: (kind, idx),
            zeros=lambda shape, device=None, dtype=None: SimpleNamespace(shape=shape, device=device, dtype=dtype),
            matmul=None if omit_op == "matmul" else _matmul,
            sin=None if omit_op == "sin" else _sin,
            exp=None if omit_op == "exp" else _exp,
            nn=SimpleNamespace(functional=nn_f),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                device=_cm,
                is_current_stream_capturing=lambda: False,
                mem_get_info=lambda _d: (80 << 30, 96 << 30),
                get_device_capability=lambda _d: sm_cap,
                Stream=_FakeStream,
                stream=_cm,
                synchronize=lambda _d: op_log.append(("default_sync", _d)),
                empty_cache=lambda: op_log.append(("empty_cache", True)),
            ),
        )
        assert sched_fn(0, fake_torch) is True
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = cw._TORCH_WARMUP_CACHE.get(0)  # noqa: SLF001
            if st is not None and st.get("finished"):
                break
            time.sleep(0.005)
        st_final = cw._TORCH_WARMUP_CACHE.get(0, {})  # noqa: SLF001
        assert st_final.get("finished") is True
        return op_log, bool(st_final.get("done"))

    try:
        # 1. SM120 (bf16): runs matmul, conv3d, sdpa in bf16 AND expanded 1D/2D conv + sin/exp in fp32 + bf16
        log_120, done_120 = _run_worker(sm_cap=(12, 0))
        assert done_120 is True
        assert ("matmul", (16, 16), "bf16") in log_120
        assert ("conv3d", (1, 4, 2, 4, 4), (4, 4, 1, 1, 1), "bf16") in log_120
        assert ("sdpa", (1, 1, 8, 16), "bf16") in log_120
        for dt_tag in ("fp32", "bf16"):
            assert ("conv1d", (1, 16, 32), (16, 16, 7), dt_tag, 1, 3, 1, 1) in log_120
            assert ("conv1d", (1, 16, 32), (16, 16, 3), dt_tag, 1, 3, 3, 1) in log_120
            assert ("pad", (1, 16, 32), (5, 5), "replicate", dt_tag) in log_120
            assert ("conv1d", (1, 16, 42), (16, 1, 12), dt_tag, 2, 0, 1, 16) in log_120
            assert ("conv_transpose1d", (1, 16, 32), (16, 16, 9), dt_tag, 5, 2, 1) in log_120
            assert ("conv_transpose1d", (1, 16, 32), (16, 1, 12), dt_tag, 2, 0, 16) in log_120
            assert ("pad", (1, 16, 32), (1, 1), "replicate", dt_tag) in log_120
            assert ("sin", (1, 16, 32), dt_tag) in log_120
            assert ("exp", (1, 16, 32), dt_tag) in log_120
            assert ("conv2d", (1, 4, 8, 8), (4, 4, 3, 3), dt_tag) in log_120
        # Verify synthetic 1D/2D conv tensor footprint stays strictly < 128 KiB (< 2 MiB peak)
        bytes_1d2d = 4 * (
            (1 * 16 * 32 + 16 * 16 * 7 + 16 * 16 * 3 + 16 * 1 * 12)
            + (1 * 16 * 32 + 16 * 16 * 9 + 16 * 1 * 12)
            + (1 * 4 * 8 * 8 + 4 * 4 * 3 * 3)
        )
        assert bytes_1d2d < 128 * 1024

        # 2. Dedup when dt == fp32 (no duplicate conv/sin/exp calls across dtypes)
        log_f32, done_f32 = _run_worker(sm_cap=(7, 5), bf16_attr=None, fp16_attr=None)
        assert done_f32 is True
        assert sum(1 for e in log_f32 if e[0] == "conv1d") == 3
        assert sum(1 for e in log_f32 if e[0] == "conv_transpose1d") == 2
        assert sum(1 for e in log_f32 if e[0] == "conv2d") == 1
        assert sum(1 for e in log_f32 if e[0] == "sin") == 1
        assert sum(1 for e in log_f32 if e[0] == "exp") == 1

        # 3. Cancel after conv1d skips conv_transpose1d & conv2d, STILL syncs stream BEFORE empty_cache (GPU quiescence!)
        log_c1, done_c1 = _run_worker(cancel_after="conv1d")
        names_c1 = [e[0] for e in log_c1]
        assert done_c1 is False
        assert "conv1d" in names_c1
        assert "conv_transpose1d" not in names_c1
        assert "conv2d" not in names_c1
        assert "stream_sync" in names_c1
        assert "empty_cache" in names_c1
        assert names_c1.index("stream_sync") < names_c1.index("empty_cache")

        # 4. Graceful degradation when any new op is missing
        for omit in ("conv1d", "conv_transpose1d", "conv2d", "sin", "exp", "pad"):
            log_m, done_m = _run_worker(omit_op=omit)
            names_m = [e[0] for e in log_m]
            assert done_m is True
            assert omit not in names_m
            for keep in ("conv1d", "conv_transpose1d", "conv2d", "sin", "exp"):
                if keep != omit:
                    assert keep in names_m

        # 5. Compiled mutations: disabling conv1d / conv_transpose1d / conv2d / early-cancel sync turns assertions RED!
        for op_name, anchor in (
            ("conv1d", 'conv1d_fn = getattr(nn_f, "conv1d", None) if nn_f is not None else None'),
            ("conv_transpose1d", 'conv_t1d_fn = getattr(nn_f, "conv_transpose1d", None) if nn_f is not None else None'),
            ("conv2d", 'conv2d_fn = getattr(nn_f, "conv2d", None) if nn_f is not None else None'),
        ):
            mut_sched = _compile_mutated_fn(
                cw.schedule_async_torch_cuda_warmup,
                anchor,
                f"{anchor.split('=')[0].strip()} = None",
            )
            log_mut, _ = _run_worker(sched_fn=mut_sched)
            with pytest.raises(AssertionError):
                assert any(e[0] == op_name and e[3] == "fp32" for e in log_mut)

        mut_nosync = _compile_mutated_fn(
            cw.schedule_async_torch_cuda_warmup,
            "if not synced_cuda:",
            "if False:",
        )
        log_ns, _ = _run_worker(cancel_after="conv1d", sched_fn=mut_nosync)
        with pytest.raises(AssertionError):
            assert "stream_sync" in [e[0] for e in log_ns]
    finally:
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)


def test_lazy_engine_universal_torch_warmup_scheduling_guards_cancel_and_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QFLazyEngine.start_bg_preload() & first ensure() schedule universal torch warmup (vision_cap unset),
    respect co-residency/env/unload guards, cancel cleanly via cancel_all_bg_preloads, and fail mutations."""
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (80 << 30, 96 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        wp = tmp_path / "uni_wu_dit10.safetensors"
        with open(wp, "wb") as fh:
            fh.truncate(10 << 30)

        # 1. start_bg_preload() invokes schedule_async_torch_cuda_warmup with vision_cap unset & budget MB
        sched_calls: list[tuple[tuple, dict]] = []

        def _spy_sched(*a, **kw):
            sched_calls.append((a, kw))
            return True

        eng = le.QFLazyEngine(
            lambda: (SimpleNamespace(xfm=1, lib=None, capacity_bytes=10 << 30), ("ck", "wu1")),
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            vram_budget_bytes=32 << 30,
            recipe_key=("uni_wu", "bg1"),
            device_id=0,
            weights_path=str(wp),
        )
        with mock.patch.object(qfe, "schedule_async_torch_cuda_warmup", side_effect=_spy_sched):
            assert eng.start_bg_preload() is True
            fl = eng._preload_flight
            if fl is not None:
                fl["done_ev"].wait(timeout=5.0)
        eng.cancel_bg_preload(wait=True)
        assert len(sched_calls) == 1
        args0, kw0 = sched_calls[0]
        assert args0[0] == 0
        assert "vision_cap" not in kw0
        assert kw0.get("vram_budget_mb") == (32 << 10)
        assert "pending_inflight_reserve_bytes" in kw0
        assert int(kw0["pending_inflight_reserve_bytes"]) >= 0

        # 2. Real schedule_async_torch_cuda_warmup skips cleanly on tight VRAM (can_admit=False) & QF_ASYNC_TORCH_WARMUP=0
        fake_t = SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            device=lambda k, i: (k, i),
            zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
            matmul=lambda a, b: a,
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                is_current_stream_capturing=lambda: False,
                mem_get_info=lambda _d: (80 << 30, 96 << 30),
                empty_cache=lambda: None,
            ),
        )
        with mock.patch.object(le, "torch", fake_t):
            with mock.patch.object(cw, "can_admit_co_residency", return_value=False):
                assert eng._schedule_universal_torch_warmup() is False
            with mock.patch.dict(os.environ, {"QF_ASYNC_TORCH_WARMUP": "0"}):
                assert eng._schedule_universal_torch_warmup() is False
            with le.bg_preload_unload_barrier():
                assert eng._schedule_universal_torch_warmup() is False
            # Admits cleanly when co-residency passes
            assert eng._schedule_universal_torch_warmup() is True
            assert le.cancel_all_bg_preloads(wait=True) is True
            cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        # 3. Foreground ensure() MUST NOT schedule universal torch warmup (avoids CUDA/GIL contention right before _open_native_session)
        class _DummyReal(qfe.QFEngineHandle):
            def __init__(self):
                self.xfm = ctypes.c_void_p(0x3333)
                self.lib = None
                self.capacity_bytes = 10 << 30
                self.host_weight_bytes = 10 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"

            def set_api_key(self, api_key):
                self.applied_api_key = api_key

        real_h = _DummyReal()
        eng_dir = le.QFLazyEngine(
            lambda: (real_h, "ck_dir"),
            device_id=0,
            is_multi_gpu=True,
            weights_path=str(wp),
        )
        ensure_calls: list[dict] = []
        with mock.patch.object(
            qfe,
            "schedule_async_torch_cuda_warmup",
            side_effect=lambda *a, **kw: (ensure_calls.append(kw), True)[1],
        ):
            assert eng_dir.ensure() is real_h
            assert eng_dir.ensure() is real_h
        assert len(ensure_calls) == 0

        # 4. cancel_all_bg_preloads() forwards cancellation to cancel_torch_cuda_warmup(wait=..., clear_done=False)
        wu_cancels: list[dict] = []
        with mock.patch.object(
            qfe,
            "cancel_torch_cuda_warmup",
            side_effect=lambda **kw: (wu_cancels.append(kw), True)[1],
        ):
            assert le.cancel_all_bg_preloads(wait=True, timeout_s=1.5) is True
        assert wu_cancels == [{"wait": True, "clear_done": False, "timeout_s": 1.5}]

        # 5. Compiled mutation: dropping _schedule_universal_torch_warmup from start_bg_preload turns RED!
        mut_start = _compile_mutated_fn(
            le.QFLazyEngine.start_bg_preload,
            "self._schedule_universal_torch_warmup()",
            "pass",
            count=-1,
        )
        mut_calls: list[tuple] = []
        eng_m = le.QFLazyEngine(
            lambda: (SimpleNamespace(xfm=1, lib=None, capacity_bytes=10 << 30), ("ck", "wu_mut")),
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("uni_wu", "bg_mut"),
            device_id=0,
            weights_path=str(wp),
        )
        try:
            with mock.patch.object(
                qfe,
                "schedule_async_torch_cuda_warmup",
                side_effect=lambda *a, **kw: (mut_calls.append((a, kw)), True)[1],
            ):
                assert mut_start(eng_m) is True
                fl_m = eng_m._preload_flight
                if fl_m is not None:
                    fl_m["done_ev"].wait(timeout=5.0)
            with pytest.raises(AssertionError):
                assert len(mut_calls) == 1
        finally:
            eng_m.cancel_bg_preload(wait=True)
            cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)


def test_r2_streaming_aware_fastclip_model_size_and_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Part A #1: _FastClipPatcher.model_size() & _ensure_handle_open() report streaming working-set on 8G/32G+DiT
    and preserve full 13.1 GiB residency on 48G/96G GPUs where everything fits (0 hardcoded GB cliffs + mutation)."""
    with _ensure_comfy_stubs():
        import qf_capi  # noqa: PLC0415
        import comfy.model_management as cmm
        from qf_internal.clip import comfy_adapter as ca
        from qf_internal.clip import holder as hl
        from qf_internal.clip import probe_config as pc
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

        ckpt = tmp_path / "qwen3vl_32b.safetensors"
        ckpt.write_bytes(b"0" * 64)
        est_13g = int(13.1 * (1 << 30))
        info = qf_capi.QFClipInfo(
            struct_size=ctypes.sizeof(qf_capi.QFClipInfo),
            arch=qf_capi.QF_CLIP_ARCH_QWEN3,
            hidden_size=5120,
            num_layers=64,
            act_dtype=qf_capi.QF_DTYPE_BF16,
            has_vision_tower=1,
            supports_current_sm=1,
            estimated_weight_bytes=est_13g,
        )

        class _FakeLib:
            def qf_clip_resident_vram_bytes(self, _h, out_b):
                out_b._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_destroy(self, _h):
                return qf_capi.QF_OK

        hld = hl._FastClipHandleHolder(
            lib=_FakeLib(),
            clip_handle=None,
            info=info,
            device_id=0,
            unload_after_encode=False,
            real_path=str(ckpt),
            cfg_snapshot={"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto"},
            ckpt_stat4=pc._clip_stat4_regular(str(ckpt)),
            lazy_open=True,
        )
        try:
            dit_lm = SimpleNamespace(
                model=object(),
                device=torch.device("cuda", 0),
                model_loaded_memory=lambda: 24 << 30,
            )
            # 1) 8G GPU (13.1 GiB > 8G) -> streaming working set (< 1.5 GiB, >> 0, << 13.1 GiB)
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(6 << 30, 8 << 30)):
                ws_8g = hld.streaming_working_set_vram_bytes(mm_mod=SimpleNamespace(current_loaded_models=[]))
                assert ws_8g is not None
                assert (256 << 20) <= ws_8g <= (2 << 30)
                assert ws_8g < est_13g

            # 2) 32G GPU with 24 GiB resident DiT -> streaming working set prevents DiT full-eviction!
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(8 << 30, 32 << 30)):
                ws_32g_dit = hld.streaming_working_set_vram_bytes(mm_mod=SimpleNamespace(current_loaded_models=[dit_lm]))
                assert ws_32g_dit is not None
                assert ws_32g_dit < (2 << 30)  # fits easily in 8 GiB free -> ZERO DiT eviction!

            # 3) 48G & 96G GPUs with 24 GiB resident DiT -> everything fits, returns None (full-residency untouched!)
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(24 << 30, 48 << 30)):
                assert hld.streaming_working_set_vram_bytes(mm_mod=SimpleNamespace(current_loaded_models=[dit_lm])) is None
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(72 << 30, 96 << 30)):
                assert hld.streaming_working_set_vram_bytes(mm_mod=SimpleNamespace(current_loaded_models=[dit_lm])) is None

            # 4) REAL _FastClipPatcher constructed via _attach_fast_clip_adapters() (proves zero NameError on mm!):
            import comfy.model_patcher as _cmp  # noqa: PLC0415

            class _TinyTextSub(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.transformer = torch.nn.Linear(4, 4)
                    self.device = torch.device("cpu")

            class _TinyCondStage(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.qwen3vl = _TinyTextSub()
                    self.device = torch.device("cpu")

            class _StubModelPatcher:
                def __init__(self, model, load_device=None, offload_device=None, size=0, weight_inplace_update=False):
                    self.model = model
                    self.load_device = load_device
                    self.offload_device = offload_device
                    self.size = int(size)
                    self.weight_inplace_update = weight_inplace_update
                    self.patches_uuid = 1
                    self.forced_hooks = None
                    self.hook_mode = None

                def model_size(self) -> int:
                    return int(self.size)

                def apply_hooks(self, *_a, **_kw):
                    return None

            fake_clip = SimpleNamespace(
                cond_stage_model=_TinyCondStage(),
                patcher=_StubModelPatcher(
                    _TinyCondStage(), load_device=torch.device("cuda", 0), offload_device=torch.device("cpu")
                ),
            )
            fake_clip.patcher.model = fake_clip.cond_stage_model
            monkeypatch.setattr(_cmp, "ModelPatcher", _StubModelPatcher, raising=False)
            cutils_mod = sys.modules.get("comfy.utils")
            if cutils_mod is None:
                import types as _types  # noqa: PLC0415

                cutils_mod = _types.ModuleType("comfy.utils")
                monkeypatch.setitem(sys.modules, "comfy.utils", cutils_mod)
            ca._attach_fast_clip_adapters(fake_clip, hld, {}, torch)
            real_patcher = fake_clip.patcher

            # Tight 8G & 32G+24G DiT: REAL _FastClipPatcher.model_size() returns streaming working set (< 2 GiB, << 13.1 GiB)
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(6 << 30, 8 << 30)):
                monkeypatch.setattr(cmm, "current_loaded_models", [], raising=False)
                ms_8g = real_patcher.model_size()
                assert ms_8g == ws_8g and (256 << 20) <= ms_8g < (2 << 30) < est_13g
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(8 << 30, 32 << 30)):
                monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                ms_32g_dit = real_patcher.model_size()
                assert ms_32g_dit == ws_32g_dit and ms_32g_dit < (2 << 30) < est_13g
            # Ample 48G / 96G: REAL _FastClipPatcher.model_size() preserves full 13.1 GiB residency
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(24 << 30, 48 << 30)):
                monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                assert real_patcher.model_size() == est_13g
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(72 << 30, 96 << 30)):
                monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                assert real_patcher.model_size() == est_13g

            # Mutation: ignoring _streaming_working_set_bytes() in _FastClipPatcher.model_size() breaks tight-VRAM check!
            orig_ms_fn = getattr(type(real_patcher).model_size, "__wrapped__", type(real_patcher).model_size)
            mut_ms_src = textwrap.dedent(inspect.getsource(orig_ms_fn))
            assert "stream_ws = self._streaming_working_set_bytes()" in mut_ms_src
            mut_ms_src = mut_ms_src.replace(
                "stream_ws = self._streaming_working_set_bytes()", "stream_ws = None", 1
            ).replace("super().model_size()", "super(type(self), self).model_size()")
            mut_ms_ns: dict[str, Any] = dict(orig_ms_fn.__globals__)
            exec(compile(mut_ms_src, "<mutated_model_size>", "exec"), mut_ms_ns)
            mut_ms = mut_ms_ns[orig_ms_fn.__name__]
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(8 << 30, 32 << 30)):
                monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                with pytest.raises(AssertionError):
                    assert mut_ms(real_patcher) < est_13g

            # Mutation: forcing full_fits=True on 32G+24G DiT breaks streaming_working_set_vram_bytes() (turns RED)!
            orig_ws_fn = getattr(
                hl._FastClipHandleHolder.streaming_working_set_vram_bytes,
                "__wrapped__",
                hl._FastClipHandleHolder.streaming_working_set_vram_bytes,
            )
            mut_ws = _compile_mutated_fn(
                orig_ws_fn,
                "if est_bytes <= alpha * eff_avail and (other_used + est_bytes) <= alpha * eff_total:",
                "if True:",
            )
            with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(8 << 30, 32 << 30)):
                with pytest.raises(AssertionError):
                    assert mut_ws(hld, mm_mod=SimpleNamespace(current_loaded_models=[dit_lm])) is not None

            # 5) _ensure_handle_open() pre-free branch uses stream_ws on tight VRAM and full est_13g on ample VRAM!
            freed_targets: list[tuple[int, Any]] = []

            class _FakeCreateLib(_FakeLib):
                def qf_clip_create(self, _p, _cfg, out_h):
                    out_h._obj.value = 0x4242
                    return qf_capi.QF_OK

            monkeypatch.setattr(
                cmm,
                "free_memory",
                lambda req, dev, **_kw: freed_targets.append((int(req), dev)) or [],
                raising=False,
            )
            with mock.patch.object(torch.cuda, "is_available", return_value=True):
                h_tight = hl._FastClipHandleHolder(
                    lib=_FakeCreateLib(),
                    clip_handle=None,
                    info=info,
                    device_id=0,
                    unload_after_encode=False,
                    real_path=str(ckpt),
                    cfg_snapshot={"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto"},
                    ckpt_stat4=pc._clip_stat4_regular(str(ckpt)),
                    lazy_open=True,
                )
                try:
                    with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(8 << 30, 32 << 30)):
                        monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                        h_tight._ensure_handle_open()
                finally:
                    h_tight.close()
                h_ample = hl._FastClipHandleHolder(
                    lib=_FakeCreateLib(),
                    clip_handle=None,
                    info=info,
                    device_id=0,
                    unload_after_encode=False,
                    real_path=str(ckpt),
                    cfg_snapshot={"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto"},
                    ckpt_stat4=pc._clip_stat4_regular(str(ckpt)),
                    lazy_open=True,
                )
                try:
                    with mock.patch.object(cw, "query_effective_cuda_vram", return_value=(24 << 30, 48 << 30)):
                        monkeypatch.setattr(cmm, "current_loaded_models", [dit_lm], raising=False)
                        h_ample._ensure_handle_open()
                finally:
                    h_ample.close()
            assert len(freed_targets) == 2
            assert freed_targets[0][0] == ws_32g_dit and freed_targets[0][0] < (2 << 30)
            assert freed_targets[1][0] == est_13g
        finally:
            hld.close()


def test_r2_warmup_24g_admission_12g_guard_inflight_reserve_and_session_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part A #2: 24G GPUs admit torch warmup while 6G/8G/12G stay guarded, in-flight DiT reserve is passed,
    upscaler stays decoupled at 700 MiB, and _open_native_session drains in-flight warmup before session_begin."""
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.model_patchers import session_mixin as sm
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

        def _fake_torch(free_b: int, total_b: int):
            return SimpleNamespace(
                bfloat16="bf16",
                float16="fp16",
                float32="fp32",
                device=lambda k, i: (k, i),
                zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
                matmul=lambda a, b: a,
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    is_initialized=lambda: True,
                    is_current_stream_capturing=lambda: False,
                    mem_get_info=lambda _d: (free_b, total_b),
                    empty_cache=lambda: None,
                ),
            )

        try:
            # 1) 6G / 8G / 12G GPUs MUST reject torch warmup
            for gb in (6, 8, 12):
                cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
                t_low = _fake_torch(int(gb * 0.9 * (1 << 30)), gb << 30)
                assert cw.schedule_async_torch_cuda_warmup(0, t_low) is False, f"{gb}G must stay guarded"

            # 2) 16G / 24G (4090/3090) / 32G GPUs MUST admit torch warmup when free VRAM fits
            for gb in (16, 24, 32):
                cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
                t_ok = _fake_torch(int(gb * 0.9 * (1 << 30)), gb << 30)
                assert cw.schedule_async_torch_cuda_warmup(0, t_ok) is True, f"{gb}G must admit warmup"
                cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

            # 3) 24G GPU with 14 GiB in-flight DiT reservation MUST reject (14G + 250M > 0.5*24G = 12G)
            t_24 = _fake_torch(22 << 30, 24 << 30)
            assert cw.schedule_async_torch_cuda_warmup(0, t_24, pending_inflight_reserve_bytes=14 << 30) is False
            assert cw.schedule_async_torch_cuda_warmup(0, t_24, pending_inflight_reserve_bytes=6 << 30) is True
            cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

            # 4) Standalone upscaler residency stays decoupled at 700 MiB (still rejects 24G!)
            assert cw.should_keep_standalone_upscaler_resident(0, torch_mod=t_24) is False

            # 5) Single-source in-flight DiT reserve deduction works for BOTH FastCLIP (pending_inflight_reserve_bytes=None)
            #    and lazy_engine._schedule_universal_torch_warmup()!
            with le._BG_PRELOAD_COORD_LOCK:
                old_res0 = le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0)
                old_res1 = le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(1)
                le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = 14 << 30
                le._INFLIGHT_PRELOAD_RESERVED_BYTES.pop(1, None)
            try:
                # FastCLIP warmup call omits pending_inflight_reserve_bytes -> auto-reads 14 GiB on dev 0 -> rejected!
                assert cw.schedule_async_torch_cuda_warmup(0, t_24) is False
                # Small same-device reserve (6 GiB) -> admitted!
                with le._BG_PRELOAD_COORD_LOCK:
                    le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = 6 << 30
                assert cw.schedule_async_torch_cuda_warmup(0, t_24) is True
                cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
                # Large reserve on DIFFERENT device (dev 1) does not block dev 0!
                with le._BG_PRELOAD_COORD_LOCK:
                    le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = 0
                    le._INFLIGHT_PRELOAD_RESERVED_BYTES[1] = 14 << 30
                assert cw.schedule_async_torch_cuda_warmup(0, t_24) is True
                cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

                eng = le.QFLazyEngine(lambda: (None, None), device_id=0, vram_budget_bytes=24 << 30)
                seen_kw: list[dict] = []
                with le._BG_PRELOAD_COORD_LOCK:
                    le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = 9 << 30
                with mock.patch.object(
                    qfe,
                    "schedule_async_torch_cuda_warmup",
                    side_effect=lambda *a, **kw: (seen_kw.append(kw), True)[1],
                ):
                    assert eng._schedule_universal_torch_warmup() is True
                assert seen_kw and seen_kw[0].get("pending_inflight_reserve_bytes") == (9 << 30)
            finally:
                with le._BG_PRELOAD_COORD_LOCK:
                    if old_res0 is None:
                        le._INFLIGHT_PRELOAD_RESERVED_BYTES.pop(0, None)
                    else:
                        le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = old_res0
                    if old_res1 is None:
                        le._INFLIGHT_PRELOAD_RESERVED_BYTES.pop(1, None)
                    else:
                        le._INFLIGHT_PRELOAD_RESERVED_BYTES[1] = old_res1

            # 6) Behavioral test of session_mixin._open_native_session():
            #    - int device ID (1) & bare torch.device('cuda') resolve exact device_id (never widened to None)
            #    - drains cancel_torch_cuda_warmup(..., wait=True, clear_done=False) strictly BEFORE qf_xfm_session_begin
            #    - fails closed (raises RuntimeError, 0 session_begin calls) when cancel returns False or raises!
            #    - mutation wait=True -> wait=False breaks the test!
            import qf_capi  # noqa: PLC0415

            def _make_fake_session_host(*, dev_attr, qf_dev_id: int, event_log: list[tuple[str, Any]]):
                class _FakeLib:
                    def qf_xfm_session_begin(self, _xfm, _bpx_ptr, out_sess_ptr):
                        event_log.append(("session_begin", qf_dev_id))
                        out_sess_ptr._obj.value = 0x9999
                        return qf_capi.QF_OK

                fake_lib = _FakeLib()
                fake_qf = SimpleNamespace(
                    lib=fake_lib,
                    xfm=ctypes.c_void_p(0x1111),
                    device_id=qf_dev_id,
                    vram_budget_bytes=0,
                    resident_vram_bytes=lambda: 0,
                    ensure=lambda: None,
                    end_session_if_open=lambda: (False, True),
                    session=None,
                )
                host = sm.QFSessionModelMixin.__new__(sm.QFSessionModelMixin)
                host._qf = fake_qf
                host.device = dev_attr
                host._num_steps = 4
                host._qf_refine_steps = None
                host._qf_evicted_since_last_session = False
                host._cfg_parallel_enabled = False
                host._sess_cfg_pairs = {}
                host._pending_cfg_begin_pairs = []
                host._ctx_key_assigner = SimpleNamespace(reset=lambda: None)
                host._session = None
                host._session_meta = None
                host._stage_needed_free_bytes = lambda *_a, **_kw: 0
                host._resolve_stage_cuda_device = lambda: None
                host._parallel_devices = lambda: ()
                return host

            class _FakeBeginParams(ctypes.Structure):
                _fields_ = [
                    ("struct_size", ctypes.c_uint32),
                    ("num_steps", ctypes.c_uint32),
                    ("max_context_dims", ctypes.c_int32 * 3),
                    ("cond_dtype", ctypes.c_uint32),
                    ("width", ctypes.c_uint32),
                    ("height", ctypes.c_uint32),
                    ("cache_threshold", ctypes.c_float),
                    ("cache_max_skip", ctypes.c_uint32),
                    ("producer_stream", ctypes.c_uint64),
                    ("options_json", ctypes.c_char_p),
                ]

            def _call_open(fn, host, tag: str):
                return fn(host, tag, (1, 16, 16), 0, 512, 512, {}, skip_end_if_open=True)

            # (a) Positive: int device_id=1 (via non-cuda device fallback) targets device_id=1, wait=True BEFORE session_begin
            ev_int: list[tuple[str, Any]] = []
            host_int = _make_fake_session_host(dev_attr=torch.device("cpu"), qf_dev_id=1, event_log=ev_int)
            with (
                mock.patch.object(sm.qfe, "QF_OK", qf_capi.QF_OK, create=True),
                mock.patch.object(sm.qfe, "QFSessionBeginParams", _FakeBeginParams, create=True),
                mock.patch.object(sm.qfe, "options_use_cond_select", lambda *_a: False, create=True),
                mock.patch.object(sm.qfe, "options_use_audio_cond_select", lambda *_a: False, create=True),
                mock.patch.object(
                    sm.qfe,
                    "cancel_torch_cuda_warmup",
                    side_effect=lambda **kw: (ev_int.append(("cancel_wu", kw)), True)[1],
                    create=True,
                ),
                mock.patch.object(sm._cp, "_maybe_soft_empty_torch_cache", lambda *_a, **_kw: None),
                mock.patch.object(sm._cp, "_has_ample_vram_headroom_to_skip_soft_empty", lambda *_a, **_kw: True),
                mock.patch.object(sm._cp, "_resolve_producer_stream_ptr", lambda *_a, **_kw: 0),
                mock.patch.object(sm.qfe, "active_stage_patchers", lambda *_a: contextlib.nullcontext(), create=True),
            ):
                _call_open(sm.QFSessionModelMixin._open_native_session, host_int, "t_int")
            assert [e[0] for e in ev_int] == ["cancel_wu", "session_begin"]
            assert ev_int[0][1] == {"device_id": 1, "wait": True, "clear_done": False}

            # (b) Positive: bare torch.device('cuda') (index=None) resolves to self._qf.device_id=2 (never None)
            ev_bare: list[tuple[str, Any]] = []
            host_bare = _make_fake_session_host(dev_attr=torch.device("cuda"), qf_dev_id=2, event_log=ev_bare)
            with (
                mock.patch.object(sm.qfe, "QF_OK", qf_capi.QF_OK, create=True),
                mock.patch.object(sm.qfe, "QFSessionBeginParams", _FakeBeginParams, create=True),
                mock.patch.object(sm.qfe, "options_use_cond_select", lambda *_a: False, create=True),
                mock.patch.object(sm.qfe, "options_use_audio_cond_select", lambda *_a: False, create=True),
                mock.patch.object(
                    sm.qfe,
                    "cancel_torch_cuda_warmup",
                    side_effect=lambda **kw: (ev_bare.append(("cancel_wu", kw)), True)[1],
                    create=True,
                ),
                mock.patch.object(sm._cp, "_maybe_soft_empty_torch_cache", lambda *_a, **_kw: None),
                mock.patch.object(sm._cp, "_has_ample_vram_headroom_to_skip_soft_empty", lambda *_a, **_kw: True),
                mock.patch.object(sm._cp, "_resolve_producer_stream_ptr", lambda *_a, **_kw: 0),
                mock.patch.object(sm.qfe, "active_stage_patchers", lambda *_a: contextlib.nullcontext(), create=True),
            ):
                _call_open(sm.QFSessionModelMixin._open_native_session, host_bare, "t_bare")
            assert ev_bare[0][1] == {"device_id": 2, "wait": True, "clear_done": False}

            # (c) Negative: cancel_torch_cuda_warmup returning False fails closed (raises RuntimeError, 0 session_begin!)
            ev_false: list[tuple[str, Any]] = []
            host_false = _make_fake_session_host(dev_attr=torch.device("cuda", 0), qf_dev_id=0, event_log=ev_false)
            with (
                mock.patch.object(sm.qfe, "QF_OK", qf_capi.QF_OK, create=True),
                mock.patch.object(sm.qfe, "QFSessionBeginParams", _FakeBeginParams, create=True),
                mock.patch.object(sm.qfe, "options_use_cond_select", lambda *_a: False, create=True),
                mock.patch.object(sm.qfe, "options_use_audio_cond_select", lambda *_a: False, create=True),
                mock.patch.object(
                    sm.qfe,
                    "cancel_torch_cuda_warmup",
                    side_effect=lambda **kw: (ev_false.append(("cancel_wu", kw)), False)[1],
                    create=True,
                ),
                mock.patch.object(sm._cp, "_maybe_soft_empty_torch_cache", lambda *_a, **_kw: None),
                mock.patch.object(sm._cp, "_has_ample_vram_headroom_to_skip_soft_empty", lambda *_a, **_kw: True),
                mock.patch.object(sm.qfe, "active_stage_patchers", lambda *_a: contextlib.nullcontext(), create=True),
            ):
                with pytest.raises(RuntimeError, match="background PyTorch CUDA warmup did not stop"):
                    _call_open(sm.QFSessionModelMixin._open_native_session, host_false, "t_false")
            assert [e[0] for e in ev_false] == ["cancel_wu"]

            # (d) Negative: cancel_torch_cuda_warmup raising fails closed (raises RuntimeError, 0 session_begin!)
            ev_err: list[tuple[str, Any]] = []
            host_err = _make_fake_session_host(dev_attr=torch.device("cuda", 0), qf_dev_id=0, event_log=ev_err)
            with (
                mock.patch.object(sm.qfe, "QF_OK", qf_capi.QF_OK, create=True),
                mock.patch.object(sm.qfe, "QFSessionBeginParams", _FakeBeginParams, create=True),
                mock.patch.object(sm.qfe, "options_use_cond_select", lambda *_a: False, create=True),
                mock.patch.object(sm.qfe, "options_use_audio_cond_select", lambda *_a: False, create=True),
                mock.patch.object(
                    sm.qfe,
                    "cancel_torch_cuda_warmup",
                    side_effect=RuntimeError("warmup join boom"),
                    create=True,
                ),
                mock.patch.object(sm._cp, "_maybe_soft_empty_torch_cache", lambda *_a, **_kw: None),
                mock.patch.object(sm._cp, "_has_ample_vram_headroom_to_skip_soft_empty", lambda *_a, **_kw: True),
                mock.patch.object(sm.qfe, "active_stage_patchers", lambda *_a: contextlib.nullcontext(), create=True),
            ):
                with pytest.raises(RuntimeError, match="failed to drain background PyTorch CUDA warmup"):
                    _call_open(sm.QFSessionModelMixin._open_native_session, host_err, "t_err")
            assert ev_err == []

            # (e) Mutation: wait=True -> wait=False breaks the behavioral contract assertion!
            orig_open_fn = getattr(
                sm.QFSessionModelMixin._open_native_session,
                "__wrapped__",
                sm.QFSessionModelMixin._open_native_session,
            )
            orig_open_src = textwrap.dedent(inspect.getsource(orig_open_fn))
            assert "_cancel_wu(device_id=_wu_dev_id, wait=True, clear_done=False)" in orig_open_src
            mut_open_src = orig_open_src.replace(
                "_cancel_wu(device_id=_wu_dev_id, wait=True, clear_done=False)",
                "_cancel_wu(device_id=_wu_dev_id, wait=False, clear_done=False)",
                1,
            )
            mut_open_ns: dict[str, Any] = dict(orig_open_fn.__globals__)
            exec(compile(mut_open_src, "<mutated_open_native_session>", "exec"), mut_open_ns)
            mut_open = mut_open_ns["_open_native_session"]
            ev_mut: list[tuple[str, Any]] = []
            host_mut = _make_fake_session_host(dev_attr=torch.device("cuda", 0), qf_dev_id=0, event_log=ev_mut)
            with (
                mock.patch.object(sm.qfe, "QF_OK", qf_capi.QF_OK, create=True),
                mock.patch.object(sm.qfe, "QFSessionBeginParams", _FakeBeginParams, create=True),
                mock.patch.object(sm.qfe, "options_use_cond_select", lambda *_a: False, create=True),
                mock.patch.object(sm.qfe, "options_use_audio_cond_select", lambda *_a: False, create=True),
                mock.patch.object(
                    sm.qfe,
                    "cancel_torch_cuda_warmup",
                    side_effect=lambda **kw: (ev_mut.append(("cancel_wu", kw)), True)[1],
                    create=True,
                ),
                mock.patch.object(sm._cp, "_maybe_soft_empty_torch_cache", lambda *_a, **_kw: None),
                mock.patch.object(sm._cp, "_has_ample_vram_headroom_to_skip_soft_empty", lambda *_a, **_kw: True),
                mock.patch.object(sm._cp, "_resolve_producer_stream_ptr", lambda *_a, **_kw: 0),
                mock.patch.object(sm.qfe, "active_stage_patchers", lambda *_a: contextlib.nullcontext(), create=True),
            ):
                _call_open(mut_open, host_mut, "t_mut")
            with pytest.raises(AssertionError):
                assert ev_mut[0][1]["wait"] is True
        finally:
            cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)


def test_r2_bg_upscaler_preload_real_worker_and_cross_gpu_surgical_yield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Part B #3: start_bg_upscaler_preload real _borrow_fn=None worker passes (spec, run_dev=...) without TypeError,
    and surgical_yield_native_vram filters explicit target_patchers by run_dev (never unloads cuda:0 from cuda:1)."""
    with _ensure_comfy_stubs():
        import qf_capi  # noqa: PLC0415
        from qf_internal.introspection import telemetry as tel
        from qf_internal.runtime_policy import cuda_warmup as cw
        from qf_internal.runtime_policy import handle as hmod
        from qf_internal.vsr import h3_upscaler as h3u

        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_BG_UPSCALER_PRELOAD", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (40 << 30, 48 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )

        # 1) Real _borrow_fn=None worker branch executes _borrow_native_upscaler cleanly (0 TypeError!)
        up_ckpt = tmp_path / "upscaler_3d_bf16.safetensors"
        up_ckpt.write_bytes(b"0" * 128)
        create_calls: list[int] = []
        destroy_calls: list[int] = []

        class _FakeUpLib:
            def qf_upscaler_create(self, _params_p, out_h):
                create_calls.append(1)
                out_h._obj.value = 0x55AA
                return qf_capi.QF_OK

            def qf_upscaler_destroy(self, _h):
                destroy_calls.append(1)
                return qf_capi.QF_OK

            def qf_last_error(self):
                return b""

        fake_t = SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            device=lambda k, i=0: SimpleNamespace(type=k, index=i),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                get_device_capability=lambda _d=0: (8, 9),
                mem_get_info=lambda _d=0: (40 << 30, 48 << 30),
            ),
        )
        fake_qfe = SimpleNamespace(
            has_ready_so=lambda **_kw: True,
            load_lib=lambda **_kw: _FakeUpLib(),
            has_native_upscaler_api=lambda _lib: True,
            engine_version_tuple=lambda _lib: (0, 0, 31),
            should_keep_standalone_upscaler_resident=lambda *_a, **_kw: True,
            can_admit_bg_upscaler_preload=lambda *_a, **_kw: True,
            bg_preload_env_disabled=lambda **_kw: False,
            in_unload_all_models=lambda: False,
            last_err=lambda _lib: "",
            _sync_native_auth_config=lambda *_a, **_kw: None,
            cuda_total_vram_bytes=lambda _d=0: 48 << 30,
        )
        with (
            mock.patch.object(h3u, "_qfe", fake_qfe),
            mock.patch.object(h3u._up_pool, "resolve_auth_snapshot", return_value=(None, "auth0", 1)),
            mock.patch.object(h3u._up_pool, "_sync_auth_with_resolved_key", return_value=None),
        ):
            h3u.clear_upscaler_cache()
            started = h3u.start_bg_upscaler_preload(
                str(up_ckpt),
                dev_id=0,
                torch_mod=fake_t,
                qfe_mod=fake_qfe,
                _borrow_fn=None,
            )
            assert started is True
            with h3u._BG_UPSCALER_PRELOAD_LOCK:
                flights = list(h3u._BG_UPSCALER_FLIGHTS.values())
            for fl in flights:
                fl["done_ev"].wait(timeout=5.0)
            assert len(create_calls) == 1, "real _borrow_fn=None worker must call _borrow_native_upscaler cleanly"
            h3u.clear_upscaler_cache()

        # 2) Cross-GPU explicit target_patchers filtering in surgical_yield_native_vram
        unloads_dev0: list[int] = []
        unloads_dev1: list[int] = []

        class _FakeEng:
            def __init__(self, dev_id: int, log_list: list[int]):
                self.device_id = dev_id
                self._log = log_list

            def resident_vram_bytes(self):
                return 8 << 30

            def unload_vram(self, req_bytes: int, **_kw):
                self._log.append(int(req_bytes))
                return 1 << 30

        dit_dev0 = SimpleNamespace(load_device=torch.device("cuda", 0), _qf=_FakeEng(0, unloads_dev0))
        dit_dev1 = SimpleNamespace(load_device=torch.device("cuda", 1), _qf=_FakeEng(1, unloads_dev1))
        fake_t_gpu = SimpleNamespace(
            device=torch.device,
            cuda=SimpleNamespace(mem_get_info=lambda _d: (512 << 20, 24 << 30)),
        )
        # Upscaler running on cuda:1 with target_patchers=[dit_dev0] MUST NOT unload cuda:0 DiT!
        freed_cross = hmod.surgical_yield_native_vram(
            2 << 30,
            torch.device("cuda", 1),
            target_patchers=(dit_dev0,),
            torch_mod=fake_t_gpu,
        )
        assert freed_cross == 0 and unloads_dev0 == []
        # Same-GPU cuda:1 DOES yield dit_dev1 while still leaving dit_dev0 untouched!
        freed_same = hmod.surgical_yield_native_vram(
            2 << 30,
            torch.device("cuda", 1),
            target_patchers=(dit_dev0, dit_dev1),
            torch_mod=fake_t_gpu,
        )
        assert freed_same > 0 and unloads_dev0 == [] and len(unloads_dev1) == 1

        # Mutation: dropping device filter in _resolve_native_unload_targets unloads cuda:0 DiT from cuda:1 -> RED!
        mut_res = _compile_mutated_fn(
            hmod._resolve_native_unload_targets,
            "if dev_idx is not None and int(eng_dev) != dev_idx:",
            "if False:",
        )
        with pytest.raises(AssertionError):
            assert mut_res((dit_dev0,), device=torch.device("cuda", 1)) == []


def test_r2_clip_vision_device_norm_deepstack_v030_compat_and_config_cache(
    tmp_path: Path,
) -> None:
    """Part B #5 + #9d + Urgent Win30x ABBA fix:
    - encode_vision validates bare cuda / wrong device_id & transfers outputs back to CPU execution_device
    - Qwen2.5-VL uses OpenAI CLIP mean/std while Qwen3-VL uses [0.5, 0.5, 0.5]
    - vision_out_num_deepstack aligns to metadata 1..3 layers even when wrapped.visual has 3 defaults
    - @console_safe_methods is on _HostEmbedRowReader (not _read_coalesced_rows)
    - v0.0.30 engine omits 'vision_config' from qf_clip_probe/create (0 QF:CA_CLP_CFG_KEY!)
    - sibling config.json create/edit/delete invalidates FastCLIP cache key."""
    with _ensure_comfy_stubs():
        import qf_capi  # noqa: PLC0415
        from qf_internal.clip import comfy_adapter as ca
        from qf_internal.clip import holder as hl
        from qf_internal.clip import node as cn
        from qf_internal.clip import probe_config as pc

        # 1) @console_safe_methods placement on _HostEmbedRowReader (not _read_coalesced_rows)
        ca_src = (_REPO_ROOT / "qf_internal" / "clip" / "comfy_adapter.py").read_text(encoding="utf-8")
        assert "@_qfe.console_safe_methods\ndef _read_coalesced_rows(" not in ca_src
        assert "@_qfe.console_safe_methods\nclass _HostEmbedRowReader:" in ca_src

        # 2) Qwen2.5-VL vs Qwen3-VL image normalization
        class Qwen25_7BVLI:
            pass

        class _VMod25:
            patch_size = 14
            spatial_merge_size = 2
            temporal_patch_size = 2

        class _VMod3:
            patch_size = 16
            spatial_merge_size = 2
            temporal_patch_size = 2
            deepstack_merger_list = [object(), object(), object()]
            deepstack_visual_indexes = [8, 16, 24]

        w25 = Qwen25_7BVLI()
        w25.visual = _VMod25()
        w3 = SimpleNamespace(visual=_VMod3(), model_type="qwen3vl_8b")

        m25, s25 = ca._resolve_vision_image_norm(w25, w25.visual, arch=qf_capi.QF_CLIP_ARCH_QWEN25_VL, has_deepstack=False)
        m3, s3 = ca._resolve_vision_image_norm(w3, w3.visual, arch=qf_capi.QF_CLIP_ARCH_QWEN3, has_deepstack=True)
        assert abs(m25[0] - 0.48145466) < 1e-6 and abs(s25[0] - 0.26862954) < 1e-6
        assert m3 == [0.5, 0.5, 0.5] and s3 == [0.5, 0.5, 0.5]

        # Patchify numerical check: zero image -> -mean/std (different for Qwen2.5-VL vs Qwen3-VL!)
        img_zero = torch.zeros((1, 28, 28, 3), dtype=torch.float32)
        p25, _, _, has_ds25, k25, _ = ca._prepare_native_vision_patches_and_grid(
            w25, {"type": "image", "data": img_zero}, torch, arch=qf_capi.QF_CLIP_ARCH_QWEN25_VL
        )
        assert has_ds25 is False and k25 == 0
        # For zero input, R channel becomes -0.48145466 / 0.26862954 ≈ -1.79226 (NOT -1.0!)
        assert abs(float(p25[0, 0].item()) - (-0.48145466 / 0.26862954)) < 1e-3

        # 3) DeepStack 1..3 alignment: metadata/cfg_snapshot specifies 2 layers [8, 16] while v_mod has 3 defaults
        fake_holder_2ds = SimpleNamespace(
            info=SimpleNamespace(arch=qf_capi.QF_CLIP_ARCH_QWEN3),
            _cfg_snapshot={"vision_config": {"deepstack_visual_indexes": [8, 16]}},
        )
        img_32 = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        _p3, _g3, _gi3, has_ds3, k3, _m3 = ca._prepare_native_vision_patches_and_grid(
            w3, {"type": "image", "data": img_32}, torch, holder=fake_holder_2ds
        )
        assert has_ds3 is True and k3 == 2

        # 4) encode_vision device validation (wrong cuda:1 -> ValueError) + CPU return transfer + 2-layer deepstack
        ckpt = tmp_path / "vis_r2.safetensors"
        ckpt.write_bytes(b"0" * 64)
        seen_num_ds: list[int] = []

        class _FakeVisLib:
            def qf_clip_create(self, _p, _cfg, out_h):
                out_h._obj.value = 0x7788
                return qf_capi.QF_OK

            def qf_clip_destroy(self, _h):
                return qf_capi.QF_OK

            def qf_clip_get_stats(self, _h, buf, cap, out_len):
                payload = json.dumps(
                    {"vision_tower_native_supported": True, "vision_spatial_merge_size": 2, "vision_num_deepstack": 2}
                ).encode("utf-8") + b"\x00"
                out_len._obj.value = len(payload)
                if buf and cap >= len(payload):
                    ctypes.memmove(buf, payload, len(payload))
                return qf_capi.QF_OK

            def qf_clip_encode(self, _h, params_ptr):
                v2 = ctypes.cast(params_ptr, ctypes.POINTER(qf_capi.QFClipEncodeParamsV2)).contents
                seen_num_ds.append(int(v2.vision_out_num_deepstack))
                return qf_capi.QF_OK

            def qf_clip_resident_vram_bytes(self, _h, out_b):
                out_b._obj.value = 0
                return qf_capi.QF_OK

        info_v = qf_capi.QFClipInfo(
            struct_size=ctypes.sizeof(qf_capi.QFClipInfo),
            arch=qf_capi.QF_CLIP_ARCH_QWEN3,
            hidden_size=8,
            num_layers=4,
            act_dtype=qf_capi.QF_DTYPE_FP32,
            has_vision_tower=1,
            supports_current_sm=1,
            estimated_weight_bytes=1 << 20,
        )
        h_v = hl._FastClipHandleHolder(
            lib=_FakeVisLib(),
            clip_handle=None,
            info=info_v,
            device_id=0,
            unload_after_encode=False,
            real_path=str(ckpt),
            cfg_snapshot={
                "attn_backend": "auto",
                "sparse_attn": "off",
                "enable_cuda_graph": "auto",
                "arch_hint": qf_capi.QF_CLIP_ARCH_QWEN3,
                "vision_config": {"deepstack_visual_indexes": [8, 16]},
            },
            ckpt_stat4=pc._clip_stat4_regular(str(ckpt)),
            lazy_open=True,
        )
        try:
            patches = torch.zeros((4, 16), dtype=torch.float32)
            grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
            # Negative: wrong CUDA device index cuda:1 on device_id=0 holder -> ValueError!
            with pytest.raises(ValueError, match="execution_device must target cuda:0"):
                h_v.encode_vision(
                    vision_patches=patches,
                    grid_thw=grid,
                    num_deepstack=2,
                    execution_device=torch.device("cuda", 1),
                    torch_mod=torch,
                )
            # Positive: num_deepstack=3 aligns down to engine's 2 deepstack layers; when native outputs live on
            # cuda:0 (requires_dev_ptrs=True) and caller requests execution_device="cpu", tensors actually
            # transfer from cuda:0 -> cpu!
            to_transfers: list[tuple[Any, Any]] = []

            class _FakeCudaBuf:
                def __init__(self, shape, dtype, dev):
                    self._cpu = torch.zeros(shape, dtype=dtype)
                    self.device = dev
                    self.dtype = dtype

                def data_ptr(self) -> int:
                    return int(self._cpu.data_ptr())

                def numel(self) -> int:
                    return int(self._cpu.numel())

                def element_size(self) -> int:
                    return int(self._cpu.element_size())

                def to(self, **kw):
                    to_transfers.append((self.device, kw.get("device")))
                    return self._cpu.to(**kw)

            h_v.lib._qf_requires_device_ptrs = True  # type: ignore[attr-defined]
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0xCAFE)),
                mock.patch.object(
                    h_v,
                    "_alloc_scratch_buf_oom_safe",
                    side_effect=lambda _tm, shape, dt, dev: _FakeCudaBuf(shape, dt, dev),
                ),
            ):
                out_v, ds_v = h_v.encode_vision(
                    vision_patches=patches,
                    grid_thw=grid,
                    num_deepstack=3,
                    execution_device="cpu",
                    torch_mod=torch,
                )
            assert seen_num_ds == [2]
            assert len(ds_v) == 2
            assert len(to_transfers) == 3  # out_buf + 2 deepstack buffers actually moved cuda:0 -> cpu!
            assert all(src == torch.device("cuda", 0) and dst == torch.device("cpu") for src, dst in to_transfers)
            assert out_v.device.type == "cpu" and all(d.device.type == "cpu" for d in ds_v)
        finally:
            h_v.close()

        # 5) LIVE WIN30X ABBA FIX: v0.0.30 engine omits 'vision_config' from qf_clip_probe/create (0 QF:CA_CLP_CFG_KEY!)
        qwen3_tensors = {
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]},
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "visual.blocks.0.attn.qkv.weight": {"dtype": "BF16", "shape": [3840, 1280]},
            "visual.deepstack_merger_list.0.norm.weight": {"dtype": "BF16", "shape": [1280]},
            "visual.deepstack_merger_list.1.norm.weight": {"dtype": "BF16", "shape": [1280]},
            "visual.deepstack_merger_list.2.norm.weight": {"dtype": "BF16", "shape": [1280]},
        }
        lib_v030 = SimpleNamespace(qf_version=lambda: b"0.0.30")
        lib_v031 = SimpleNamespace(qf_version=lambda: b"0.0.31")
        assert pc._engine_supports_clip_vision_config(lib_v030) is False
        assert pc._engine_supports_clip_vision_config(lib_v031) is True

        cfg_30 = pc._build_clip_config_json(
            "minimax",
            qwen3_tensors,
            qf_capi.QF_CLIP_ARCH_QWEN3,
            include_vision_config=pc._engine_supports_clip_vision_config(lib_v030),
        )
        cfg_31 = pc._build_clip_config_json(
            "minimax",
            qwen3_tensors,
            qf_capi.QF_CLIP_ARCH_QWEN3,
            include_vision_config=pc._engine_supports_clip_vision_config(lib_v031),
        )
        assert cfg_30 is not None and "vision_config" not in json.loads(cfg_30.decode("utf-8"))
        assert json.loads(cfg_30.decode("utf-8")) == {"rope_theta": 5000000.0}
        assert cfg_31 is not None and json.loads(cfg_31.decode("utf-8"))["vision_config"] == {
            "deepstack_visual_indexes": [8, 16, 24]
        }
        # Sanitizer strips vision_config defensively when targeting v0.0.30
        san_30 = pc._sanitize_clip_config_json_for_lib(cfg_31, lib_v030)
        assert san_30 is not None and "vision_config" not in json.loads(san_30.decode("utf-8"))
        assert pc._sanitize_clip_config_json_for_lib(b'{"vision_config":{"deepstack_visual_indexes":[8]}}', lib_v030) is None
        assert pc._sanitize_clip_config_json_for_lib(cfg_31, lib_v031) == cfg_31

        # End-to-end node-level QuantFuncFastCLIP.load_clip() against a strict v0.0.30 mock DLL that rejects
        # unknown 'vision_config' with QF:CA_CLP_CFG_KEY (matching real win30x ABBA failure!) + mutation check!
        st_v30 = tmp_path / "h3_qwen3vl_v030.safetensors"
        hdr_v30 = {
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128], "data_offsets": [0, 256]},
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [2560], "data_offsets": [256, 5376]},
            "model.layers.0.self_attn.q_proj.weight": {"dtype": "I8", "shape": [16, 16], "data_offsets": [5376, 5632]},
            "model.layers.0.self_attn.q_proj.comfy_quant": {"dtype": "U8", "shape": [40], "data_offsets": [5632, 5672]},
            "visual.blocks.0.attn.qkv.weight": {"dtype": "BF16", "shape": [16, 16], "data_offsets": [5672, 6184]},
            "visual.deepstack_merger_list.0.norm.weight": {"dtype": "BF16", "shape": [16], "data_offsets": [6184, 6216]},
            "visual.deepstack_merger_list.1.norm.weight": {"dtype": "BF16", "shape": [16], "data_offsets": [6216, 6248]},
            "visual.deepstack_merger_list.2.norm.weight": {"dtype": "BF16", "shape": [16], "data_offsets": [6248, 6280]},
        }
        hdr_v30_b = json.dumps(hdr_v30).encode("utf-8")
        cq_v30 = b'{"format":"int8_tensorwise","convrot":1}'
        assert len(cq_v30) == 40
        payload_v30 = bytearray(6280)
        payload_v30[5632:5672] = cq_v30
        st_v30.write_bytes(len(hdr_v30_b).to_bytes(8, "little") + hdr_v30_b + bytes(payload_v30))

        class _StrictV030ClipLib:
            _qf_has_clip_api = True

            def __init__(self):
                self.probe_cfgs: list[dict] = []
                self.create_cfgs: list[dict] = []
                self._last_err = b""

            def qf_version(self):
                return b"0.0.30"

            def qf_last_error(self):
                return self._last_err

            def _check_cfg(self, cfg_ptr, dst_list):
                raw_json = cfg_ptr._obj.config_json_utf8
                parsed = json.loads(raw_json.decode("utf-8")) if raw_json else {}
                dst_list.append(parsed)
                if "vision_config" in parsed:
                    self._last_err = b"QF:CA_CLP_CFG_KEY"
                    return 1
                return qf_capi.QF_OK

            def qf_clip_probe(self, _p, cfg_ptr, out_info):
                st = self._check_cfg(cfg_ptr, self.probe_cfgs)
                if st != qf_capi.QF_OK:
                    return st
                out_info._obj.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                out_info._obj.arch = qf_capi.QF_CLIP_ARCH_QWEN3
                out_info._obj.hidden_size = 2560
                out_info._obj.num_layers = 36
                out_info._obj.act_dtype = qf_capi.QF_DTYPE_BF16
                out_info._obj.has_vision_tower = 1
                out_info._obj.supports_current_sm = 1
                out_info._obj.estimated_weight_bytes = 1 << 20
                return qf_capi.QF_OK

            def qf_clip_create(self, _p, cfg_ptr, out_h):
                st = self._check_cfg(cfg_ptr, self.create_cfgs)
                if st != qf_capi.QF_OK:
                    return st
                out_h._obj.value = 0x3030
                return qf_capi.QF_OK

            def qf_clip_destroy(self, _h):
                return qf_capi.QF_OK

            def qf_clip_resident_vram_bytes(self, _h, out_b):
                out_b._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_get_info(self, *_a):
                return qf_capi.QF_OK

            def qf_clip_encode(self, *_a):
                return qf_capi.QF_OK

            def qf_clip_set_runtime_options(self, *_a):
                return qf_capi.QF_OK

            def qf_clip_unload_vram(self, *_a):
                return qf_capi.QF_OK

            def qf_clip_get_stats(self, *_a):
                return qf_capi.QF_OK

        strict_v30 = _StrictV030ClipLib()
        fp_v30 = SimpleNamespace(
            get_full_path_or_raise=lambda _k, _n: str(st_v30),
            get_folder_paths=lambda _k: [],
        )
        loader_v30 = cn.QuantFuncFastCLIP()
        with cn._CLIP_CACHE_LOCK:
            cn._CLIP_CACHE.clear()
        (clip_v30,) = loader_v30.load_clip(
            st_v30.name,
            type="minimax",
            _folder_paths=fp_v30,
            _lib=strict_v30,
            _native_builder=lambda **kw: SimpleNamespace(_qf_fast_clip_holder=kw["holder"]),
            unload_after_encode=False,
        )
        # Trigger lazy reopen / qf_clip_create too!
        clip_v30._qf_fast_clip_holder._ensure_handle_open()
        clip_v30._qf_fast_clip_holder.close()
        with cn._CLIP_CACHE_LOCK:
            cn._CLIP_CACHE.clear()
        assert strict_v30.probe_cfgs and strict_v30.probe_cfgs[0] == {"rope_theta": 5000000.0}
        assert all("vision_config" not in c for c in strict_v30.probe_cfgs)
        assert strict_v30.create_cfgs and strict_v30.create_cfgs[0] == {"rope_theta": 5000000.0}
        assert all("vision_config" not in c for c in strict_v30.create_cfgs)

        # Mutation: if _engine_supports_clip_vision_config wrongly returns True on v0.0.30, load_clip FAILS with QF:CA_CLP_CFG_KEY!
        strict_v30_mut = _StrictV030ClipLib()
        with mock.patch.object(pc, "_engine_supports_clip_vision_config", return_value=True):
            with pytest.raises(RuntimeError, match="QF:CA_CLP_CFG_KEY"):
                loader_v30.load_clip(
                    st_v30.name,
                    type="minimax",
                    _folder_paths=fp_v30,
                    _lib=strict_v30_mut,
                    _native_builder=lambda **kw: SimpleNamespace(_qf_fast_clip_holder=kw["holder"]),
                    unload_after_encode=False,
                )

        # 5b) LIVE WIN30X ABBA CATCH: v0.0.30 DLL reports native vision unsupported & falls back to PyTorch
        #     vision encoder instead of calling native encode_vision() and hitting QF:CA_CLPE_ARG!
        class _StrictV030VisionRejectLib(_StrictV030ClipLib):
            def __init__(self):
                super().__init__()
                self.encode_calls = 0

            def qf_clip_encode(self, _h, params_ptr):
                self.encode_calls += 1
                self._last_err = b"QF:CA_CLPE_ARG"
                return 1

        vis_v30_lib = _StrictV030VisionRejectLib()
        h_v30_vis = hl._FastClipHandleHolder(
            lib=vis_v30_lib,
            clip_handle=None,
            info=info_v,
            device_id=0,
            unload_after_encode=False,
            real_path=str(st_v30),
            cfg_snapshot={"attn_backend": "auto", "sparse_attn": "off", "enable_cuda_graph": "auto"},
            ckpt_stat4=pc._clip_stat4_regular(str(st_v30)),
            lazy_open=True,
        )
        try:
            # probe_vision_capability() reports native vision unsupported on v0.0.30
            cap_v30 = h_v30_vis.probe_vision_capability()
            assert cap_v30.get("vision_tower_native_supported") is False
            assert cap_v30.get("disabled_by_env") is False
            # Direct encode_vision() raises QFFastClipUnsupportedError BEFORE calling qf_clip_encode!
            with pytest.raises(hl.QFFastClipUnsupportedError, match="Engine >= 0.0.31"):
                h_v30_vis.encode_vision(
                    vision_patches=patches,
                    grid_thw=grid,
                    num_deepstack=2,
                    execution_device="cpu",
                    torch_mod=torch,
                )
            assert vis_v30_lib.encode_calls == 0

            # Real _attach_fast_clip_adapters() vision hook skips native encode_vision and runs PyTorch fallback cleanly!
            import comfy.model_patcher as _cmp  # noqa: PLC0415

            pytorch_vis_calls: list[Any] = []

            class _FakeV030Transformer(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.visual = _VMod3()
                    self.model_type = "qwen3vl_8b"
                    self.p = torch.nn.Parameter(torch.zeros(1))

                def preprocess_embed(self, embed, device):
                    pytorch_vis_calls.append(device)
                    return (torch.ones((1, 8), dtype=torch.float32), {"grid": [[1, 2, 2]], "deepstack": []})

            class _FakeV030Sub(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.transformer = _FakeV030Transformer()
                    self.device = torch.device("cpu")

            class _FakeV030CondStage(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.qwen3vl = _FakeV030Sub()
                    self.device = torch.device("cpu")

            class _FakeV030Patcher:
                def __init__(self, model, load_device=None, offload_device=None, size=0, weight_inplace_update=False):
                    self.model = model
                    self.load_device = load_device
                    self.offload_device = offload_device
                    self.size = int(size)
                    self.weight_inplace_update = weight_inplace_update
                    self.patches_uuid = 1
                    self.forced_hooks = None
                    self.hook_mode = None

                def model_size(self) -> int:
                    return int(self.size)

                def apply_hooks(self, *_a, **_kw):
                    return None

            c_v30 = SimpleNamespace(cond_stage_model=_FakeV030CondStage())
            c_v30.patcher = _FakeV030Patcher(
                c_v30.cond_stage_model,
                load_device=torch.device("cpu"),
                offload_device=torch.device("cpu"),
            )
            orig_mp_cls = getattr(_cmp, "ModelPatcher", None)
            _cmp.ModelPatcher = _FakeV030Patcher  # type: ignore[attr-defined]
            cutils_orig = sys.modules.get("comfy.utils")
            if cutils_orig is None:
                import types as _types  # noqa: PLC0415

                sys.modules["comfy.utils"] = _types.ModuleType("comfy.utils")
            try:
                ca._attach_fast_clip_adapters(c_v30, h_v30_vis, {}, torch)
            finally:
                if orig_mp_cls is not None:
                    _cmp.ModelPatcher = orig_mp_cls  # type: ignore[attr-defined]
                if cutils_orig is None:
                    sys.modules.pop("comfy.utils", None)

            nat_out = c_v30.cond_stage_model.qwen3vl.transformer.preprocess_embed(
                {"type": "image", "data": torch.zeros((1, 32, 32, 3), dtype=torch.float32)},
                torch.device("cpu"),
            )
            assert len(pytorch_vis_calls) == 1, "v0.0.30 must fall back cleanly to PyTorch vision encoder"
            assert vis_v30_lib.encode_calls == 0, "v0.0.30 must NEVER call native qf_clip_encode for vision"
            assert isinstance(nat_out, tuple) and nat_out[0].shape == (1, 8)

            # Mutation: forcing _engine_supports_clip_vision_config=True on v0.0.30 reproduces QF:CA_CLPE_ARG failure!
            with mock.patch.object(pc, "_engine_supports_clip_vision_config", return_value=True):
                with pytest.raises(RuntimeError, match="QF:CA_CLPE_ARG"):
                    h_v30_vis.encode_vision(
                        vision_patches=patches,
                        grid_thw=grid,
                        num_deepstack=2,
                        execution_device="cpu",
                        torch_mod=torch,
                    )
        finally:
            h_v30_vis.close()

        # 6) Sibling config.json create / edit / delete invalidates FastCLIP cache key!
        cache_dir = tmp_path / "clip_cfg_cache"
        cache_dir.mkdir()
        ckpt_c = cache_dir / "model.safetensors"
        ckpt_c.write_bytes(b"ABCD" * 16)
        st4 = cn._ckpt_stat4(str(ckpt_c))
        k_absent = cn._build_clip_cache_key(
            lib_v031, str(ckpt_c), st4, "minimax",
            attention_backend="int8", sparse_attn="off", dev_id=0, vram_budget_mb=0,
            enable_cuda_graph="auto", unload_after_encode=False, emb_dir=None,
        )
        cfg_file = cache_dir / "config.json"
        cfg_file.write_text(json.dumps({"vision_config": {"deepstack_visual_indexes": [8, 16]}}), encoding="utf-8")
        k_created = cn._build_clip_cache_key(
            lib_v031, str(ckpt_c), st4, "minimax",
            attention_backend="int8", sparse_attn="off", dev_id=0, vram_budget_mb=0,
            enable_cuda_graph="auto", unload_after_encode=False, emb_dir=None,
        )
        cfg_file.write_text(json.dumps({"vision_config": {"deepstack_visual_indexes": [4, 12, 20]}}), encoding="utf-8")
        k_edited = cn._build_clip_cache_key(
            lib_v031, str(ckpt_c), st4, "minimax",
            attention_backend="int8", sparse_attn="off", dev_id=0, vram_budget_mb=0,
            enable_cuda_graph="auto", unload_after_encode=False, emb_dir=None,
        )
        cfg_file.unlink()
        k_deleted = cn._build_clip_cache_key(
            lib_v031, str(ckpt_c), st4, "minimax",
            attention_backend="int8", sparse_attn="off", dev_id=0, vram_budget_mb=0,
            enable_cuda_graph="auto", unload_after_encode=False, emb_dir=None,
        )
        assert k_absent != k_created
        assert k_created != k_edited
        assert k_deleted == k_absent
