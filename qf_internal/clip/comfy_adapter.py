"""L2 FastCLIP submodule `comfy_adapter`."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import contextlib
import inspect
import math
import os
import sys
import threading
import types
from types import SimpleNamespace
from typing import Any
import weakref

from . import probe_config as _pc
from . import holder as _hl
from ..runtime_policy import _engine_facade as _qfe
from ..introspection import safetensors_header as _qfh
from ..introspection import telemetry as _qf_tel
from .. import _facade as _qf_fac_c
_qf_capi = _qf_fac_c.import_root_module('qf_capi', __name__)

_AUX_COALESCE_MAX_GAP_BYTES = 4 * 1024 * 1024
_AUX_COALESCE_MAX_SPAN_BYTES = 64 * 1024 * 1024
_SPAN_ALIGN_BYTES = 16
_SPAN_ALIGN_MASK = ~(_SPAN_ALIGN_BYTES - 1)
_AUX_ZERO_COPY_MIN_UTIL = 0.90
_VISION_H2D_CHUNK_BYTES = 64 * 1024 * 1024
_VISION_H2D_RING_SLOTS = 2
_BG_VISION_PREFETCH_ENV = "QF_CLIP_BG_VISION_PREFETCH"
_KEEP_VISION_RESIDENT_ENV = "QF_KEEP_VISION_RESIDENT"
_BG_VISION_JOIN_TIMEOUT_SEC = 5.0
_BG_VISION_RAM_SAFETY_MULT = 4
_EMBED_COALESCE_MAX_GAP_BYTES = 64 * 1024
_EMBED_COALESCE_MAX_SPAN_BYTES = 4 * 1024 * 1024


def _coalesce_st_spans(
    items: list[tuple[str, int, int]],
    *,
    max_gap: int = _AUX_COALESCE_MAX_GAP_BYTES,
    max_span: int = _AUX_COALESCE_MAX_SPAN_BYTES,
) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
    """Sort tensor byte ranges by offset, down-align span starts to 16 B, and coalesce nearby spans."""
    if not items:
        return []
    ordered = sorted(items, key=lambda rec: (rec[1], rec[2], rec[0]))
    spans: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    cur_lo, cur_hi = ordered[0][1], ordered[0][2]
    aligned_lo = cur_lo & _SPAN_ALIGN_MASK
    cur_group: list[tuple[str, int, int]] = [ordered[0]]
    for rec in ordered[1:]:
        _key, lo, hi = rec
        new_hi = hi if hi > cur_hi else cur_hi
        if (lo - cur_hi) <= max_gap and (new_hi - aligned_lo) <= max_span:
            cur_hi = new_hi
            cur_group.append(rec)
        else:
            spans.append((aligned_lo, cur_hi, cur_group))
            cur_lo, cur_hi = lo, hi
            aligned_lo = cur_lo & _SPAN_ALIGN_MASK
            cur_group = [rec]
    spans.append((aligned_lo, cur_hi, cur_group))
    return spans


def _merged_interval_bytes(group: list[tuple[str, int, int]]) -> int:
    """Return total unique covered bytes across [lo, hi) intervals in group."""
    total = 0
    prev_hi = -1
    for _key, lo, hi in sorted(group, key=lambda rec: (rec[1], rec[2])):
        if hi <= lo:
            continue
        start = lo if lo > prev_hi else prev_hi
        if hi > start:
            total += hi - start
            prev_hi = hi
    return total


def _read_exact_into(fh: Any, buf: bytearray, key_hint: str) -> None:
    """Read exactly len(buf) bytes from fh at current offset into owned bytearray."""
    total = len(buf)
    if total == 0:
        return
    if hasattr(fh, "readinto"):
        pos = 0
        mv = memoryview(buf)
        try:
            while pos < total:
                got = fh.readinto(mv[pos:])
                if got is None or int(got) <= 0:
                    raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key_hint!r}")
                pos += int(got)
        finally:
            mv.release()
        return
    raw = fh.read(total)
    if raw is None or len(raw) != total:
        raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key_hint!r}")
    buf[:] = raw


def _read_coalesced_st_spans(
    fh: Any,
    data_start: int,
    spans: list[tuple[int, int, list[tuple[str, int, int]]]],
    file_size: int,
) -> dict[str, tuple[bytearray, int, int]]:
    """Read each coalesced span into its OWN independent bytearray (zero cross-span aliasing)."""
    out: dict[str, tuple[bytearray, int, int]] = {}
    for span_lo, span_hi, group in spans:
        first_key = group[0][0]
        if span_lo < 0 or span_hi < span_lo or int(data_start) + span_hi > int(file_size):
            raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {first_key!r}")
        span_len = span_hi - span_lo
        # Each span MUST own its own buffer so zero-copy torch.frombuffer views are never overwritten.
        span_buf = bytearray(span_len)
        if span_len > 0:
            fh.seek(int(data_start) + span_lo)
            _read_exact_into(fh, span_buf, first_key)
        for key, lo, hi in group:
            out[key] = (span_buf, lo - span_lo, hi - lo)
    return out


def _tensor_from_owned_span(
    span_entry: tuple[bytearray, int, int],
    info: Mapping[str, Any],
    key: str,
    torch_mod: Any,
    *,
    allow_shared_span_view: bool = False,
) -> Any:
    """Create a tensor view directly over an owned span buffer with dtype alignment validation."""
    span_buf, rel_off, nbytes = span_entry
    dt = _pc._safetensors_dtype_to_torch(info["dtype"], torch_mod)
    shape = tuple(info["shape"])
    if rel_off < 0 or nbytes < 0 or (rel_off + nbytes) > len(span_buf):
        raise RuntimeError(
            f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r} "
            f"(offset={rel_off}, nbytes={nbytes}, span={len(span_buf)})"
        )
    if nbytes == 0:
        return torch_mod.empty(shape, dtype=dt)
    itemsize = int(getattr(dt, "itemsize", 0) or 0)
    if itemsize <= 0 and hasattr(torch_mod, "empty"):
        itemsize = int(torch_mod.empty((), dtype=dt).element_size())
    if itemsize <= 0 or (nbytes % itemsize) != 0:
        raise RuntimeError(
            f"QuantFuncFastCLIP: misaligned auxiliary tensor {key!r} "
            f"(offset={rel_off}, {nbytes} bytes for {dt})"
        )
    count = nbytes // itemsize
    # If the safetensors tensor offset is not a multiple of itemsize (e.g. unpadded a8w4 checkpoints
    # emitted by qf_clip_convert.py with 82-byte .comfy_quant entries), NEVER expose an unaligned
    # zero-copy view; copy into a freshly aligned independent bytearray instead.
    if (rel_off % itemsize) != 0:
        aligned_buf = bytearray(span_buf[rel_off : rel_off + nbytes])
        return torch_mod.frombuffer(aligned_buf, dtype=dt, count=count, offset=0).reshape(shape)
    view = torch_mod.frombuffer(span_buf, dtype=dt, count=count, offset=rel_off).reshape(shape)
    # Clone whenever span_buf holds multiple tensors or gap slack (unless caller opted into
    # dense shared-span zero-copy view) so a tiny surviving tensor never pins a multi-MiB buffer.
    if not allow_shared_span_view and (len(span_buf) != nbytes or rel_off != 0):
        return view.clone()
    return view


def _resolve_aux_target_dtype(
    load_dev: Any,
    cmm_mod: Any,
    holder: _hl._FastClipHandleHolder,
    torch_mod: Any,
) -> Any:
    if cmm_mod.supports_cast(load_dev, torch_mod.bfloat16):
        return torch_mod.bfloat16
    if getattr(load_dev, "type", None) == "cuda" and int(holder.info.act_dtype) == _qf_capi.QF_DTYPE_FP16:
        return torch_mod.float16
    return torch_mod.float32


def _cast_float_aux_to_dtype(t: Any, target_dtype: Any, torch_mod: Any, fp16_max: float) -> Any:
    if target_dtype == torch_mod.float16:
        t_f32 = t.float()
        t_f32 = torch_mod.where(
            torch_mod.isfinite(t_f32),
            t_f32.clamp(-fp16_max, fp16_max),
            t_f32,
        )
        return t_f32.to(dtype=torch_mod.float16)
    return t.to(dtype=target_dtype)


def _dequant_fp8_aux_to_dtype(w_fp8: Any, scale_t: Any | None, torch_mod: Any, target_dtype: Any) -> Any:
    w_f32 = w_fp8.float()
    if scale_t is not None:
        s_f32 = scale_t.float()
        if int(s_f32.numel()) == 0:
            raise RuntimeError(
                f"QuantFuncFastCLIP: invalid empty FP8 scale shape {tuple(int(d) for d in s_f32.shape)}"
            )
        if int(s_f32.numel()) == 1:
            s_view = s_f32.reshape(())
        elif s_f32.ndim == 1 and w_f32.ndim >= 1 and int(s_f32.shape[0]) == int(w_f32.shape[0]):
            s_view = s_f32.reshape((int(w_f32.shape[0]),) + (1,) * (w_f32.ndim - 1))
        elif w_f32.ndim == 2 and s_f32.ndim == 2:
            if (
                int(w_f32.shape[0]) % int(s_f32.shape[0]) == 0
                and int(w_f32.shape[1]) % int(s_f32.shape[1]) == 0
                and tuple(int(d) for d in s_f32.shape) != tuple(int(d) for d in w_f32.shape)
            ):
                s_view = s_f32.repeat_interleave(int(w_f32.shape[0]) // int(s_f32.shape[0]), dim=0).repeat_interleave(
                    int(w_f32.shape[1]) // int(s_f32.shape[1]), dim=1
                )
            else:
                s_view = s_f32
        else:
            s_view = s_f32
        w_f32 = w_f32 * s_view
    return _cast_float_aux_to_dtype(w_f32, target_dtype, torch_mod, float(_pc._clip_limits().fp16_finite_max))


def _dequant_fp8_aux_to_bf16(w_fp8: Any, scale_t: Any | None, torch_mod: Any) -> Any:
    return _dequant_fp8_aux_to_dtype(w_fp8, scale_t, torch_mod, torch_mod.bfloat16)


def _dequant_int8_aux_to_dtype(
    w_i8: Any,
    scale_t: Any | None,
    cq: Mapping[str, Any],
    torch_mod: Any,
    target_dtype: Any,
    key: str,
) -> Any:
    if scale_t is None:
        raise RuntimeError(f"QuantFuncFastCLIP: int8 auxiliary weight {key!r} requires .weight_scale or .scale_weight")
    w_f32 = w_i8.to(dtype=torch_mod.float32)
    s_f32 = scale_t.to(dtype=torch_mod.float32)
    if not bool(torch_mod.isfinite(s_f32).all().item()):
        raise RuntimeError(f"QuantFuncFastCLIP: non-finite scale for int8 auxiliary weight {key!r}")
    if int(s_f32.numel()) == 1:
        s_view = s_f32.reshape(())
    elif s_f32.ndim == 1 and w_f32.ndim >= 1 and int(s_f32.shape[0]) == int(w_f32.shape[0]):
        s_view = s_f32.reshape((int(w_f32.shape[0]),) + (1,) * (w_f32.ndim - 1))
    elif (
        s_f32.ndim == 2
        and w_f32.ndim == 2
        and tuple(int(d) for d in s_f32.shape) in ((int(w_f32.shape[0]), 1), (int(w_f32.shape[0]), int(w_f32.shape[1])))
    ):
        s_view = s_f32
    else:
        raise RuntimeError(
            f"QuantFuncFastCLIP: incompatible int8 scale shape {tuple(int(d) for d in s_f32.shape)} "
            f"for auxiliary weight {key!r} {tuple(int(d) for d in w_f32.shape)}"
        )
    y = w_f32 * s_view
    if cq.get("convrot") is True:
        lim = _pc._clip_limits()
        raw_gs = cq.get("convrot_groupsize", lim.convrot_gs)
        if isinstance(raw_gs, bool) or not isinstance(raw_gs, int) or raw_gs != int(lim.convrot_gs):
            raise RuntimeError(
                f"QuantFuncFastCLIP: int8 auxiliary weight {key!r} requires convrot_groupsize=={lim.convrot_gs}"
            )
        y = _apply_regular_diamond_h256_f32(y, torch_mod)
    return _cast_float_aux_to_dtype(y, target_dtype, torch_mod, float(_pc._clip_limits().fp16_finite_max))


def _dequant_nvfp4_aux_to_dtype(
    w_u8: Any,
    ws_t: Any | None,
    ws2_t: Any | None,
    pqs_t: Any | None,
    cq: Mapping[str, Any],
    torch_mod: Any,
    target_dtype: Any,
    key: str,
) -> Any:
    if w_u8.ndim != 2 or w_u8.dtype != torch_mod.uint8:
        raise RuntimeError(f"QuantFuncFastCLIP: nvfp4 auxiliary weight {key!r} must be 2D U8")
    n = int(w_u8.shape[0])
    k_half = int(w_u8.shape[1])
    k = k_half * 2
    if n <= 0 or k <= 0 or (k % 16) != 0:
        raise RuntimeError(
            f"QuantFuncFastCLIP: invalid nvfp4 auxiliary weight shape {(n, k_half)} for {key!r}"
        )
    if ws_t is None or ws_t.ndim != 2:
        raise RuntimeError(f"QuantFuncFastCLIP: nvfp4 auxiliary weight {key!r} requires 2D .weight_scale")
    fp8_dt = getattr(torch_mod, "float8_e4m3fn", None)
    if ws_t.dtype == torch_mod.uint8:
        ws_u8 = ws_t
    elif fp8_dt is not None and ws_t.dtype == fp8_dt:
        ws_u8 = ws_t.view(torch_mod.uint8)
    else:
        raise RuntimeError(
            f"QuantFuncFastCLIP: unsupported nvfp4 .weight_scale dtype {ws_t.dtype!r} for {key!r}"
        )

    raw_convrot = cq.get("convrot")
    if raw_convrot is not None and not isinstance(raw_convrot, bool):
        raise RuntimeError(f"QuantFuncFastCLIP: nvfp4 convrot must be bool for {key!r}, got {raw_convrot!r}")
    if raw_convrot is True:
        raise RuntimeError(f"QuantFuncFastCLIP: nvfp4 auxiliary weight {key!r} with convrot=True is unsupported")
    rot_kind_raw = cq.get("rot_kind")
    if rot_kind_raw is not None and not (
        isinstance(rot_kind_raw, str) and rot_kind_raw.strip().lower() in ("", "none")
    ):
        raise RuntimeError(
            f"QuantFuncFastCLIP: nvfp4 auxiliary weight {key!r} with rot_kind={rot_kind_raw!r} is unsupported"
        )
    raw_d1_fused = cq.get("d1_fused")
    if raw_d1_fused is not None and (not isinstance(raw_d1_fused, bool) or raw_d1_fused):
        raise RuntimeError(
            f"QuantFuncFastCLIP: nvfp4 auxiliary weight {key!r} with d1_fused={raw_d1_fused!r} is unsupported"
        )

    k_sb_raw = k // 16
    n_pad_128 = ((n + 127) // 128) * 128
    k_sb_pad_4 = ((k_sb_raw + 3) // 4) * 4
    rowmajor_sf_raw = cq.get("rowmajor_sf")
    if rowmajor_sf_raw is not None and not isinstance(rowmajor_sf_raw, bool):
        raise RuntimeError(
            f"QuantFuncFastCLIP: nvfp4 rowmajor_sf must be bool for {key!r}, got {rowmajor_sf_raw!r}"
        )
    sf_layout_raw = cq.get("sf_layout")
    if sf_layout_raw is not None and not isinstance(sf_layout_raw, str):
        raise RuntimeError(
            f"QuantFuncFastCLIP: nvfp4 sf_layout must be string for {key!r}, got {sf_layout_raw!r}"
        )
    sf_layout_str = str(sf_layout_raw).strip().lower() if isinstance(sf_layout_raw, str) else ""
    if sf_layout_str == "swizzle_32_4_4" and rowmajor_sf_raw is True:
        raise RuntimeError(
            f"QuantFuncFastCLIP: conflicting nvfp4 sf_layout={sf_layout_raw!r} and rowmajor_sf=True for {key!r}"
        )
    if sf_layout_str == "rowmajor" and rowmajor_sf_raw is False:
        raise RuntimeError(
            f"QuantFuncFastCLIP: conflicting nvfp4 sf_layout={sf_layout_raw!r} and rowmajor_sf=False for {key!r}"
        )
    explicit_rowmajor = (sf_layout_str == "rowmajor") or (rowmajor_sf_raw is True)
    ws_shape = tuple(int(d) for d in ws_u8.shape)
    if explicit_rowmajor:
        if ws_shape != (n, k_sb_raw):
            raise RuntimeError(
                f"QuantFuncFastCLIP: nvfp4 rowmajor .weight_scale shape mismatch for {key!r}: "
                f"got {ws_shape}, expected {(n, k_sb_raw)}"
            )
        use_swizzle = False
    elif sf_layout_str == "swizzle_32_4_4":
        if ws_shape != (n_pad_128, k_sb_pad_4):
            raise RuntimeError(
                f"QuantFuncFastCLIP: nvfp4 swizzled .weight_scale shape mismatch for {key!r}: "
                f"got {ws_shape}, expected {(n_pad_128, k_sb_pad_4)}"
            )
        use_swizzle = True
    elif sf_layout_str:
        raise RuntimeError(
            f"QuantFuncFastCLIP: unsupported nvfp4 sf_layout {sf_layout_raw!r} for {key!r}"
        )
    elif ws_shape == (n_pad_128, k_sb_pad_4):
        use_swizzle = True
    elif rowmajor_sf_raw is not False and (n % 128) != 0 and ws_shape == (n, k_sb_raw):
        use_swizzle = False
    else:
        raise RuntimeError(
            f"QuantFuncFastCLIP: ambiguous or mismatched nvfp4 .weight_scale shape for {key!r}: "
            f"got {ws_shape} for weight {(n, k_half)}"
        )

    if use_swizzle:
        ws_flat = ws_u8.contiguous().reshape(-1)
        rows = torch_mod.arange(n, dtype=torch_mod.long)
        ks = torch_mod.arange(k_sb_raw, dtype=torch_mod.long)
        r_blk = (rows // 128) * (k_sb_pad_4 // 4)
        r_in = ((rows % 32) * 16) + (((rows % 128) // 32) * 4)
        k_blk = ks // 4
        k_in = ks % 4
        idx = (r_blk.unsqueeze(1) + k_blk.unsqueeze(0)) * 512 + (r_in.unsqueeze(1) + k_in.unsqueeze(0))
        sf_u8 = ws_flat.index_select(0, idx.reshape(-1)).reshape(n, k_sb_raw)
    else:
        sf_u8 = ws_u8.contiguous()

    if int(((sf_u8 & 0x7F) == 0x7F).sum().item()) > 0:
        raise RuntimeError(f"QuantFuncFastCLIP: NaN FP8 scale entry in nvfp4 auxiliary weight {key!r}")
    if fp8_dt is None:
        raise RuntimeError(f"QuantFuncFastCLIP: torch has no float8_e4m3fn dtype for nvfp4 auxiliary weight {key!r}")
    sf_f32 = sf_u8.view(fp8_dt).to(dtype=torch_mod.float32)

    lo_first = cq.get("lo_first") is True
    lo_nib = w_u8 & 0x0F
    hi_nib = (w_u8 >> 4) & 0x0F
    even_nib, odd_nib = (lo_nib, hi_nib) if lo_first else (hi_nib, lo_nib)
    nibs = torch_mod.stack((even_nib, odd_nib), dim=-1).reshape(n, k)
    e2m1_lut = torch_mod.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch_mod.float32,
    )
    w_f32 = e2m1_lut.index_select(0, nibs.reshape(-1).to(dtype=torch_mod.long)).reshape(n, k)
    y = w_f32 * sf_f32.repeat_interleave(16, dim=1)

    if ws2_t is not None:
        ws2_f32 = ws2_t.to(dtype=torch_mod.float32)
        if not bool(torch_mod.isfinite(ws2_f32).all().item()):
            raise RuntimeError(f"QuantFuncFastCLIP: non-finite .weight_scale_2 for nvfp4 auxiliary weight {key!r}")
        if int(ws2_f32.numel()) == 1:
            y = y * ws2_f32.reshape(())
        elif ws2_f32.ndim == 1 and int(ws2_f32.shape[0]) == n:
            y = y * ws2_f32.reshape(n, 1)
        elif ws2_f32.ndim == 2 and tuple(int(d) for d in ws2_f32.shape) == (n, 1):
            y = y * ws2_f32
        else:
            raise RuntimeError(
                f"QuantFuncFastCLIP: incompatible .weight_scale_2 shape {tuple(int(d) for d in ws2_f32.shape)} "
                f"for nvfp4 auxiliary weight {key!r}"
            )

    if pqs_t is not None:
        pqs_f32 = pqs_t.to(dtype=torch_mod.float32)
        if not bool(torch_mod.isfinite(pqs_f32).all().item()):
            raise RuntimeError(f"QuantFuncFastCLIP: non-finite .pre_quant_scale for nvfp4 auxiliary weight {key!r}")
        if int(pqs_f32.numel()) == 1:
            y = y * pqs_f32.reshape(())
        elif pqs_f32.ndim == 1 and int(pqs_f32.shape[0]) == k:
            y = y * pqs_f32.reshape(1, k)
        elif pqs_f32.ndim == 2 and tuple(int(d) for d in pqs_f32.shape) == (1, k):
            y = y * pqs_f32
        else:
            raise RuntimeError(
                f"QuantFuncFastCLIP: incompatible .pre_quant_scale shape {tuple(int(d) for d in pqs_f32.shape)} "
                f"for nvfp4 auxiliary weight {key!r}"
            )

    return _cast_float_aux_to_dtype(y, target_dtype, torch_mod, float(_pc._clip_limits().fp16_finite_max))


def _matches_aux_filter(key: str, *, include_text: bool, include_vision: bool) -> bool:
    if include_text and include_vision:
        return _pc._is_wrapper_aux_key(key)
    if include_text:
        return _pc._is_text_aux_key(key)
    if include_vision:
        return _pc._is_vision_aux_key(key)
    return False


def _read_small_aux_tensors(
    real_path: str,
    hdr_info: dict[str, Any],
    torch_mod: Any,
    *,
    include_text: bool = True,
    include_vision: bool = True,
    target_dtype: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    lim = _pc._clip_limits()
    eff_dtype = target_dtype if target_dtype is not None else torch_mod.bfloat16
    tensors = hdr_info["tensors"]
    data_start = int(hdr_info["data_start"])
    metadata = dict(hdr_info["metadata"])
    tokenizer_data: dict[str, Any] = (
        {k: v for k, v in metadata.items() if k.endswith("_tokenizer_json") and isinstance(v, str)}
        if include_text
        else {}
    )

    aux_cq_map: dict[str, dict[str, Any]] = {}
    for cq_name, cq_dict in hdr_info.get("comfy_quant_entries") or ():
        if isinstance(cq_name, str) and cq_name.endswith(".comfy_quant") and isinstance(cq_dict, Mapping):
            base = cq_name[: -len(".comfy_quant")]
            if _pc._is_wrapper_aux_key(f"{base}.weight"):
                aux_cq_map[base] = dict(cq_dict)
    qmeta_raw = metadata.get("_quantization_metadata")
    if isinstance(qmeta_raw, str):
        try:
            qmeta_obj = _qfh.strict_json_loads(qmeta_raw, context="_quantization_metadata")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"QuantFuncFastCLIP: invalid _quantization_metadata: {exc}") from exc
        layers_map = qmeta_obj.get("layers") if isinstance(qmeta_obj, dict) else None
        if isinstance(layers_map, dict):
            for lname, lentry in layers_map.items():
                if not isinstance(lentry, Mapping):
                    continue
                base = str(lname)
                if base.endswith(".weight"):
                    base = base[: -len(".weight")]
                if base not in aux_cq_map and _pc._is_wrapper_aux_key(f"{base}.weight"):
                    aux_cq_map[base] = dict(lentry)

    fp8_aux_scales: dict[str, str] = {}
    aux_quant_plan: dict[str, dict[str, Any]] = {}
    skip_aux_keys: set[str] = set()
    to_read: list[tuple[str, Mapping[str, Any], bool]] = []

    for base in aux_cq_map:
        for sfx in (*_pc._AUX_QUANT_COMPANION_SUFFIXES, ".scale_inv", ".scale", *_pc._AUX_QUANT_DROP_SUFFIXES):
            cand = f"{base}{sfx}"
            if cand in tensors:
                skip_aux_keys.add(cand)

    for k, info in tensors.items():
        if k == "scaled_fp8" or k.endswith(_pc._AUX_QUANT_DROP_SUFFIXES):
            skip_aux_keys.add(k)
            continue
        if _pc._is_wrapper_aux_key(k) and k.endswith(_pc._AUX_QUANT_COMPANION_SUFFIXES):
            skip_aux_keys.add(k)
            continue
        if not _pc._is_wrapper_aux_key(k):
            continue
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        if k.endswith(".weight") and base in aux_cq_map:
            cq = aux_cq_map[base]
            fmt = str(cq.get("format", "")).strip().lower()
            in_scope = _matches_aux_filter(k, include_text=include_text, include_vision=include_vision)
            if fmt in _pc._STANDARD_FP8_FORMATS:
                if in_scope and info["dtype"] not in _pc._FP8_ST_DTYPES:
                    raise RuntimeError(
                        f"QuantFuncFastCLIP: {fmt} auxiliary weight {k!r} has dtype {info['dtype']!r}"
                    )
                sc_k = _hl._find_fp8_aux_scale_key(k, tensors)
                if sc_k is not None:
                    fp8_aux_scales[k] = sc_k
                    skip_aux_keys.add(sc_k)
            elif fmt == "int8_tensorwise":
                if in_scope and info["dtype"] != "I8":
                    raise RuntimeError(
                        f"QuantFuncFastCLIP: int8_tensorwise auxiliary weight {k!r} has dtype {info['dtype']!r}"
                    )
                sc_k = None
                for sfx in (".weight_scale", ".scale_weight"):
                    cand = f"{base}{sfx}"
                    if cand in tensors:
                        sc_k = cand
                        break
                aux_quant_plan[k] = {"kind": "int8", "cq": cq, "scale_key": sc_k}
            elif fmt == "nvfp4":
                if in_scope and info["dtype"] != "U8":
                    raise RuntimeError(
                        f"QuantFuncFastCLIP: nvfp4 auxiliary weight {k!r} has dtype {info['dtype']!r}"
                    )
                ws_k = f"{base}.weight_scale" if f"{base}.weight_scale" in tensors else None
                ws2_k = f"{base}.weight_scale_2" if f"{base}.weight_scale_2" in tensors else None
                pqs_k = f"{base}.pre_quant_scale" if f"{base}.pre_quant_scale" in tensors else None
                aux_quant_plan[k] = {"kind": "nvfp4", "cq": cq, "ws_key": ws_k, "ws2_key": ws2_k, "pqs_key": pqs_k}
            elif in_scope:
                raise RuntimeError(
                    f"QuantFuncFastCLIP: unsupported quantized auxiliary format {fmt!r} for {k!r}"
                )
        elif info["dtype"] in _pc._FP8_ST_DTYPES:
            sc_k = _hl._find_fp8_aux_scale_key(k, tensors)
            if sc_k is not None:
                fp8_aux_scales[k] = sc_k
                skip_aux_keys.add(sc_k)
        elif info["dtype"] in ("U8", "I8", "I4", "U4") and _matches_aux_filter(
            k, include_text=include_text, include_vision=include_vision
        ):
            raise RuntimeError(
                f"QuantFuncFastCLIP: unsupported unmodeled quantized auxiliary weight {k!r} (dtype={info['dtype']!r})"
            )

    for k, info in tensors.items():
        is_tok = include_text and (k in _pc._TINY_STRING_TENSORS or k.endswith("_tokenizer_json"))
        is_wrap = _matches_aux_filter(k, include_text=include_text, include_vision=include_vision)
        if not is_tok and not is_wrap:
            continue
        if not is_tok and k in skip_aux_keys:
            continue
        lo, hi = info["data_offsets"]
        nbytes = int(hi) - int(lo)
        if nbytes < 0 or nbytes > lim.max_aux_tensor_bytes:
            continue
        to_read.append((k, info, is_tok))

    aux_sd: dict[str, Any] = {}
    if not to_read:
        return tokenizer_data, aux_sd

    def _validated_span_item(key: str, info: Mapping[str, Any], file_sz: int, *, is_companion: bool) -> tuple[str, int, int]:
        lo, hi = info["data_offsets"]
        lo_i = int(lo)
        hi_i = int(hi)
        nbytes = hi_i - lo_i
        if nbytes < 0 or lo_i < 0 or int(data_start) + hi_i > int(file_sz):
            raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
        if is_companion and nbytes > lim.max_aux_tensor_bytes:
            raise RuntimeError(
                f"QuantFuncFastCLIP: auxiliary companion tensor {key!r} size {nbytes} "
                f"exceeds limit {lim.max_aux_tensor_bytes}"
            )
        return (key, lo_i, hi_i)

    fh, file_size = _pc._open_regular_ro(real_path)
    try:
        needed_items: list[tuple[str, int, int]] = []
        seen_keys: set[str] = set()
        for k, info, is_tok in to_read:
            if k not in seen_keys:
                needed_items.append(_validated_span_item(k, info, file_size, is_companion=False))
                seen_keys.add(k)
            if not is_tok:
                plan = aux_quant_plan.get(k)
                comp_keys: tuple[str | None, ...] = ()
                if plan is not None and plan["kind"] == "int8":
                    comp_keys = (plan["scale_key"],)
                elif plan is not None and plan["kind"] == "nvfp4":
                    comp_keys = (plan["ws_key"], plan["ws2_key"], plan["pqs_key"])
                elif info["dtype"] in _pc._FP8_ST_DTYPES:
                    comp_keys = (fp8_aux_scales.get(k),)
                for ck in comp_keys:
                    if ck is not None and ck not in seen_keys:
                        needed_items.append(_validated_span_item(ck, tensors[ck], file_size, is_companion=True))
                        seen_keys.add(ck)

        spans = _coalesce_st_spans(
            needed_items,
            max_gap=_AUX_COALESCE_MAX_GAP_BYTES,
            max_span=_AUX_COALESCE_MAX_SPAN_BYTES,
        )
        span_map = _read_coalesced_st_spans(fh, data_start, spans, file_size)
        span_dense_flags: dict[str, bool] = {}
        if include_vision and not include_text:
            to_read_aux = {k: info for k, info, is_tok in to_read if not is_tok}
            for span_lo, span_hi, group in spans:
                span_len = span_hi - span_lo
                surviving_group: list[tuple[str, int, int]] = []
                for key_g, lo_g, hi_g in group:
                    info_g = to_read_aux.get(key_g)
                    if info_g is None:
                        continue
                    if key_g in aux_quant_plan or info_g["dtype"] in _pc._FP8_ST_DTYPES:
                        continue
                    if info_g["dtype"] == "BF16" and eff_dtype != torch_mod.bfloat16:
                        continue
                    dt_g = _pc._safetensors_dtype_to_torch(info_g["dtype"], torch_mod)
                    itemsize_g = int(getattr(dt_g, "itemsize", 0) or 0)
                    if itemsize_g <= 0 and hasattr(torch_mod, "empty"):
                        itemsize_g = int(torch_mod.empty((), dtype=dt_g).element_size())
                    if itemsize_g <= 0 or ((lo_g - span_lo) % itemsize_g) != 0:
                        continue
                    surviving_group.append((key_g, lo_g, hi_g))
                surviving_b = _merged_interval_bytes(surviving_group)
                is_dense = span_len > 0 and (surviving_b / span_len) >= _AUX_ZERO_COPY_MIN_UTIL
                if is_dense:
                    for key_g, _lo_g, _hi_g in surviving_group:
                        span_dense_flags[key_g] = True

        def _get_opt_companion(ckey: str | None) -> Any | None:
            if ckey is None:
                return None
            return _tensor_from_owned_span(
                span_map[ckey],
                tensors[ckey],
                ckey,
                torch_mod,
                allow_shared_span_view=span_dense_flags.get(ckey, False),
            )

        with _pc._non_inference_ctx(torch_mod):
            for k, info, is_tok in to_read:
                t = _tensor_from_owned_span(
                    span_map[k],
                    info,
                    k,
                    torch_mod,
                    allow_shared_span_view=span_dense_flags.get(k, False),
                )
                if is_tok:
                    tokenizer_data[k] = t
                else:
                    plan = aux_quant_plan.get(k)
                    if plan is not None and plan["kind"] == "int8":
                        sc_t = _get_opt_companion(plan["scale_key"])
                        t = _dequant_int8_aux_to_dtype(t, sc_t, plan["cq"], torch_mod, eff_dtype, k)
                    elif plan is not None and plan["kind"] == "nvfp4":
                        ws_t = _get_opt_companion(plan["ws_key"])
                        ws2_t = _get_opt_companion(plan["ws2_key"])
                        pqs_t = _get_opt_companion(plan["pqs_key"])
                        t = _dequant_nvfp4_aux_to_dtype(t, ws_t, ws2_t, pqs_t, plan["cq"], torch_mod, eff_dtype, k)
                    elif info["dtype"] in _pc._FP8_ST_DTYPES:
                        sc_t = _get_opt_companion(fp8_aux_scales.get(k))
                        t = _dequant_fp8_aux_to_dtype(t, sc_t, torch_mod, eff_dtype)
                    elif t.dtype == torch_mod.bfloat16 and eff_dtype != torch_mod.bfloat16:
                        t = _cast_float_aux_to_dtype(t, eff_dtype, torch_mod, float(lim.fp16_finite_max))
                    aux_sd[k] = t
    finally:
        fh.close()
    return tokenizer_data, aux_sd


def _safe_tensor_version(t: Any) -> int | None:
    is_inf = getattr(t, "is_inference", None)
    if callable(is_inf) and bool(is_inf()):
        return None
    return int(t._version)  # noqa: SLF001


def _find_embed_prefix(tensors: Mapping[str, Any]) -> str | None:
    for pfx in _pc._EMBED_WEIGHT_PREFIXES:
        if f"{pfx}.weight" in tensors:
            return pfx
    return None


def _embed_dtype_spec(dt_name: str, torch_mod: Any) -> tuple[Any, int, str]:
    table = {
        "BF16": ("bfloat16", 2, "BF16"),
        "F16": ("float16", 2, "F16"),
        "FP16": ("float16", 2, "F16"),
        "F32": ("float32", 4, "F32"),
        "FP32": ("float32", 4, "F32"),
        "F8_E4M3": ("float8_e4m3fn", 1, "F8_E4M3"),
        "I8": ("int8", 1, "I8"),
    }
    entry = table.get(str(dt_name))
    if entry is None:
        raise ValueError(f"QuantFuncFastCLIP: unsupported embedding dtype {dt_name!r}")
    attr, elem_bytes, canonical = entry
    torch_dt = getattr(torch_mod, attr, None)
    if torch_dt is None:
        raise ValueError(f"QuantFuncFastCLIP: torch has no dtype {attr!r} for embedding {dt_name!r}")
    return torch_dt, elem_bytes, canonical


def _apply_regular_diamond_h256_f32(x: Any, torch_mod: Any) -> Any:
    """Inverse 4-stage Radix-4 H_256 transform matching the native host embedding table."""
    lim = _pc._clip_limits()
    gs = int(lim.convrot_gs)
    inv_16 = float(lim.h256_inv_scale)
    orig_shape = tuple(int(d) for d in x.shape)
    h = orig_shape[-1]
    if h <= 0 or (h % gs) != 0:
        raise ValueError(f"QuantFuncFastCLIP: embedding convrot requires hidden_size % {gs} == 0, got {h}")
    n_rows = int(x.numel()) // h
    if n_rows == 0:
        return x
    y = x.reshape(n_rows, h // gs, gs)
    stride = 1
    while stride < gs:
        step = stride * 4
        n_groups = gs // step
        v = y.reshape(n_rows, h // gs, n_groups, 4, stride)
        a = v[..., 0, :]
        b = v[..., 1, :]
        c = v[..., 2, :]
        d = v[..., 3, :]
        s = (a + b) + (c + d)
        y = torch_mod.stack((s - 2.0 * d, s - 2.0 * c, s - 2.0 * b, s - 2.0 * a), dim=-2).reshape(
            n_rows, h // gs, gs
        )
        stride *= 4
    return (y * inv_16).reshape(orig_shape)


def _read_coalesced_rows(
    fh: Any,
    base_abs_off: int,
    row_bytes: int,
    tids: list[int],
    dst_u8: Any,
    torch_mod: Any,
    *,
    kind_label: str,
) -> int:
    """Read unique rows sorted by offset, coalescing spans within gap/span limits; return IO read count."""
    if not tids or row_bytes <= 0:
        return 0
    pairs = sorted(((int(tid), idx) for idx, tid in enumerate(tids)), key=lambda p: p[0])
    spans: list[list[tuple[int, int]]] = [[pairs[0]]]
    span_start_tid = pairs[0][0]
    prev_tid = pairs[0][0]
    for pair in pairs[1:]:
        tid = pair[0]
        gap = (tid - prev_tid - 1) * row_bytes
        span_len = (tid - span_start_tid + 1) * row_bytes
        if gap <= _EMBED_COALESCE_MAX_GAP_BYTES and span_len <= _EMBED_COALESCE_MAX_SPAN_BYTES:
            spans[-1].append(pair)
        else:
            spans.append([pair])
            span_start_tid = tid
        prev_tid = tid

    use_readinto = hasattr(dst_u8, "numpy") and hasattr(fh, "readinto")
    io_reads = 0
    for group in spans:
        first_tid = group[0][0]
        last_tid = group[-1][0]
        span_off = base_abs_off + first_tid * row_bytes
        fh.seek(span_off)
        io_reads += 1
        if len(group) == 1:
            _tid, orig_idx = group[0]
            if use_readinto:
                mv = memoryview(dst_u8[orig_idx].numpy())
                try:
                    got = fh.readinto(mv)
                finally:
                    mv.release()
                if got is None or int(got) != row_bytes:
                    raise RuntimeError(f"QuantFuncFastCLIP: truncated {kind_label} tid={first_tid}")
            else:
                chunk = fh.read(row_bytes)
                if chunk is None or len(chunk) != row_bytes:
                    raise RuntimeError(f"QuantFuncFastCLIP: truncated {kind_label} tid={first_tid}")
                dst_u8[orig_idx].copy_(torch_mod.frombuffer(bytearray(chunk), dtype=torch_mod.uint8))
        else:
            span_len = (last_tid - first_tid + 1) * row_bytes
            span_buf = bytearray(span_len)
            _read_exact_into(fh, span_buf, f"{kind_label} tid={first_tid}")
            span_view = torch_mod.frombuffer(span_buf, dtype=torch_mod.uint8)
            for tid, orig_idx in group:
                rel = (tid - first_tid) * row_bytes
                dst_u8[orig_idx].copy_(span_view[rel : rel + row_bytes])
    return io_reads


@_qfe.console_safe_methods
class _HostEmbedRowReader:
    """Zero-VRAM, zero-full-table-copy token-sliced embedding reader mirroring C++ HostEmbedTable."""

    def __init__(
        self,
        *,
        real_path: str,
        hdr_info: Mapping[str, Any],
        embed_prefix: str,
        scale_by_sqrt_h: bool,
        torch_mod: Any,
    ) -> None:
        lim = _pc._clip_limits()
        tensors = hdr_info["tensors"]
        data_start = int(hdr_info["data_start"])
        w_key = f"{embed_prefix}.weight"
        w_info = tensors.get(w_key)
        if not isinstance(w_info, Mapping):
            raise ValueError(f"QuantFuncFastCLIP: missing embedding tensor {w_key!r}")
        shape = list(w_info["shape"])
        if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
            raise ValueError(f"QuantFuncFastCLIP: embedding weight {w_key!r} must be 2D, got {shape!r}")
        vocab_size = int(shape[0])
        hidden_size = int(shape[1])
        w_torch_dt, w_elem_bytes, w_canon_dt = _embed_dtype_spec(w_info["dtype"], torch_mod)
        w_lo, w_hi = int(w_info["data_offsets"][0]), int(w_info["data_offsets"][1])
        row_bytes = hidden_size * w_elem_bytes
        total_bytes = vocab_size * row_bytes
        if w_lo < 0 or (w_hi - w_lo) < total_bytes:
            raise ValueError(f"QuantFuncFastCLIP: truncated embedding payload {w_key!r}")

        fh, file_size = _pc._open_regular_ro(real_path)
        try:
            if data_start + w_hi > file_size:
                raise ValueError(f"QuantFuncFastCLIP: truncated embedding payload {w_key!r}")

            # Optional <prefix>.comfy_quant JSON for Regular Diamond ConvRot-256.
            has_convrot_h256 = False
            cq_key = f"{embed_prefix}.comfy_quant"
            cq_obj: dict[str, Any] | None = None
            for cname, cdict in hdr_info.get("comfy_quant_entries") or ():
                if cname == cq_key and isinstance(cdict, Mapping):
                    cq_obj = dict(cdict)
                    break
            if cq_obj is None and cq_key in tensors:
                cq_info = tensors[cq_key]
                cq_lo, cq_hi = int(cq_info["data_offsets"][0]), int(cq_info["data_offsets"][1])
                cq_nbytes = cq_hi - cq_lo
                if cq_nbytes < 2 or cq_nbytes > lim.max_comfy_quant_bytes or data_start + cq_hi > file_size:
                    raise ValueError(f"QuantFuncFastCLIP: invalid .comfy_quant tensor {cq_key!r}")
                fh.seek(data_start + cq_lo)
                cq_raw = fh.read(cq_nbytes)
                if len(cq_raw) != cq_nbytes:
                    raise ValueError(f"QuantFuncFastCLIP: truncated .comfy_quant tensor {cq_key!r}")
                parsed = _qfh.strict_json_loads(cq_raw.decode("utf-8"), context=cq_key)
                if isinstance(parsed, dict):
                    cq_obj = parsed
            if cq_obj is not None and cq_obj.get("convrot") is True:
                raw_gs = cq_obj.get("convrot_groupsize", lim.convrot_gs)
                if isinstance(raw_gs, bool) or int(raw_gs) != int(lim.convrot_gs) or (hidden_size % int(lim.convrot_gs)) != 0:
                    raise ValueError(
                        "QuantFuncFastCLIP: embedding convrot requires convrot_groupsize==256 and H % 256 == 0"
                    )
                has_convrot_h256 = True

            # Optional scale tensor (.weight_scale or .scale_weight).
            scale_kind = "none"
            scale_torch_dt: Any = None
            scale_elem_bytes = 0
            scale_abs_offset = 0
            scalar_scale_f32 = 1.0

            sc_key: str | None = None
            sc_info: Mapping[str, Any] | None = None
            for sfx in _pc._EMBED_SCALE_SUFFIXES:
                cand = f"{embed_prefix}{sfx}"
                if cand in tensors:
                    sc_key = cand
                    sc_info = tensors[cand]
                    break

            if sc_info is not None and sc_key is not None:
                sc_torch_dt, sc_elem_bytes, sc_canon_dt = _embed_dtype_spec(sc_info["dtype"], torch_mod)
                if sc_canon_dt not in ("F32", "BF16", "F16"):
                    raise ValueError(f"QuantFuncFastCLIP: embedding scale {sc_key!r} must be float, got {sc_canon_dt!r}")
                sc_shape = [int(d) for d in sc_info["shape"]]
                sc_lo, sc_hi = int(sc_info["data_offsets"][0]), int(sc_info["data_offsets"][1])
                if sc_lo < 0 or data_start + sc_hi > file_size:
                    raise ValueError(f"QuantFuncFastCLIP: truncated embedding scale {sc_key!r}")
                if sc_shape in ([], [1], [1, 1]):
                    if (sc_hi - sc_lo) < sc_elem_bytes:
                        raise ValueError(f"QuantFuncFastCLIP: truncated scalar embedding scale {sc_key!r}")
                    fh.seek(data_start + sc_lo)
                    sc_raw = fh.read(sc_elem_bytes)
                    if len(sc_raw) != sc_elem_bytes:
                        raise ValueError(f"QuantFuncFastCLIP: truncated scalar embedding scale {sc_key!r}")
                    with _pc._non_inference_ctx(torch_mod):
                        scalar_scale_f32 = float(
                            torch_mod.frombuffer(bytearray(sc_raw), dtype=sc_torch_dt)
                            .to(dtype=torch_mod.float32)
                            .item()
                        )
                    if not math.isfinite(scalar_scale_f32):
                        raise ValueError(f"QuantFuncFastCLIP: non-finite scalar embedding scale {sc_key!r}")
                    scale_kind = "scalar"
                elif sc_shape in ([vocab_size], [vocab_size, 1]):
                    if (sc_hi - sc_lo) < vocab_size * sc_elem_bytes:
                        raise ValueError(f"QuantFuncFastCLIP: truncated per-token embedding scale {sc_key!r}")
                    scale_kind = "per_token"
                    scale_torch_dt = sc_torch_dt
                    scale_elem_bytes = sc_elem_bytes
                    scale_abs_offset = data_start + sc_lo
                else:
                    raise ValueError(
                        f"QuantFuncFastCLIP: embedding scale {sc_key!r} must be scalar, [V], or [V,1], got {sc_shape!r}"
                    )
            elif w_canon_dt == "I8":
                raise ValueError(
                    f"QuantFuncFastCLIP: INT8 embedding {w_key!r} requires .weight_scale or .scale_weight"
                )
        finally:
            fh.close()

        self._real_path = real_path
        self.embed_prefix = embed_prefix
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self._weight_torch_dt = w_torch_dt
        self._weight_canon_dt = w_canon_dt
        self._weight_row_bytes = row_bytes
        self._weight_abs_offset = data_start + w_lo
        self._has_convrot_h256 = has_convrot_h256
        self._scale_kind = scale_kind
        self._scale_torch_dt = scale_torch_dt
        self._scale_elem_bytes = scale_elem_bytes
        self._scale_abs_offset = scale_abs_offset
        self._scalar_scale_f32 = scalar_scale_f32
        self._scale_by_sqrt_h = bool(scale_by_sqrt_h)
        self._embed_scale_factor = float(math.sqrt(float(hidden_size))) if self._scale_by_sqrt_h else 1.0
        self._fp16_finite_max = float(lim.fp16_finite_max)
        self._cache_max_rows = int(lim.embed_cache_max_rows)
        self._cache: OrderedDict[tuple[Any, int], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.last_lookup_row_reads: int = 0
        self.last_lookup_io_reads: int = 0
        self.last_lookup_weight_io_reads: int = 0
        self.last_lookup_scale_io_reads: int = 0

    @classmethod
    def try_create(
        cls,
        *,
        real_path: str | None,
        hdr_info: Mapping[str, Any] | None,
        holder: _hl._FastClipHandleHolder,
        torch_mod: Any,
    ) -> _HostEmbedRowReader | None:
        if not real_path or not isinstance(hdr_info, Mapping):
            return None
        tensors = hdr_info.get("tensors")
        if not isinstance(tensors, Mapping) or "data_start" not in hdr_info:
            return None
        embed_prefix = _find_embed_prefix(tensors)
        if embed_prefix is None:
            return None
        if not os.path.isfile(real_path):
            return None
        scale_by_sqrt_h = int(getattr(holder.info, "arch", _qf_capi.QF_CLIP_ARCH_UNKNOWN)) in (
            _qf_capi.QF_CLIP_ARCH_GEMMA3,
            _qf_capi.QF_CLIP_ARCH_GEMMA4,
        )
        return cls(
            real_path=real_path,
            hdr_info=hdr_info,
            embed_prefix=embed_prefix,
            scale_by_sqrt_h=scale_by_sqrt_h,
            torch_mod=torch_mod,
        )

    def _read_and_decode_rows(self, tids: list[int], *, out_dtype: Any, torch_mod: Any) -> Any:
        n = len(tids)
        raw_u8 = torch_mod.empty((n, self._weight_row_bytes), dtype=torch_mod.uint8)
        sc_u8 = (
            torch_mod.empty((n, self._scale_elem_bytes), dtype=torch_mod.uint8)
            if self._scale_kind == "per_token"
            else None
        )
        fh, _file_size = _pc._open_regular_ro(self._real_path)
        try:
            w_reads = _read_coalesced_rows(
                fh,
                self._weight_abs_offset,
                self._weight_row_bytes,
                tids,
                raw_u8,
                torch_mod,
                kind_label="embedding row",
            )
            sc_reads = (
                _read_coalesced_rows(
                    fh,
                    self._scale_abs_offset,
                    self._scale_elem_bytes,
                    tids,
                    sc_u8,
                    torch_mod,
                    kind_label="embedding scale row",
                )
                if sc_u8 is not None
                else 0
            )
        finally:
            fh.close()
        with self._lock:
            self.last_lookup_row_reads = n
            self.last_lookup_weight_io_reads = w_reads
            self.last_lookup_scale_io_reads = sc_reads
            self.last_lookup_io_reads = w_reads

        raw_rows = raw_u8.view(self._weight_torch_dt).reshape(n, self.hidden_size)
        if (
            self._weight_torch_dt == out_dtype
            and self._scale_kind == "none"
            and not self._has_convrot_h256
            and not self._scale_by_sqrt_h
            and out_dtype != torch_mod.float16
        ):
            return raw_rows

        row_scales: Any = None
        if self._scale_kind == "scalar":
            row_scales = self._scalar_scale_f32
        elif sc_u8 is not None:
            row_scales = sc_u8.view(self._scale_torch_dt).reshape(n, 1).to(dtype=torch_mod.float32)
            if not bool(torch_mod.isfinite(row_scales).all().item()):
                raise ValueError("QuantFuncFastCLIP: non-finite per-token embedding scale")

        if self._weight_canon_dt == "F8_E4M3":
            y = raw_rows.to(dtype=torch_mod.float32)
            scaled = y * row_scales if row_scales is not None else y
            y = torch_mod.where(torch_mod.isfinite(y), scaled, torch_mod.zeros_like(y))
        else:
            y = raw_rows.to(dtype=torch_mod.float32)
            if row_scales is not None:
                y = y * row_scales

        if self._has_convrot_h256:
            y = _apply_regular_diamond_h256_f32(y, torch_mod)
        if self._scale_by_sqrt_h:
            y = y * self._embed_scale_factor
        if out_dtype == torch_mod.float16:
            y = torch_mod.where(
                torch_mod.isfinite(y),
                y.clamp(-self._fp16_finite_max, self._fp16_finite_max),
                y,
            )
            return y.to(dtype=torch_mod.float16)
        return y.to(dtype=out_dtype)

    def lookup(self, ids_cpu: Any, *, out_dtype: Any, device: Any, torch_mod: Any) -> Any:
        with _pc._non_inference_ctx(torch_mod):
            if ids_cpu.ndim != 2:
                raise ValueError(f"QuantFuncFastCLIP: embedding lookup expects 2D input_ids, got {tuple(ids_cpu.shape)}")
            bsz, seq_len = int(ids_cpu.shape[0]), int(ids_cpu.shape[1])
            if bsz == 0 or seq_len == 0:
                with self._lock:
                    self.last_lookup_row_reads = 0
                    self.last_lookup_io_reads = 0
                    self.last_lookup_weight_io_reads = 0
                    self.last_lookup_scale_io_reads = 0
                return torch_mod.empty((bsz, seq_len, self.hidden_size), dtype=out_dtype, device=device)
            flat_ids = ids_cpu.reshape(-1)
            min_id = int(flat_ids.min().item())
            max_id = int(flat_ids.max().item())
            if min_id < 0 or max_id >= self.vocab_size:
                raise ValueError(
                    f"QuantFuncFastCLIP: token_id out of [0, {self.vocab_size}): min={min_id}, max={max_id}"
                )
            uniq_ids, inv_idx = torch_mod.unique(flat_ids, sorted=True, return_inverse=True)
            uniq_list = [int(x) for x in uniq_ids.tolist()]
            resolved_rows: list[Any] = [None] * len(uniq_list)
            missing_pos: list[int] = []
            missing_tids: list[int] = []
            with self._lock:
                for pos, tid in enumerate(uniq_list):
                    key = (out_dtype, tid)
                    cached = self._cache.get(key)
                    if cached is not None:
                        self._cache.move_to_end(key)
                        resolved_rows[pos] = cached
                    else:
                        missing_pos.append(pos)
                        missing_tids.append(tid)

            if missing_tids:
                decoded_batch = self._read_and_decode_rows(missing_tids, out_dtype=out_dtype, torch_mod=torch_mod)
                with self._lock:
                    for idx_m, (pos, tid) in enumerate(zip(missing_pos, missing_tids)):
                        row_t = decoded_batch[idx_m].clone()
                        resolved_rows[pos] = row_t
                        key = (out_dtype, tid)
                        self._cache[key] = row_t
                        self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_max_rows:
                        self._cache.popitem(last=False)
            else:
                with self._lock:
                    self.last_lookup_row_reads = 0
                    self.last_lookup_io_reads = 0
                    self.last_lookup_weight_io_reads = 0
                    self.last_lookup_scale_io_reads = 0

            table_u = torch_mod.stack(resolved_rows, dim=0)
            out_cpu = table_u.index_select(0, inv_idx.to(dtype=torch_mod.long)).reshape(bsz, seq_len, self.hidden_size)
            if device is not None and out_cpu.device != device:
                return out_cpu.to(device=device)
            return out_cpu


def _find_clip_submodules(cond_stage_model: Any) -> list[Any]:
    out: list[Any] = []
    if hasattr(cond_stage_model, "gemma3_12b"):
        out.append(cond_stage_model.gemma3_12b)
    if hasattr(cond_stage_model, "transformer"):
        out.append(cond_stage_model)
    for child in getattr(cond_stage_model, "_modules", {}).values():
        if child is not None and hasattr(child, "transformer") and child not in out:
            out.append(child)
    return out


def _normalize_aux_state_dict(aux_sd: Mapping[str, Any], *, include_aggregate_alias: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = dict(aux_sd)
    for k, v in aux_sd.items():
        if include_aggregate_alias and k.startswith("text_embedding_projection.aggregate_embed."):
            out.setdefault("text_embedding_projection." + k[len("text_embedding_projection.aggregate_embed.") :], v)
        elif k.startswith(_pc._NESTED_MODEL_AUX_PREFIXES) or (k.startswith("model.") and ".deepstack_merger_list." in k):
            out.setdefault(k[len("model.") :], v)
    return out


def _assign_aux_state_dicts(
    orig_trs: list[Any],
    cond_stage_model: Any,
    aux_sd: Mapping[str, Any],
    torch_mod: Any = None,
) -> None:
    if not aux_sd:
        return
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    norm_aux = _normalize_aux_state_dict(aux_sd, include_aggregate_alias=False)
    cond_aux = _normalize_aux_state_dict(aux_sd, include_aggregate_alias=True)
    with _pc._non_inference_ctx(torch_mod):
        for tr_mod in orig_trs:
            tr_mod.load_state_dict(norm_aux, strict=False, assign=True)
        cond_stage_model.load_state_dict(cond_aux, strict=False, assign=True)


def _materialize_remaining_meta_params(
    root_mod: Any,
    torch_mod: Any,
    *,
    skip_mod_ids: set[int] | None = None,
) -> None:
    with _pc._non_inference_ctx(torch_mod):
        for mod in root_mod.modules():
            if skip_mod_ids is not None and id(mod) in skip_mod_ids:
                continue
            for pname, param in list(mod._parameters.items()):  # noqa: SLF001
                if param is not None and getattr(param.device, "type", None) == "meta":
                    mod.register_parameter(
                        pname,
                        torch_mod.nn.Parameter(
                            torch_mod.zeros(param.shape, dtype=param.dtype, device="cpu"),
                            requires_grad=False,
                        ),
                    )


def _aux_vram_guard_policy() -> SimpleNamespace:
    """Bounded low-VRAM aux projection guard thresholds (no module-global numeric pollution)."""
    return SimpleNamespace(
        min_aux_bytes=64 * 1024 * 1024,
        aux_mult_num=3,
        aux_mult_den=2,
        extra_headroom_bytes=512 * 1024 * 1024,
        min_free_bytes=1024 * 1024 * 1024,
    )


def _module_storage_bytes(mod: Any) -> int:
    """Total deduplicated parameter + buffer bytes of an nn.Module (safe on meta tensors)."""
    total = 0
    seen: set[int] = set()
    for getter in ("parameters", "buffers"):
        fn = getattr(mod, getter, None)
        if not callable(fn):
            continue
        for t in fn():
            if t is None:
                continue
            tid = id(t)
            if tid in seen:
                continue
            seen.add(tid)
            try:
                total += int(t.numel()) * int(t.element_size())
            except Exception:  # noqa: BLE001
                pass
    return total


def _find_cuda_device_for_call(mod: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    """Resolve target CUDA device from call arguments or module tensors; returns None on CPU."""
    def _scan(obj: Any, depth: int = 0) -> Any:
        if obj is None or depth > 3:
            return None
        dev = getattr(obj, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda":
            return dev
        if isinstance(obj, (tuple, list)):
            for item in obj:
                found = _scan(item, depth + 1)
                if found is not None:
                    return found
        elif isinstance(obj, Mapping):
            for item in obj.values():
                found = _scan(item, depth + 1)
                if found is not None:
                    return found
        return None

    dev = _scan(args)
    if dev is not None:
        return dev
    dev = _scan(kwargs)
    if dev is not None:
        return dev
    for getter in ("parameters", "buffers"):
        fn = getattr(mod, getter, None)
        if not callable(fn):
            continue
        for t in fn():
            if t is None:
                continue
            tdev = getattr(t, "device", None)
            if tdev is not None and getattr(tdev, "type", None) == "cuda":
                return tdev
    return None


def _is_torch_cuda_oom(exc: BaseException, torch_mod: Any) -> bool:
    for cls in (
        getattr(torch_mod, "OutOfMemoryError", None),
        getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None),
    ):
        if cls is not None and isinstance(exc, cls):
            return True
    return bool(_qfe.is_oom_exception(exc))


def _flush_comfy_cuda_cache(torch_mod: Any) -> None:
    cmm = sys.modules.get("comfy.model_management")
    if cmm is None:
        try:
            import comfy.model_management as cmm  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            cmm = None
    soft_fn = getattr(cmm, "soft_empty_cache", None) if cmm is not None else None
    if callable(soft_fn):
        try:
            soft_fn()
            return
        except Exception:  # noqa: BLE001
            pass
    empty_fn = getattr(getattr(torch_mod, "cuda", None), "empty_cache", None)
    if callable(empty_fn):
        try:
            empty_fn()
        except Exception:  # noqa: BLE001
            pass


def _release_holder_for_aux_vram(holder_ref: Any, patcher_ref: Any, torch_mod: Any) -> None:
    hld = holder_ref() if callable(holder_ref) else holder_ref
    if hld is not None and callable(getattr(hld, "unload_vram", None)):
        try:
            hld.unload_vram()
        except Exception as exc:  # noqa: BLE001
            _pc._LOG.warning("QuantFuncFastCLIP: low-VRAM aux unload_vram failed: %s", exc)
    p_obj = patcher_ref() if callable(patcher_ref) else patcher_ref
    if p_obj is not None and callable(getattr(p_obj, "_sync_native_accounting", None)):
        try:
            p_obj._sync_native_accounting()  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    _flush_comfy_cuda_cache(torch_mod)


def _clone_out_of_inference_mode(obj: Any, torch_mod: Any) -> Any:
    """Recursively clone tensors created under torch.inference_mode() into normal tensors."""
    tensor_cls = getattr(torch_mod, "Tensor", None)
    if tensor_cls is not None and isinstance(obj, tensor_cls):
        is_inf = getattr(obj, "is_inference", None)
        if callable(is_inf) and bool(is_inf()):
            return obj.clone()
        return obj
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return type(obj)(*(_clone_out_of_inference_mode(v, torch_mod) for v in obj))
        return tuple(_clone_out_of_inference_mode(v, torch_mod) for v in obj)
    if isinstance(obj, list):
        return [_clone_out_of_inference_mode(v, torch_mod) for v in obj]
    if isinstance(obj, dict):
        return {k: _clone_out_of_inference_mode(v, torch_mod) for k, v in obj.items()}
    return obj


def _align_up(val: int, align: int = _SPAN_ALIGN_BYTES) -> int:
    mask = align - 1
    return (val + mask) & ~mask


def _move_vision_root_to_device_fast(
    v_root: Any,
    target_dev: Any,
    torch_mod: Any,
    *,
    holder: Any = None,
) -> None:
    """Move module parameters & buffers to CUDA deduplicated by underlying storage via a 2x64 MiB pinned H2D ring."""
    if holder is not None and getattr(target_dev, "type", None) == "cuda":
        try:
            holder._qf_post_unload_idle_ran = False  # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    tensors_to_move: list[Any] = []
    seen_tids: set[int] = set()
    for getter in ("parameters", "buffers"):
        fn = getattr(v_root, getter, None)
        if not callable(fn):
            continue
        for t in fn():
            if t is None or id(t) in seen_tids:
                continue
            tdev = getattr(t, "device", None)
            if tdev is None or tdev == target_dev or getattr(tdev, "type", None) == "meta":
                continue
            seen_tids.add(id(t))
            tensors_to_move.append(t)
    if not tensors_to_move:
        return

    cuda_mod = getattr(torch_mod, "cuda", None)
    event_cls = getattr(cuda_mod, "Event", None) if cuda_mod is not None else None
    strided_layout = getattr(torch_mod, "strided", None)
    def _is_fast_movable_cpu_tensor(t: Any) -> bool:
        if getattr(getattr(t, "device", None), "type", None) != "cpu":
            return False
        if bool(getattr(t, "is_sparse", False)) or bool(getattr(t, "is_quantized", False)):
            return False
        is_conj = getattr(t, "is_conj", None)
        if callable(is_conj) and bool(is_conj()):
            return False
        is_neg = getattr(t, "is_neg", None)
        if callable(is_neg) and bool(is_neg()):
            return False
        if strided_layout is not None and getattr(t, "layout", strided_layout) != strided_layout:
            return False
        return callable(getattr(t, "untyped_storage", None))

    can_fast = (
        getattr(target_dev, "type", None) == "cuda"
        and callable(event_cls)
        and all(_is_fast_movable_cpu_tensor(t) for t in tensors_to_move)
    )
    if not can_fast:
        v_root.to(target_dev)
        return

    unique_storages: list[tuple[Any, int, int]] = []
    storage_offset_map: dict[tuple[int, int], int] = {}
    empty_tensors: list[Any] = []
    non_empty_tensors: list[tuple[Any, tuple[int, int]]] = []
    cursor = 0
    for t in tensors_to_move:
        st = t.untyped_storage()
        st_nbytes = int(st.nbytes())
        if st_nbytes == 0:
            empty_tensors.append(t)
            continue
        st_key = (int(st.data_ptr()), st_nbytes)
        if st_key not in storage_offset_map:
            aligned_off = _align_up(cursor, _SPAN_ALIGN_BYTES)
            storage_offset_map[st_key] = aligned_off
            unique_storages.append((st, aligned_off, st_nbytes))
            cursor = aligned_off + st_nbytes
        non_empty_tensors.append((t, st_key))

    total_arena_bytes = cursor
    if total_arena_bytes > 0:
        dev_ctx = (
            cuda_mod.device(target_dev)
            if getattr(target_dev, "index", None) is not None and callable(getattr(cuda_mod, "device", None))
            else contextlib.nullcontext()
        )
        with dev_ctx:
            arena_u8 = torch_mod.empty((total_arena_bytes,), dtype=torch_mod.uint8, device=target_dev)
            chunk_cap = min(_VISION_H2D_CHUNK_BYTES, total_arena_bytes)
            ring_bufs: list[Any] = []
            ring_events: list[Any] = []
            ring_pending: list[bool] = []
            try:
                for _ in range(_VISION_H2D_RING_SLOTS):
                    ring_bufs.append(torch_mod.empty((chunk_cap,), dtype=torch_mod.uint8, pin_memory=True))
                    ring_events.append(event_cls())
                    ring_pending.append(False)
            except Exception:  # noqa: BLE001
                ring_bufs.clear()
                ring_events.clear()
                ring_pending.clear()
                del arena_u8
                v_root.to(target_dev)
                return

            exc_in_flight = False
            dma_untracked = False
            try:
                chunk_idx = 0
                for st, base_off, st_nbytes in unique_storages:
                    src_u8 = torch_mod.empty((0,), dtype=torch_mod.uint8).set_(st, 0, (st_nbytes,), (1,))
                    pos = 0
                    while pos < st_nbytes:
                        take = min(chunk_cap, st_nbytes - pos)
                        slot = chunk_idx & (_VISION_H2D_RING_SLOTS - 1)
                        if ring_pending[slot]:
                            ring_events[slot].synchronize()
                            ring_pending[slot] = False
                        stage = ring_bufs[slot][:take]
                        stage.copy_(src_u8[pos : pos + take])
                        dma_untracked = True
                        arena_u8[base_off + pos : base_off + pos + take].copy_(stage, non_blocking=True)
                        ring_events[slot].record()
                        dma_untracked = False
                        ring_pending[slot] = True
                        pos += take
                        chunk_idx += 1
            except BaseException:
                exc_in_flight = True
                raise
            finally:
                first_err: BaseException | None = None
                if dma_untracked:
                    sync_fn = getattr(cuda_mod, "synchronize", None)
                    if callable(sync_fn):
                        try:
                            sync_fn(target_dev)
                        except BaseException as exc:  # noqa: BLE001
                            if first_err is None:
                                first_err = exc
                for slot in range(len(ring_pending)):
                    if ring_pending[slot]:
                        try:
                            ring_events[slot].synchronize()
                        except BaseException as exc:  # noqa: BLE001
                            if first_err is None:
                                first_err = exc
                        finally:
                            ring_pending[slot] = False
                ring_bufs.clear()
                ring_events.clear()
                if first_err is not None and not exc_in_flight:
                    raise first_err

            arena_storage = arena_u8.untyped_storage()
            for t, st_key in non_empty_tensors:
                base_off = storage_offset_map[st_key]
                itemsize = int(t.element_size())
                rebuilt = torch_mod.empty((0,), dtype=t.dtype, device=target_dev)
                rebuilt.set_(
                    arena_storage,
                    (base_off // itemsize) + int(t.storage_offset()),
                    tuple(t.size()),
                    tuple(t.stride()),
                )
                t.data = rebuilt

    for t in empty_tensors:
        t.data = t.data.to(target_dev)


def _estimate_vision_aux_bytes(vision_roots_or_refs: Any) -> int:
    total = 0
    seen_storages: set[int] = set()
    for item in (vision_roots_or_refs or ()):
        root = item() if isinstance(item, weakref.ref) else item
        if root is None:
            continue
        for t in (*root.parameters(), *root.buffers()):
            if getattr(t, "is_meta", False):
                total += int(t.numel()) * int(t.element_size())
                continue
            try:
                st_ptr = int(t.untyped_storage().data_ptr())
                st_sz = int(t.untyped_storage().nbytes())
            except Exception:  # noqa: BLE001
                st_ptr = 0
                st_sz = int(t.numel()) * int(t.element_size())
            if st_ptr and st_ptr in seen_storages:
                continue
            if st_ptr:
                seen_storages.add(st_ptr)
            total += st_sz
    return total


def _bg_vision_prefetch_enabled(est_vis_bytes: int = 0) -> bool:
    raw = os.environ.get(_BG_VISION_PREFETCH_ENV)
    if raw is not None:
        norm = raw.strip().lower()
        if norm not in ("", "auto"):
            if norm in _hl._TRUTHY_ENV_VALUES:
                return True
            return False
    vis_est = max(1, int(est_vis_bytes or 0))
    check_ram = getattr(_qfe, "check_host_ram_headroom", None)
    if callable(check_ram):
        return bool(check_ram(vis_est, min_ram_mult=_BG_VISION_RAM_SAFETY_MULT))
    return False


def _should_offload_vision_after_preprocess(
    holder: Any,
    target_dev: Any,
    vision_root_refs: Any,
    torch_mod: Any,
) -> bool:
    """Return True if Vision ViT should offload back to CPU right after preprocess_embed."""
    raw_keep = os.environ.get(_KEEP_VISION_RESIDENT_ENV)
    if raw_keep is not None:
        norm_keep = raw_keep.strip().lower()
        if norm_keep not in ("", "auto", "1", "true", "yes", "on"):
            return True
    if holder is None or bool(getattr(holder, "unload_after_encode", False)):
        return True
    if getattr(target_dev, "type", None) != "cuda":
        return True
    dev_idx = getattr(target_dev, "index", None)
    if dev_idx is None:
        cur_fn = getattr(getattr(torch_mod, "cuda", None), "current_device", None)
        try:
            dev_idx = int(cur_fn()) if callable(cur_fn) else 0
        except Exception:  # noqa: BLE001
            dev_idx = 0
    holder_budget_mb = int(getattr(holder, "_vram_budget_mb", 0) or 0)
    vis_bytes = _estimate_vision_aux_bytes(vision_root_refs)
    info = getattr(holder, "info", None)
    llm_est_raw = max(0, int(getattr(info, "estimated_weight_bytes", 0) or 0))
    llm_res = max(0, int(_qfe.safe_resident_vram_bytes(holder, non_blocking=True) or 0))
    if llm_est_raw > 0:
        unknown_next = False
        next_need: int | None = max(0, llm_est_raw - llm_res)
        cand_vis_bytes = max(1, vis_bytes)
    else:
        unknown_next = True
        next_need = None
        if vis_bytes <= 0:
            return True
        cand_vis_bytes = vis_bytes
    admitted = bool(
        _qfe.can_admit_co_residency(
            int(dev_idx),
            candidate_bytes=cand_vis_bytes,
            next_stage_need_bytes=next_need,
            unknown_next_stage=unknown_next,
            candidate_already_resident=True,
            vram_budget_mb=holder_budget_mb,
            torch_mod=torch_mod,
        )
    )
    return not admitted


class _BgVisionPrefetcher:
    """Optional background reader for deferred `visual.*` tensors with cancel/join and zero late publish."""

    def __init__(
        self,
        *,
        real_path: str,
        hdr_info: dict[str, Any],
        torch_mod: Any,
        aux_dtype: Any,
        join_timeout_s: float = _BG_VISION_JOIN_TIMEOUT_SEC,
    ) -> None:
        self._real_path = real_path
        self._hdr_info = hdr_info
        self._torch_mod = torch_mod
        self._aux_dtype = aux_dtype
        self._join_timeout_s = float(join_timeout_s)
        self._lock = threading.Lock()
        self._cancel_ev = threading.Event()
        self._gen = 0
        self._thread: threading.Thread | None = None
        self._prefetched_sd: dict[str, Any] | None = None
        self._error: BaseException | None = None

    def start(self) -> bool:
        with self._lock:
            if self._cancel_ev.is_set():
                return False
            if (self._thread is not None and self._thread.is_alive()) or self._prefetched_sd is not None:
                return True
            self._gen += 1
            gen = self._gen
            self._error = None

            def _worker(my_gen: int) -> None:
                sd: dict[str, Any] | None = None
                err: BaseException | None = None
                try:
                    if self._cancel_ev.is_set():
                        return
                    with _pc._non_inference_ctx(self._torch_mod):
                        _tok_unused, sd = _read_small_aux_tensors(
                            self._real_path,
                            self._hdr_info,
                            self._torch_mod,
                            include_text=False,
                            include_vision=True,
                            target_dtype=self._aux_dtype,
                        )
                except BaseException as exc:  # noqa: BLE001
                    err = exc
                with self._lock:
                    if self._cancel_ev.is_set() or self._gen != my_gen:
                        sd = None
                        return
                    if err is not None:
                        self._error = err
                        self._prefetched_sd = None
                    else:
                        self._prefetched_sd = sd if sd is not None else {}

            th = threading.Thread(
                target=_worker,
                args=(gen,),
                name="qf-bg-vision-prefetch",
                daemon=True,
            )
            self._thread = th
            try:
                th.start()
            except BaseException:
                self._thread = None
                self._gen += 1
                return False
            return True

    def cancel_nonblocking(self) -> None:
        """Non-blocking cancel for GC/__del__/destroy_nonblocking (zero join, zero wait)."""
        self._cancel_ev.set()
        if self._lock.acquire(blocking=False):
            try:
                self._gen += 1
                self._prefetched_sd = None
                self._error = None
            finally:
                self._lock.release()

    def cancel_and_discard(self) -> None:
        """Invalidate generation and discard idle prefetched vision tensors without blocking join."""
        with self._lock:
            self._cancel_ev.set()
            self._gen += 1
            self._prefetched_sd = None
            self._error = None

    def cancel_and_join(self, timeout_s: float | None = None) -> bool:
        """Signal cancel, invalidate generation against late publish, drop buffer, and bounded-join."""
        wait_s = self._join_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        with self._lock:
            self._cancel_ev.set()
            self._gen += 1
            self._prefetched_sd = None
            self._error = None
            th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=wait_s)
            still_alive = th.is_alive()
            with self._lock:
                if not still_alive and self._thread is th:
                    self._thread = None
                self._prefetched_sd = None
            return not still_alive
        with self._lock:
            if th is None:
                self._thread = None
            self._prefetched_sd = None
        return True

    def consume(self, timeout_s: float | None = None) -> tuple[bool, dict[str, Any] | None]:
        """Return (True, vis_sd) if prefetch completed cleanly; (False, None) to fall back synchronously."""
        wait_s = self._join_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        with self._lock:
            th = self._thread
            my_gen = self._gen
            if self._cancel_ev.is_set():
                self._prefetched_sd = None
                return False, None
            if self._prefetched_sd is not None:
                sd = self._prefetched_sd
                self._prefetched_sd = None
                return True, sd
        if th is not None and th is not threading.current_thread():
            th.join(timeout=wait_s)
            if th.is_alive():
                with self._lock:
                    if self._gen == my_gen:
                        self._cancel_ev.set()
                        self._gen += 1
                        self._prefetched_sd = None
                return False, None
        with self._lock:
            if self._thread is th:
                self._thread = None
            if self._cancel_ev.is_set() or self._gen != my_gen:
                self._prefetched_sd = None
                return False, None
            if self._prefetched_sd is not None:
                sd = self._prefetched_sd
                self._prefetched_sd = None
                return True, sd
            return False, None


def _offload_single_aux_module(mod: Any, offload_dev: Any, torch_mod: Any) -> bool:
    """Move non-meta params/buffers to `offload_dev`; returns True iff CUDA tensors were moved off GPU."""
    dst_dev = offload_dev if offload_dev is not None else torch_mod.device("cpu")
    if isinstance(dst_dev, str):
        dst_dev = torch_mod.device(dst_dev)
    has_non_dst = False
    had_cuda = False
    for getter in ("parameters", "buffers"):
        fn = getattr(mod, getter, None)
        if not callable(fn):
            continue
        for t in fn():
            tdev = getattr(t, "device", None)
            if t is not None and tdev is not None and tdev != dst_dev and getattr(tdev, "type", None) != "meta":
                has_non_dst = True
                if getattr(tdev, "type", None) == "cuda":
                    had_cuda = True
        if has_non_dst and had_cuda:
            break
    if has_non_dst:
        with _pc._non_inference_ctx(torch_mod):
            mod.to(dst_dev)
        return bool(had_cuda and getattr(dst_dev, "type", None) != "cuda")
    return False


def _restore_if_guard_offloaded(mod: Any, cuda_dev: Any, torch_mod: Any) -> None:
    """Restore an aux module back to CUDA iff the VRAM guard previously offloaded it from CUDA."""
    if not getattr(mod, "_qf_aux_guard_offloaded", False):
        return
    target_dev = (
        cuda_dev
        if (cuda_dev is not None and getattr(cuda_dev, "type", None) == "cuda")
        else getattr(mod, "_qf_aux_guard_offloaded_dev", None)
    )
    if target_dev is None or getattr(target_dev, "type", None) != "cuda":
        return
    needs_move = False
    for getter in ("parameters", "buffers"):
        fn = getattr(mod, getter, None)
        if not callable(fn):
            continue
        for t in fn():
            tdev = getattr(t, "device", None)
            if t is not None and tdev is not None and getattr(tdev, "type", None) != "meta" and tdev != target_dev:
                needs_move = True
                break
        if needs_move:
            break
    if needs_move:
        with _pc._non_inference_ctx(torch_mod):
            mod.to(target_dev)
    mod._qf_aux_guard_offloaded = False  # noqa: SLF001
    mod._qf_aux_guard_offloaded_dev = None  # noqa: SLF001


def _aux_req_free_bytes(mod: Any, pol: Any) -> int:
    aux_bytes = _module_storage_bytes(mod)
    return max(
        (aux_bytes * pol.aux_mult_num) // pol.aux_mult_den + pol.extra_headroom_bytes,
        pol.min_free_bytes,
    )


def _maybe_release_cast_buffers_post_aux(mod: Any, cuda_dev: Any, torch_mod: Any) -> bool:
    """Release large ComfyUI STREAM_CAST_BUFFERS after aux forward ONLY when post-forward VRAM is tight."""
    if cuda_dev is None or getattr(cuda_dev, "type", None) != "cuda":
        return False
    pol = _aux_vram_guard_policy()
    if _qfe.comfy_stream_cast_buffer_bytes() < pol.min_aux_bytes:
        return False
    cuda_ns = getattr(torch_mod, "cuda", None)
    mem_info_fn = getattr(cuda_ns, "mem_get_info", None) if cuda_ns is not None else None
    if not callable(mem_info_fn):
        return False
    try:
        phys_free = int(mem_info_fn(cuda_dev)[0])
    except Exception:  # noqa: BLE001
        return False
    if phys_free < _aux_req_free_bytes(mod, pol):
        _qfe.release_comfy_stream_cast_buffers(None, torch_mod, flush_cache=True, use_soft_empty_cache=True)
        return True
    return False


def _maybe_pre_unload_for_aux(
    mod: Any,
    cuda_dev: Any,
    holder_ref: Any,
    patcher_ref: Any,
    torch_mod: Any,
) -> bool:
    """Unload native CLIP backbone before an aux op ONLY when physical free VRAM is below policy floor."""
    if cuda_dev is None or getattr(cuda_dev, "type", None) != "cuda":
        return False
    cuda_ns = getattr(torch_mod, "cuda", None)
    mem_info_fn = getattr(cuda_ns, "mem_get_info", None) if cuda_ns is not None else None
    if not callable(mem_info_fn):
        return False
    try:
        phys_free = int(mem_info_fn(cuda_dev)[0])
    except Exception:  # noqa: BLE001
        return False
    pol = _aux_vram_guard_policy()
    if phys_free < _aux_req_free_bytes(mod, pol):
        _release_holder_for_aux_vram(holder_ref, patcher_ref, torch_mod)
        return True
    return False


def install_aux_vram_guard(
    cond_stage_model: Any,
    holder: Any,
    torch_mod: Any | None = None,
    *,
    patcher: Any = None,
    skip_modules: Any = (),
    min_aux_bytes: int | None = None,
) -> list[Any]:
    """Generically guard all large non-backbone PyTorch aux submodules under `cond_stage_model`.

    Discovers every non-backbone `nn.Module` whose parameter+buffer footprint is `>= min_aux_bytes`
    (default 64 MiB -- automatically covering `text_embedding_projection`, `vision_tower`/`visual`,
    `video/audio_embeddings_connector`, `text_connector`, and any future model's aux heads without
    hardcoding model/attribute names). Uses weakrefs only so zero reference cycles are introduced,
    is strictly idempotent against repeated installation, is a zero-overhead no-op on ample VRAM
    (`>= 16 GiB`), unloads `holder` + flushes cache on low VRAM (`6G/8G/12G`), retries once on
    `torch.OutOfMemoryError`, and releases cast/CUDA buffers back after low-VRAM forward completion.
    """
    if cond_stage_model is None or holder is None:
        return []
    if torch_mod is None:
        import torch as torch_mod  # noqa: PLC0415
    nn = torch_mod.nn
    if not isinstance(cond_stage_model, nn.Module):
        return []

    pol = _aux_vram_guard_policy()
    thresh = pol.min_aux_bytes if min_aux_bytes is None else max(0, int(min_aux_bytes))

    skip_ids: set[int] = set()
    for sm in skip_modules or ():
        if sm is not None:
            skip_ids.add(id(sm))

    # Automatically recognize native backbone proxies and embed shims even when skip_modules is empty.
    for mod in cond_stage_model.modules():
        if hasattr(mod, "_wrapped_box") and hasattr(mod, "_holder"):
            skip_ids.add(id(mod))
            shim = getattr(mod, "_shim", None)
            if shim is not None:
                skip_ids.add(id(shim))
        elif hasattr(mod, "_row_reader") and hasattr(mod, "_tls"):
            skip_ids.add(id(mod))

    # Build ancestor container set: containers wrapping a native backbone proxy must be descended
    # into rather than guarded as a whole (so the guard fires AFTER backbone encode, before aux heads).
    container_ids: set[int] = {id(cond_stage_model)}

    def _mark_containers(node: Any) -> bool:
        has_proxy = id(node) in skip_ids
        for child in node.children():
            if _mark_containers(child):
                has_proxy = True
        if has_proxy:
            container_ids.add(id(node))
        return has_proxy

    _mark_containers(cond_stage_model)

    targets: list[Any] = []
    seen_targets: set[int] = set()

    def _collect(node: Any) -> None:
        for child in node.children():
            cid = id(child)
            if cid in container_ids:
                _collect(child)
                continue
            if cid in skip_ids or cid in seen_targets:
                continue
            if (
                isinstance(child, (nn.ModuleList, nn.ModuleDict))
                or getattr(type(child), "forward", None) is nn.Module.forward
            ):
                _collect(child)
                continue
            if _module_storage_bytes(child) >= thresh:
                seen_targets.add(cid)
                targets.append(child)

    _collect(cond_stage_model)

    holder_ref = weakref.ref(holder)
    patcher_ref = weakref.ref(patcher) if patcher is not None else None
    guarded: list[Any] = []

    for aux_mod in targets:
        if getattr(aux_mod, "_qf_aux_vram_guard_installed", False):
            guarded.append(aux_mod)
            continue
        if not callable(getattr(aux_mod, "register_forward_pre_hook", None)):
            continue

        tls = threading.local()
        mod_ref = weakref.ref(aux_mod)

        def _get_stack(t_local: Any = tls) -> list[list[Any]]:
            st = getattr(t_local, "stack", None)
            if st is None:
                st = []
                t_local.stack = st
            return st

        def _post_cleanup(m_obj: Any, t_mod: Any = torch_mod, p_ref: Any = patcher_ref) -> None:
            p_obj = p_ref() if callable(p_ref) else None
            off_dev = getattr(p_obj, "offload_device", None) if p_obj is not None else None
            prev_cuda_dev = _find_cuda_device_for_call(m_obj, (), {})
            try:
                moved = _offload_single_aux_module(m_obj, off_dev, t_mod)
                if moved:
                    m_obj._qf_aux_guard_offloaded = True  # noqa: SLF001
                    m_obj._qf_aux_guard_offloaded_dev = prev_cuda_dev  # noqa: SLF001
            except Exception as exc:  # noqa: BLE001
                _pc._LOG.warning("QuantFuncFastCLIP: low-VRAM aux post-offload failed: %s", exc)
            _qfe.release_comfy_stream_cast_buffers(None, t_mod, flush_cache=False)
            _flush_comfy_cuda_cache(t_mod)

        def _pre_hook(
            m: Any,
            args: tuple[Any, ...],
            *,
            _h_ref: Any = holder_ref,
            _p_ref: Any = patcher_ref,
            _t_mod: Any = torch_mod,
            _get_st: Any = _get_stack,
        ) -> None:
            cuda_dev = _find_cuda_device_for_call(m, args, {})
            if cuda_dev is None and getattr(m, "_qf_aux_guard_offloaded", False):
                cuda_dev = getattr(m, "_qf_aux_guard_offloaded_dev", None)
            triggered = _maybe_pre_unload_for_aux(m, cuda_dev, _h_ref, _p_ref, _t_mod)
            _get_st().append([triggered, False, cuda_dev])

        def _post_hook(
            m: Any,
            args: tuple[Any, ...],
            _output: Any,
            *,
            _get_st: Any = _get_stack,
            _cleanup: Any = _post_cleanup,
            _t_mod: Any = torch_mod,
        ) -> None:
            st = _get_st()
            frame = st.pop() if st else None
            if st:
                if frame is not None and frame[0]:
                    st[-1][0] = True
                return
            if frame is not None and frame[0]:
                _cleanup(m)
            else:
                cuda_dev = _find_cuda_device_for_call(m, args, {})
                if cuda_dev is None and frame is not None and len(frame) > 2:
                    cuda_dev = frame[2]
                if cuda_dev is None and getattr(m, "_qf_aux_guard_offloaded", False):
                    cuda_dev = getattr(m, "_qf_aux_guard_offloaded_dev", None)
                _maybe_release_cast_buffers_post_aux(m, cuda_dev, _t_mod)

        orig_fwd = aux_mod.forward
        is_bound_self = isinstance(orig_fwd, types.MethodType) and orig_fwd.__self__ is aux_mod
        orig_func = orig_fwd.__func__ if is_bound_self else orig_fwd

        def _invoke_orig(
            *args: Any,
            _m_ref: Any = mod_ref,
            _fn: Any = orig_func,
            _bound: bool = is_bound_self,
            **kwargs: Any,
        ) -> Any:
            if _bound:
                m_live = _m_ref()
                if m_live is None:
                    raise RuntimeError("QuantFuncFastCLIP: guarded auxiliary module has been collected")
                return _fn(m_live, *args, **kwargs)
            return _fn(*args, **kwargs)

        def _guarded_forward(
            *args: Any,
            _m_ref: Any = mod_ref,
            _h_ref: Any = holder_ref,
            _p_ref: Any = patcher_ref,
            _t_mod: Any = torch_mod,
            _get_st: Any = _get_stack,
            _cleanup: Any = _post_cleanup,
            _invoke: Any = _invoke_orig,
            **kwargs: Any,
        ) -> Any:
            st = _get_st()
            in_hook_call = bool(st and not st[-1][1])
            frame: list[Any] | None = None
            if in_hook_call:
                frame = st[-1]
                frame[1] = True
            direct_triggered = False
            m_live = _m_ref()
            call_cuda_dev = _find_cuda_device_for_call(m_live, args, kwargs) if m_live is not None else None
            if call_cuda_dev is None and m_live is not None and getattr(m_live, "_qf_aux_guard_offloaded", False):
                call_cuda_dev = getattr(m_live, "_qf_aux_guard_offloaded_dev", None)
            if frame is not None and len(frame) > 2 and frame[2] is None and call_cuda_dev is not None:
                frame[2] = call_cuda_dev
            try:
                if m_live is not None:
                    if in_hook_call and frame is not None and not frame[0] and kwargs:
                        kw_dev = _find_cuda_device_for_call(m_live, (), kwargs)
                        if _maybe_pre_unload_for_aux(m_live, kw_dev, _h_ref, _p_ref, _t_mod):
                            frame[0] = True
                    elif not in_hook_call:
                        if _maybe_pre_unload_for_aux(m_live, call_cuda_dev, _h_ref, _p_ref, _t_mod):
                            if st:
                                st[-1][0] = True
                            else:
                                direct_triggered = True
                    _restore_if_guard_offloaded(m_live, call_cuda_dev, _t_mod)
                out = _invoke(*args, **kwargs)
            except BaseException as exc:
                if not (isinstance(exc, Exception) and _is_torch_cuda_oom(exc, _t_mod)):
                    if in_hook_call and st and st[-1] is frame:
                        popped = st.pop()
                        if st:
                            if popped[0]:
                                st[-1][0] = True
                        else:
                            m_now = _m_ref()
                            if popped[0] and m_now is not None:
                                _cleanup(m_now)
                    elif direct_triggered and not st:
                        m_now = _m_ref()
                        if m_now is not None:
                            _cleanup(m_now)
                    raise
                if in_hook_call and frame is not None:
                    frame[0] = True
                elif st:
                    st[-1][0] = True
                else:
                    direct_triggered = True
                _qfe.release_comfy_stream_cast_buffers(None, _t_mod, flush_cache=False)
                _release_holder_for_aux_vram(_h_ref, _p_ref, _t_mod)
                try:
                    m_now = _m_ref()
                    if m_now is not None:
                        _restore_if_guard_offloaded(m_now, call_cuda_dev, _t_mod)
                    out = _invoke(*args, **kwargs)
                except BaseException:
                    if in_hook_call and st and st[-1] is frame:
                        st.pop()
                        if st:
                            st[-1][0] = True
                        else:
                            m_now = _m_ref()
                            if m_now is not None:
                                _cleanup(m_now)
                    elif not st:
                        m_now = _m_ref()
                        if m_now is not None:
                            _cleanup(m_now)
                    raise
            if direct_triggered and not st:
                m_now = _m_ref()
                if m_now is not None:
                    _cleanup(m_now)
            elif not st:
                m_now = _m_ref()
                if m_now is not None:
                    _maybe_release_cast_buffers_post_aux(m_now, call_cuda_dev, _t_mod)
            return out

        pre_handle = aux_mod.register_forward_pre_hook(_pre_hook)
        post_handle = (
            aux_mod.register_forward_hook(_post_hook)
            if callable(getattr(aux_mod, "register_forward_hook", None))
            else None
        )
        aux_mod.forward = _guarded_forward
        aux_mod._qf_aux_vram_guard_installed = True  # noqa: SLF001
        aux_mod._qf_aux_vram_guard_handles = (pre_handle, post_handle)  # noqa: SLF001
        aux_mod._qf_aux_vram_guard_tls = tls  # noqa: SLF001
        guarded.append(aux_mod)

    return guarded


_FLAT_TEXT_PATCH_ATTRS = (
    "patches",
    "weight_wrapper_patches",
)
_FLAT_STRUCTURAL_PATCH_ATTRS = (
    "object_patches",
    "object_patches_backup",
    "forced_hooks",
    "hook_patches",
    "current_hooks",
    "hook_backup",
)
_NESTED_TEXT_PATCH_ATTRS = ("callbacks",)
_NESTED_STRUCTURAL_PATCH_ATTRS = ("wrappers", "injections")


def _has_nonempty_nested(val: Any) -> bool:
    """Return True if a nested container holds any non-empty leaf (handles empty CallbacksMP/WrappersMP dicts)."""
    if val is None:
        return False
    if isinstance(val, Mapping):
        return any(_has_nonempty_nested(v) for v in val.values())
    if isinstance(val, (list, tuple, set, frozenset)):
        return any(_has_nonempty_nested(v) for v in val)
    if isinstance(val, (bool, int, float, str, bytes)):
        return bool(val)
    return True


def _inspect_clip_patch_state(holder: Any, cond_stage_model: Any) -> tuple[bool, bool]:
    """Inspect all live attached patchers and model UUID; return (any_patch_active, structural_patch_active)."""
    attached = getattr(holder, "_attached_patchers", None)
    live_patchers = list(attached) if attached is not None else []
    if not live_patchers:
        return True, True
    any_active = False
    structural_active = False
    clean_weight_uuids: set[Any] = set()
    for p in live_patchers:
        p_struct = False
        p_weight = False
        p_any = False
        for attr in _FLAT_STRUCTURAL_PATCH_ATTRS:
            if bool(getattr(p, attr, None)):
                p_struct = True
                p_any = True
        for attr in _NESTED_STRUCTURAL_PATCH_ATTRS:
            if _has_nonempty_nested(getattr(p, attr, None)):
                p_struct = True
                p_any = True
        for attr in _FLAT_TEXT_PATCH_ATTRS:
            if bool(getattr(p, attr, None)):
                p_any = True
                p_weight = True
        for attr in _NESTED_TEXT_PATCH_ATTRS:
            if _has_nonempty_nested(getattr(p, attr, None)):
                p_any = True
        if p_any:
            any_active = True
        if p_struct:
            structural_active = True
        if not p_struct and not p_weight:
            p_uuid = getattr(p, "patches_uuid", None)
            if p_uuid is not None:
                clean_weight_uuids.add(p_uuid)
    cur_uuid = getattr(cond_stage_model, "current_weight_patches_uuid", None) if cond_stage_model is not None else None
    if cur_uuid is not None and cur_uuid not in clean_weight_uuids:
        return True, True
    return any_active, structural_active


def _norm_device_key(dev: Any) -> str | None:
    return str(dev) if dev is not None else None


def _sub_cache_meta_tuple(s_live: Any, tag: int) -> tuple[Any, ...]:
    return (
        tag,
        type(s_live).__module__,
        type(s_live).__qualname__,
        _norm_device_key(getattr(s_live, "execution_device", None)),
        str(getattr(s_live, "dtype", None)),
        getattr(s_live, "layer", None),
        getattr(s_live, "layer_idx", None),
        getattr(s_live, "layer_norm_hidden_state", None),
        getattr(s_live, "enable_attention_masks", None),
        getattr(s_live, "return_attention_masks", None),
        getattr(s_live, "zero_out_masked", None),
        getattr(s_live, "return_projected_pooled", None),
        getattr(s_live, "special_tokens", None),
        getattr(s_live, "min_length", None),
        getattr(s_live, "max_length", None),
        getattr(s_live, "pad_left", None),
        getattr(s_live, "padding_side", None),
        getattr(s_live, "template_end", None),
    )


def _install_cond_stage_etw_cache(
    cond_stage_model: Any,
    holder: Any,
    subs: list[Any],
    torch_mod: Any,
) -> None:
    """Install idempotent post-connector cache on cond_stage_model.encode_token_weights (weakref-only, 0 refcycles)."""
    orig_etw = getattr(cond_stage_model, "encode_token_weights", None)
    if not callable(orig_etw) or getattr(cond_stage_model, "_qf_etw_cache_installed", False):
        return
    etw_is_bound = isinstance(orig_etw, types.MethodType) and orig_etw.__self__ is cond_stage_model
    etw_fn = orig_etw.__func__ if etw_is_bound else orig_etw
    cs_ref = weakref.ref(cond_stage_model)
    hld_ref = weakref.ref(holder)
    sub_refs = tuple(weakref.ref(s) for s in subs)

    def _cached_encode_token_weights(
        *args: Any,
        _cs_ref: Any = cs_ref,
        _h_ref: Any = hld_ref,
        _sub_refs: tuple[Any, ...] = sub_refs,
        _fn: Any = etw_fn,
        _bound: bool = etw_is_bound,
        _t_mod: Any = torch_mod,
        **kwargs: Any,
    ) -> Any:
        cs_live = _cs_ref()
        if cs_live is None:
            raise RuntimeError("QuantFuncFastCLIP: clip cond_stage_model has been collected")
        h_live = _h_ref()
        if h_live is not None:
            any_patch, struct_patch = _inspect_clip_patch_state(h_live, cs_live)
            if any_patch:
                with contextlib.ExitStack() as _es:
                    _es.enter_context(h_live.cond_stage_cache_scope())
                    if struct_patch:
                        _es.enter_context(h_live.vision_cache_bypass_scope())
                    return _fn(cs_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)
        live_subs: list[Any] | None = None
        if h_live is not None and h_live._caches_enabled() and not h_live._in_cond_stage_cache():
            resolved = [r() for r in _sub_refs]
            if all(s is not None for s in resolved):
                live_subs = resolved
        etw_digest: bytes | None = None
        if h_live is not None and live_subs is not None:
            meta = (
                "cond_etw",
                type(cs_live).__module__,
                type(cs_live).__qualname__,
                _norm_device_key(getattr(cs_live, "execution_device", None)),
                str(getattr(cs_live, "dtype", None)),
                getattr(cs_live, "layer", None),
                getattr(cs_live, "layer_idx", None),
                getattr(cs_live, "text_projection_type", None),
                getattr(cs_live, "compat_mode", None),
                getattr(cs_live, "clip_name", None),
                getattr(cs_live, "text_encoder_key", None),
                getattr(cs_live, "template_end", None),
                bool(getattr(h_live, "unload_after_encode", False)),
                tuple(_sub_cache_meta_tuple(s, idx) for idx, s in enumerate(live_subs)),
                args,
                kwargs,
            )
            etw_digest = h_live.compute_sub_forward_cache_key(meta, _t_mod)
            if etw_digest is not None:
                hit, cached_payload = h_live.lookup_sub_forward_cache(
                    etw_digest, _t_mod, namespace="cond_etw"
                )
                if hit:
                    cached_out, tags_per_sub = cached_payload
                    for sub_i, has_tags, tags_val in tags_per_sub:
                        if has_tags and 0 <= sub_i < len(live_subs):
                            xfm_live = getattr(live_subs[sub_i], "transformer", None)
                            if xfm_live is not None:
                                xfm_live.last_token_tags = tags_val
                    return cached_out
        if etw_digest is not None and h_live is not None and live_subs is not None:
            cache_epoch = h_live.cache_epoch()
            with h_live.cond_stage_cache_scope():
                out_val = _fn(cs_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)
            tags_per_sub: list[tuple[int, bool, Any]] = []
            for sub_i, s_live in enumerate(live_subs):
                xfm_live = getattr(s_live, "transformer", None)
                has_tags = xfm_live is not None and hasattr(xfm_live, "last_token_tags")
                tags_val = getattr(xfm_live, "last_token_tags", None) if has_tags else None
                tags_per_sub.append((sub_i, has_tags, tags_val))
            h_live.store_sub_forward_cache(
                etw_digest,
                (out_val, tuple(tags_per_sub)),
                _t_mod,
                namespace="cond_etw",
                expected_epoch=cache_epoch,
            )
            return out_val
        return _fn(cs_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)

    cond_stage_model.encode_token_weights = _cached_encode_token_weights
    cond_stage_model._qf_etw_cache_installed = True  # noqa: SLF001


def _resolve_vision_image_norm(
    wrapped: Any,
    v_mod: Any,
    *,
    arch: int | None = None,
    has_deepstack: bool = False,
) -> tuple[list[float], list[float]]:
    """Resolve per-channel `(image_mean, image_std)` without hardcoding Qwen3-VL [-1,1] onto Qwen2.5-VL."""
    for obj in (v_mod, wrapped):
        if obj is None:
            continue
        m = getattr(obj, "image_mean", None)
        s = getattr(obj, "image_std", None)
        if (
            isinstance(m, (list, tuple))
            and isinstance(s, (list, tuple))
            and len(m) == 3
            and len(s) == 3
        ):
            return [float(x) for x in m], [float(x) for x in s]

    clip_mean = [0.48145466, 0.4578275, 0.40821073]
    clip_std = [0.26862954, 0.26130258, 0.27577711]
    qwen3_mean = [0.5, 0.5, 0.5]
    qwen3_std = [0.5, 0.5, 0.5]

    if arch == _qf_capi.QF_CLIP_ARCH_QWEN25_VL:
        return clip_mean, clip_std
    if arch == _qf_capi.QF_CLIP_ARCH_QWEN3 or has_deepstack:
        return qwen3_mean, qwen3_std

    w_name = type(wrapped).__name__.lower() if wrapped is not None else ""
    v_name = type(v_mod).__name__.lower() if v_mod is not None else ""
    m_type = str(getattr(wrapped, "model_type", "") or "").lower()
    if "qwen25" in w_name or "qwen2vl" in v_name or "qwen2_vl" in m_type or "qwen25" in m_type:
        return clip_mean, clip_std
    if "qwen3" in w_name or "qwen3" in v_name or "qwen3" in m_type or "minimax" in m_type:
        return qwen3_mean, qwen3_std
    # Default to OpenAI CLIP mean/std when arch is unknown and no DeepStack merger is present
    # (matching comfy.text_encoders.qwen_vl.process_qwen2vl_images default for Qwen2.5-VL / Qwen3.5).
    return clip_mean, clip_std


def _patchify_qwen3_vl_cpu(
    frames: Any,
    torch_mod: Any,
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    is_video_block: bool = False,
    image_mean: Sequence[float] = (0.5, 0.5, 0.5),
    image_std: Sequence[float] = (0.5, 0.5, 0.5),
) -> tuple[Any, Any]:
    """Pure-CPU Qwen2.5-VL / Qwen3-VL / MiniMax-H3 resize, channel norm, and patchify (0 PyTorch CUDA ops)."""
    x = frames.detach().to(device="cpu", dtype=torch_mod.float32)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    t_in, height, width, _ch = (int(d) for d in x.shape)
    imgs = x.permute(0, 3, 1, 2)
    factor = int(patch_size) * int(merge_size)
    min_pixels = 3136
    max_pixels = 12845056
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = math.ceil(height / beta / factor) * factor
        w_bar = math.ceil(width / beta / factor) * factor
    nn_f = torch_mod.nn.functional
    imgs = nn_f.interpolate(imgs, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    mean_t = torch_mod.tensor(list(image_mean), dtype=torch_mod.float32, device="cpu").view(1, 3, 1, 1)
    std_t = torch_mod.tensor(list(image_std), dtype=torch_mod.float32, device="cpu").view(1, 3, 1, 1)
    imgs = (imgs - mean_t) / std_t
    grid_h = h_bar // int(patch_size)
    grid_w = w_bar // int(patch_size)
    if is_video_block:
        if t_in < temporal_patch_size:
            pad_n = temporal_patch_size - t_in
            imgs = torch_mod.cat([imgs, imgs[-1:].repeat(pad_n, 1, 1, 1)], dim=0)
        grid_t = imgs.shape[0] // temporal_patch_size
        imgs = imgs[: grid_t * temporal_patch_size]
        patches = imgs.reshape(
            grid_t,
            temporal_patch_size,
            3,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten = patches.reshape(
            grid_t * grid_h * grid_w,
            3 * temporal_patch_size * patch_size * patch_size,
        ).contiguous()
        grid = torch_mod.tensor([[grid_t, grid_h, grid_w]], dtype=torch_mod.long, device="cpu")
        return flatten, grid
    out_patches: list[Any] = []
    out_grids: list[list[int]] = []
    for idx in range(t_in):
        img_rep = imgs[idx : idx + 1].repeat(temporal_patch_size, 1, 1, 1)
        p = img_rep.reshape(
            1,
            temporal_patch_size,
            3,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        p = p.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        out_patches.append(
            p.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size).contiguous()
        )
        out_grids.append([1, grid_h, grid_w])
    flatten = torch_mod.cat(out_patches, dim=0).contiguous() if len(out_patches) > 1 else out_patches[0]
    grid = torch_mod.tensor(out_grids, dtype=torch_mod.long, device="cpu")
    return flatten, grid


def _prepare_native_vision_patches_and_grid(
    wrapped: Any,
    embed: Any,
    torch_mod: Any,
    *,
    arch: int | None = None,
    holder: Any = None,
) -> tuple[Any, Any, Any, bool, int, int] | None:
    """Prepare pure-CPU (patches, grid_orig, grid_i32, has_deepstack, k_req, merge_size) for native ViT encode."""
    if not isinstance(embed, Mapping) or embed.get("type") != "image":
        return None
    if hasattr(wrapped, "multi_modal_projector"):
        return None
    v_mod = getattr(wrapped, "visual", None)
    if v_mod is None or not (hasattr(v_mod, "patch_size") and hasattr(v_mod, "spatial_merge_size")):
        return None
    data = embed.get("data")
    if data is None or not hasattr(data, "shape") or getattr(data, "ndim", 0) != 4:
        return None
    if int(data.shape[-1]) != 3:
        return None

    patch_size = int(getattr(v_mod, "patch_size", 16) or 16)
    merge_size = int(getattr(v_mod, "spatial_merge_size", 2) or 2)
    temporal_patch_size = int(getattr(v_mod, "temporal_patch_size", 2) or 2)
    ds_list = getattr(v_mod, "deepstack_merger_list", None)
    has_deepstack = ds_list is not None
    cfg_snap = getattr(holder, "_cfg_snapshot", None) if holder is not None else None
    cfg_ds_idxs = (
        _pc._normalize_deepstack_indexes(cfg_snap["vision_config"].get("deepstack_visual_indexes"))
        if (isinstance(cfg_snap, Mapping) and isinstance(cfg_snap.get("vision_config"), Mapping))
        else None
    )
    ds_idxs = cfg_ds_idxs if cfg_ds_idxs is not None else _pc._normalize_deepstack_indexes(
        getattr(v_mod, "deepstack_visual_indexes", None)
    )
    if has_deepstack:
        k_req = len(ds_idxs) if ds_idxs is not None else len(ds_list)
    else:
        k_req = 0

    eff_arch = arch
    if eff_arch is None and holder is not None:
        raw_arch = getattr(getattr(holder, "info", None), "arch", None)
        if isinstance(raw_arch, int) and not isinstance(raw_arch, bool) and raw_arch != _qf_capi.QF_CLIP_ARCH_UNKNOWN:
            eff_arch = int(raw_arch)
    image_mean, image_std = _resolve_vision_image_norm(
        wrapped,
        v_mod,
        arch=eff_arch,
        has_deepstack=has_deepstack,
    )

    data_cpu = data.detach().to(device="cpu")
    is_vid = bool(embed.get("minimax_video_block", False))
    patches_cpu = None
    grid_orig = None
    if is_vid:
        try:
            from comfy.text_encoders.minimax import process_video_block  # noqa: PLC0415

            patches_cpu, grid_orig = process_video_block(
                data_cpu,
                patch_size=patch_size,
                temporal_patch_size=temporal_patch_size,
                merge_size=merge_size,
            )
        except Exception:  # noqa: BLE001
            patches_cpu, grid_orig = _patchify_qwen3_vl_cpu(
                data_cpu,
                torch_mod,
                patch_size=patch_size,
                temporal_patch_size=temporal_patch_size,
                merge_size=merge_size,
                is_video_block=True,
                image_mean=image_mean,
                image_std=image_std,
            )
    else:
        try:
            from comfy.text_encoders.qwen_vl import process_qwen2vl_images  # noqa: PLC0415

            patches_cpu, grid_orig = process_qwen2vl_images(
                data_cpu,
                patch_size=patch_size,
                image_mean=image_mean,
                image_std=image_std,
            )
        except Exception:  # noqa: BLE001
            patches_cpu, grid_orig = _patchify_qwen3_vl_cpu(
                data_cpu,
                torch_mod,
                patch_size=patch_size,
                temporal_patch_size=temporal_patch_size,
                merge_size=merge_size,
                is_video_block=False,
                image_mean=image_mean,
                image_std=image_std,
            )
    patches_cpu = patches_cpu.detach().to(device="cpu", dtype=torch_mod.float32).contiguous()
    grid_i32 = grid_orig.detach().to(device="cpu", dtype=torch_mod.int32).contiguous()
    return patches_cpu, grid_orig, grid_i32, has_deepstack, int(k_req), int(merge_size)


def _extract_wrapped_deepstack_indexes(vision_roots: Sequence[Any], orig_trs: Sequence[Any]) -> tuple[int, ...] | None:
    for root in (*vision_roots, *(getattr(tr, "visual", None) for tr in orig_trs)):
        if root is None:
            continue
        for cand in (
            getattr(root, "deepstack_visual_indexes", None),
            getattr(getattr(root, "config", None), "deepstack_visual_indexes", None),
        ):
            norm = _pc._normalize_deepstack_indexes(cand)
            if norm is not None:
                return norm
    return None


def _attach_fast_clip_adapters(
    clip: Any,
    holder: _hl._FastClipHandleHolder,
    aux_sd: dict[str, Any],
    torch_mod: Any,
    *,
    real_path: str | None = None,
    hdr_info: dict[str, Any] | None = None,
    aux_dtype: Any = None,
) -> Any:
    import comfy.model_patcher as mp  # noqa: PLC0415
    import comfy.utils as cutils  # noqa: PLC0415

    nn = torch_mod.nn
    proxies: list[Any] = []
    subs = _find_clip_submodules(clip.cond_stage_model)
    orig_trs = [sub.transformer for sub in subs]
    vision_roots: list[Any] = []
    seen_vr: set[int] = set()
    for host_mod in (clip.cond_stage_model, *subs, *orig_trs):
        for v_attr in _pc._VISION_CHILD_ATTRS:
            v_mod = getattr(host_mod, v_attr, None)
            if isinstance(v_mod, nn.Module) and id(v_mod) not in seen_vr:
                seen_vr.add(id(v_mod))
                vision_roots.append(v_mod)
    already_has_vis = any(_pc._is_vision_aux_key(k) for k in aux_sd)
    has_vis_in_ckpt = (
        bool(real_path)
        and isinstance(hdr_info, Mapping)
        and any(_pc._is_vision_aux_key(k) for k in hdr_info.get("tensors", ()))
    )
    has_deferred_vision = bool(has_vis_in_ckpt and not already_has_vis)
    deferred_vision_mod_ids: set[int] = (
        {id(m) for root in vision_roots for m in root.modules()} if has_deferred_vision else set()
    )
    vision_state: dict[str, Any] = {"loaded": not has_deferred_vision, "lock": threading.Lock()}
    cond_stage_ref = weakref.ref(clip.cond_stage_model)
    orig_tr_refs = [weakref.ref(t) for t in orig_trs]
    vision_root_refs = [weakref.ref(v) for v in vision_roots]
    proxy_refs: list[Any] = []
    guarded_aux_refs: list[Any] = []

    # Tier-3 deepstack_visual_indexes extraction from wrapped.visual BEFORE lazy handle open.
    wrapped_ds_idxs = _extract_wrapped_deepstack_indexes(vision_roots, orig_trs)
    cfg_snap = getattr(holder, "_cfg_snapshot", None)
    allow_vision_cfg = _pc._engine_supports_clip_vision_config(getattr(holder, "lib", None))
    if (
        allow_vision_cfg
        and wrapped_ds_idxs is not None
        and isinstance(cfg_snap, dict)
        and cfg_snap.get("deepstack_source") in (None, "", "default_qwen3_vl")
        and callable(getattr(holder, "update_vision_config", None))
    ):
        upd_vc = {"deepstack_visual_indexes": list(wrapped_ds_idxs)}
        upd_cfg_bytes = (
            _pc._build_clip_config_json(
                str(cfg_snap.get("resolved_type") or (hdr_info or {}).get("resolved_type") or ""),
                (hdr_info or {}).get("tensors", {}),
                int(cfg_snap.get("arch_hint", _qf_capi.QF_CLIP_ARCH_UNKNOWN) or 0),
                metadata=(hdr_info or {}).get("metadata"),
                real_path=real_path,
                wrapped_indexes=wrapped_ds_idxs,
                vision_config=upd_vc,
                include_vision_config=True,
            )
            if isinstance(hdr_info, Mapping)
            else None
        )
        holder.update_vision_config(upd_vc, deepstack_source="wrapped_visual", config_json_bytes=upd_cfg_bytes)

    has_caller_deepstack = bool(
        isinstance(cfg_snap, Mapping)
        and isinstance(cfg_snap.get("vision_config"), Mapping)
        and cfg_snap["vision_config"].get("deepstack_visual_indexes")
    )
    vis_cap: dict[str, Any] = {}
    if has_deferred_vision and callable(getattr(holder, "probe_vision_capability", None)):
        try:
            vis_cap = holder.probe_vision_capability()
        except Exception:  # noqa: BLE001
            vis_cap = {}
    classify_wu = getattr(_qfe, "classify_torch_vision_warmup_action", None)
    if has_deferred_vision and callable(classify_wu):
        warmup_action = classify_wu(vis_cap, has_caller_deepstack_indexes=has_caller_deepstack)
    elif has_deferred_vision:
        warmup_action = "defer"
    else:
        warmup_action = "skip"
    native_vision_state: dict[str, bool] = {
        "disabled": (warmup_action == "run"),
        "lazy_warmup_done": (warmup_action == "run"),
    }

    bg_prefetcher: _BgVisionPrefetcher | None = None
    est_vis_bytes = _estimate_vision_aux_bytes(vision_roots) if has_deferred_vision else 0
    explicit_bg_prefetch = os.environ.get(_BG_VISION_PREFETCH_ENV, "").strip().lower() in (
        "1", "true", "yes", "on",
    )
    if (
        has_deferred_vision
        and (warmup_action == "run" or (warmup_action == "defer" and explicit_bg_prefetch))
        and real_path
        and isinstance(hdr_info, dict)
        and _bg_vision_prefetch_enabled(est_vis_bytes)
    ):
        bg_prefetcher = _BgVisionPrefetcher(
            real_path=real_path,
            hdr_info=hdr_info,
            torch_mod=torch_mod,
            aux_dtype=aux_dtype,
        )

    def _load_deferred_vision() -> None:
        if vision_state["loaded"]:
            return
        with vision_state["lock"]:
            if vision_state["loaded"]:
                return
            cond_stage_obj = cond_stage_ref()
            if cond_stage_obj is None:
                return
            live_trs = [t for ref in orig_tr_refs if (t := ref()) is not None]
            live_roots = [v for ref in vision_root_refs if (v := ref()) is not None]
            with _pc._non_inference_ctx(torch_mod):
                if real_path and isinstance(hdr_info, dict):
                    vis_sd: dict[str, Any] | None = None
                    if bg_prefetcher is not None:
                        got_pf, pf_sd = bg_prefetcher.consume()
                        if got_pf:
                            vis_sd = pf_sd
                    if vis_sd is None:
                        _tok_unused, vis_sd = _read_small_aux_tensors(
                            real_path,
                            hdr_info,
                            torch_mod,
                            include_text=False,
                            include_vision=True,
                            target_dtype=aux_dtype,
                        )
                    if vis_sd:
                        _assign_aux_state_dicts(live_trs, cond_stage_obj, vis_sd, torch_mod)
                for v_root in live_roots:
                    _materialize_remaining_meta_params(v_root, torch_mod)
            vision_state["loaded"] = True

    def _offload_aux_modules(offload_dev: Any = None) -> None:
        dst_dev = offload_dev if offload_dev is not None else torch_mod.device("cpu")
        if isinstance(dst_dev, str):
            dst_dev = torch_mod.device(dst_dev)
        with _pc._non_inference_ctx(torch_mod):
            if vision_state["loaded"]:
                for vr_ref in vision_root_refs:
                    v_root = vr_ref()
                    if v_root is not None:
                        _offload_single_aux_module(v_root, dst_dev, torch_mod)
            for p_ref in proxy_refs:
                proxy_obj = p_ref()
                if proxy_obj is not None:
                    tc_mod = getattr(proxy_obj, "text_connector", None)
                    if tc_mod is not None:
                        _offload_single_aux_module(tc_mod, dst_dev, torch_mod)
            for aux_ref in guarded_aux_refs:
                aux_mod = aux_ref()
                if aux_mod is not None:
                    _offload_single_aux_module(aux_mod, dst_dev, torch_mod)

    if has_deferred_vision:
        for v_root in vision_roots:
            if hasattr(v_root, "register_forward_pre_hook"):
                v_root.register_forward_pre_hook(lambda _mod, _args, _ld=_load_deferred_vision: _ld())

    row_reader = _HostEmbedRowReader.try_create(
        real_path=real_path,
        hdr_info=hdr_info,
        holder=holder,
        torch_mod=torch_mod,
    )

    @_qfe.console_safe_methods
    class _FastClipEmbedShim(nn.Module):
        def __init__(self, hidden_size: int, reader: _HostEmbedRowReader | None = None) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self._row_reader = reader
            self._tls = threading.local()
            with _pc._non_inference_ctx(torch_mod):
                self.weight = nn.Parameter(
                    torch_mod.empty((1,), dtype=torch_mod.float32, device="cpu"),
                    requires_grad=False,
                )

        def _tls_records(self) -> list[Any]:
            recs = getattr(self._tls, "alloc_records", None)
            if recs is None:
                recs = []
                self._tls.alloc_records = recs
            return recs

        @property
        def _alloc_records(self) -> list[Any]:
            return self._tls_records()

        @_alloc_records.setter
        def _alloc_records(self, value: list[Any]) -> None:
            self._tls.alloc_records = value

        def forward(self, input_ids: Any, out_dtype: Any = None) -> Any:
            try:
                in_inf_mode = bool(
                    callable(getattr(torch_mod, "is_inference_mode_enabled", None))
                    and torch_mod.is_inference_mode_enabled()
                )
                with _pc._non_inference_ctx(torch_mod):
                    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch_mod.int32).contiguous()
                    dt = out_dtype if out_dtype is not None else torch_mod.float32
                    dev = getattr(input_ids, "device", None)
                    is_cuda_target = getattr(dev, "type", None) == "cuda"
                    cpu_ref = None
                    if self._row_reader is not None:
                        if is_cuda_target:
                            out_cpu = self._row_reader.lookup(
                                ids_cpu,
                                out_dtype=dt,
                                device=torch_mod.device("cpu"),
                                torch_mod=torch_mod,
                            )
                            out = out_cpu.to(device=dev)
                        else:
                            out = self._row_reader.lookup(
                                ids_cpu,
                                out_dtype=dt,
                                device=dev,
                                torch_mod=torch_mod,
                            )
                            # Deep copy so in-place edits under inference_mode() (version unavailable) are detected.
                            cpu_ref = out.clone()
                        has_real = True
                    else:
                        out = torch_mod.zeros(
                            (int(input_ids.shape[0]), int(input_ids.shape[1]), self.hidden_size),
                            dtype=dt,
                            device=dev,
                        )
                        has_real = False
                    self._tls_records().append(
                        SimpleNamespace(
                            ids=ids_cpu,
                            tensor=out,
                            cpu_ref=cpu_ref,
                            version=_safe_tensor_version(out),
                            has_real_embeds=bool(has_real),
                            in_inference_mode=in_inf_mode,
                        )
                    )
                    return out
            except BaseException:
                self._tls_records().clear()
                raise

    for sub_idx, sub in enumerate(_find_clip_submodules(clip.cond_stage_model)):
        orig_tr = sub.transformer
        embed_shim = _FastClipEmbedShim(int(holder.info.hidden_size), row_reader)
        orig_forward = orig_tr.forward

        @_qfe.console_safe_methods
        class _FastClipTransformerProxy(nn.Module):
            def __init__(
                self,
                wrapped: Any,
                shim: _FastClipEmbedShim,
                hld: _hl._FastClipHandleHolder,
                owner_sub: Any,
                orig_fwd: Any,
                sub_tag: int,
            ) -> None:
                super().__init__()
                # Store wrapped transformer in a tuple and owner submodule as weakref to prevent refcycles.
                self._wrapped_box = (wrapped,)
                self._owner_sub_ref = weakref.ref(owner_sub)
                self._orig_forward = orig_fwd
                self._shim = shim
                self._holder = hld
                self._patcher_ref: Any = None
                self.num_layers = int(getattr(wrapped, "num_layers", int(hld.info.num_layers)))
                self.dtype = getattr(wrapped, "dtype", _pc._qf_dtype_to_torch(int(hld.info.act_dtype), torch_mod))
                shim_ref = weakref.ref(shim)
                hld_ref = weakref.ref(hld)
                wrapped_ref = weakref.ref(wrapped)
                for attr in ("preprocess_embed", "build_image_inputs"):
                    raw_fn = getattr(wrapped, attr, None)
                    if callable(raw_fn):
                        def _make_mm_guard(
                            fn: Any = raw_fn,
                            attr_name: str = attr,
                            _s_ref: Any = shim_ref,
                            _h_ref: Any = hld_ref,
                            _w_ref: Any = wrapped_ref,
                            _cs_ref: Any = cond_stage_ref,
                            _vr_refs: tuple[Any, ...] = tuple(vision_root_refs),
                            _ld: Any = _load_deferred_vision,
                            _vs: Any = vision_state,
                            _tag: int = sub_tag,
                        ) -> Any:
                            def _guarded(*args: Any, **kwargs: Any) -> Any:
                                try:
                                    if attr_name == "preprocess_embed":
                                        exc_in_pre = False
                                        target_dev = None
                                        h_live = None
                                        try:
                                            target_dev = kwargs.get("device")
                                            if target_dev is None and len(args) >= 2:
                                                target_dev = args[1]
                                            if isinstance(target_dev, str):
                                                target_dev = torch_mod.device(target_dev)
                                            if (
                                                getattr(target_dev, "type", None) == "cuda"
                                                and getattr(target_dev, "index", None) is None
                                                and hasattr(torch_mod, "cuda")
                                                and callable(getattr(torch_mod.cuda, "current_device", None))
                                            ):
                                                target_dev = torch_mod.device("cuda", int(torch_mod.cuda.current_device()))
                                            h_live = _h_ref()
                                            w_live = _w_ref()
                                            cs_live = _cs_ref()
                                            vis_cache_allowed = h_live is not None and not h_live._in_vision_cache_bypass()
                                            if vis_cache_allowed:
                                                _any_p, struct_p = _inspect_clip_patch_state(h_live, cs_live)
                                                if struct_p:
                                                    vis_cache_allowed = False
                                            vis_key_pair = None
                                            if vis_cache_allowed and w_live is not None:
                                                vis_key_pair = h_live.compute_vision_cache_key(
                                                    w_live, _tag, args, kwargs, torch_mod
                                                )
                                            vis_epoch: int | None = None
                                            if vis_key_pair is not None and h_live is not None:
                                                vis_key, _vis_digest = vis_key_pair
                                                hit, cached_out = h_live.lookup_vision_cache(vis_key, target_dev, torch_mod)
                                                if hit:
                                                    return cached_out
                                                vis_epoch = h_live.cache_epoch()

                                            # Prefer native Engine C++ Vision Tower (0 PyTorch CUDA ops, 0 libcublasLt JIT).
                                            if (
                                                not native_vision_state["disabled"]
                                                and h_live is not None
                                                and w_live is not None
                                                and callable(getattr(h_live, "encode_vision", None))
                                                and not _hl._native_vision_tower_env_disabled()
                                                and _pc._engine_supports_clip_vision_config(getattr(h_live, "lib", None))
                                            ):
                                                embed_arg = args[0] if args else kwargs.get("embed")
                                                prep = _prepare_native_vision_patches_and_grid(
                                                    w_live, embed_arg, torch_mod, holder=h_live
                                                )
                                                if prep is not None:
                                                    patches_cpu, grid_orig, grid_i32, has_ds, k_req, m_sz = prep
                                                    try:
                                                        merged_nat, ds_nat = h_live.encode_vision(
                                                            vision_patches=patches_cpu,
                                                            grid_thw=grid_i32,
                                                            num_deepstack=k_req,
                                                            spatial_merge_size=m_sz,
                                                            execution_device=target_dev,
                                                            torch_mod=torch_mod,
                                                        )
                                                        raw_nat_out = (
                                                            (merged_nat, {"grid": grid_orig, "deepstack": ds_nat})
                                                            if has_ds
                                                            else (merged_nat, grid_orig)
                                                        )
                                                        with _pc._non_inference_ctx(torch_mod):
                                                            out_val = _clone_out_of_inference_mode(raw_nat_out, torch_mod)
                                                        if vis_key_pair is not None:
                                                            vis_key, _vis_digest = vis_key_pair
                                                            h_live.store_vision_cache(
                                                                vis_key,
                                                                out_val,
                                                                torch_mod,
                                                                expected_epoch=vis_epoch,
                                                            )
                                                        return out_val
                                                    except _hl.QFFastClipUnsupportedError:
                                                        native_vision_state["disabled"] = True
                                                        if not native_vision_state["lazy_warmup_done"]:
                                                            native_vision_state["lazy_warmup_done"] = True
                                                            try:
                                                                _qfe.schedule_async_torch_cuda_warmup(
                                                                    int(getattr(h_live, "device_id", 0) or 0),
                                                                    torch_mod,
                                                                    vram_budget_mb=int(getattr(h_live, "_vram_budget_mb", 0) or 0),
                                                                )
                                                            except Exception:  # noqa: BLE001
                                                                pass

                                            _ld()
                                            if getattr(target_dev, "type", None) == "cuda":
                                                if h_live is not None:
                                                    try:
                                                        h_live._qf_post_unload_idle_ran = False  # noqa: SLF001
                                                    except Exception:  # noqa: BLE001
                                                        pass
                                                with _pc._non_inference_ctx(torch_mod):
                                                    for vr_ref in _vr_refs:
                                                        v_root = vr_ref()
                                                        if v_root is None:
                                                            continue
                                                        _move_vision_root_to_device_fast(
                                                            v_root, target_dev, torch_mod, holder=h_live
                                                        )
                                            inf_fn = getattr(torch_mod, "inference_mode", None)
                                            inf_ctx = inf_fn() if callable(inf_fn) else contextlib.nullcontext()
                                            with inf_ctx:
                                                raw_out_val = fn(*args, **kwargs)
                                            with _pc._non_inference_ctx(torch_mod):
                                                out_val = _clone_out_of_inference_mode(raw_out_val, torch_mod)
                                            if vis_key_pair is not None and h_live is not None:
                                                vis_key, _vis_digest = vis_key_pair
                                                h_live.store_vision_cache(
                                                    vis_key,
                                                    out_val,
                                                    torch_mod,
                                                    expected_epoch=vis_epoch,
                                                )
                                            return out_val
                                        except BaseException:
                                            exc_in_pre = True
                                            raise
                                        finally:
                                            if exc_in_pre or _should_offload_vision_after_preprocess(
                                                h_live, target_dev, _vr_refs, torch_mod
                                            ):
                                                _offload_aux_modules()
                                    try:
                                        return fn(*args, **kwargs)
                                    except Exception:
                                        if _vs["loaded"]:
                                            raise
                                        _ld()
                                        return fn(*args, **kwargs)
                                except BaseException:
                                    s_obj = _s_ref()
                                    if s_obj is not None:
                                        s_obj._tls_records().clear()
                                    raise
                            return _guarded
                        setattr(self, attr, _make_mm_guard())
                for mod_attr in ("text_connector", *_pc._VISION_CHILD_ATTRS, "audio_projector", "audio_model", "audio_tower"):
                    mod_val = getattr(wrapped, mod_attr, None)
                    if isinstance(mod_val, nn.Module):
                        setattr(self, mod_attr, mod_val)

            def _apply(self, fn: Any, recurse: bool = True) -> Any:
                if not vision_state["loaded"] and deferred_vision_mod_ids:
                    if recurse:
                        for child in self.children():
                            if id(child) not in deferred_vision_mod_ids:
                                child._apply(fn, recurse=recurse)  # noqa: SLF001
                    return super()._apply(fn, recurse=False)
                return super()._apply(fn, recurse=recurse)

            def _ensure_vision_loaded(self) -> None:
                _load_deferred_vision()

            def get_input_embeddings(self) -> Any:
                return self._shim

            def forward(
                self,
                x: Any,
                attention_mask: Any = None,
                embeds: Any = None,
                num_tokens: Any = None,
                intermediate_output: Any = None,
                final_layer_norm_intermediate: bool = True,
                dtype: Any = None,
                embeds_info: Any = (),
                **kwargs: Any,
            ) -> Any:
                try:
                    wrapped = self._wrapped_box[0]
                    mro_names = {cls.__name__ for cls in type(wrapped).__mro__}
                    pos_ids = kwargs.get("position_ids", None)
                    has_images = bool(embeds_info) and any(e.get("type") == "image" for e in embeds_info)
                    if hasattr(wrapped, "last_token_tags") or "MiniMaxQwen3VL" in mro_names:
                        seq_l = int(embeds.shape[1]) if embeds is not None else int(x.shape[1])
                        try:
                            from comfy.text_encoders.minimax import token_tags_from_embeds_info  # noqa: PLC0415

                            self.last_token_tags = token_tags_from_embeds_info(seq_l, embeds_info or ())
                        except Exception:  # noqa: BLE001
                            pass

                    if pos_ids is None and attention_mask is not None and "Flux3Qwen3VL" in mro_names:
                        pos_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)

                    vis_mask = kwargs.get("visual_pos_masks", None)
                    deepstack = kwargs.get("deepstack_embeds", None)
                    if has_images and embeds is not None and pos_ids is None:
                        if hasattr(wrapped, "build_image_inputs"):
                            pos_ids, vis_mask, deepstack = wrapped.build_image_inputs(embeds, embeds_info)
                        elif (
                            "Qwen25_7BVLI" in mro_names
                            or "Qwen35" in mro_names
                            or any(
                                isinstance(e.get("extra"), (dict, list, tuple)) or hasattr(e.get("extra"), "shape")
                                for e in embeds_info
                                if e.get("type") == "image"
                            )
                        ):
                            try:
                                from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids  # noqa: PLC0415

                                pos_ids = qwen2vl_mrope_position_ids(
                                    embeds_info, int(embeds.shape[1]), torch_mod.device("cpu")
                                )
                            except Exception:  # noqa: BLE001
                                pass
                    bsz_cur = int(embeds.shape[0]) if embeds is not None else (int(x.shape[0]) if x is not None else 0)
                    seq_cur = int(embeds.shape[1]) if embeds is not None else (int(x.shape[1]) if x is not None else 0)
                    if (
                        pos_ids is not None
                        and pos_ids.ndim == 2
                        and bsz_cur == 1
                        and tuple(int(d) for d in pos_ids.shape) == (3, seq_cur)
                    ):
                        pos_ids = pos_ids.unsqueeze(1)
                except BaseException:
                    self._shim._alloc_records.clear()
                    raise

                recs = self._shim._alloc_records
                self._shim._alloc_records = []
                cuda_real_direct = False
                is_single_exact = False
                no_mm_inject = False
                try:
                    custom_mm_keys = set(kwargs.keys()) - {"position_ids", "visual_pos_masks", "deepstack_embeds"}
                    has_custom_mm_kwargs = any(kwargs.get(k) is not None for k in custom_mm_keys)
                    no_mm_inject = (
                        not has_images
                        and not embeds_info
                        and not has_custom_mm_kwargs
                        and vis_mask is None
                        and not deepstack
                    )
                    hidden_sz = int(self._holder.info.hidden_size)
                    ids_host = None
                    emb_dev = None
                    if x is not None:
                        ids_host = x
                    elif embeds is not None:
                        in_inf_mode = bool(
                            callable(getattr(torch_mod, "is_inference_mode_enabled", None))
                            and torch_mod.is_inference_mode_enabled()
                        )
                        any_rec_inf = any(bool(getattr(r, "in_inference_mode", False)) for r in recs)
                        need_value_verify = in_inf_mode or any_rec_inf
                        all_recs_real = bool(recs) and all(bool(getattr(r, "has_real_embeds", False)) for r in recs)
                        is_single_exact = len(recs) == 1 and embeds is recs[0].tensor
                        is_derived_batch = (
                            bool(recs)
                            and embeds.ndim == 3
                            and int(embeds.shape[2]) == hidden_sz
                            and sum(int(r.ids.shape[0]) for r in recs) == int(embeds.shape[0])
                            and all(int(r.ids.shape[1]) == int(embeds.shape[1]) for r in recs)
                        )
                        if bool(getattr(embeds, "is_cuda", False)) and all_recs_real:
                            if (
                                embeds.ndim != 3
                                or int(embeds.shape[0]) <= 0
                                or int(embeds.shape[1]) <= 0
                                or int(embeds.shape[2]) != hidden_sz
                            ):
                                raise ValueError(
                                    f"QuantFuncFastCLIP: embeds must be non-empty [B, S, {hidden_sz}], got {tuple(embeds.shape)}"
                                )
                            if not (
                                is_single_exact
                                or is_derived_batch
                                or has_images
                                or bool(embeds_info)
                                or not no_mm_inject
                            ):
                                raise ValueError(
                                    f"QuantFuncFastCLIP: unrecognized CUDA embeds shape {tuple(embeds.shape)} "
                                    f"for {len(recs)} shim lookup record(s)"
                                )
                            emb_dev = embeds
                            cuda_real_direct = True
                        else:
                            def _pristine_rec_ref(r: Any) -> Any:
                                if getattr(r, "has_real_embeds", False):
                                    ref = getattr(r, "cpu_ref", None)
                                    if ref is not None:
                                        return ref
                                    if self._shim._row_reader is not None:
                                        return self._shim._row_reader.lookup(
                                            r.ids,
                                            out_dtype=r.tensor.dtype,
                                            device=torch_mod.device("cpu"),
                                            torch_mod=torch_mod,
                                        )
                                return torch_mod.zeros(
                                    tuple(r.tensor.shape),
                                    dtype=r.tensor.dtype,
                                    device=r.tensor.device,
                                )

                            def _rec_is_unmodified(r: Any) -> bool:
                                cur_ver = _safe_tensor_version(r.tensor)
                                if r.version is None or cur_ver is None or cur_ver != int(r.version):
                                    return False
                                if need_value_verify:
                                    exp = _pristine_rec_ref(r)
                                    if exp.device != r.tensor.device or exp.dtype != r.tensor.dtype:
                                        exp = exp.to(device=r.tensor.device, dtype=r.tensor.dtype)
                                    return bool(torch_mod.equal(r.tensor, exp))
                                return True

                            rec_unmod_flags = [_rec_is_unmodified(r) for r in recs]
                            all_recs_unmodified = bool(recs) and all(rec_unmod_flags)
                            embeds_ver = _safe_tensor_version(embeds)
                            if not need_value_verify and embeds_ver is not None:
                                embeds_unmodified = embeds_ver == 0
                            elif no_mm_inject and all_recs_unmodified and (is_single_exact or is_derived_batch):
                                if is_single_exact:
                                    embeds_unmodified = True
                                else:
                                    ref = recs[0].tensor if len(recs) == 1 else torch_mod.cat([r.tensor for r in recs], dim=0)
                                    ref_cmp = (
                                        ref.to(device=embeds.device, dtype=embeds.dtype)
                                        if (ref.device != embeds.device or ref.dtype != embeds.dtype)
                                        else ref
                                    )
                                    embeds_unmodified = bool(torch_mod.equal(embeds, ref_cmp))
                            else:
                                embeds_unmodified = False

                            if (
                                no_mm_inject
                                and all_recs_unmodified
                                and embeds_unmodified
                                and (is_single_exact or is_derived_batch)
                            ):
                                ids_host = recs[0].ids if len(recs) == 1 else torch_mod.cat([r.ids for r in recs], dim=0)
                            elif (
                                not has_images
                                and not embeds_info
                                and recs
                                and not all_recs_real
                                and any(rec_unmod_flags)
                            ):
                                # Check meta skeleton proactively before orig_forward: PyTorch Meta dispatch on ops like F.linear
                                # can return dummy meta tensors without raising, silently corrupting downstream state.
                                if any(getattr(p.device, "type", None) == "meta" for p in wrapped.parameters()):
                                    raise RuntimeError(
                                        "QuantFuncFastCLIP: unsupported derived/unmodified shim embeddings on meta skeleton; "
                                        "refusing zero-filled input"
                                    )
                                return self._orig_forward(
                                    x,
                                    attention_mask=attention_mask,
                                    embeds=embeds,
                                    num_tokens=num_tokens,
                                    intermediate_output=intermediate_output,
                                    final_layer_norm_intermediate=final_layer_norm_intermediate,
                                    dtype=dtype,
                                    embeds_info=embeds_info,
                                    **kwargs,
                                )
                            else:
                                emb_dev = embeds
                    else:
                        return self._orig_forward(
                            x,
                            attention_mask=attention_mask,
                            embeds=embeds,
                            num_tokens=num_tokens,
                            intermediate_output=intermediate_output,
                            final_layer_norm_intermediate=final_layer_norm_intermediate,
                            dtype=dtype,
                            embeds_info=embeds_info,
                            **kwargs,
                        )
                finally:
                    recs.clear()

                owner_sub = self._owner_sub_ref() if self._owner_sub_ref is not None else None
                mask_cpu_arg = None
                is_left_padded = bool(getattr(owner_sub, "pad_left", False)) or getattr(owner_sub, "padding_side", None) == "left"
                if attention_mask is not None:
                    mask_cpu_arg = attention_mask.to(device="cpu", dtype=torch_mod.int32).contiguous()
                    if not is_left_padded:
                        if mask_cpu_arg.ndim == 2 and int(mask_cpu_arg.shape[0]) > 0 and int(mask_cpu_arg.shape[1]) > 0:
                            is_left_padded = bool(
                                int(((mask_cpu_arg[:, 0] == 0) & ((mask_cpu_arg != 0).sum(dim=1) > 0)).sum().item()) > 0
                            )
                        elif mask_cpu_arg.ndim == 1 and int(mask_cpu_arg.numel()) > 0:
                            is_left_padded = bool(
                                int(mask_cpu_arg[0].item()) == 0 and int((mask_cpu_arg != 0).sum().item()) > 0
                            )
                is_causal_arch = int(self._holder.info.arch) != _qf_capi.QF_CLIP_ARCH_UMT5
                can_trunc_emb = bool(
                    cuda_real_direct
                    and is_causal_arch
                    and is_single_exact
                    and no_mm_inject
                    and not embeds_info
                )
                can_trunc_vlm_b1 = bool(
                    (has_images or vis_mask is not None)
                    and is_causal_arch
                    and deepstack is None
                    and _pc._can_truncate_right_pad_vlm_b1(mask_cpu_arg, vis_mask, is_left_padded)
                )
                use_truncate_right_pad = bool(
                    getattr(owner_sub, "zero_out_masked", False) is True
                    and deepstack is None
                    and not is_left_padded
                    and (
                        ((emb_dev is None or can_trunc_emb) and not has_images and vis_mask is None)
                        or can_trunc_vlm_b1
                    )
                )

                tc = getattr(self, "text_connector", None)
                target_dt = dtype if dtype is not None else torch_mod.float32
                use_out_fp32 = bool(target_dt == torch_mod.float32 and tc is None)

                try:
                    out_h, inter_h, pooled_h = self._holder.encode(
                        input_ids_host=ids_host,
                        inputs_embeds_dev=emb_dev,
                        attention_mask_host=mask_cpu_arg,
                        position_ids_host=pos_ids,
                        visual_pos_mask_host=vis_mask,
                        deepstack_embeds_dev=deepstack,
                        intermediate_output=intermediate_output,
                        final_layer_norm_intermediate=final_layer_norm_intermediate,
                        truncate_right_pad=use_truncate_right_pad,
                        out_fp32=use_out_fp32,
                        execution_device=getattr(owner_sub, "execution_device", None),
                        out_dtype=dtype,
                        torch_mod=torch_mod,
                    )
                finally:
                    p_ref = getattr(self, "_patcher_ref", None)
                    patcher_obj = p_ref() if callable(p_ref) else None
                    if patcher_obj is not None and hasattr(patcher_obj, "_sync_native_accounting"):
                        patcher_obj._sync_native_accounting()  # noqa: SLF001
                if tc is not None and inter_h is not None:
                    first_p = next(tc.parameters(), None)
                    if first_p is not None and getattr(first_p, "device", None) != inter_h.device:
                        if getattr(inter_h.device, "type", None) == "cuda" and (
                            _module_storage_bytes(tc) >= _aux_vram_guard_policy().min_aux_bytes
                        ):
                            _maybe_pre_unload_for_aux(
                                tc, inter_h.device, weakref.ref(self._holder), getattr(self, "_patcher_ref", None), torch_mod
                            )
                        with _pc._non_inference_ctx(torch_mod):
                            tc.to(inter_h.device)
                    try:
                        inter_h = tc(inter_h)
                    finally:
                        if self._holder.unload_after_encode:
                            _offload_aux_modules()
                if no_mm_inject and not vision_state["loaded"] and bg_prefetcher is not None:
                    bg_prefetcher.cancel_and_discard()
                if pooled_h is not None:
                    return out_h, inter_h, pooled_h
                return out_h, inter_h

        proxy_mod = _FastClipTransformerProxy(orig_tr, embed_shim, holder, sub, orig_forward, sub_idx)
        sub.transformer = proxy_mod
        proxies.append(proxy_mod)
        proxy_refs.append(weakref.ref(proxy_mod))
        orig_sub_fwd = getattr(sub, "forward", None)
        if callable(orig_sub_fwd) and not getattr(sub, "_qf_sub_fwd_cache_installed", False):
            sub_is_bound = isinstance(orig_sub_fwd, types.MethodType) and orig_sub_fwd.__self__ is sub
            sub_fwd_fn = orig_sub_fwd.__func__ if sub_is_bound else orig_sub_fwd
            sub_ref = weakref.ref(sub)
            hld_ref = weakref.ref(holder)

            def _cached_sub_forward(
                *args: Any,
                _s_ref: Any = sub_ref,
                _h_ref: Any = hld_ref,
                _cs_ref: Any = cond_stage_ref,
                _fn: Any = sub_fwd_fn,
                _bound: bool = sub_is_bound,
                _tag: int = sub_idx,
                _t_mod: Any = torch_mod,
                **kwargs: Any,
            ) -> Any:
                s_live = _s_ref()
                if s_live is None:
                    raise RuntimeError("QuantFuncFastCLIP: clip submodule has been collected")
                h_live = _h_ref()
                cs_live = _cs_ref()
                if h_live is not None:
                    any_patch, struct_patch = _inspect_clip_patch_state(h_live, cs_live)
                    if any_patch:
                        with contextlib.ExitStack() as _es:
                            _es.enter_context(h_live.cond_stage_cache_scope())
                            if struct_patch:
                                _es.enter_context(h_live.vision_cache_bypass_scope())
                            return _fn(s_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)
                sub_digest: bytes | None = None
                if (
                    h_live is not None
                    and h_live._caches_enabled()
                    and not h_live._in_cond_stage_cache()
                ):
                    meta = (
                        "sd1_sub_fwd",
                        *_sub_cache_meta_tuple(s_live, _tag),
                        bool(getattr(h_live, "unload_after_encode", False)),
                        args,
                        kwargs,
                    )
                    sub_digest = h_live.compute_sub_forward_cache_key(meta, _t_mod)
                    if sub_digest is not None:
                        hit, cached_payload = h_live.lookup_sub_forward_cache(sub_digest, _t_mod)
                        if hit:
                            cached_out, has_tags, tags_val = cached_payload
                            xfm_live = getattr(s_live, "transformer", None)
                            if has_tags and xfm_live is not None:
                                xfm_live.last_token_tags = tags_val
                            return cached_out
                if sub_digest is not None and h_live is not None:
                    cache_epoch = h_live.cache_epoch()
                    with h_live.sub_forward_cache_scope():
                        out_val = _fn(s_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)
                    xfm_live = getattr(s_live, "transformer", None)
                    has_tags = xfm_live is not None and hasattr(xfm_live, "last_token_tags")
                    tags_val = getattr(xfm_live, "last_token_tags", None) if has_tags else None
                    h_live.store_sub_forward_cache(
                        sub_digest,
                        (out_val, has_tags, tags_val),
                        _t_mod,
                        expected_epoch=cache_epoch,
                    )
                    return out_val
                return _fn(s_live, *args, **kwargs) if _bound else _fn(*args, **kwargs)

            sub.forward = _cached_sub_forward
            sub._qf_sub_fwd_cache_installed = True  # noqa: SLF001

    _assign_aux_state_dicts(orig_trs, clip.cond_stage_model, aux_sd, torch_mod)
    _materialize_remaining_meta_params(
        clip.cond_stage_model,
        torch_mod,
        skip_mod_ids=deferred_vision_mod_ids if deferred_vision_mod_ids else None,
    )

    try:
        _mp_init_params = inspect.signature(mp.ModelPatcher.__init__).parameters
        _mp_accepts_fast_disk = "fast_disk" in _mp_init_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in _mp_init_params.values()
        )
    except (TypeError, ValueError):
        _mp_accepts_fast_disk = False

    @_qfe.console_safe_methods
    class _FastClipPatcher(mp.ModelPatcher):
        def __init__(
            self,
            model: Any,
            load_device: Any,
            offload_device: Any,
            size: int = 0,
            weight_inplace_update: bool = False,
            fast_disk: bool = False,
            *,
            fast_holder: _hl._FastClipHandleHolder | None = None,
        ) -> None:
            init_kwargs: dict[str, Any] = {
                "load_device": load_device,
                "offload_device": offload_device,
                "size": size,
                "weight_inplace_update": weight_inplace_update,
            }
            if _mp_accepts_fast_disk:
                init_kwargs["fast_disk"] = fast_disk
            super().__init__(model, **init_kwargs)
            self._qf_clip_holder = fast_holder
            self._accounting_register_in_flight = False
            initial_resident = self._native_vram_bytes()
            est_bytes = int(fast_holder.info.estimated_weight_bytes) if fast_holder is not None else 0
            self._initial_vram_bytes = initial_resident if initial_resident > 0 else est_bytes
            self.is_clip = True
            if fast_holder is not None:
                self._sync_native_accounting()

        def is_dynamic(self) -> bool:
            return False

        def _native_vram_bytes(self) -> int:
            hld = getattr(self, "_qf_clip_holder", None)
            if hld is None:
                return 0
            return max(0, int(hld.resident_vram_bytes()))

        def _sync_native_accounting(self) -> int:
            res = self._native_vram_bytes()
            self.model.model_loaded_weight_memory = res
            self.model.model_offload_buffer_memory = 0
            self.model.model_lowvram = False
            self.model.device = self.load_device if res > 0 else self.offload_device
            return res

        def _streaming_working_set_bytes(self) -> int | None:
            hld = getattr(self, "_qf_clip_holder", None)
            fn = getattr(hld, "streaming_working_set_vram_bytes", None) if hld is not None else None
            if not callable(fn):
                return None
            try:
                ws = fn(
                    torch_mod=torch_mod,
                    mm_mod=sys.modules.get("comfy.model_management"),
                    exclude_patcher=self,
                )
            except (RuntimeError, OSError, ValueError):
                return None
            if ws is None:
                return None
            return min(int(self._initial_vram_bytes), int(ws)) if int(self._initial_vram_bytes) > 0 else int(ws)

        def model_size(self) -> int:
            if getattr(self, "_accounting_register_in_flight", False):
                return 0
            res = self._native_vram_bytes()
            if res > 0:
                return res
            stream_ws = self._streaming_working_set_bytes()
            if stream_ws is not None:
                return max(int(super().model_size()), int(stream_ws))
            return max(int(super().model_size()), int(self._initial_vram_bytes))

        def loaded_size(self) -> int:
            return self._native_vram_bytes()

        def current_loaded_device(self) -> Any:
            return self.load_device if self._native_vram_bytes() > 0 else self.offload_device

        def partially_load(self, device_to: Any, extra_memory: int = 0, force_patch_weights: bool = False) -> int:
            del device_to, extra_memory, force_patch_weights
            self._sync_native_accounting()
            self.model.current_weight_patches_uuid = self.patches_uuid
            self.apply_hooks(self.forced_hooks, force_apply=True)
            return 0

        def load(
            self,
            device_to: Any = None,
            lowvram_model_memory: int = 0,
            force_patch_weights: bool = False,
            full_load: bool = False,
        ) -> None:
            del device_to, lowvram_model_memory, force_patch_weights, full_load
            self._sync_native_accounting()
            self.model.current_weight_patches_uuid = self.patches_uuid
            self.apply_hooks(self.forced_hooks, force_apply=True)

        def patch_model(
            self,
            device_to: Any = None,
            lowvram_model_memory: int = 0,
            load_weights: bool = True,
            force_patch_weights: bool = False,
        ) -> Any:
            with self.use_ejected():
                for k in self.object_patches:
                    old = cutils.set_attr(self.model, k, self.object_patches[k])
                    if k not in self.object_patches_backup:
                        self.object_patches_backup[k] = old
                if load_weights:
                    self.load(
                        device_to=device_to,
                        lowvram_model_memory=lowvram_model_memory,
                        force_patch_weights=force_patch_weights,
                        full_load=(lowvram_model_memory == 0),
                    )
            self.inject_model()
            return self.model

        def unpatch_model(self, device_to: Any = None, unpatch_weights: bool = True) -> None:
            del device_to
            self.eject_model()
            if unpatch_weights:
                self.unpatch_hooks()
                self.model.current_weight_patches_uuid = None
            keys = list(self.object_patches_backup.keys())
            for k in keys:
                cutils.set_attr(self.model, k, self.object_patches_backup[k])
            self.object_patches_backup.clear()
            self._sync_native_accounting()

        def partially_unload(
            self,
            device_to: Any,
            memory_to_free: int | float | None = None,
            force_patch_weights: bool = False,
        ) -> int:
            del force_patch_weights
            if memory_to_free is not None:
                if isinstance(memory_to_free, float) and math.isnan(memory_to_free):
                    return 0
                if memory_to_free <= 0:
                    return 0
            hld = getattr(self, "_qf_clip_holder", None)
            freed = 0
            retired = False
            if hld is not None:
                try:
                    if not _qfe.in_unload_all_models() and _hl.should_retire_holder_on_idle_unload(hld):
                        before = _qfe.safe_resident_vram_bytes(hld)
                        retired = _hl.call_retire_preserve_caches(hld, non_blocking=False, run_bg_cancel=False)
                        if retired:
                            freed = max(0, before)
                    else:
                        freed, retired = _qfe.offload_handle_vram_with_oom_fallback(
                            hld, allow_retire=True, raise_non_oom=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    _pc._LOG.warning("QuantFuncFastCLIP: partially_unload skipped: %s", exc)
                    return 0
            if freed > 0 or retired:
                _qfe.note_free_memory_native_freed(max(1, freed))
            if bg_prefetcher is not None:
                bg_prefetcher.cancel_and_join()
            _offload_aux_modules(device_to if device_to is not None else self.offload_device)
            self._sync_native_accounting()
            return freed

        def detach(self, unpatch_all: bool = True) -> Any:
            if sys is None or sys.is_finalizing() or _qfe is None:
                return getattr(self, "model", None)
            _log_ref = getattr(_pc, "_LOG", None)
            self.eject_model()
            self.model_patches_to(self.offload_device)
            do_free_mem_soft_offload = (
                not unpatch_all
                and _qfe.in_free_memory()
                and not _qfe.in_unload_all_models()
            )
            if unpatch_all or do_free_mem_soft_offload:
                hld = getattr(self, "_qf_clip_holder", None)
                skip_native = do_free_mem_soft_offload and _qfe.is_handle_protected_in_free_memory(
                    self, getattr(self, "model", None), hld
                )
                if not skip_native:
                    freed = 0
                    retired = False
                    tried_idle_retire = False
                    if unpatch_all and hld is not None and _qfe.in_unload_all_models():
                        retire_fn = getattr(hld, "retire_for_full_unload", None)
                        if callable(retire_fn):
                            preserve = bool(
                                _hl is not None
                                and _hl._supports_kwarg(retire_fn, "preserve_caches")
                                and _hl.holder_can_soft_keep_global(hld)
                            )
                            try:
                                if preserve:
                                    retired = _hl.call_retire_preserve_caches(hld, non_blocking=False, run_bg_cancel=False)
                                else:
                                    retired = _qfe._call_retire_for_full_unload_no_bg(retire_fn, non_blocking=False)  # noqa: SLF001
                            except Exception as exc:  # noqa: BLE001
                                if _log_ref is not None:
                                    _log_ref.warning("QuantFuncFastCLIP: retire during detach fell back: %s", exc)
                                retired = False
                            if not retired and getattr(hld, "clip_handle", None) is not None:
                                mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                                if callable(mark_fn):
                                    retired = bool(mark_fn(preserve_caches=preserve, run_post_unload_cb=False))
                                elif callable(getattr(hld, "request_deferred_retire", None)):
                                    hld.request_deferred_retire(preserve_caches=preserve)
                    elif (
                        hld is not None
                        and _hl is not None
                        and not _qfe.in_unload_all_models()
                        and _hl.should_retire_holder_on_idle_unload(hld)
                    ):
                        tried_idle_retire = True
                        before = _qfe.safe_resident_vram_bytes(hld)
                        preserve_idle = _hl.holder_can_soft_keep_global(hld)
                        try:
                            if preserve_idle:
                                retired = _hl.call_retire_preserve_caches(hld, non_blocking=False, run_bg_cancel=False)
                            else:
                                retired = _qfe._call_retire_for_full_unload_no_bg(hld.retire_for_full_unload, non_blocking=False)  # noqa: SLF001
                            if retired:
                                freed = max(0, before)
                            elif getattr(hld, "clip_handle", None) is not None:
                                mark_fn = getattr(hld, "mark_deferred_soft_retire", None)
                                if callable(mark_fn):
                                    if mark_fn(preserve_caches=preserve_idle, run_post_unload_cb=False):
                                        retired = True
                                        freed = max(0, before)
                                elif callable(getattr(hld, "request_deferred_retire", None)):
                                    hld.request_deferred_retire(preserve_caches=preserve_idle)
                        except Exception as exc:  # noqa: BLE001
                            if _log_ref is not None:
                                _log_ref.warning("QuantFuncFastCLIP: idle retire during detach failed: %s", exc)
                            retired = False
                    if not retired and not tried_idle_retire and hld is not None:
                        try:
                            freed, retired = _qfe.offload_handle_vram_with_oom_fallback(
                                hld, allow_retire=True, raise_non_oom=True,
                            )
                        except Exception as exc:  # noqa: BLE001
                            if _log_ref is not None:
                                _log_ref.warning("QuantFuncFastCLIP: unload_vram during detach failed: %s", exc)
                    if freed > 0 or retired:
                        _qfe.note_free_memory_native_freed(max(1, freed))
                    if bg_prefetcher is not None:
                        bg_prefetcher.cancel_and_join()
                    _offload_aux_modules(self.offload_device)
                if unpatch_all:
                    self.unpatch_model(self.offload_device, unpatch_weights=True)
                else:
                    self._sync_native_accounting()
            else:
                self._sync_native_accounting()
            if sys is None or sys.is_finalizing():
                return getattr(self, "model", None)
            for callback in self.get_all_callbacks(mp.CallbacksMP.ON_DETACH):
                callback(self, unpatch_all)
            return getattr(self, "model", None)

        def clone(self, *args: Any, **kwargs: Any) -> Any:
            cloned = super().clone(*args, **kwargs)
            cloned._qf_clip_holder = self._qf_clip_holder
            cloned._initial_vram_bytes = self._initial_vram_bytes
            cloned._accounting_register_in_flight = False
            hld = self._qf_clip_holder
            if hld is not None:
                attached = getattr(hld, "_attached_patchers", None)
                if attached is not None:
                    attached.add(cloned)
            cloned._sync_native_accounting()
            return cloned

    base_p = clip.patcher
    patcher = _FastClipPatcher(
        clip.cond_stage_model,
        load_device=base_p.load_device,
        offload_device=base_p.offload_device,
        fast_holder=holder,
    )
    patcher.hook_mode = getattr(base_p, "hook_mode", patcher.hook_mode)
    clip.patcher = patcher
    offload_dev = patcher.offload_device
    orig_post_unload_cb = getattr(holder, "_post_unload_cb", None)

    def _cancel_bg_vision(_pf: _BgVisionPrefetcher | None = bg_prefetcher) -> None:
        if _pf is not None:
            _pf.cancel_and_join()

    def _cancel_bg_vision_nonblocking(_pf: _BgVisionPrefetcher | None = bg_prefetcher) -> None:
        if _pf is not None:
            _pf.cancel_nonblocking()

    def _composed_post_unload_cb(
        _dev: Any = offload_dev,
        _orig: Any = orig_post_unload_cb,
        _cancel: Any = _cancel_bg_vision,
    ) -> None:
        try:
            _cancel()
        finally:
            try:
                _offload_aux_modules(_dev)
            finally:
                if callable(_orig):
                    _orig()

    _composed_post_unload_cb._qf_bg_cancel = _cancel_bg_vision  # type: ignore[attr-defined]
    _composed_post_unload_cb._qf_bg_cancel_nonblocking = _cancel_bg_vision_nonblocking  # type: ignore[attr-defined]
    holder._post_unload_cb = _composed_post_unload_cb  # noqa: SLF001
    if bg_prefetcher is not None:
        bg_prefetcher.start()
    if has_deferred_vision and warmup_action == "run":
        try:
            _qfe.schedule_async_torch_cuda_warmup(
                int(getattr(holder, "device_id", 0) or 0),
                torch_mod,
                vram_budget_mb=int(getattr(holder, "_vram_budget_mb", 0) or 0),
                vision_cap=vis_cap,
                has_caller_deepstack_indexes=has_caller_deepstack,
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        patcher_ref = weakref.ref(patcher)
        holder._patcher_ref = patcher_ref  # noqa: SLF001
        attached_patchers = getattr(holder, "_attached_patchers", None)
        if attached_patchers is None:
            attached_patchers = weakref.WeakSet()
            try:
                holder._attached_patchers = attached_patchers  # noqa: SLF001
            except Exception:  # noqa: BLE001
                attached_patchers = None
        if attached_patchers is not None:
            attached_patchers.add(patcher)
        for proxy_mod in proxies:
            proxy_mod._patcher_ref = patcher_ref  # noqa: SLF001
        guarded_mods = install_aux_vram_guard(
            clip.cond_stage_model,
            holder,
            torch_mod,
            patcher=patcher,
            skip_modules=(*proxies, *orig_trs),
        )
        for aux_mod in guarded_mods:
            guarded_aux_refs.append(weakref.ref(aux_mod))
        _install_cond_stage_etw_cache(clip.cond_stage_model, holder, subs, torch_mod)
        _install_prompt_text_recorder(clip)
    except BaseException:
        if bg_prefetcher is not None:
            bg_prefetcher.cancel_and_join()
        raise
    return clip


def _install_prompt_text_recorder(clip: Any) -> None:
    """Record raw prompt text in conditioning metadata (`_qf_prompt_text`) using weakrefs and TLS."""
    orig_tokenize = getattr(clip, "tokenize", None)
    orig_sched = getattr(clip, "encode_from_tokens_scheduled", None)
    if not callable(orig_tokenize) or not callable(orig_sched):
        return
    if getattr(clip, "_qf_prompt_recorder_installed", False):
        return
    clip_ref = weakref.ref(clip)
    tok_is_bound = isinstance(orig_tokenize, types.MethodType) and orig_tokenize.__self__ is clip
    tok_fn = orig_tokenize.__func__ if tok_is_bound else orig_tokenize
    sched_is_bound = isinstance(orig_sched, types.MethodType) and orig_sched.__self__ is clip
    sched_fn = orig_sched.__func__ if sched_is_bound else orig_sched
    try:
        clip._qf_prompt_text_tls = threading.local()  # noqa: SLF001
    except Exception:  # noqa: BLE001
        return

    def _wrapped_tokenize(
        text: Any,
        *args: Any,
        _c_ref: Any = clip_ref,
        _fn: Any = tok_fn,
        _bound: bool = tok_is_bound,
        **kwargs: Any,
    ) -> Any:
        c = _c_ref()
        if c is None:
            raise RuntimeError("QuantFuncFastCLIP: clip object has been collected")
        toks = _fn(c, text, *args, **kwargs) if _bound else _fn(text, *args, **kwargs)
        try:
            tls = getattr(c, "_qf_prompt_text_tls", None)
            if tls is not None:
                tls.last_text = text if isinstance(text, str) else None
        except Exception:  # noqa: BLE001
            pass
        return toks

    def _wrapped_encode_scheduled(
        tokens: Any,
        *args: Any,
        _c_ref: Any = clip_ref,
        _fn: Any = sched_fn,
        _bound: bool = sched_is_bound,
        **kwargs: Any,
    ) -> Any:
        c = _c_ref()
        if c is None:
            raise RuntimeError("QuantFuncFastCLIP: clip object has been collected")
        out = _fn(c, tokens, *args, **kwargs) if _bound else _fn(tokens, *args, **kwargs)
        tls = getattr(c, "_qf_prompt_text_tls", None)
        raw_text = getattr(tls, "last_text", None) if tls is not None else None
        if raw_text is None:
            raw_text = getattr(c, "_qf_last_tokenized_text", None)
        if isinstance(raw_text, str) and isinstance(out, list):
            for entry in out:
                if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                    entry[1].setdefault("_qf_prompt_text", raw_text)
        return out

    try:
        clip.tokenize = _wrapped_tokenize
        clip.encode_from_tokens_scheduled = _wrapped_encode_scheduled
        clip._qf_prompt_recorder_installed = True  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass


def _build_skeleton_ops(cops: Any) -> Any:
    def _wrap_op(base_cls: type) -> type:
        @_qfe.console_safe_methods
        class _SkipBackboneLoadOp(base_cls):
            def _apply(self, fn: Any, recurse: bool = True) -> Any:
                w = getattr(self, "weight", None)
                if w is not None and getattr(getattr(w, "device", None), "type", None) == "meta":
                    return self
                return super()._apply(fn, recurse=recurse)

            def _load_from_state_dict(
                self,
                state_dict: Any,
                prefix: str,
                local_metadata: Any,
                strict: bool,
                missing_keys: list[str],
                unexpected_keys: list[str],
                error_msgs: list[str],
            ) -> Any:
                if _pc._is_wrapper_aux_prefix(prefix):
                    import torch as _torch_mod  # noqa: PLC0415

                    with _pc._non_inference_ctx(_torch_mod):
                        for pname, param in list(self._parameters.items()):  # noqa: SLF001
                            full_k = f"{prefix}{pname}"
                            if (
                                param is not None
                                and getattr(getattr(param, "device", None), "type", None) == "meta"
                                and full_k in state_dict
                                and getattr(getattr(state_dict[full_k], "device", None), "type", None) != "meta"
                            ):
                                src_t = state_dict[full_k].detach()
                                if callable(getattr(src_t, "is_inference", None)) and src_t.is_inference():
                                    src_t = src_t.clone()
                                self.register_parameter(
                                    pname,
                                    _torch_mod.nn.Parameter(src_t, requires_grad=False),
                                )
                        direct_keys = {
                            f"{prefix}{n}" for n in (*self._parameters.keys(), *self._buffers.keys())  # noqa: SLF001
                        }
                        direct_keys.update(
                            k for k in state_dict
                            if isinstance(k, str) and k.startswith(prefix) and "." not in k[len(prefix):]
                        )
                        if any(
                            getattr(state_dict[k], "is_meta", False)
                            or getattr(getattr(state_dict[k], "device", None), "type", None) == "meta"
                            for k in direct_keys
                            if k in state_dict
                        ):
                            return None
                        return super()._load_from_state_dict(
                            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
                        )
                return None

        return _SkipBackboneLoadOp

    @_qfe.console_safe_methods
    class _FastClipSkeletonOps(cops.manual_cast):
        pass

    for _op_name in dir(cops.manual_cast):
        if _op_name.startswith("_") or not _op_name[0].isupper():
            continue
        _op_cls = getattr(cops.manual_cast, _op_name, None)
        if isinstance(_op_cls, type) and hasattr(_op_cls, "_load_from_state_dict"):
            setattr(_FastClipSkeletonOps, _op_name, _wrap_op(_op_cls))

    return _FastClipSkeletonOps


def _build_native_fast_clip(
    *,
    real_path: str,
    hdr_info: dict[str, Any],
    holder: _hl._FastClipHandleHolder,
    embedding_directory: Any,
    device_id: int,
) -> Any:
    import comfy.model_management as cmm  # noqa: PLC0415
    import comfy.ops as cops  # noqa: PLC0415
    import comfy.sd as csd  # noqa: PLC0415
    import torch  # noqa: PLC0415

    resolved_type = str(hdr_info["resolved_type"])
    clip_type = getattr(csd.CLIPType, resolved_type.upper(), None)
    if clip_type is None:
        raise RuntimeError(f"QuantFuncFastCLIP: unknown ComfyUI CLIPType {resolved_type!r}")

    load_dev = torch.device("cuda", int(device_id)) if torch.cuda.is_available() else torch.device("cpu")
    aux_dtype = _resolve_aux_target_dtype(load_dev, cmm, holder, torch)
    clamp_to_fp32 = aux_dtype == torch.float32
    fp8_dtypes = tuple(
        dt for dt in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if dt is not None
    )

    with torch.inference_mode(False), torch.no_grad():
        tokenizer_data, aux_sd = _read_small_aux_tensors(
            real_path, hdr_info, torch, include_vision=False, target_dtype=aux_dtype
        )
        meta_sd: dict[str, Any] = {}
        for k, info in hdr_info["tensors"].items():
            if k in _pc._TINY_STRING_TENSORS or k.endswith("_tokenizer_json"):
                if k in tokenizer_data:
                    meta_sd[k] = tokenizer_data[k]
                continue
            meta_dt = _pc._safetensors_dtype_to_torch(info["dtype"], torch)
            if _pc._is_wrapper_aux_key(k) and meta_dt.is_floating_point:
                if aux_dtype == torch.float16:
                    if meta_dt == torch.bfloat16 or meta_dt in fp8_dtypes:
                        meta_dt = torch.float16
                elif clamp_to_fp32:
                    meta_dt = torch.float32
            elif clamp_to_fp32 and meta_dt.is_floating_point:
                meta_dt = torch.float32
            meta_sd[k] = torch.empty(tuple(info["shape"]), dtype=meta_dt, device="meta")

        model_options: dict[str, Any] = {
            "initial_device": torch.device("meta"),
            "load_device": load_dev,
            "offload_device": torch.device("cpu"),
            "custom_operations": _build_skeleton_ops(cops),
        }
        if aux_dtype != torch.bfloat16:
            model_options["dtype"] = aux_dtype
        load_te_kwargs: dict[str, Any] = {
            "state_dicts": [meta_sd],
            "embedding_directory": embedding_directory,
            "clip_type": clip_type,
            "model_options": model_options,
        }
        try:
            te_params = inspect.signature(csd.load_text_encoder_state_dicts).parameters
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in te_params.values())
        except (TypeError, ValueError):
            te_params = {}
            has_var_kw = True
        if has_var_kw or "disable_dynamic" in te_params:
            load_te_kwargs["disable_dynamic"] = True
        if has_var_kw or "tokenizer_data" in te_params:
            load_te_kwargs["tokenizer_data"] = tokenizer_data
        clip = csd.load_text_encoder_state_dicts(**load_te_kwargs)
        clip = _attach_fast_clip_adapters(
            clip, holder, aux_sd, torch, real_path=real_path, hdr_info=hdr_info, aux_dtype=aux_dtype
        )
    clip._qf_fast_clip_holder = holder
    clip._qf_clip_type = resolved_type
    if getattr(holder, "clip_handle", None) is not None and not holder.unload_after_encode:
        patcher = clip.patcher
        patcher._accounting_register_in_flight = True  # noqa: SLF001
        try:
            cmm.load_models_gpu([patcher])
        finally:
            patcher._accounting_register_in_flight = False  # noqa: SLF001
    return clip


def _fallback_stock_clip(
    *,
    real_path: str,
    resolved_type: str,
    device_choice: str,
    embedding_directory: Any,
    comfy_load_clip: Any = None,
    emit_convert_hint: bool = True,
) -> Any:
    import comfy.sd as csd  # noqa: PLC0415

    load_fn = comfy_load_clip if callable(comfy_load_clip) else csd.load_clip
    clip_type = getattr(csd.CLIPType, resolved_type.upper(), csd.CLIPType.STABLE_DIFFUSION)
    model_options: dict[str, Any] = {}
    if device_choice == "cpu":
        model_options["load_device"] = "cpu"
        model_options["offload_device"] = "cpu"
    if emit_convert_hint:
        _qfe.say(
            f"[qf_native] QuantFuncFastCLIP: standard checkpoint {os.path.basename(real_path)!r} "
            f"using ComfyUI fallback; run scripts/qf_clip_convert.py for accelerated low-bit inference."
        )
    return load_fn(
        ckpt_paths=[real_path],
        embedding_directory=embedding_directory,
        clip_type=clip_type,
        model_options=model_options,
    )
