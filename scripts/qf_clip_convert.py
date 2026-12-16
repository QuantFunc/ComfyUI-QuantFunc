#!/usr/bin/env python3
"""Offline non-NVFP4 streaming converter for QuantFunc Fast CLIP text encoders.

Converts BF16 / FP16 / FP32 / FP8 safetensors text encoders (single file or HF sharded
directory) into single-file cross-SM checkpoints:
  - int8_convrot : Regular Diamond ConvRot-256 + per-row symmetric INT8
  - a8w4         : Regular Diamond ConvRot-256 + group-16 asymmetric 4-bit weights

Strictly rejects 'nvfp4' (non-NVFP4 CLI boundary) and refuses unsafe inputs
(FIFOs, symlinks, duplicate JSON keys, NaN/Inf/NUL headers, path traversals).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import stat
import struct
import sys
import tempfile
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import qf_checkpoint_convert as _cc  # noqa: E402

_PROTECTED_EXACT_BASES = frozenset(
    {
        "lm_head.weight",
        "output.weight",
        "model.lm_head.weight",
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "shared.weight",
        "model.shared.weight",
        "wte.weight",
        "transformer.wte.weight",
    }
)
_PROTECTED_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_model.",
    "model.vision_model.",
    "vision_tower.",
    "model.vision_tower.",
    "merger.",
    "model.merger.",
    "deepstack_merger_list.",
    "model.deepstack_merger_list.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "text_embedding_projection.",
    "audio_projector.",
    "model.audio_projector.",
    "text_connector.",
    "model.text_connector.",
    "per_layer_model_projection.",
    "model.per_layer_model_projection.",
    "embed_tokens_per_layer.",
    "model.embed_tokens_per_layer.",
    "audio_decoder.",
    "model.audio_decoder.",
    "audio_model.",
    "model.audio_model.",
    "audio_tower.",
    "model.audio_tower.",
    "mask_decoder.",
)
_PROTECTED_NAME_SUBSTRS = (
    "norm",
    "layer_scalar",
    "relative_attention_bias",
    "embed_tokens",
    "shared.weight",
    "token_embedding",
    "position_embedding",
    "embed_audio",
    "embed_vision",
    "per_layer_input_gate",
    "per_layer_projection",
    "per_layer_model_projection",
    ".audio_tower.",
    ".audio_model.",
    ".mm_projector.",
    ".vision_model.",
    ".vision_tower.",
    ".multi_modal_projector.",
    ".audio_projector.",
    "linear_attn",
)
_EMBED_BASES = frozenset(
    {
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "shared.weight",
        "model.shared.weight",
        "wte.weight",
        "transformer.wte.weight",
    }
)
_ALLOWED_INPUT_FP8_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2"})
_DROP_QUANT_AUX_SUFFIXES = (".comfy_quant", ".input_scale", ".scale_input", ".scaled_fp8")
_PREQUANT_INT_DTYPES = frozenset({"I8", "U8", "I4", "U4"})
_FORBIDDEN_Q4_WEIGHT_SUFFIXES = (".qweight", ".qweight_n64", ".wscales", ".wcscales", ".wtscale", ".qzeros", ".g_idx")
_QUANT_META_KEYS = frozenset({"_quantization_metadata", "quantization_config"})
_MAX_INDEX_DEPTH = 8
_A8W4_GROUP = 16
_FP8_E4M3_MAX = 448.0
_LLOYD_ITERS = 12
_LLOYD_MAX_SAMPLES = 4_000_000
_VERIFY_SAMPLE_COUNT = 8
_DEFAULT_GAUSS_CENTERS = (
    -0.980636,
    -0.794702,
    -0.638559,
    -0.501811,
    -0.378427,
    -0.264235,
    -0.156098,
    -0.051630,
    0.051630,
    0.156098,
    0.264235,
    0.378427,
    0.501811,
    0.638559,
    0.794702,
    0.980636,
)
_DISK_MARGIN_BYTES = 64 * 1024 * 1024


class ClipConvertError(Exception):
    """Domain/security error exiting with code 2 cleanly."""


def _is_embed_key(key: str) -> bool:
    return key in _EMBED_BASES or key.endswith(".embed_tokens.weight")


def _is_protected_tensor(
    key: str,
    info: _cc.TensorInfo,
    *,
    quant_embed: str,
    src_quant_meta: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    if not key.endswith(".weight"):
        return True, "non_weight_param"
    pfx = key[: -len(".weight")]
    meta_entry = (src_quant_meta or {}).get(pfx)
    is_legal_int8 = bool(
        info.dtype == "I8" and isinstance(meta_entry, dict) and meta_entry.get("format") == "int8_tensorwise"
    )
    if info.dtype in ("U8", "I8", "I4", "U4", "I16", "I32", "I64", "BOOL") and not is_legal_int8:
        return True, f"non_float_dtype:{info.dtype}"
    if key.startswith(_PROTECTED_PREFIXES):
        return True, "protected_prefix"
    if any(sub in key for sub in _PROTECTED_NAME_SUBSTRS):
        if _is_embed_key(key) and quant_embed != "none":
            pass
        else:
            return True, "protected_component"
    if key in _PROTECTED_EXACT_BASES and not (_is_embed_key(key) and quant_embed != "none"):
        return True, "protected_exact"
    if len(info.shape) != 2:
        return True, f"non_2d:{len(info.shape)}D"
    _n_out, k_in = int(info.shape[0]), int(info.shape[1])
    if _is_embed_key(key):
        if quant_embed == "int8_h256" and (k_in % _cc.CONVROT_GROUPSIZE != 0):
            return True, f"k_unaligned_256:{k_in}"
        return False, "embed_quant"
    if k_in % _cc.CONVROT_GROUPSIZE != 0:
        return True, f"k_unaligned_256:{k_in}"
    return False, "linear_quant"


def _json_depth(obj: Any, cur: int = 0) -> int:
    if cur > _MAX_INDEX_DEPTH:
        return cur
    if isinstance(obj, dict):
        if not obj:
            return cur + 1
        return max(_json_depth(v, cur + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return cur + 1
        return max(_json_depth(v, cur + 1) for v in obj)
    return cur


def _read_regular_text_bounded(path: str, *, max_bytes: int, context: str) -> str:
    fh, st = _cc.open_regular_file_nonblock(path)
    try:
        if st.st_size > max_bytes:
            raise ClipConvertError(f"{context} exceeds max size {max_bytes} bytes")
        raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ClipConvertError(f"{context} exceeds max size {max_bytes} bytes")
        if b"\x00" in raw:
            raise ClipConvertError(f"NUL byte inside {context}")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ClipConvertError(f"Invalid UTF-8 in {context}: {exc}") from exc
    finally:
        fh.close()


def _resolve_input_shards(input_path: str) -> tuple[list[str], str]:
    try:
        real_in = os.path.realpath(input_path)
    except OSError as exc:
        raise ClipConvertError(f"Cannot resolve input path {input_path!r}: {exc}") from exc

    if os.path.isdir(real_in):
        idx_path = os.path.join(real_in, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            txt = _read_regular_text_bounded(
                idx_path, max_bytes=_cc.MAX_INDEX_JSON_BYTES, context="model.safetensors.index.json"
            )
            try:
                idx_obj = _cc._strict_json_loads(txt, "model.safetensors.index.json")  # noqa: SLF001
            except Exception as exc:
                raise ClipConvertError(f"Invalid model.safetensors.index.json: {exc}") from exc
            if _json_depth(idx_obj) > _MAX_INDEX_DEPTH:
                raise ClipConvertError(f"model.safetensors.index.json exceeds depth {_MAX_INDEX_DEPTH}")
            if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
                raise ClipConvertError("model.safetensors.index.json missing weight_map object")
            seen_shards: list[str] = []
            seen_set: set[str] = set()
            for tname, rel_shard in idx_obj["weight_map"].items():
                if not isinstance(rel_shard, str) or not rel_shard:
                    raise ClipConvertError(f"Invalid shard filename for {tname!r}")
                if os.path.isabs(rel_shard) or "\\" in rel_shard:
                    raise ClipConvertError(f"Disallowed shard path {rel_shard!r}")
                parts = rel_shard.split("/")
                if any(p in ("", ".", "..") for p in parts):
                    raise ClipConvertError(f"Path traversal in shard entry {rel_shard!r}")
                cand = os.path.join(real_in, *parts)
                if os.path.islink(cand):
                    raise ClipConvertError(f"Symlink shard refused: {cand!r}")
                try:
                    real_shard = os.path.realpath(cand)
                except OSError as exc:
                    raise ClipConvertError(f"Cannot resolve shard {cand!r}: {exc}") from exc
                if os.path.commonpath([real_in, real_shard]) != real_in or real_shard == real_in:
                    raise ClipConvertError(f"Shard {rel_shard!r} escapes input directory")
                if real_shard not in seen_set:
                    seen_set.add(real_shard)
                    seen_shards.append(real_shard)
            if not seen_shards:
                raise ClipConvertError("weight_map in model.safetensors.index.json is empty")
            return seen_shards, real_in

        st_files = sorted(
            os.path.join(real_in, fn)
            for fn in os.listdir(real_in)
            if fn.endswith(".safetensors") and not os.path.islink(os.path.join(real_in, fn))
        )
        if len(st_files) != 1:
            raise ClipConvertError(
                f"Directory {input_path!r} must contain model.safetensors.index.json or a single .safetensors file"
            )
        return st_files, real_in

    if os.path.islink(input_path):
        pass  # Allow reading resolved regular file only via nonblocking open; output symlink is rejected.
    return [real_in], os.path.dirname(real_in)


def _open_and_parse_shards(
    shard_paths: list[str],
) -> tuple[
    list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]],
    dict[str, str],
    dict[str, tuple[int, _cc.TensorInfo]],
    dict[str, str],
]:
    parsed: list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]] = []
    merged_meta: dict[str, str] = {}
    raw_quant_meta: dict[str, str] = {}
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]] = {}

    for sp in shard_paths:
        fh, st = _cc.open_regular_file_nonblock(sp)
        try:
            tensors, raw_meta, data_start = _cc.read_safetensors_header(fh, st.st_size, path=sp)
            # Also explicitly verify checked_numel * elem_bytes == data_offsets span
            for tname, info in tensors.items():
                elem_bytes = _cc.DTYPE_NBYTES.get(info.dtype)
                if elem_bytes is None:
                    raise ClipConvertError(f"Unsupported tensor dtype {info.dtype!r} on {tname!r}")
                expected_bytes = elem_bytes
                for d in info.shape:
                    expected_bytes *= int(d)
                if info.nbytes != expected_bytes:
                    raise ClipConvertError(
                        f"Span mismatch on {tname!r}: offsets span {info.nbytes} != {expected_bytes}"
                    )
                if tname in tensor_loc:
                    raise ClipConvertError(f"Duplicate tensor {tname!r} across shards")
                tensor_loc[tname] = (len(parsed), info)
            for mk, mv in raw_meta.items():
                if mk in _QUANT_META_KEYS:
                    if mk in raw_quant_meta and raw_quant_meta[mk] != str(mv):
                        raise ClipConvertError(f"Conflicting {mk!r} metadata across shards")
                    raw_quant_meta[mk] = str(mv)
                else:
                    merged_meta[mk] = str(mv)
            parsed.append((sp, fh, st, tensors, data_start))
        except Exception:
            fh.close()
            for _, ofh, _, _, _ in parsed:
                ofh.close()
            raise
    return parsed, merged_meta, tensor_loc, raw_quant_meta


def _validate_clip_out_target(out_path: str, input_path: str, shard_paths: list[str], *, overwrite: bool) -> str:
    abs_out = os.path.abspath(out_path)
    out_dir = os.path.dirname(abs_out) or "."
    if not os.path.isdir(out_dir):
        raise ClipConvertError(f"Output directory does not exist: {out_dir!r}")
    if os.path.islink(abs_out):
        raise ClipConvertError(f"Refusing symlink output target: {out_path!r}")
    for src in [input_path, *shard_paths]:
        try:
            if os.path.exists(abs_out) and os.path.exists(src) and os.path.samefile(abs_out, src):
                raise ClipConvertError(f"Output path {out_path!r} collides with input {src!r}")
        except OSError:
            pass
    if os.path.lexists(abs_out) and not overwrite:
        raise ClipConvertError(f"Output file already exists: {out_path!r}; pass --overwrite to replace")
    if os.path.lexists(abs_out):
        st_out = os.lstat(abs_out)
        if not stat.S_ISREG(st_out.st_mode):
            raise ClipConvertError(f"Output target is not a regular file: {out_path!r}")
    return out_dir


def _find_fp8_scale_info(
    weight_key: str,
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
) -> tuple[str | None, int | None, _cc.TensorInfo | None]:
    base = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    for sfx in (".weight_scale_inv", ".weight_scale", ".scale_weight", ".scale_inv", ".scale"):
        cand = f"{base}{sfx}" if not sfx.startswith(".weight_") else (weight_key[:-7] + sfx if weight_key.endswith(".weight") else base + sfx)
        if cand in tensor_loc:
            idx, info = tensor_loc[cand]
            return cand, idx, info
    return None, None, None


def _find_int8_scale_info(
    weight_key: str,
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
) -> tuple[str | None, int | None, _cc.TensorInfo | None]:
    base = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    for sfx in (".weight_scale", ".scale_weight", ".scale"):
        cand = f"{base}{sfx}"
        if cand in tensor_loc:
            idx, info = tensor_loc[cand]
            return cand, idx, info
    return None, None, None


def _validate_input_quant_entry(prefix: str, cq: Any, source: str) -> dict[str, Any]:
    if not isinstance(cq, dict) or not isinstance(cq.get("format"), str) or not cq.get("format"):
        raise ClipConvertError(f"Malformed quantization descriptor in {source}")
    fmt = str(cq["format"]).strip().lower()
    if fmt in _ALLOWED_INPUT_FP8_FORMATS:
        return {"format": fmt, "convrot": False, "convrot_groupsize": None}
    if fmt == "int8_tensorwise":
        raw_convrot = cq.get("convrot", False)
        if not isinstance(raw_convrot, bool):
            raise ClipConvertError(f"Invalid non-boolean 'convrot' in {source}: {raw_convrot!r}")
        convrot_gs: int | None = None
        if raw_convrot:
            raw_gs = cq.get("convrot_groupsize", _cc.CONVROT_GROUPSIZE)
            if isinstance(raw_gs, bool) or not isinstance(raw_gs, int) or raw_gs not in _cc.VALID_CONVROT_GROUPSIZES:
                raise ClipConvertError(f"Unsupported convrot_groupsize {raw_gs!r} in {source}")
            convrot_gs = int(raw_gs)
        return {"format": "int8_tensorwise", "convrot": raw_convrot, "convrot_groupsize": convrot_gs}
    raise ClipConvertError(f"Unsupported pre-quantized input format {fmt!r} on {prefix!r}")


def _validate_and_collect_input_quant(
    parsed_shards: list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]],
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
    raw_quant_meta: dict[str, str],
) -> dict[str, dict[str, Any]]:
    qcfg_raw = raw_quant_meta.get("quantization_config")
    if qcfg_raw is not None and str(qcfg_raw).strip() not in ("", "null"):
        raise ClipConvertError(
            "Unsupported pre-quantized quantization_config metadata; provide unquantized or FP8/int8_tensorwise weights"
        )
    src_quant_meta: dict[str, dict[str, Any]] = {}
    qmeta_raw = raw_quant_meta.get("_quantization_metadata")
    if qmeta_raw is not None:
        try:
            qmeta_obj = _cc._strict_json_loads(qmeta_raw, "_quantization_metadata")  # noqa: SLF001
        except Exception as exc:
            raise ClipConvertError(f"Invalid _quantization_metadata JSON: {exc}") from exc
        layers = qmeta_obj.get("layers") if isinstance(qmeta_obj, dict) else None
        if not isinstance(layers, dict):
            raise ClipConvertError("Malformed _quantization_metadata.layers object")
        for lname, lentry in layers.items():
            src_quant_meta[str(lname)] = _validate_input_quant_entry(str(lname), lentry, f"_quantization_metadata[{lname!r}]")

    for tname in sorted(tensor_loc.keys()):
        if not tname.endswith(".comfy_quant"):
            continue
        sidx, info = tensor_loc[tname]
        if info.dtype not in ("U8", "I8") or info.nbytes < 2 or info.nbytes > _cc.MAX_COMFY_QUANT_PAYLOAD_BYTES:
            raise ClipConvertError(f"Invalid quantization metadata tensor {tname!r}")
        _sp, fh, _st, _ts, data_start = parsed_shards[sidx]
        fh.seek(data_start + info.begin)
        raw_payload = fh.read(info.nbytes)
        if len(raw_payload) != info.nbytes:
            raise ClipConvertError(f"Truncated quantization metadata tensor {tname!r}")
        try:
            cq_obj = _cc._strict_json_loads(raw_payload.decode("utf-8"), tname)  # noqa: SLF001
        except Exception as exc:
            raise ClipConvertError(f"Invalid quantization metadata JSON in {tname!r}: {exc}") from exc
        prefix = tname[: -len(".comfy_quant")]
        src_quant_meta[prefix] = _validate_input_quant_entry(prefix, cq_obj, tname)

    for tname, (_sidx, info) in tensor_loc.items():
        if tname.endswith(_FORBIDDEN_Q4_WEIGHT_SUFFIXES):
            raise ClipConvertError(f"Pre-quantized packed input tensor {tname!r} cannot be re-converted")
        if tname.endswith(".weight"):
            prefix = tname[: -len(".weight")]
            if tname.endswith(".weight") and info.dtype in _PREQUANT_INT_DTYPES:
                desc = src_quant_meta.get(prefix)
                if not isinstance(desc, dict) or desc.get("format") != "int8_tensorwise" or info.dtype != "I8":
                    raise ClipConvertError(
                        f"Pre-quantized or bare integer weight {tname!r} ({info.dtype}) without valid int8_tensorwise metadata"
                    )
                sc_name, _sc_idx, _sc_info = _find_int8_scale_info(tname, tensor_loc)
                if sc_name is None:
                    raise ClipConvertError(f"int8_tensorwise weight {tname!r} missing scale tensor")
            else:
                desc = src_quant_meta.get(prefix)
                if isinstance(desc, dict) and desc.get("format") == "int8_tensorwise":
                    raise ClipConvertError(f"Weight {tname!r} dtype {info.dtype!r} disagrees with int8_tensorwise metadata")

    # Reject BnB and half-width nibble-packed companion scales (not emitted by float/FP8/int8_tensorwise inputs).
    for tname in tensor_loc:
        if tname.endswith(
            (
                ".weight_scale_2",
                ".weight_codebook",
                ".weight_s_channel",
                ".absmax",
                ".quant_map",
                ".nested_absmax",
                ".nested_quant_map",
            )
        ) or tname.endswith(".weight_s_" + "rel"):
            raise ClipConvertError(f"Pre-quantized companion tensor {tname!r} cannot be re-converted")

    return src_quant_meta


def _read_dequant_nd_fp8_to_bf16(
    parsed_shards: list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]],
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
    w_key: str,
    *,
    device: Any,
    torch_mod: Any,
) -> Any:
    s_idx, w_info = tensor_loc[w_key]
    _sp, fh, _st, _t, data_start = parsed_shards[s_idx]
    w_f32 = _cc._read_full_tensor(fh, data_start, w_info).to(device=device, dtype=torch_mod.float32)  # noqa: SLF001
    sc_name, sc_idx, sc_info = _find_fp8_scale_info(w_key, tensor_loc)
    if sc_info is not None and sc_idx is not None:
        _ssp, sfh, _sst, _st2, s_data_start = parsed_shards[sc_idx]
        s_raw = _cc._read_full_tensor(sfh, s_data_start, sc_info)  # noqa: SLF001
        sc_sfx = "." + sc_name.rsplit(".", 1)[-1] if sc_name and "." in sc_name else sc_name
        s_f32 = _cc._prepare_scale_f32(  # noqa: SLF001
            s_raw,
            scale_suffix=sc_sfx,
            scale_semantics="auto",
            layer_name=w_key,
        ).to(device=device)
        if int(s_f32.numel()) == 1:
            s_view = s_f32.reshape(())
        elif s_f32.ndim == 1 and w_f32.ndim >= 1 and int(s_f32.shape[0]) == int(w_f32.shape[0]):
            s_view = s_f32.reshape((int(w_f32.shape[0]),) + (1,) * (w_f32.ndim - 1))
        else:
            s_view = s_f32
        w_f32 = w_f32 * s_view
    if not bool(torch_mod.isfinite(w_f32).all()):
        raise ClipConvertError(f"Non-finite values in protected FP8 tensor {w_key!r}")
    return w_f32.to(dtype=torch_mod.bfloat16)


def _read_dequant_rows(
    parsed_shards: list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]],
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
    w_key: str,
    row0: int,
    row1: int,
    *,
    device: Any,
    torch_mod: Any,
    src_quant_meta: dict[str, dict[str, Any]] | None = None,
) -> Any:
    s_idx, w_info = tensor_loc[w_key]
    _sp, fh, _st, _tensors, data_start = parsed_shards[s_idx]
    raw_t = _cc._read_2d_row_chunk(fh, data_start, w_info, row0, row1)  # noqa: SLF001
    pfx = w_key[: -len(".weight")] if w_key.endswith(".weight") else w_key
    src_desc = (src_quant_meta or {}).get(pfx)
    if w_info.dtype == "I8" and isinstance(src_desc, dict) and src_desc.get("format") == "int8_tensorwise":
        sc_name, sc_idx, sc_info = _find_int8_scale_info(w_key, tensor_loc)
        if sc_name is None or sc_idx is None or sc_info is None:
            raise ClipConvertError(f"Missing scale tensor for int8_tensorwise weight {w_key!r}")
        _ssp, sfh, _sst, _sts, s_data_start = parsed_shards[sc_idx]
        sc_t = _cc._read_full_tensor(sfh, s_data_start, sc_info).to(device=device, dtype=torch_mod.float32)  # noqa: SLF001
        if not bool(torch_mod.isfinite(sc_t).all()):
            raise ClipConvertError(f"Non-finite values in scale tensor {sc_name!r}")
        if sc_t.ndim == 0 or int(sc_t.numel()) == 1:
            sc_slice = sc_t.reshape(1, 1)
        elif sc_t.ndim == 1 and int(sc_t.shape[0]) == int(w_info.shape[0]):
            sc_slice = sc_t[row0:row1].unsqueeze(1)
        elif sc_t.ndim == 2 and int(sc_t.shape[0]) == int(w_info.shape[0]) and int(sc_t.shape[1]) == 1:
            sc_slice = sc_t[row0:row1, :]
        else:
            raise ClipConvertError(f"Unsupported int8 scale shape {tuple(sc_t.shape)} on {sc_name!r}")
        w_f32 = raw_t.to(device=device, dtype=torch_mod.float32) * sc_slice
        if src_desc.get("convrot"):
            w_f32 = _cc.unrotate_chunk(w_f32, int(src_desc["convrot_groupsize"]), device)
    elif w_info.dtype in _cc.FP8_DTYPES:
        scale_key, scale_sidx, scale_info = _find_fp8_scale_info(w_key, tensor_loc)
        if scale_info is not None and scale_sidx is not None:
            _ssp, sfh, _sst, _stensors, s_data_start = parsed_shards[scale_sidx]
            scale_suffix = "." + scale_key.rsplit(".", 1)[-1] if scale_key and "." in scale_key else scale_key
            layout, block_hw, s_eff, _eff_cr = _cc._setup_fp8_2d_dequant(  # noqa: SLF001
                sfh,
                s_data_start,
                tuple(w_info.shape),
                scale_info,
                scale_suffix=scale_suffix,
                explicit_block_size=None,
                layer_explicit=False,
                layer_name=w_key,
                chunk_rows=max(1, row1 - row0),
                scale_semantics="auto",
            )
            w_f32 = _cc.dequantize_fp8_chunk(
                raw_t,
                s_eff,
                w_full_shape=tuple(w_info.shape),
                r0=row0,
                r1=row1,
                layout=layout,
                block_hw=block_hw,
                device=device,
                layer_name=w_key,
            )
        else:
            w_f32 = raw_t.to(device=device, dtype=torch_mod.float32)
    else:
        w_f32 = raw_t.to(device=device, dtype=torch_mod.float32)
    if not bool(torch_mod.isfinite(w_f32).all()):
        raise ClipConvertError(f"Non-finite values in tensor {w_key!r} rows {row0}:{row1}")
    return w_f32


def _make_canonical_comfy_quant_bytes(fmt: str) -> bytes:
    if fmt == "int8_convrot":
        return _cc.CANONICAL_COMFY_QUANT_BYTES
    obj = {"format": "asym_w4a8_int8", "group_size": _A8W4_GROUP, "convrot": True, "convrot_groupsize": _cc.CONVROT_GROUPSIZE}
    return json.dumps(obj, separators=(",", ":"), sort_keys=False).encode("utf-8")


def _fit_per_tensor_codebook_a8w4(
    parsed_shards: list[tuple[str, Any, os.stat_result, dict[str, _cc.TensorInfo], int]],
    tensor_loc: dict[str, tuple[int, _cc.TensorInfo]],
    w_key: str,
    *,
    chunk_rows: int,
    device: Any,
    torch_mod: Any,
    src_quant_meta: dict[str, dict[str, Any]] | None = None,
) -> Any:
    _s_idx, w_info = tensor_loc[w_key]
    n_rows, k_cols = int(w_info.shape[0]), int(w_info.shape[1])
    total_elems = n_rows * k_cols
    stride = max(1, (total_elems + _LLOYD_MAX_SAMPLES - 1) // _LLOYD_MAX_SAMPLES)
    samples: list[Any] = []
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        w_f32 = _read_dequant_rows(
            parsed_shards, tensor_loc, w_key, r0, r1, device=device, torch_mod=torch_mod, src_quant_meta=src_quant_meta
        )
        w_rot = _cc._apply_convrot_transform_f32(w_f32, _cc.CONVROT_GROUPSIZE)  # noqa: SLF001
        n_c = r1 - r0
        g_cnt = k_cols // _A8W4_GROUP
        grp = w_rot.reshape(n_c, g_cnt, _A8W4_GROUP)
        gmax = grp.abs().max(dim=2).values.clamp(min=1e-12)
        normed = (grp / gmax.unsqueeze(-1)).reshape(-1)
        flat_off = (r0 * k_cols) % stride
        first = (stride - flat_off) % stride
        samples.append(normed[first::stride].to(dtype=torch_mod.float32))
    all_s = torch_mod.cat(samples, dim=0)
    if int(all_s.numel()) == 0:
        return torch_mod.tensor(_DEFAULT_GAUSS_CENTERS, dtype=torch_mod.float32, device=device)

    centers = torch_mod.tensor(_DEFAULT_GAUSS_CENTERS, dtype=torch_mod.float32, device=device)
    for _ in range(_LLOYD_ITERS):
        diffs = all_s.unsqueeze(1) - centers.unsqueeze(0)
        idx = diffs.abs().argmin(dim=1)
        new_c = centers.clone()
        for b in range(16):
            sel = all_s[idx == b]
            if int(sel.numel()) > 0:
                new_c[b] = sel.mean()
        centers, _ = torch_mod.sort(new_c.clamp(-1.0, 1.0))
    return centers.to(dtype=torch_mod.float32).contiguous()


def _quantize_a8w4_chunk(
    w_rot: Any,
    codebook_f32: Any,
    torch_mod: Any,
) -> tuple[Any, Any, Any]:
    n_c, k_cols = int(w_rot.shape[0]), int(w_rot.shape[1])
    g_cnt = k_cols // _A8W4_GROUP
    grp = w_rot.reshape(n_c, g_cnt, _A8W4_GROUP)
    gmax = grp.abs().max(dim=2).values
    s_ch = (gmax.max(dim=1).values / 127.0).clamp(min=1e-12).to(torch_mod.float32)  # strictly 1D [N_chunk]
    rel_f32 = (gmax / s_ch.unsqueeze(1)).clamp(0.0, 127.0)
    s_rel_fp8 = rel_f32.to(torch_mod.float8_e4m3fn)
    # Guarantee zero 0x7F / 0xFF NaN bytes in F8_E4M3 output
    u8_view = s_rel_fp8.view(torch_mod.uint8)
    bad_mask = (u8_view & 0x7F) == 0x7F
    if bool(bad_mask.any()):
        u8_view = u8_view.clone()
        u8_view[bad_mask] = 0x7E
        s_rel_fp8 = u8_view.view(torch_mod.float8_e4m3fn)

    sr_deq = s_rel_fp8.float()
    cb_dev = codebook_f32.to(device=w_rot.device, dtype=torch_mod.float32).reshape(1, 1, 16)
    sub_batch = max(1, min(n_c, (1 << 24) // max(1, g_cnt * 256)))
    idx_chunks: list[Any] = []
    for r0 in range(0, n_c, sub_batch):
        r1 = min(n_c, r0 + sub_batch)
        cand_i8 = (sr_deq[r0:r1].unsqueeze(-1) * cb_dev).round().clamp(-127.0, 127.0)
        target = grp[r0:r1] / s_ch[r0:r1].reshape(-1, 1, 1)
        idx_sub = (target.unsqueeze(-1) - cand_i8.unsqueeze(-2)).abs().argmin(dim=-1)
        idx_chunks.append(idx_sub.reshape(r1 - r0, k_cols))
    q_idx = torch_mod.cat(idx_chunks, dim=0).to(torch_mod.uint8)
    lo = q_idx[:, 0::2] & 0x0F
    hi = (q_idx[:, 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch_mod.int8).contiguous()
    return packed, s_ch.contiguous(), s_rel_fp8.contiguous()


def _quantize_int8_row_chunk(w_f32: Any, *, apply_h256: bool, torch_mod: Any) -> tuple[Any, Any]:
    src = _cc._apply_convrot_transform_f32(w_f32, _cc.CONVROT_GROUPSIZE) if apply_h256 else w_f32  # noqa: SLF001
    scale = (src.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-12).to(torch_mod.float32)
    q = torch_mod.clamp(torch_mod.round(src / scale), -127.0, 127.0).to(torch_mod.int8)
    return q.contiguous(), scale.contiguous()


def _dequant_verify_int8(q_i8: Any, scale_f32: Any, *, apply_inv_h256: bool, device: Any) -> Any:
    w_rot = q_i8.to(device=device, dtype=scale_f32.dtype) * scale_f32.to(device=device).reshape(-1, 1)
    return _cc.unrotate_chunk(w_rot, _cc.CONVROT_GROUPSIZE, device) if apply_inv_h256 else w_rot


def _dequant_verify_a8w4(packed_i8: Any, s_ch: Any, s_rel_fp8: Any, cb_f32: Any, *, device: Any, torch_mod: Any) -> Any:
    u8 = packed_i8.to(device=device).view(torch_mod.uint8)
    lo = (u8 & 0x0F).to(torch_mod.int64)
    hi = ((u8 >> 4) & 0x0F).to(torch_mod.int64)
    n_r, k_half = int(u8.shape[0]), int(u8.shape[1])
    k_cols = k_half * 2
    idx = torch_mod.empty((n_r, k_cols), dtype=torch_mod.int64, device=device)
    idx[:, 0::2] = lo
    idx[:, 1::2] = hi
    idx_g = idx.reshape(n_r, k_cols // _A8W4_GROUP, _A8W4_GROUP)
    cb_vals = cb_f32.to(device=device, dtype=torch_mod.float32)[idx_g]
    sr_vals = s_rel_fp8.to(device=device, dtype=torch_mod.float32).unsqueeze(-1)
    int8_q = (sr_vals * cb_vals).round().clamp(-127.0, 127.0).reshape(n_r, k_cols)
    w_rot = int8_q * s_ch.to(device=device, dtype=torch_mod.float32).reshape(n_r, 1)
    return _cc.unrotate_chunk(w_rot, _cc.CONVROT_GROUPSIZE, device)


def _cosine_and_sqnr(ref: Any, est: Any, torch_mod: Any) -> tuple[float, float]:
    r = ref.float().reshape(-1)
    e = est.float().reshape(-1)
    cos = float(torch_mod.nn.functional.cosine_similarity(r.unsqueeze(0), e.unsqueeze(0)).item())
    sig_pow = float((r * r).mean().item())
    err_pow = float(((r - e) ** 2).mean().item())
    sqnr = 10.0 * math.log10(max(sig_pow, 1e-12) / max(err_pow, 1e-12))
    return cos, sqnr


def convert_clip_checkpoint(
    *,
    input_path: str,
    output_path: str | None,
    fmt: str | None,
    quant_embed: str = "none",
    per_tensor_codebook: bool = False,
    chunk_rows: int = 2048,
    device_arg: str = "auto",
    verify: bool = False,
    inspect_only: bool = False,
    overwrite: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    if not inspect_only:
        if fmt not in ("int8_convrot", "a8w4"):
            raise ClipConvertError(f"Unsupported --format {fmt!r}; only 'int8_convrot' or 'a8w4' are allowed.")
        if output_path is None:
            raise ClipConvertError("--output is required unless --inspect is specified.")
        if chunk_rows < _cc.CONVROT_GROUPSIZE or (chunk_rows % _cc.CONVROT_GROUPSIZE) != 0:
            raise ClipConvertError(f"--chunk-rows must be >= {_cc.CONVROT_GROUPSIZE} and divisible by {_cc.CONVROT_GROUPSIZE}")

    shard_paths, _base_dir = _resolve_input_shards(input_path)
    parsed_shards, merged_meta, tensor_loc, raw_quant_meta = _open_and_parse_shards(shard_paths)
    try:
        src_quant_meta = _validate_and_collect_input_quant(parsed_shards, tensor_loc, raw_quant_meta)
        consumed_src_aux: set[str] = set()
        consumed_fp8_scales: set[str] = set()
        quant_keys: list[str] = []
        dequant_fp8_keys: list[str] = []
        passthrough_keys: list[str] = []
        summary: dict[str, int] = {"quantized": 0, "dequantized_fp8": 0, "passthrough": 0, "skipped_scales": 0}

        for tname in sorted(tensor_loc.keys()):
            _sidx, info = tensor_loc[tname]
            if tname == "scaled_fp8" or tname.endswith(".scaled_fp8"):
                consumed_src_aux.add(tname)
                continue
            is_prot, _reason = _is_protected_tensor(
                tname, info, quant_embed=quant_embed, src_quant_meta=src_quant_meta
            )
            if not is_prot:
                quant_keys.append(tname)
                pfx = tname[: -len(".weight")]
                for sfx in _DROP_QUANT_AUX_SUFFIXES:
                    aux_k = f"{pfx}{sfx}"
                    if aux_k in tensor_loc:
                        consumed_src_aux.add(aux_k)
                sc_name, _, _ = _find_fp8_scale_info(tname, tensor_loc)
                if sc_name is not None:
                    consumed_fp8_scales.add(sc_name)
                    consumed_src_aux.add(sc_name)
                sc_i8, _, _ = _find_int8_scale_info(tname, tensor_loc)
                if sc_i8 is not None and isinstance(src_quant_meta.get(pfx), dict) and src_quant_meta[pfx].get("format") == "int8_tensorwise":
                    consumed_src_aux.add(sc_i8)
                summary["quantized"] += 1
            elif tname.endswith(".weight") and info.dtype in _cc.FP8_DTYPES:
                dequant_fp8_keys.append(tname)
                pfx = tname[: -len(".weight")]
                for sfx in _DROP_QUANT_AUX_SUFFIXES:
                    aux_k = f"{pfx}{sfx}"
                    if aux_k in tensor_loc:
                        consumed_src_aux.add(aux_k)
                sc_name, _, _ = _find_fp8_scale_info(tname, tensor_loc)
                if sc_name is not None:
                    consumed_fp8_scales.add(sc_name)
                    consumed_src_aux.add(sc_name)
                summary["dequantized_fp8"] += 1

        reserved_keys = set(quant_keys) | set(dequant_fp8_keys)
        for tname in sorted(tensor_loc.keys()):
            if tname in reserved_keys:
                continue
            if tname in consumed_src_aux:
                summary["skipped_scales"] += 1
                continue
            passthrough_keys.append(tname)
            summary["passthrough"] += 1

        report = {
            "shards": [os.path.basename(p) for p in shard_paths],
            "total_tensors": len(tensor_loc),
            "quantizable_tensors": len(quant_keys),
            "passthrough_tensors": len(passthrough_keys),
            "consumed_fp8_scales": len(consumed_fp8_scales),
            "format": fmt or "inspect",
        }
        if inspect_only:
            return report

        assert output_path is not None and fmt is not None
        out_dir = _validate_clip_out_target(output_path, input_path, shard_paths, overwrite=overwrite)
        torch_mod = _cc._require_torch()  # noqa: SLF001
        device = _cc.resolve_device(device_arg)
        default_cb = torch_mod.tensor(_DEFAULT_GAUSS_CENTERS, dtype=torch_mod.float32, device=device).contiguous()
        cq_bytes_lin = _make_canonical_comfy_quant_bytes(fmt)
        cq_bytes_emb_h256 = _cc.CANONICAL_COMFY_QUANT_BYTES
        cq_bytes_emb_raw = b'{"format":"int8_tensorwise","convrot":false}'

        # Plan output header entries first so offsets are exact in one streaming pass
        planned: list[tuple[str, str, list[int], int]] = []
        per_key_fmt: dict[str, str] = {}
        for wk in quant_keys:
            _sidx, info = tensor_loc[wk]
            n_r, k_c = int(info.shape[0]), int(info.shape[1])
            pfx = wk[: -len(".weight")]
            is_emb = _is_embed_key(wk)
            eff_fmt = ("int8_h256" if quant_embed == "int8_h256" else "int8_per_row") if is_emb else fmt
            per_key_fmt[wk] = eff_fmt
            if eff_fmt == "a8w4":
                planned.append((wk, "I8", [n_r, k_c // 2], n_r * (k_c // 2)))
                planned.append((f"{pfx}.weight_s_channel", "F32", [n_r], n_r * 4))
                sr_k = k_c // _A8W4_GROUP
                planned.append((f"{pfx}.weight_s_rel", "F8_E4M3", [n_r, sr_k], n_r * sr_k))
                planned.append((f"{pfx}.weight_codebook", "F32", [16], 16 * 4))
                planned.append((f"{pfx}.comfy_quant", "U8", [len(cq_bytes_lin)], len(cq_bytes_lin)))
            else:
                cq_b = cq_bytes_emb_h256 if eff_fmt == "int8_h256" else (cq_bytes_emb_raw if eff_fmt == "int8_per_row" else cq_bytes_lin)
                planned.append((wk, "I8", [n_r, k_c], n_r * k_c))
                planned.append((f"{pfx}.weight_scale", "F32", [n_r, 1], n_r * 4))
                planned.append((f"{pfx}.comfy_quant", "U8", [len(cq_b)], len(cq_b)))

        for dk in dequant_fp8_keys:
            _sidx, info = tensor_loc[dk]
            numel = 1
            for d in info.shape:
                numel *= int(d)
            planned.append((dk, "BF16", list(info.shape), numel * int(_cc.DTYPE_NBYTES["BF16"])))

        for pk in passthrough_keys:
            _sidx, info = tensor_loc[pk]
            planned.append((pk, info.dtype, list(info.shape), int(info.nbytes)))

        header_dict: dict[str, Any] = {}
        if merged_meta:
            header_dict["__metadata__"] = merged_meta
        cursor = 0
        for name, dt, shape, nbytes in planned:
            header_dict[name] = {"dtype": dt, "shape": shape, "data_offsets": [cursor, cursor + nbytes]}
            cursor += nbytes

        hdr_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes = hdr_bytes + (b" " * pad)
        total_out_bytes = 8 + len(hdr_bytes) + cursor

        free_bytes = shutil.disk_usage(out_dir).free
        if free_bytes < total_out_bytes + _DISK_MARGIN_BYTES:
            raise ClipConvertError(f"Insufficient disk space in {out_dir!r}")

        tmp_fd = -1
        tmp_path: str | None = None
        verify_candidates = list(quant_keys)
        verify_chosen: set[str] = set()
        if verify and verify_candidates:
            step = max(1, len(verify_candidates) // _VERIFY_SAMPLE_COUNT)
            start = seed % len(verify_candidates)
            for i in range(min(_VERIFY_SAMPLE_COUNT, len(verify_candidates))):
                verify_chosen.add(verify_candidates[(start + i * step) % len(verify_candidates)])

        try:
            tmp_fd, tmp_path = tempfile.mkstemp(prefix=".qf_clip_", suffix=".tmp", dir=out_dir)
            with os.fdopen(tmp_fd, "wb") as out_fh:
                tmp_fd = -1
                out_fh.write(struct.pack("<Q", len(hdr_bytes)))
                out_fh.write(hdr_bytes)

                for wk in quant_keys:
                    _sidx, info = tensor_loc[wk]
                    n_r, k_c = int(info.shape[0]), int(info.shape[1])
                    eff_fmt = per_key_fmt[wk]
                    cb = (
                        _fit_per_tensor_codebook_a8w4(
                            parsed_shards,
                            tensor_loc,
                            wk,
                            chunk_rows=chunk_rows,
                            device=device,
                            torch_mod=torch_mod,
                            src_quant_meta=src_quant_meta,
                        )
                        if (eff_fmt == "a8w4" and per_tensor_codebook)
                        else default_cb
                    )

                    q_chunks: list[bytes] = []
                    s1_chunks: list[bytes] = []
                    s2_chunks: list[bytes] = []
                    ref_sample: Any = None
                    est_parts: list[Any] = []

                    for r0 in range(0, n_r, chunk_rows):
                        r1 = min(n_r, r0 + chunk_rows)
                        w_f32 = _read_dequant_rows(
                            parsed_shards,
                            tensor_loc,
                            wk,
                            r0,
                            r1,
                            device=device,
                            torch_mod=torch_mod,
                            src_quant_meta=src_quant_meta,
                        )
                        if eff_fmt == "a8w4":
                            w_rot = _cc._apply_convrot_transform_f32(w_f32, _cc.CONVROT_GROUPSIZE)  # noqa: SLF001
                            pk_i8, sc_f32, sr_fp8 = _quantize_a8w4_chunk(w_rot, cb, torch_mod)
                            q_chunks.append(_cc.tensor_to_bytes(pk_i8))
                            s1_chunks.append(_cc.tensor_to_bytes(sc_f32))
                            s2_chunks.append(_cc.tensor_to_bytes(sr_fp8))
                            if wk in verify_chosen:
                                if ref_sample is None:
                                    ref_sample = w_f32[: min(16, r1 - r0)].cpu()
                                    est_parts.append(
                                        _dequant_verify_a8w4(
                                            pk_i8[: min(16, r1 - r0)],
                                            sc_f32[: min(16, r1 - r0)],
                                            sr_fp8[: min(16, r1 - r0)],
                                            cb,
                                            device=device,
                                            torch_mod=torch_mod,
                                        ).cpu()
                                    )
                        else:
                            apply_h = eff_fmt in ("int8_convrot", "int8_h256")
                            q_i8, sc_f32 = _quantize_int8_row_chunk(w_f32, apply_h256=apply_h, torch_mod=torch_mod)
                            q_chunks.append(_cc.tensor_to_bytes(q_i8))
                            s1_chunks.append(_cc.tensor_to_bytes(sc_f32))
                            if wk in verify_chosen and ref_sample is None:
                                ref_sample = w_f32[: min(16, r1 - r0)].cpu()
                                est_parts.append(
                                    _dequant_verify_int8(
                                        q_i8[: min(16, r1 - r0)],
                                        sc_f32[: min(16, r1 - r0)],
                                        apply_inv_h256=apply_h,
                                        device=device,
                                    ).cpu()
                                )

                    if wk in verify_chosen and ref_sample is not None and est_parts:
                        cos, sqnr = _cosine_and_sqnr(ref_sample, est_parts[0], torch_mod)
                        min_cos = 0.9920 if eff_fmt == "a8w4" else 0.9990
                        min_sqnr = 18.0 if eff_fmt == "a8w4" else 30.0
                        if not (math.isfinite(cos) and cos >= min_cos and sqnr >= min_sqnr):
                            raise ClipConvertError(
                                f"Verification failed on {wk!r} ({eff_fmt}): cosine={cos:.4f}, SQNR={sqnr:.2f} dB"
                            )

                    for b in q_chunks:
                        out_fh.write(b)
                    for b in s1_chunks:
                        out_fh.write(b)
                    if eff_fmt == "a8w4":
                        for b in s2_chunks:
                            out_fh.write(b)
                        out_fh.write(_cc.tensor_to_bytes(cb.cpu()))
                        out_fh.write(cq_bytes_lin)
                    else:
                        cq_b = cq_bytes_emb_h256 if eff_fmt == "int8_h256" else (cq_bytes_emb_raw if eff_fmt == "int8_per_row" else cq_bytes_lin)
                        out_fh.write(cq_b)

                for dk in dequant_fp8_keys:
                    _sidx, info = tensor_loc[dk]
                    if len(info.shape) == 2:
                        n_r = int(info.shape[0])
                        for r0 in range(0, n_r, chunk_rows):
                            r1 = min(n_r, r0 + chunk_rows)
                            bf16_chunk = _read_dequant_rows(
                                parsed_shards,
                                tensor_loc,
                                dk,
                                r0,
                                r1,
                                device=device,
                                torch_mod=torch_mod,
                                src_quant_meta=src_quant_meta,
                            ).to(dtype=torch_mod.bfloat16)
                            out_fh.write(_cc.tensor_to_bytes(bf16_chunk))
                    else:
                        bf16_t = _read_dequant_nd_fp8_to_bf16(
                            parsed_shards, tensor_loc, dk, device=device, torch_mod=torch_mod
                        )
                        out_fh.write(_cc.tensor_to_bytes(bf16_t))

                for pk in passthrough_keys:
                    sidx, info = tensor_loc[pk]
                    _sp, fh, _st, _t, data_start = parsed_shards[sidx]
                    _cc._stream_copy_passthrough(  # noqa: SLF001
                        fh,
                        out_fh,
                        data_start,
                        info,
                        check_float_finite=(info.dtype in _cc.FLOAT_DTYPES),
                    )
                out_fh.flush()
                os.fsync(out_fh.fileno())

            _cc.atomic_publish(tmp_path, output_path, overwrite=overwrite)
            tmp_path = None
            report["verified_layers"] = len(verify_chosen)
            return report
        finally:
            if tmp_fd >= 0:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    finally:
        for _sp, fh, _st, _t, _ds in parsed_shards:
            try:
                fh.close()
            except OSError:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert CLIP/text encoder safetensors for QuantFunc Fast CLIP.")
    p.add_argument("-i", "--input", required=True, help="Input safetensors file or HuggingFace sharded directory.")
    p.add_argument("-o", "--output", default=None, help="Output single safetensors file path.")
    p.add_argument(
        "-f",
        "--format",
        dest="fmt",
        default=None,
        help="Target format: int8_convrot or a8w4.",
    )
    p.add_argument(
        "--quant-embed",
        choices=("none", "int8_per_row", "int8_h256"),
        default="none",
        help="Optional embedding table quantization mode.",
    )
    p.add_argument("--per-tensor-codebook", action="store_true", help="Fit per-tensor 16-entry codebook for a8w4.")
    p.add_argument("--chunk-rows", type=int, default=2048, help="Streaming row chunk size (multiple of 256).")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Execution device.")
    p.add_argument("--verify", action="store_true", help="Run sampled dequantization quality self-check.")
    p.add_argument("--inspect", action="store_true", help="Header-only inspection mode (no output written).")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing regular output file.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed for sampling checks.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) and exc.code != 0 else (0 if exc.code == 0 else 2)
    try:
        report = convert_clip_checkpoint(
            input_path=args.input,
            output_path=args.output,
            fmt=args.fmt,
            quant_embed=args.quant_embed,
            per_tensor_codebook=args.per_tensor_codebook,
            chunk_rows=args.chunk_rows,
            device_arg=args.device,
            verify=args.verify,
            inspect_only=args.inspect,
            overwrite=args.overwrite,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0
    except (ClipConvertError, _cc.ConvertError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
