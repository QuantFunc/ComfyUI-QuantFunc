"""Universal Fast CLIP (`QuantFuncFastCLIP`) text-encoder loader for ComfyUI."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import contextlib
import ctypes
import json
import math
import mmap
import os
import re
import threading
from types import SimpleNamespace
from typing import Any
import weakref

if __package__:
    from . import qf_capi as _qf_capi
    from . import qf_engine as _qfe
    from . import qf_file_hints as _qfh
    try:
        from . import qf_api_key as _qf_api_key
    except ImportError:
        _qf_api_key = getattr(_qfe, "_qf_api_key", None)
else:
    import qf_capi as _qf_capi
    import qf_engine as _qfe
    import qf_file_hints as _qfh
    try:
        import qf_api_key as _qf_api_key
    except ImportError:
        _qf_api_key = getattr(_qfe, "_qf_api_key", None)

_LOG = _qfe.logger(__name__)

_CLIP_TYPES = (
    "auto",
    "stable_diffusion",
    "stable_cascade",
    "sd3",
    "stable_audio",
    "mochi",
    "ltxv",
    "pixart",
    "cosmos",
    "lumina2",
    "wan",
    "hidream",
    "chroma",
    "ace",
    "omnigen2",
    "qwen_image",
    "hunyuan_image",
    "flux2",
    "ovis",
    "longcat_image",
    "cogvideox",
    "lens",
    "pixeldit",
    "ideogram4",
    "boogu",
    "krea2",
    "joyimage",
    "mage",
    "minimax",
    "yue2",
    "flux3",
    "moss_image",
    "fibo2",
    "pan2",
)

_ATTN_BACKEND_MODES = ("auto", "int8", "fp16", "int4")
_SPARSE_ATTN_MODES = ("off", "balanced", "fast")
_GRAPH_MODES = ("auto", "off", "on")
_DEVICE_MODES = ("default", "cpu")

_STANDARD_FP8_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2"})
_COMFY_EMULATED_NVFP4_FORMATS = frozenset({"nvfp4", "int8_tensorwise", "float8_e4m3fn", "float8_e5m2"})
_PACKED_LEGACY_SUFFIXES = (
    ".qweight",
    ".qweight_n64",
    ".wscales",
    ".wcscales",
    ".wtscale",
    ".weight_scale_2",
    ".weight_s_" + "rel",
    ".qzeros",
    ".g_idx",
    ".absmax",
    ".quant_map",
)
_TINY_STRING_TENSORS = frozenset({"tokenizer_json", "spiece_model", "tekken_model", "yue2_tokenizer_json"})
_TEXT_AUX_PREFIXES = (
    "text_embedding_projection.",
    "text_connector.",
    "model.text_connector.",
    "audio_projector.",
    "model.audio_projector.",
    "audio_model.",
    "model.audio_model.",
    "audio_tower.",
    "model.audio_tower.",
)
_EMBED_WEIGHT_PREFIXES = (
    "model.embed_tokens",
    "embed_tokens",
    "model.language_model.embed_tokens",
    "encoder.embed_tokens",
    "shared",
    "model.shared",
    "wte",
    "transformer.wte",
)
_EMBED_SCALE_SUFFIXES = (".weight_scale", ".scale_weight")
_VISION_AUX_PREFIXES = (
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
)
_WRAPPER_AUX_PREFIXES = _TEXT_AUX_PREFIXES + _VISION_AUX_PREFIXES
_VISION_CHILD_ATTRS = (
    "visual",
    "vision_model",
    "vision_tower",
    "merger",
    "deepstack_merger_list",
    "multi_modal_projector",
    "mm_projector",
)
_TEXT_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_NESTED_MODEL_AUX_PREFIXES = tuple(p for p in _WRAPPER_AUX_PREFIXES if p.startswith("model."))
_FP8_ST_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
_AUX_QUANT_DROP_SUFFIXES = (".comfy_quant", ".input_scale", ".scale_input", ".scaled_fp8")
_AUX_FP8_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".scale_weight", ".scale_inv", ".scale")
_STATS_JSON_BUF_BYTES = 2048


def _is_wrapper_aux_prefix(text: str) -> bool:
    return text.startswith(_WRAPPER_AUX_PREFIXES) or ".deepstack_merger_list." in text


def _is_wrapper_aux_key(key: str) -> bool:
    return _is_wrapper_aux_prefix(key) or key.endswith(".logit_scale") or key == "logit_scale"


def _is_text_aux_key(key: str) -> bool:
    return (_is_wrapper_aux_prefix(key) and key.startswith(_TEXT_AUX_PREFIXES)) or (
        key.endswith(".logit_scale") or key == "logit_scale"
    )


def _is_vision_aux_key(key: str) -> bool:
    return _is_wrapper_aux_prefix(key) and (key.startswith(_VISION_AUX_PREFIXES) or ".deepstack_merger_list." in key)


def _clip_limits() -> SimpleNamespace:
    return SimpleNamespace(
        max_vram_budget_mb=131072,
        vram_budget_step=256,
        mib_bytes=1024 * 1024,
        max_aux_tensor_bytes=2048 * 1024 * 1024,
        max_comfy_quant_bytes=int(_qfh._MAX_COMFY_QUANT_PAYLOAD_BYTES),  # noqa: SLF001
        max_header_bytes=int(_qfh._MAX_SAFETENSORS_HEADER_BYTES),  # noqa: SLF001
        hidden_small_shared=2560,
        hidden_mid_shared=4096,
        hidden_large=5120,
        hidden_gemma4_12b=3840,
        hidden_qwen25_7b=3584,
        qwen25_7b_kbias=512,
        llama3_8b_ff=14336,
        umt5_wi1_dim=10240,
        convrot_gs=256,
        a8w4_gs=16,
        gemma4_global_head_dim=512,
        gemma3_sliding_window=1024,
        gemma3_rope_theta_global=1000000.0,
        gemma3_rope_theta_sliding=10000.0,
        gemma3_rope_scale=8.0,
        qwen3_vl_rope_theta=5000000.0,
        mistral3_24b_rope_theta=1000000000.0,
        mistral3_full_num_layers=40,
        embed_cache_max_rows=2048,
        h256_inv_scale=0.0625,
        fp16_finite_max=65504.0,
    )


def _open_mmap_ro(fh: Any, file_size: int) -> Any:
    if int(file_size) <= 0:
        return None
    try:
        return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    except (AttributeError, OSError, ValueError):
        return None


def _infer_text_num_layers(tensors: Mapping[str, Any]) -> int:
    max_idx = -1
    for key in tensors:
        if (
            key.startswith(_VISION_AUX_PREFIXES)
            or ".vision_tower." in key
            or ".vision_model." in key
            or ".visual." in key
        ):
            continue
        match = _TEXT_LAYER_INDEX_RE.search(key)
        if match is not None:
            idx = int(match.group(1))
            if idx > max_idx:
                max_idx = idx
    return max_idx + 1 if max_idx >= 0 else 0


def _resolve_regular_clip_path(clip_path: str) -> str:
    try:
        real_path = os.path.realpath(clip_path)
    except OSError as exc:
        raise RuntimeError(f"QuantFuncFastCLIP: cannot resolve checkpoint path {clip_path!r}: {exc}") from exc
    if not os.path.isfile(real_path):
        raise RuntimeError(f"QuantFuncFastCLIP: checkpoint not found or broken symlink: {clip_path!r}")
    return real_path


def _open_regular_ro(path: str) -> tuple[Any, int]:
    try:
        return _qfh._open_regular_safetensors(path)  # noqa: SLF001
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"QuantFuncFastCLIP: cannot open checkpoint {path!r}: {exc}") from exc


def _infer_dims(tensors: dict[str, dict[str, Any]]) -> tuple[int, int]:
    hidden = 0
    for cand in (
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.language_model.layers.0.input_layernorm.weight",
    ):
        info = tensors.get(cand)
        if info and info["shape"]:
            hidden = int(info["shape"][0])
            break
    if hidden == 0:
        for emb_k in ("shared.weight", "model.embed_tokens.weight"):
            info = tensors.get(emb_k)
            if info and len(info["shape"]) == 2:
                hidden = int(info["shape"][1])
                break

    inter = 0
    for cand in (
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    ):
        info = tensors.get(cand)
        if info and info["shape"]:
            inter = int(info["shape"][0])
            break
    if inter == 0:
        info = tensors.get("model.layers.0.mlp.up_gate_proj.weight")
        if info and info["shape"]:
            inter = int(info["shape"][0]) // 2
    return hidden, inter


def _resolve_auto_clip_type(tensors: dict[str, dict[str, Any]]) -> str:
    lim = _clip_limits()
    hidden, inter = _infer_dims(tensors)
    has_visual = any(k.startswith(("visual.", "model.visual.", "vision_model.", "vision_tower.")) for k in tensors)
    has_deepstack = any("deepstack_merger_list" in k for k in tensors)
    has_linear_attn = (
        "model.language_model.layers.0.linear_attn.A_log" in tensors
        or "model.layers.0.linear_attn.A_log" in tensors
    )
    has_q_norm = (
        "model.layers.0.self_attn.q_norm.weight" in tensors
        or "model.language_model.layers.0.self_attn.q_norm.weight" in tensors
    )
    k_bias = tensors.get("model.layers.0.self_attn.k_proj.bias")
    k_bias_dim = int(k_bias["shape"][0]) if k_bias and k_bias["shape"] else 0

    if "shared.weight" in tensors and (
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in tensors
        or "encoder.block.23.layer.1.DenseReluDense.wi_1.weight" in tensors
    ):
        wi1 = tensors.get("encoder.block.23.layer.1.DenseReluDense.wi_1.weight")
        if (wi1 and wi1["shape"] and int(wi1["shape"][0]) == lim.umt5_wi1_dim) or (
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in tensors
            and hidden == lim.hidden_mid_shared
        ):
            return "wan"

    has_gemma_l47_qnorm = (
        "model.layers.47.self_attn.q_norm.weight" in tensors
        or "model.language_model.layers.47.self_attn.q_norm.weight" in tensors
    )
    has_gemma_post_ffn = (
        "model.layers.0.post_feedforward_layernorm.weight" in tensors
        or "model.language_model.layers.0.post_feedforward_layernorm.weight" in tensors
    )
    has_l5_vproj = (
        "model.layers.5.self_attn.v_proj.weight" in tensors
        or "model.language_model.layers.5.self_attn.v_proj.weight" in tensors
    )
    if has_gemma_l47_qnorm and (
        (
            not has_l5_vproj
            and ("text_embedding_projection.video_aggregate_embed.weight" in tensors or hidden == lim.hidden_gemma4_12b)
        )
        or (has_gemma_post_ffn and hidden == lim.hidden_gemma4_12b)
    ):
        return "ltxv"

    if hidden == lim.hidden_large and has_deepstack and not has_linear_attn:
        return "minimax"

    if hidden == lim.hidden_qwen25_7b and k_bias_dim == lim.qwen25_7b_kbias:
        return "qwen_image"

    if (
        ("model.layers.0.mlp.gate_proj.weight" in tensors or "model.layers.0.mlp.gate_up_proj.weight" in tensors)
        and not has_q_norm
        and k_bias_dim == 0
    ):
        if hidden == lim.hidden_mid_shared and inter == lim.llama3_8b_ff:
            return "hidream"
        if hidden == lim.hidden_large and not has_visual:
            return "flux2"

    if hidden == lim.hidden_small_shared:
        raise RuntimeError(
            "QuantFuncFastCLIP: type='auto' cannot disambiguate hidden_size=2560 shared across "
            "multiple encoder types (e.g. flux2, lumina2, flux3, fibo2, krea2); "
            "please select the exact 'type' explicitly."
        )
    if hidden == lim.hidden_mid_shared and has_visual:
        raise RuntimeError(
            "QuantFuncFastCLIP: type='auto' cannot disambiguate hidden_size=4096 vision-language checkpoints "
            "(e.g. qwen_image, ideogram4, joyimage); please select the exact 'type' explicitly."
        )
    if hidden == lim.hidden_mid_shared and has_q_norm:
        raise RuntimeError(
            "QuantFuncFastCLIP: type='auto' cannot disambiguate hidden_size=4096 encoder variants "
            "(e.g. flux2 vs generic encoder); please select the exact 'type' explicitly."
        )
    raise RuntimeError(
        "QuantFuncFastCLIP: type='auto' could not uniquely identify this checkpoint; "
        "please select the target 'type' explicitly on QuantFuncFastCLIP."
    )


def inspect_clip_checkpoint(clip_path: str, *, type_name: str = "auto") -> dict[str, Any]:
    """Perform bounded header-only inspection of a CLIP safetensors checkpoint."""
    lim = _clip_limits()
    real_path = _resolve_regular_clip_path(clip_path)
    fh, file_size = _open_regular_ro(real_path)
    try:
        try:
            tensors, metadata, data_start = _qfh.read_safetensors_header_entries(  # noqa: SLF001
                fh, file_size, path=real_path, max_bytes=lim.max_header_bytes
            )
        except ValueError as exc:
            raise RuntimeError(f"QuantFuncFastCLIP: {exc}") from exc

        quant_formats: set[str] = set()
        comfy_quant_entries: list[tuple[str, dict[str, Any]]] = []
        qmeta_layer_keys: set[str] = set()
        has_packed_legacy = False
        has_bare_int_linear = False
        cq_payload_cache: dict[bytes, tuple[str, dict[str, Any]]] = {}
        mm = _open_mmap_ro(fh, file_size)
        try:
            for name, info in tensors.items():
                if name.endswith(_PACKED_LEGACY_SUFFIXES):
                    has_packed_legacy = True
                if name.endswith(".comfy_quant"):
                    lo, hi = info["data_offsets"]
                    nbytes = hi - lo
                    if nbytes < 2 or nbytes > lim.max_comfy_quant_bytes or info["dtype"] not in ("U8", "I8"):
                        raise RuntimeError(f"QuantFuncFastCLIP: invalid .comfy_quant tensor {name!r}")
                    if lo < 0 or data_start + hi > file_size:
                        raise RuntimeError(f"QuantFuncFastCLIP: truncated .comfy_quant tensor {name!r}")
                    if mm is not None:
                        payload = mm[data_start + lo : data_start + hi]
                    else:
                        fh.seek(data_start + lo)
                        payload = fh.read(nbytes)
                    if len(payload) != nbytes:
                        raise RuntimeError(f"QuantFuncFastCLIP: truncated .comfy_quant tensor {name!r}")
                    cached = cq_payload_cache.get(payload)
                    if cached is not None:
                        fmt, cq = cached
                    else:
                        try:
                            cq = _qfh.strict_json_loads(payload.decode("utf-8"), context=name)
                        except Exception as exc:
                            raise RuntimeError(f"QuantFuncFastCLIP: invalid .comfy_quant JSON in {name!r}: {exc}") from exc
                        if not isinstance(cq, dict) or "format" not in cq:
                            raise RuntimeError(f"QuantFuncFastCLIP: missing 'format' in {name!r}")
                        fmt = str(cq["format"]).strip().lower()
                        cq_payload_cache[payload] = (fmt, cq)
                    quant_formats.add(fmt)
                    comfy_quant_entries.append((name, dict(cq)))
        finally:
            if mm is not None:
                mm.close()

        qmeta_raw = metadata.get("_quantization_metadata")
        if qmeta_raw is not None:
            if not isinstance(qmeta_raw, str):
                raise RuntimeError("QuantFuncFastCLIP: _quantization_metadata must be a JSON string")
            try:
                qmeta_obj = _qfh.strict_json_loads(qmeta_raw, context="_quantization_metadata")
            except Exception as exc:
                raise RuntimeError(f"QuantFuncFastCLIP: invalid _quantization_metadata: {exc}") from exc
            layers_map = qmeta_obj.get("layers") if isinstance(qmeta_obj, dict) else None
            if isinstance(layers_map, dict):
                for lname, lentry in layers_map.items():
                    if not isinstance(lentry, dict) or "format" not in lentry:
                        raise RuntimeError(f"QuantFuncFastCLIP: malformed quantization entry for {lname!r}")
                    qmeta_layer_keys.add(str(lname))
                    quant_formats.add(str(lentry["format"]).strip().lower())

        cq_prefixes = {n[: -len(".comfy_quant")] for n, _ in comfy_quant_entries}
        for name, info in tensors.items():
            if name.endswith(".weight") and info["dtype"] in ("I8", "U8", "I4", "U4"):
                base = name[: -len(".weight")]
                if base not in cq_prefixes and base not in qmeta_layer_keys and name not in qmeta_layer_keys:
                    has_bare_int_linear = True
                    break
    finally:
        fh.close()

    resolved_type = _resolve_auto_clip_type(tensors) if type_name == "auto" else str(type_name)
    is_standard_fp_or_fp8 = (
        (not quant_formats and not has_packed_legacy and not has_bare_int_linear)
        or (bool(quant_formats) and not has_packed_legacy and not has_bare_int_linear and quant_formats <= _STANDARD_FP8_FORMATS)
    )
    hidden, inter = _infer_dims(tensors)
    return {
        "real_path": real_path,
        "resolved_type": resolved_type,
        "tensors": tensors,
        "metadata": metadata,
        "data_start": data_start,
        "quant_formats": sorted(quant_formats),
        "comfy_quant_entries": comfy_quant_entries,
        "has_packed_legacy": has_packed_legacy,
        "has_bare_int_linear": has_bare_int_linear,
        "is_standard_fp_or_fp8": is_standard_fp_or_fp8,
        "hidden_size": hidden,
        "intermediate_size": inter,
    }


def _attn_backend_to_enum(attn_backend: str) -> int:
    mapping = {
        "auto": _qf_capi.QF_CLIP_ATTN_AUTO,
        "int8": _qf_capi.QF_CLIP_ATTN_INT8,
        "fp16": _qf_capi.QF_CLIP_ATTN_FP16,
        "int4": _qf_capi.QF_CLIP_ATTN_INT4,
    }
    if attn_backend not in mapping:
        raise ValueError(f"Invalid attention_backend {attn_backend!r}; expected one of {_ATTN_BACKEND_MODES}")
    return int(mapping[attn_backend])


def _sparse_mode_to_enum(sparse_attn: str) -> int:
    mapping = {
        "off": _qf_capi.QF_CLIP_SPARSE_OFF,
        "balanced": _qf_capi.QF_CLIP_SPARSE_BALANCED,
        "fast": _qf_capi.QF_CLIP_SPARSE_FAST,
    }
    if sparse_attn not in mapping:
        raise ValueError(f"Invalid sparse_attn {sparse_attn!r}; expected one of {_SPARSE_ATTN_MODES}")
    return int(mapping[sparse_attn])


def _graph_mode_to_enum(enable_cuda_graph: str) -> int:
    mapping = {"auto": 0, "off": 1, "on": 2}
    if enable_cuda_graph not in mapping:
        raise ValueError(f"Invalid enable_cuda_graph {enable_cuda_graph!r}; expected one of {_GRAPH_MODES}")
    return int(mapping[enable_cuda_graph])


def _has_q_norm(tensors: Mapping[str, Any]) -> bool:
    return (
        "model.layers.0.self_attn.q_norm.weight" in tensors
        or "model.language_model.layers.0.self_attn.q_norm.weight" in tensors
    )


def _has_post_ffn_norm(tensors: Mapping[str, Any]) -> bool:
    return (
        "model.layers.0.post_feedforward_layernorm.weight" in tensors
        or "model.language_model.layers.0.post_feedforward_layernorm.weight" in tensors
    )


def _has_l5_vproj(tensors: Mapping[str, Any]) -> bool:
    return (
        "model.layers.5.self_attn.v_proj.weight" in tensors
        or "model.language_model.layers.5.self_attn.v_proj.weight" in tensors
    )


def _has_gemma4_struct(tensors: Mapping[str, Any], lim: SimpleNamespace) -> bool:
    if any(k.endswith(".layer_scalar") for k in tensors):
        return True
    return any(
        k.endswith(".self_attn.q_norm.weight")
        and isinstance(info, Mapping)
        and bool(info.get("shape"))
        and int(info["shape"][0]) == lim.gemma4_global_head_dim
        for k, info in tensors.items()
    )


def _resolve_clip_arch_hint(type_name: str, tensors: Mapping[str, Any]) -> int:
    norm = str(type_name or "auto").strip().lower()
    if norm == "auto":
        return _qf_capi.QF_CLIP_ARCH_UNKNOWN
    lim = _clip_limits()
    has_q_norm = _has_q_norm(tensors)
    if norm in ("ltxv", "gemma4", "gemma3", "lumina2"):
        has_post_ffn = _has_post_ffn_norm(tensors)
        has_g4 = _has_gemma4_struct(tensors, lim)
        has_l5_v = _has_l5_vproj(tensors)
        if has_g4 or (not has_l5_v and (has_post_ffn or norm in ("ltxv", "gemma4"))):
            return _qf_capi.QF_CLIP_ARCH_GEMMA4
        if has_post_ffn and has_q_norm:
            return _qf_capi.QF_CLIP_ARCH_GEMMA3
        if norm == "gemma3":
            return _qf_capi.QF_CLIP_ARCH_GEMMA3
        if norm in ("ltxv", "gemma4"):
            return _qf_capi.QF_CLIP_ARCH_GEMMA4
        return _qf_capi.QF_CLIP_ARCH_UNKNOWN
    if norm == "flux2":
        return _qf_capi.QF_CLIP_ARCH_QWEN3 if has_q_norm else _qf_capi.QF_CLIP_ARCH_MISTRAL
    if norm in ("qwen_image", "longcat_image"):
        return _qf_capi.QF_CLIP_ARCH_QWEN3 if has_q_norm else _qf_capi.QF_CLIP_ARCH_QWEN25_VL
    direct = {
        "mistral": _qf_capi.QF_CLIP_ARCH_MISTRAL,
        "qwen3": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "z_image": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "flux3": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "fibo2": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "krea2": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "minimax": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "ideogram4": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "boogu": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "joyimage": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "mage": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "ovis": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "ace": _qf_capi.QF_CLIP_ARCH_QWEN3,
        "qwen2_vl": _qf_capi.QF_CLIP_ARCH_QWEN25_VL,
        "qwen25_vl": _qf_capi.QF_CLIP_ARCH_QWEN25_VL,
        "hunyuan_image": _qf_capi.QF_CLIP_ARCH_QWEN25_VL,
        "omnigen2": _qf_capi.QF_CLIP_ARCH_QWEN25_VL,
        "umt5": _qf_capi.QF_CLIP_ARCH_UMT5,
        "wan": _qf_capi.QF_CLIP_ARCH_UMT5,
        "llama": _qf_capi.QF_CLIP_ARCH_LLAMA,
        "hidream": _qf_capi.QF_CLIP_ARCH_LLAMA,
    }
    return int(direct.get(norm, _qf_capi.QF_CLIP_ARCH_UNKNOWN))


def _build_clip_config_json(
    resolved_type: str,
    tensors: Mapping[str, Any],
    arch_hint: int,
) -> bytes | None:
    del resolved_type
    lim = _clip_limits()
    hidden, _inter = _infer_dims(tensors)
    has_q_norm = _has_q_norm(tensors)
    has_post_ffn = _has_post_ffn_norm(tensors)
    has_visual = any(
        k.startswith(
            ("visual.", "model.visual.", "vision_model.", "model.vision_model.", "vision_tower.", "model.vision_tower.")
        )
        or "deepstack_merger_list" in k
        for k in tensors
    )
    has_qkv_bias = any(
        f"{pfx}{p}_proj.bias" in tensors
        for pfx in ("model.layers.0.self_attn.", "model.language_model.layers.0.self_attn.")
        for p in ("q", "k", "v")
    )

    is_gemma3 = arch_hint == _qf_capi.QF_CLIP_ARCH_GEMMA3 or (
        arch_hint == _qf_capi.QF_CLIP_ARCH_UNKNOWN
        and has_post_ffn
        and has_q_norm
        and not _has_gemma4_struct(tensors, lim)
        and _has_l5_vproj(tensors)
    )
    if is_gemma3:
        payload: dict[str, Any] = {
            "model_type": "gemma3",
            "rms_norm_add": True,
            "sliding_window": lim.gemma3_sliding_window,
            "rope_parameters": {
                "full_attention": {"rope_theta": lim.gemma3_rope_theta_global},
                "sliding_attention": {"rope_theta": lim.gemma3_rope_theta_sliding},
            },
            "rope_scaling": {"factor": lim.gemma3_rope_scale},
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    if arch_hint == _qf_capi.QF_CLIP_ARCH_GEMMA4 or has_post_ffn:
        return None

    if has_q_norm and has_visual and arch_hint in (_qf_capi.QF_CLIP_ARCH_UNKNOWN, _qf_capi.QF_CLIP_ARCH_QWEN3):
        return json.dumps({"rope_theta": lim.qwen3_vl_rope_theta}, separators=(",", ":")).encode("utf-8")

    if (
        (not has_q_norm)
        and (not has_qkv_bias)
        and hidden == lim.hidden_large
        and arch_hint in (_qf_capi.QF_CLIP_ARCH_UNKNOWN, _qf_capi.QF_CLIP_ARCH_MISTRAL)
    ):
        mistral_payload: dict[str, Any] = {
            "model_type": "mistral",
            "rope_theta": lim.mistral3_24b_rope_theta,
        }
        n_layers = _infer_text_num_layers(tensors)
        if 0 < n_layers < lim.mistral3_full_num_layers:
            mistral_payload["final_norm"] = False
        return json.dumps(mistral_payload, separators=(",", ":")).encode("utf-8")

    return None


def _build_clip_config(
    *,
    device_id: int,
    attn_backend: str,
    sparse_attn: str,
    vram_budget_mb: int,
    enable_cuda_graph: str,
    arch_hint: int = _qf_capi.QF_CLIP_ARCH_UNKNOWN,
    config_json_bytes: bytes | None = None,
) -> _qf_capi.QFClipConfig:
    cfg = _qf_capi.QFClipConfig()
    cfg.struct_size = ctypes.sizeof(_qf_capi.QFClipConfig)
    cfg.device_id = int(device_id)
    cfg.attn_mode = _attn_backend_to_enum(attn_backend)
    cfg.sparse_mode = _sparse_mode_to_enum(sparse_attn)
    cfg.vram_budget_mb = max(0, int(vram_budget_mb))
    cfg.graph_mode = _graph_mode_to_enum(enable_cuda_graph)
    cfg.arch_hint = int(arch_hint)
    cfg.flags = 0
    cfg._config_json_keepalive = config_json_bytes  # noqa: SLF001
    cfg.config_json_utf8 = config_json_bytes
    return cfg


def _try_resolve_clip_lib(explicit_lib: Any = None) -> Any:
    if explicit_lib is not None:
        _qfe._bind_optional_clip(explicit_lib)  # noqa: SLF001
        return explicit_lib
    try:
        lib = _qfe.load_lib()
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("QuantFuncFastCLIP: engine unavailable during optional load: %s", exc)
        return None
    if lib is not None:
        _qfe._bind_optional_clip(lib)  # noqa: SLF001
    return lib


def _qf_dtype_to_torch(qf_dtype: int, torch_mod: Any) -> Any:
    if qf_dtype == _qf_capi.QF_DTYPE_FP16:
        return torch_mod.float16
    if qf_dtype == _qf_capi.QF_DTYPE_BF16:
        return torch_mod.bfloat16
    if qf_dtype == _qf_capi.QF_DTYPE_FP32:
        return torch_mod.float32
    return torch_mod.bfloat16


def _safetensors_dtype_to_torch(dt: str, torch_mod: Any) -> Any:
    attr_map = {
        "BF16": "bfloat16",
        "F16": "float16",
        "F32": "float32",
        "F64": "float64",
        "I64": "int64",
        "I32": "int32",
        "I16": "int16",
        "U16": "uint16",
        "I8": "int8",
        "U8": "uint8",
        "BOOL": "bool",
        "F8_E4M3": "float8_e4m3fn",
        "F8_E5M2": "float8_e5m2",
    }
    attr = attr_map.get(dt)
    resolved = getattr(torch_mod, attr, None) if attr else None
    if resolved is None:
        raise RuntimeError(f"QuantFuncFastCLIP: unsupported safetensors dtype {dt!r}")
    return resolved


def _format_diag(lib: Any, prefix: str, status: int) -> str:
    detail = ""
    try:
        detail = str(_qfe.last_err(lib) or "").strip()
    except Exception:  # noqa: BLE001
        raw_fn = getattr(lib, "qf_last_error", None)
        if callable(raw_fn):
            try:
                raw = raw_fn()
                detail = raw.decode("utf-8", "replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw or "").strip()
            except Exception:  # noqa: BLE001
                detail = ""
    ak_mod = _qf_api_key if _qf_api_key is not None else getattr(_qfe, "_qf_api_key", None)
    redact_fn = getattr(ak_mod, "redact_api_keys", None)
    if callable(redact_fn) and detail:
        detail = str(redact_fn(detail)).strip()
    if detail and detail != "(none)":
        return f"{prefix} (status={status}): {detail}"
    return f"{prefix} (status={status})"


@_qfe.console_safe_methods
class _FastClipHandleHolder:
    """Owns native qf_clip_t handle lifecycle and executes validated C-API calls."""

    def __init__(
        self,
        *,
        lib: Any,
        clip_handle: Any,
        info: _qf_capi.QFClipInfo,
        device_id: int,
        unload_after_encode: bool,
    ) -> None:
        self.lib = lib
        self.clip_handle = clip_handle
        self.info = info
        self.device_id = int(device_id)
        self.unload_after_encode = bool(unload_after_encode)
        self._closed = False
        self._lock = threading.RLock()
        self._scratch_out_buf: Any = None
        self._scratch_out_key: tuple[Any, ...] | None = None
        self._scratch_pooled_buf: Any = None
        self._scratch_pooled_key: tuple[Any, ...] | None = None
        self._post_unload_cb: Any = None
        self._fin = weakref.finalize(self, _destroy_clip_handle, lib, clip_handle)

    def _clear_scratch(self) -> None:
        with self._lock:
            self._scratch_out_buf = None
            self._scratch_out_key = None
            self._scratch_pooled_buf = None
            self._scratch_pooled_key = None

    def resident_vram_bytes(self) -> int:
        if self._closed or self.clip_handle is None:
            return 0
        res_fn = getattr(self.lib, "qf_clip_resident_vram_bytes", None)
        if not callable(res_fn):
            return 0
        out_bytes = ctypes.c_uint64(0)
        st = int(res_fn(self.clip_handle, ctypes.byref(out_bytes)))
        if st != _qf_capi.QF_OK:
            return 0
        return int(out_bytes.value)

    def unload_vram(self) -> int:
        with self._lock:
            self._clear_scratch()
            if self._closed or self.clip_handle is None:
                return 0
            freed = ctypes.c_uint64(0)
            st = int(self.lib.qf_clip_unload_vram(self.clip_handle, ctypes.byref(freed)))
            if st != _qf_capi.QF_OK:
                raise RuntimeError(_format_diag(self.lib, "QuantFuncFastCLIP: qf_clip_unload_vram failed", st))
            return int(freed.value)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                self._clear_scratch()
                return
            self._closed = True
            self._clear_scratch()
            self._fin()
            self.clip_handle = None

    def encode(
        self,
        *,
        input_ids_host: Any | None = None,
        inputs_embeds_dev: Any | None = None,
        attention_mask_host: Any | None = None,
        position_ids_host: Any | None = None,
        visual_pos_mask_host: Any | None = None,
        deepstack_embeds_dev: list[Any] | None = None,
        intermediate_output: Any = None,
        final_layer_norm_intermediate: bool = True,
        return_pooled: bool = False,
        force_dense: bool = False,
        truncate_right_pad: bool = False,
        out_fp32: bool = False,
        execution_device: Any = None,
        out_dtype: Any = None,
        torch_mod: Any = None,
    ) -> tuple[Any, Any, Any]:
        if torch_mod is None:
            import torch as torch_mod  # noqa: PLC0415
        if self._closed or self.clip_handle is None:
            raise RuntimeError("QuantFuncFastCLIP: clip handle has already been destroyed")
        if (input_ids_host is None) == (inputs_embeds_dev is None):
            raise ValueError("QuantFuncFastCLIP: encode requires exactly one of input_ids_host or inputs_embeds_dev")

        requires_dev_ptrs = isinstance(self.lib, ctypes.CDLL) or bool(getattr(self.lib, "_qf_requires_device_ptrs", False))
        if execution_device is not None:
            run_dev = execution_device
            if requires_dev_ptrs:
                dev_idx = 0 if getattr(run_dev, "index", None) is None else int(run_dev.index)
                if getattr(run_dev, "type", None) != "cuda" or dev_idx != int(self.device_id):
                    raise ValueError(
                        f"QuantFuncFastCLIP: execution_device must target cuda:{self.device_id}, got {run_dev!r}"
                    )
        elif requires_dev_ptrs:
            if not torch_mod.cuda.is_available():
                raise RuntimeError("QuantFuncFastCLIP: CUDA device pointers required, but CUDA is unavailable")
            run_dev = torch_mod.device("cuda", self.device_id)
        else:
            run_dev = torch_mod.device("cpu")
        if getattr(run_dev, "type", None) == "cuda" and getattr(run_dev, "index", None) is None:
            norm_idx = (
                int(self.device_id)
                if requires_dev_ptrs
                else (
                    int(torch_mod.cuda.current_device())
                    if hasattr(torch_mod, "cuda") and callable(getattr(torch_mod.cuda, "current_device", None))
                    else 0
                )
            )
            run_dev = torch_mod.device("cuda", norm_idx)

        hidden_sz = int(self.info.hidden_size)
        num_layers = int(self.info.num_layers)
        if input_ids_host is not None:
            ids_cpu = input_ids_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if ids_cpu.ndim != 2 or int(ids_cpu.shape[0]) <= 0 or int(ids_cpu.shape[1]) <= 0:
                raise ValueError(f"QuantFuncFastCLIP: input_ids must be non-empty 2D [B, S], got {tuple(ids_cpu.shape)}")
            bsz, seq_len = int(ids_cpu.shape[0]), int(ids_cpu.shape[1])
            emb_dev = None
        else:
            act_dt = _qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
            emb_dev = inputs_embeds_dev.to(device=run_dev, dtype=act_dt).contiguous()
            if (
                emb_dev.ndim != 3
                or int(emb_dev.shape[0]) <= 0
                or int(emb_dev.shape[1]) <= 0
                or int(emb_dev.shape[2]) != hidden_sz
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: inputs_embeds must be [B, S, {hidden_sz}], got {tuple(emb_dev.shape)}"
                )
            bsz, seq_len = int(emb_dev.shape[0]), int(emb_dev.shape[1])
            ids_cpu = None
        flags = 0
        if final_layer_norm_intermediate:
            flags |= _qf_capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
        if out_fp32:
            flags |= _qf_capi.QF_CLIP_FLAG_OUTPUT_FP32
        if return_pooled:
            flags |= _qf_capi.QF_CLIP_FLAG_RETURN_POOLED
        if force_dense:
            flags |= _qf_capi.QF_CLIP_FLAG_FORCE_DENSE
        if truncate_right_pad:
            flags |= _qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD

        tap_layers: list[int] = []
        single_int_pre_norm = 0
        want_stack = False
        want_single_tap = False
        if isinstance(intermediate_output, list):
            tap_layers = [int(x) for x in intermediate_output]
            want_stack = True
        elif intermediate_output == "all":
            flags |= _qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK
            want_stack = True
        elif isinstance(intermediate_output, int) and not isinstance(intermediate_output, bool):
            idx = int(intermediate_output)
            if idx < 0:
                idx = num_layers + idx
            tap_layers = [idx]
            single_int_pre_norm = 1
            want_single_tap = True

        mask_cpu = None
        if attention_mask_host is not None:
            mask_cpu = attention_mask_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if mask_cpu.ndim not in (1, 2) or int(mask_cpu.numel()) < bsz * seq_len or (
                mask_cpu.ndim == 2 and tuple(int(d) for d in mask_cpu.shape) != (bsz, seq_len)
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: attention_mask must cover ({bsz}, {seq_len}), got {tuple(mask_cpu.shape)}"
                )

        pos_cpu = None
        if position_ids_host is not None:
            pos_cpu = position_ids_host.to(device="cpu", dtype=torch_mod.int32).contiguous()
            if pos_cpu.ndim == 3:
                if tuple(int(d) for d in pos_cpu.shape) != (3, bsz, seq_len):
                    raise ValueError(
                        f"QuantFuncFastCLIP: 3D position_ids must be (3, {bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
                flags |= _qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D
            elif pos_cpu.ndim == 2:
                if int(pos_cpu.shape[0]) != bsz or int(pos_cpu.shape[1]) < seq_len:
                    raise ValueError(
                        f"QuantFuncFastCLIP: position_ids must cover ({bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
            elif pos_cpu.ndim == 1:
                if bsz != 1 or int(pos_cpu.numel()) < seq_len:
                    raise ValueError(
                        f"QuantFuncFastCLIP: 1D position_ids must cover ({bsz}, {seq_len}), got {tuple(pos_cpu.shape)}"
                    )
            else:
                raise ValueError(f"QuantFuncFastCLIP: invalid position_ids ndim {pos_cpu.ndim}")

        vis_mask_cpu = None
        num_visual_tokens = 0
        if visual_pos_mask_host is not None:
            vis_mask_cpu = visual_pos_mask_host.to(device="cpu", dtype=torch_mod.uint8).contiguous()
            if vis_mask_cpu.ndim not in (1, 2) or int(vis_mask_cpu.numel()) < bsz * seq_len or (
                vis_mask_cpu.ndim == 2 and tuple(int(d) for d in vis_mask_cpu.shape) != (bsz, seq_len)
            ):
                raise ValueError(
                    f"QuantFuncFastCLIP: visual_pos_mask must cover ({bsz}, {seq_len}), got {tuple(vis_mask_cpu.shape)}"
                )
            num_visual_tokens = int((vis_mask_cpu != 0).sum().item())

        ds_tensors: list[Any] = []
        ds_ptr_arr = None
        if deepstack_embeds_dev:
            if vis_mask_cpu is None:
                raise ValueError("QuantFuncFastCLIP: deepstack_embeds requires visual_pos_mask")
            act_dt = _qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
            ds_tensors = [t.to(device=run_dev, dtype=act_dt).contiguous() for t in deepstack_embeds_dev]
            for dt_t in ds_tensors:
                if dt_t.ndim != 2 or int(dt_t.shape[0]) != num_visual_tokens or int(dt_t.shape[1]) != hidden_sz:
                    raise ValueError(
                        f"QuantFuncFastCLIP: deepstack tensor must be ({num_visual_tokens}, {hidden_sz}), got {tuple(dt_t.shape)}"
                    )
            ds_ptr_arr = (ctypes.c_void_p * len(ds_tensors))(*[int(t.data_ptr()) for t in ds_tensors])

        tap_arr = (ctypes.c_int32 * len(tap_layers))(*tap_layers) if tap_layers else None

        buf_dtype = torch_mod.float32 if out_fp32 else _qf_dtype_to_torch(int(self.info.act_dtype), torch_mod)
        if flags & _qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK:
            out_shape: tuple[int, ...] = (bsz, num_layers + 1, seq_len, hidden_sz)
        elif tap_layers:
            out_shape = (bsz, len(tap_layers), seq_len, hidden_sz)
        else:
            out_shape = (bsz, seq_len, hidden_sz)

        with self._lock:
            out_key = (out_shape, buf_dtype, str(run_dev))
            if (
                self._scratch_out_buf is None
                or self._scratch_out_key != out_key
                or getattr(self._scratch_out_buf, "device", None) != run_dev
            ):
                with _non_inference_ctx(torch_mod):
                    self._scratch_out_buf = torch_mod.empty(out_shape, dtype=buf_dtype, device=run_dev)
                self._scratch_out_key = out_key
            out_buf = self._scratch_out_buf

            pooled_buf = None
            if return_pooled:
                pooled_shape = (bsz, hidden_sz)
                pooled_key = (pooled_shape, buf_dtype, str(run_dev))
                if (
                    self._scratch_pooled_buf is None
                    or self._scratch_pooled_key != pooled_key
                    or getattr(self._scratch_pooled_buf, "device", None) != run_dev
                ):
                    with _non_inference_ctx(torch_mod):
                        self._scratch_pooled_buf = torch_mod.empty(pooled_shape, dtype=buf_dtype, device=run_dev)
                    self._scratch_pooled_key = pooled_key
                pooled_buf = self._scratch_pooled_buf

            ep = _qf_capi.QFClipEncodeParams()
            ep.struct_size = ctypes.sizeof(_qf_capi.QFClipEncodeParams)
            ep.flags = int(flags)
            ep.batch_size = int(bsz)
            ep.seq_len = int(seq_len)
            ep.input_ids_host = (
                ctypes.cast(int(ids_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32)) if ids_cpu is not None else None
            )
            ep.inputs_embeds_dev = int(emb_dev.data_ptr()) if emb_dev is not None else None
            ep.inputs_embeds_dtype = int(self.info.act_dtype) if emb_dev is not None else 0
            ep.attention_mask_host = (
                ctypes.cast(int(mask_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32)) if mask_cpu is not None else None
            )
            ep.position_ids_host = (
                ctypes.cast(int(pos_cpu.data_ptr()), ctypes.POINTER(ctypes.c_int32)) if pos_cpu is not None else None
            )
            ep.visual_pos_mask_host = (
                ctypes.cast(int(vis_mask_cpu.data_ptr()), ctypes.POINTER(ctypes.c_uint8))
                if vis_mask_cpu is not None
                else None
            )
            ep.deepstack_embeds_dev = ds_ptr_arr
            ep.num_deepstack = len(ds_tensors)
            ep.num_visual_tokens = int(num_visual_tokens)
            ep.tap_layers_host = tap_arr
            ep.num_taps = len(tap_layers)
            ep.single_int_pre_norm = int(single_int_pre_norm)
            ep.out_hidden_dev = int(out_buf.data_ptr())
            ep.out_hidden_bytes = int(out_buf.numel()) * int(out_buf.element_size())
            ep.out_pooled_dev = int(pooled_buf.data_ptr()) if pooled_buf is not None else None
            ep.out_pooled_bytes = (
                int(pooled_buf.numel()) * int(pooled_buf.element_size()) if pooled_buf is not None else 0
            )
            stream_ptr = 0
            if getattr(run_dev, "type", None) == "cuda":
                raw_stream = int(torch_mod.cuda.current_stream(run_dev).cuda_stream)
                stream_ptr = raw_stream if raw_stream != 0 else 1
            ep.stream_native = stream_ptr or None

            all_pad = bool(
                truncate_right_pad
                and mask_cpu is not None
                and int((mask_cpu != 0).sum().item()) == 0
            )
            s_eff = seq_len
            try:
                st = int(self.lib.qf_clip_encode(self.clip_handle, ctypes.byref(ep)))
                if st == _qf_capi.QF_ERR_AUTH:
                    raise RuntimeError(
                        _qfe._format_license_auth_error(  # noqa: SLF001
                            _qfe.last_err(self.lib),
                            f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                            emit_event=True,
                        )
                    )
                if st != _qf_capi.QF_OK:
                    raise RuntimeError(_format_diag(self.lib, "QuantFuncFastCLIP: qf_clip_encode failed", st))
                if truncate_right_pad and mask_cpu is not None and not all_pad:
                    stats_fn = getattr(self.lib, "qf_clip_get_stats", None)
                    if callable(stats_fn):
                        stats_buf = ctypes.create_string_buffer(_STATS_JSON_BUF_BYTES)
                        out_len = ctypes.c_size_t(0)
                        st_s = int(
                            stats_fn(
                                self.clip_handle,
                                stats_buf,
                                ctypes.c_size_t(_STATS_JSON_BUF_BYTES),
                                ctypes.byref(out_len),
                            )
                        )
                        if st_s == _qf_capi.QF_OK and int(out_len.value) > 1:
                            n_written = min(int(out_len.value), _STATS_JSON_BUF_BYTES)
                            raw_json = stats_buf.raw[:n_written].split(b"\x00", 1)[0]
                            if raw_json:
                                stats_obj = json.loads(raw_json.decode("utf-8"))
                                val_s = stats_obj.get("effective_seq_len")
                                if isinstance(val_s, int) and not isinstance(val_s, bool) and 0 < val_s <= seq_len:
                                    s_eff = int(val_s)
            finally:
                if self.unload_after_encode:
                    try:
                        self.unload_vram()
                    except Exception as exc:  # noqa: BLE001
                        _LOG.warning("QuantFuncFastCLIP: unload_vram after encode failed: %s", exc)
                    post_cb = getattr(self, "_post_unload_cb", None)
                    if callable(post_cb):
                        try:
                            post_cb()
                        except Exception as exc:  # noqa: BLE001
                            _LOG.warning("QuantFuncFastCLIP: aux offload after encode failed: %s", exc)

            target_dt = out_dtype if out_dtype is not None else torch_mod.float32
            if all_pad:
                res_out = torch_mod.zeros(out_shape, dtype=target_dt, device=run_dev)
                res_pooled = (
                    torch_mod.zeros(pooled_buf.shape, dtype=target_dt, device=run_dev)
                    if pooled_buf is not None
                    else None
                )
            else:
                if 0 < s_eff < seq_len:
                    if out_buf.ndim == 4:
                        num_taps_out = int(out_buf.shape[1])
                        valid_flat_elems = bsz * num_taps_out * s_eff * hidden_sz
                        valid_slice = (
                            out_buf.view(-1)[:valid_flat_elems]
                            .view(bsz, num_taps_out, s_eff, hidden_sz)
                            .to(dtype=target_dt)
                        )
                        res_out = torch_mod.zeros(out_shape, dtype=target_dt, device=run_dev)
                        res_out[:, :, :s_eff, :] = valid_slice
                    else:
                        valid_flat_elems = bsz * s_eff * hidden_sz
                        valid_slice = (
                            out_buf.view(-1)[:valid_flat_elems]
                            .view(bsz, s_eff, hidden_sz)
                            .to(dtype=target_dt)
                        )
                        res_out = torch_mod.zeros(out_shape, dtype=target_dt, device=run_dev)
                        res_out[:, :s_eff, :] = valid_slice
                else:
                    res_out = out_buf.to(dtype=target_dt)
                    if int(res_out.data_ptr()) == int(out_buf.data_ptr()):
                        res_out = res_out.clone()
                res_pooled = None
                if pooled_buf is not None:
                    res_pooled = pooled_buf.to(dtype=target_dt)
                    if int(res_pooled.data_ptr()) == int(pooled_buf.data_ptr()):
                        res_pooled = res_pooled.clone()

        if want_stack:
            return res_out[:, -1, :, :] if out_buf.ndim == 4 else res_out, res_out, res_pooled
        if want_single_tap:
            tapped = res_out[:, 0, :, :] if res_out.ndim == 4 else res_out
            return tapped, tapped, res_pooled
        return res_out, None, res_pooled


def _destroy_clip_handle(lib: Any, clip_handle: Any) -> None:
    if lib is None or clip_handle is None:
        return
    destroy_fn = getattr(lib, "qf_clip_destroy", None)
    if callable(destroy_fn):
        try:
            destroy_fn(clip_handle)
        except Exception:  # noqa: BLE001
            pass


def _find_fp8_aux_scale_key(w_key: str, tensors: Mapping[str, Any]) -> str | None:
    base = w_key[: -len(".weight")] if w_key.endswith(".weight") else w_key
    for sfx in _AUX_FP8_SCALE_SUFFIXES:
        cand = f"{base}{sfx}"
        if cand in tensors:
            return cand
    return None


def _read_single_st_tensor(
    fh: Any,
    data_start: int,
    info: Mapping[str, Any],
    key: str,
    torch_mod: Any,
    *,
    mm: Any = None,
    file_size: int | None = None,
) -> Any:
    lo, hi = info["data_offsets"]
    nbytes = int(hi) - int(lo)
    if nbytes < 0:
        raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
    start = int(data_start) + int(lo)
    end = start + nbytes
    if file_size is not None and (int(lo) < 0 or end > int(file_size)):
        raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
    dt = _safetensors_dtype_to_torch(info["dtype"], torch_mod)
    shape = tuple(info["shape"])
    if nbytes == 0:
        return torch_mod.empty(shape, dtype=dt)
    if hasattr(torch_mod, "uint8") and hasattr(torch_mod, "empty"):
        raw_u8 = torch_mod.empty((nbytes,), dtype=torch_mod.uint8)
        if hasattr(raw_u8, "numpy"):
            if mm is not None:
                mm_mv = memoryview(mm)
                src_mv = None
                dst_mv = None
                try:
                    src_mv = mm_mv[start:end]
                    if len(src_mv) != nbytes:
                        raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
                    dst_mv = memoryview(raw_u8.numpy())
                    dst_mv[:] = src_mv
                finally:
                    if dst_mv is not None:
                        dst_mv.release()
                    if src_mv is not None:
                        src_mv.release()
                    mm_mv.release()
                return raw_u8.view(dt).reshape(shape)
            if hasattr(fh, "readinto"):
                fh.seek(start)
                dst_mv = memoryview(raw_u8.numpy())
                try:
                    got = fh.readinto(dst_mv)
                finally:
                    dst_mv.release()
                if got is None or int(got) != nbytes:
                    raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
                return raw_u8.view(dt).reshape(shape)
    fh.seek(start)
    raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise RuntimeError(f"QuantFuncFastCLIP: truncated auxiliary tensor {key!r}")
    buf = bytearray(raw)
    return torch_mod.frombuffer(buf, dtype=dt).clone().reshape(shape)


def _dequant_fp8_aux_to_bf16(w_fp8: Any, scale_t: Any | None, torch_mod: Any) -> Any:
    w_f32 = w_fp8.float()
    if scale_t is not None:
        s_f32 = scale_t.float()
        if int(s_f32.numel()) == 1:
            s_view = s_f32.reshape(())
        elif s_f32.ndim == 1 and w_f32.ndim >= 1 and int(s_f32.shape[0]) == int(w_f32.shape[0]):
            s_view = s_f32.reshape((int(w_f32.shape[0]),) + (1,) * (w_f32.ndim - 1))
        elif (
            w_f32.ndim == 2
            and s_f32.ndim == 2
            and int(w_f32.shape[0]) % max(1, int(s_f32.shape[0])) == 0
            and int(w_f32.shape[1]) % max(1, int(s_f32.shape[1])) == 0
            and tuple(int(d) for d in s_f32.shape) != tuple(int(d) for d in w_f32.shape)
        ):
            s_view = s_f32.repeat_interleave(int(w_f32.shape[0]) // int(s_f32.shape[0]), dim=0).repeat_interleave(
                int(w_f32.shape[1]) // int(s_f32.shape[1]), dim=1
            )
        else:
            s_view = s_f32
        w_f32 = w_f32 * s_view
    return w_f32.to(dtype=torch_mod.bfloat16)


def _matches_aux_filter(key: str, *, include_text: bool, include_vision: bool) -> bool:
    if include_text and include_vision:
        return _is_wrapper_aux_key(key)
    if include_text:
        return _is_text_aux_key(key)
    if include_vision:
        return _is_vision_aux_key(key)
    return False


def _read_small_aux_tensors(
    real_path: str,
    hdr_info: dict[str, Any],
    torch_mod: Any,
    *,
    include_text: bool = True,
    include_vision: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    lim = _clip_limits()
    tensors = hdr_info["tensors"]
    data_start = int(hdr_info["data_start"])
    metadata = dict(hdr_info["metadata"])
    tokenizer_data: dict[str, Any] = (
        {k: v for k, v in metadata.items() if k.endswith("_tokenizer_json") and isinstance(v, str)}
        if include_text
        else {}
    )
    fp8_aux_scales: dict[str, str] = {}
    skip_aux_keys: set[str] = set()
    to_read: list[tuple[str, Mapping[str, Any], bool]] = []
    for k, info in tensors.items():
        if k == "scaled_fp8" or k.endswith(_AUX_QUANT_DROP_SUFFIXES):
            skip_aux_keys.add(k)
            continue
        if _is_wrapper_aux_key(k) and info["dtype"] in _FP8_ST_DTYPES:
            sc_k = _find_fp8_aux_scale_key(k, tensors)
            if sc_k is not None:
                fp8_aux_scales[k] = sc_k
                skip_aux_keys.add(sc_k)

    for k, info in tensors.items():
        is_tok = include_text and (k in _TINY_STRING_TENSORS or k.endswith("_tokenizer_json"))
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

    fh, file_size = _open_regular_ro(real_path)
    mm = _open_mmap_ro(fh, file_size)
    try:
        with _non_inference_ctx(torch_mod):
            for k, info, is_tok in to_read:
                t = _read_single_st_tensor(fh, data_start, info, k, torch_mod, mm=mm, file_size=file_size)
                if is_tok:
                    tokenizer_data[k] = t
                else:
                    if info["dtype"] in _FP8_ST_DTYPES:
                        sc_t = None
                        sc_k = fp8_aux_scales.get(k)
                        if sc_k is not None:
                            sc_info = tensors[sc_k]
                            sc_lo, sc_hi = sc_info["data_offsets"]
                            sc_bytes = int(sc_hi) - int(sc_lo)
                            if 0 <= sc_bytes <= lim.max_aux_tensor_bytes:
                                sc_t = _read_single_st_tensor(
                                    fh, data_start, sc_info, sc_k, torch_mod, mm=mm, file_size=file_size
                                )
                        t = _dequant_fp8_aux_to_bf16(t, sc_t, torch_mod)
                    aux_sd[k] = t
    finally:
        if mm is not None:
            mm.close()
        fh.close()
    return tokenizer_data, aux_sd


def _safe_tensor_version(t: Any) -> int | None:
    is_inf = getattr(t, "is_inference", None)
    if callable(is_inf) and bool(is_inf()):
        return None
    return int(t._version)  # noqa: SLF001


def _find_embed_prefix(tensors: Mapping[str, Any]) -> str | None:
    for pfx in _EMBED_WEIGHT_PREFIXES:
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


def _non_inference_ctx(torch_mod: Any) -> contextlib.ExitStack:
    stack = contextlib.ExitStack()
    inf_fn = getattr(torch_mod, "inference_mode", None)
    if callable(inf_fn):
        stack.enter_context(inf_fn(False))
    ng_fn = getattr(torch_mod, "no_grad", None)
    if callable(ng_fn):
        stack.enter_context(ng_fn())
    return stack


def _apply_regular_diamond_h256_f32(x: Any, torch_mod: Any) -> Any:
    """Inverse 4-stage Radix-4 H_256 transform matching the native host embedding table."""
    lim = _clip_limits()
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
        lim = _clip_limits()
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

        fh, file_size = _open_regular_ro(real_path)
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
            for sfx in _EMBED_SCALE_SUFFIXES:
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
                    with _non_inference_ctx(torch_mod):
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

    @classmethod
    def try_create(
        cls,
        *,
        real_path: str | None,
        hdr_info: Mapping[str, Any] | None,
        holder: _FastClipHandleHolder,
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
        fh, _file_size = _open_regular_ro(self._real_path)
        try:
            use_readinto = hasattr(raw_u8, "numpy") and hasattr(fh, "readinto")
            for i, tid in enumerate(tids):
                off = self._weight_abs_offset + tid * self._weight_row_bytes
                fh.seek(off)
                if use_readinto:
                    mv = memoryview(raw_u8[i].numpy())
                    try:
                        got = fh.readinto(mv)
                    finally:
                        mv.release()
                    if got is None or int(got) != self._weight_row_bytes:
                        raise RuntimeError(f"QuantFuncFastCLIP: truncated embedding row tid={tid}")
                else:
                    chunk = fh.read(self._weight_row_bytes)
                    if len(chunk) != self._weight_row_bytes:
                        raise RuntimeError(f"QuantFuncFastCLIP: truncated embedding row tid={tid}")
                    raw_u8[i].copy_(torch_mod.frombuffer(bytearray(chunk), dtype=torch_mod.uint8))

            if sc_u8 is not None:
                use_sc_readinto = hasattr(sc_u8, "numpy") and hasattr(fh, "readinto")
                for i, tid in enumerate(tids):
                    sc_off = self._scale_abs_offset + tid * self._scale_elem_bytes
                    fh.seek(sc_off)
                    if use_sc_readinto:
                        mv = memoryview(sc_u8[i].numpy())
                        try:
                            got = fh.readinto(mv)
                        finally:
                            mv.release()
                        if got is None or int(got) != self._scale_elem_bytes:
                            raise RuntimeError(f"QuantFuncFastCLIP: truncated embedding scale row tid={tid}")
                    else:
                        chunk = fh.read(self._scale_elem_bytes)
                        if len(chunk) != self._scale_elem_bytes:
                            raise RuntimeError(f"QuantFuncFastCLIP: truncated embedding scale row tid={tid}")
                        sc_u8[i].copy_(torch_mod.frombuffer(bytearray(chunk), dtype=torch_mod.uint8))
        finally:
            fh.close()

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
        with _non_inference_ctx(torch_mod):
            if ids_cpu.ndim != 2:
                raise ValueError(f"QuantFuncFastCLIP: embedding lookup expects 2D input_ids, got {tuple(ids_cpu.shape)}")
            bsz, seq_len = int(ids_cpu.shape[0]), int(ids_cpu.shape[1])
            if bsz == 0 or seq_len == 0:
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
        elif k.startswith(_NESTED_MODEL_AUX_PREFIXES) or (k.startswith("model.") and ".deepstack_merger_list." in k):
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
    with _non_inference_ctx(torch_mod):
        for tr_mod in orig_trs:
            tr_mod.load_state_dict(norm_aux, strict=False, assign=True)
        cond_stage_model.load_state_dict(cond_aux, strict=False, assign=True)


def _materialize_remaining_meta_params(
    root_mod: Any,
    torch_mod: Any,
    *,
    skip_mod_ids: set[int] | None = None,
) -> None:
    with _non_inference_ctx(torch_mod):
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


def _attach_fast_clip_adapters(
    clip: Any,
    holder: _FastClipHandleHolder,
    aux_sd: dict[str, Any],
    torch_mod: Any,
    *,
    real_path: str | None = None,
    hdr_info: dict[str, Any] | None = None,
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
        for v_attr in _VISION_CHILD_ATTRS:
            v_mod = getattr(host_mod, v_attr, None)
            if isinstance(v_mod, nn.Module) and id(v_mod) not in seen_vr:
                seen_vr.add(id(v_mod))
                vision_roots.append(v_mod)
    already_has_vis = any(_is_vision_aux_key(k) for k in aux_sd)
    has_vis_in_ckpt = (
        bool(real_path)
        and isinstance(hdr_info, Mapping)
        and any(_is_vision_aux_key(k) for k in hdr_info.get("tensors", ()))
    )
    has_deferred_vision = bool(has_vis_in_ckpt and not already_has_vis)
    deferred_vision_mod_ids: set[int] = (
        {id(m) for root in vision_roots for m in root.modules()} if has_deferred_vision else set()
    )
    vision_state: dict[str, Any] = {"loaded": not has_deferred_vision, "lock": threading.Lock()}

    def _load_deferred_vision() -> None:
        if vision_state["loaded"]:
            return
        with vision_state["lock"]:
            if vision_state["loaded"]:
                return
            with _non_inference_ctx(torch_mod):
                if real_path and isinstance(hdr_info, dict):
                    _tok_unused, vis_sd = _read_small_aux_tensors(
                        real_path,
                        hdr_info,
                        torch_mod,
                        include_text=False,
                        include_vision=True,
                    )
                    if vis_sd:
                        _assign_aux_state_dicts(orig_trs, clip.cond_stage_model, vis_sd, torch_mod)
                for v_root in vision_roots:
                    _materialize_remaining_meta_params(v_root, torch_mod)
            vision_state["loaded"] = True

    def _offload_aux_modules(offload_dev: Any = None) -> None:
        dst_dev = offload_dev if offload_dev is not None else torch_mod.device("cpu")
        if isinstance(dst_dev, str):
            dst_dev = torch_mod.device(dst_dev)
        with _non_inference_ctx(torch_mod):
            if vision_state["loaded"]:
                for v_root in vision_roots:
                    if any(
                        getattr(t, "device", None) != dst_dev
                        for t in (*v_root.parameters(), *v_root.buffers())
                        if t is not None
                    ):
                        v_root.to(dst_dev)
            for proxy_obj in proxies:
                tc_mod = getattr(proxy_obj, "text_connector", None)
                if tc_mod is not None and any(
                    getattr(t, "device", None) != dst_dev
                    for t in (*tc_mod.parameters(), *tc_mod.buffers())
                    if t is not None
                ):
                    tc_mod.to(dst_dev)

    if has_deferred_vision:
        for v_root in vision_roots:
            if hasattr(v_root, "register_forward_pre_hook"):
                v_root.register_forward_pre_hook(lambda _mod, _args: _load_deferred_vision())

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
            self._alloc_records: list[Any] = []
            with _non_inference_ctx(torch_mod):
                self.weight = nn.Parameter(
                    torch_mod.empty((1,), dtype=torch_mod.float32, device="cpu"),
                    requires_grad=False,
                )

        def forward(self, input_ids: Any, out_dtype: Any = None) -> Any:
            in_inf_mode = bool(
                callable(getattr(torch_mod, "is_inference_mode_enabled", None))
                and torch_mod.is_inference_mode_enabled()
            )
            with _non_inference_ctx(torch_mod):
                ids_cpu = input_ids.detach().to(device="cpu", dtype=torch_mod.int32).contiguous()
                dt = out_dtype if out_dtype is not None else torch_mod.float32
                if self._row_reader is not None:
                    out = self._row_reader.lookup(
                        ids_cpu,
                        out_dtype=dt,
                        device=input_ids.device,
                        torch_mod=torch_mod,
                    )
                    has_real = True
                else:
                    out = torch_mod.zeros(
                        (int(input_ids.shape[0]), int(input_ids.shape[1]), self.hidden_size),
                        dtype=dt,
                        device=input_ids.device,
                    )
                    has_real = False
                self._alloc_records.append(
                    SimpleNamespace(
                        ids=ids_cpu,
                        tensor=out,
                        version=_safe_tensor_version(out),
                        has_real_embeds=bool(has_real),
                        in_inference_mode=in_inf_mode,
                    )
                )
                return out

    for sub in _find_clip_submodules(clip.cond_stage_model):
        orig_tr = sub.transformer
        embed_shim = _FastClipEmbedShim(int(holder.info.hidden_size), row_reader)
        orig_forward = orig_tr.forward

        @_qfe.console_safe_methods
        class _FastClipTransformerProxy(nn.Module):
            def __init__(self, wrapped: Any, shim: _FastClipEmbedShim, hld: _FastClipHandleHolder) -> None:
                super().__init__()
                # Store wrapped transformer in a tuple so nn.Module does not register meta backbone layers in _modules.
                self._wrapped_box = (wrapped,)
                self._shim = shim
                self._holder = hld
                self._patcher_ref: Any = None
                self.num_layers = int(getattr(wrapped, "num_layers", int(hld.info.num_layers)))
                self.dtype = getattr(wrapped, "dtype", _qf_dtype_to_torch(int(hld.info.act_dtype), torch_mod))
                for attr in ("preprocess_embed", "build_image_inputs"):
                    raw_fn = getattr(wrapped, attr, None)
                    if callable(raw_fn):
                        def _make_mm_guard(fn: Any = raw_fn, attr_name: str = attr) -> Any:
                            def _guarded(*args: Any, **kwargs: Any) -> Any:
                                _load_deferred_vision()
                                if attr_name == "preprocess_embed":
                                    target_dev = kwargs.get("device")
                                    if target_dev is None and len(args) >= 2:
                                        target_dev = args[1]
                                    if isinstance(target_dev, str):
                                        target_dev = torch_mod.device(target_dev)
                                    if getattr(target_dev, "type", None) == "cuda":
                                        if (
                                            getattr(target_dev, "index", None) is None
                                            and hasattr(torch_mod, "cuda")
                                            and callable(getattr(torch_mod.cuda, "current_device", None))
                                        ):
                                            target_dev = torch_mod.device("cuda", int(torch_mod.cuda.current_device()))
                                        with _non_inference_ctx(torch_mod):
                                            for v_root in vision_roots:
                                                first_vp = next(v_root.parameters(), None)
                                                if first_vp is not None and getattr(first_vp, "device", None) != target_dev:
                                                    v_root.to(target_dev)
                                return fn(*args, **kwargs)
                            return _guarded
                        setattr(self, attr, _make_mm_guard())
                for mod_attr in ("text_connector", *_VISION_CHILD_ATTRS, "audio_projector", "audio_model", "audio_tower"):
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
                if has_images:
                    _load_deferred_vision()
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

                            pos_ids = qwen2vl_mrope_position_ids(embeds_info, int(embeds.shape[1]), embeds.device)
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

                recs = self._shim._alloc_records
                self._shim._alloc_records = []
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

                        def _pristine_rec_ref(r: Any) -> Any:
                            if getattr(r, "has_real_embeds", False) and self._shim._row_reader is not None:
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
                        is_single_exact = len(recs) == 1 and embeds is recs[0].tensor
                        is_derived_batch = (
                            bool(recs)
                            and embeds.ndim == 3
                            and int(embeds.shape[2]) == hidden_sz
                            and sum(int(r.ids.shape[0]) for r in recs) == int(embeds.shape[0])
                            and all(int(r.ids.shape[1]) == int(embeds.shape[1]) for r in recs)
                        )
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
                            return orig_forward(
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
                        return orig_forward(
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

                mask_cpu_arg = None
                is_left_padded = bool(getattr(sub, "pad_left", False)) or getattr(sub, "padding_side", None) == "left"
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
                use_truncate_right_pad = bool(
                    getattr(sub, "zero_out_masked", False) is True
                    and emb_dev is None
                    and deepstack is None
                    and not has_images
                    and vis_mask is None
                    and not is_left_padded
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
                        execution_device=getattr(sub, "execution_device", None),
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
                        with _non_inference_ctx(torch_mod):
                            tc.to(inter_h.device)
                    try:
                        inter_h = tc(inter_h)
                    finally:
                        if self._holder.unload_after_encode:
                            _offload_aux_modules()
                if pooled_h is not None:
                    return out_h, inter_h, pooled_h
                return out_h, inter_h

        proxy_mod = _FastClipTransformerProxy(orig_tr, embed_shim, holder)
        sub.transformer = proxy_mod
        proxies.append(proxy_mod)

    _assign_aux_state_dicts(orig_trs, clip.cond_stage_model, aux_sd, torch_mod)
    _materialize_remaining_meta_params(
        clip.cond_stage_model,
        torch_mod,
        skip_mod_ids=deferred_vision_mod_ids if deferred_vision_mod_ids else None,
    )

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
            fast_holder: _FastClipHandleHolder | None = None,
        ) -> None:
            super().__init__(
                model,
                load_device=load_device,
                offload_device=offload_device,
                size=size,
                weight_inplace_update=weight_inplace_update,
                fast_disk=fast_disk,
            )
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

        def model_size(self) -> int:
            if getattr(self, "_accounting_register_in_flight", False):
                return 0
            res = self._native_vram_bytes()
            if res > 0:
                return res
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

        def partially_unload(self, device_to: Any, memory_to_free: int = 0, force_patch_weights: bool = False) -> int:
            del memory_to_free, force_patch_weights
            hld = getattr(self, "_qf_clip_holder", None)
            freed = int(hld.unload_vram()) if hld is not None else 0
            _offload_aux_modules(device_to if device_to is not None else self.offload_device)
            self._sync_native_accounting()
            return freed

        def detach(self, unpatch_all: bool = True) -> Any:
            self.eject_model()
            self.model_patches_to(self.offload_device)
            if unpatch_all:
                hld = getattr(self, "_qf_clip_holder", None)
                if hld is not None:
                    try:
                        hld.unload_vram()
                    except Exception:  # noqa: BLE001
                        pass
                _offload_aux_modules(self.offload_device)
                self.unpatch_model(self.offload_device, unpatch_weights=True)
            else:
                self._sync_native_accounting()
            for callback in self.get_all_callbacks(mp.CallbacksMP.ON_DETACH):
                callback(self, unpatch_all)
            return self.model

        def clone(self, *args: Any, **kwargs: Any) -> Any:
            cloned = super().clone(*args, **kwargs)
            cloned._qf_clip_holder = self._qf_clip_holder
            cloned._initial_vram_bytes = self._initial_vram_bytes
            cloned._accounting_register_in_flight = False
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
    holder._post_unload_cb = lambda: _offload_aux_modules(patcher.offload_device)  # noqa: SLF001
    patcher_ref = weakref.ref(patcher)
    for proxy_mod in proxies:
        proxy_mod._patcher_ref = patcher_ref  # noqa: SLF001
    return clip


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
                if _is_wrapper_aux_prefix(prefix):
                    import torch as _torch_mod  # noqa: PLC0415

                    with _non_inference_ctx(_torch_mod):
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
    holder: _FastClipHandleHolder,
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
    clamp_to_fp32 = not cmm.supports_cast(load_dev, torch.bfloat16)

    with torch.inference_mode(False), torch.no_grad():
        tokenizer_data, aux_sd = _read_small_aux_tensors(real_path, hdr_info, torch, include_vision=False)
        meta_sd: dict[str, Any] = {}
        for k, info in hdr_info["tensors"].items():
            if k in _TINY_STRING_TENSORS or k.endswith("_tokenizer_json"):
                if k in tokenizer_data:
                    meta_sd[k] = tokenizer_data[k]
                continue
            meta_dt = _safetensors_dtype_to_torch(info["dtype"], torch)
            if clamp_to_fp32 and meta_dt.is_floating_point:
                meta_dt = torch.float32
            meta_sd[k] = torch.empty(tuple(info["shape"]), dtype=meta_dt, device="meta")

        model_options: dict[str, Any] = {
            "initial_device": torch.device("meta"),
            "load_device": load_dev,
            "offload_device": torch.device("cpu"),
            "custom_operations": _build_skeleton_ops(cops),
        }
        if clamp_to_fp32:
            model_options["dtype"] = torch.float32
        clip = csd.load_text_encoder_state_dicts(
            state_dicts=[meta_sd],
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=True,
            tokenizer_data=tokenizer_data,
        )
        clip = _attach_fast_clip_adapters(clip, holder, aux_sd, torch, real_path=real_path, hdr_info=hdr_info)
    clip._qf_fast_clip_holder = holder
    clip._qf_clip_type = resolved_type
    if not holder.unload_after_encode:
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


@_qfe.console_safe_methods
class QuantFuncFastCLIP:
    """Universal Fast CLIP node with header-only preflight, strict quant whitelist, and VRAM offload."""

    DESCRIPTION = "Fast text encoder loader with optional sparse attention and automatic VRAM offload."
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "QuantFunc"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        import folder_paths  # noqa: PLC0415

        return {
            "required": {
                "clip_name": (folder_paths.get_filename_list("text_encoders"),),
                "type": (
                    list(_CLIP_TYPES),
                    {
                        "default": "auto",
                        "tooltip": "Text encoder family preset. Pick explicitly for shared hidden sizes.",
                    },
                ),
                "attention_backend": (
                    list(_ATTN_BACKEND_MODES),
                    {
                        "default": "auto",
                        "tooltip": "Attention execution backend. Auto selects the optimal backend for your GPU.",
                    },
                ),
                "sparse_attn": (
                    list(_SPARSE_ATTN_MODES),
                    {
                        "default": "off",
                        "tooltip": "Optional block-sparse attention for long prompts (off = exact dense).",
                    },
                ),
            },
            "optional": {
                "device": (list(_DEVICE_MODES), {"default": "default"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        clip_name: str = "",
        type: str = "auto",
        attention_backend: str = "auto",
        sparse_attn: str = "off",
        device: str = "default",
        **_kwargs: Any,
    ) -> Any:
        if type not in _CLIP_TYPES:
            return f"Unsupported type {type!r}"
        if attention_backend not in _ATTN_BACKEND_MODES:
            return f"Unsupported attention_backend {attention_backend!r}"
        if sparse_attn not in _SPARSE_ATTN_MODES:
            return f"Unsupported sparse_attn {sparse_attn!r}"
        if device not in _DEVICE_MODES:
            return f"Unsupported device {device!r}"
        return True

    def load_clip(
        self,
        clip_name: str,
        type: str = "auto",
        attention_backend: str = "auto",
        sparse_attn: str = "off",
        device: str = "default",
        vram_budget_mb: int = 0,
        enable_cuda_graph: str = "auto",
        unload_after_encode: bool = False,
        *,
        _folder_paths: Any = None,
        _lib: Any = None,
        _comfy_load_clip: Any = None,
        _native_builder: Any = None,
    ) -> tuple[Any]:
        if _folder_paths is None:
            import folder_paths as _folder_paths  # noqa: PLC0415

        _attn_backend_to_enum(attention_backend)
        _sparse_mode_to_enum(sparse_attn)
        _graph_mode_to_enum(enable_cuda_graph)
        if type not in _CLIP_TYPES:
            raise ValueError(f"QuantFuncFastCLIP: invalid type {type!r}")
        if device not in _DEVICE_MODES:
            raise ValueError(f"QuantFuncFastCLIP: invalid device {device!r}")

        clip_path = _folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        hdr_info = inspect_clip_checkpoint(clip_path, type_name=type)
        real_path = str(hdr_info["real_path"])
        fallback_path = (
            str(clip_path)
            if (not real_path.lower().endswith(".safetensors") and str(clip_path).lower().endswith(".safetensors"))
            else real_path
        )
        resolved_type = str(hdr_info["resolved_type"])
        is_std = bool(hdr_info["is_standard_fp_or_fp8"])

        emb_dirs = _folder_paths.get_folder_paths("embeddings")
        emb_dir = emb_dirs[0] if emb_dirs else None

        if device == "cpu":
            if not is_std:
                raise RuntimeError(
                    f"QuantFuncFastCLIP: quantized checkpoint {os.path.basename(real_path)!r} "
                    f"(formats={hdr_info['quant_formats']}) requires GPU execution and cannot run on device='cpu'."
                )
            return (
                _fallback_stock_clip(
                    real_path=fallback_path,
                    resolved_type=resolved_type,
                    device_choice="cpu",
                    embedding_directory=emb_dir,
                    comfy_load_clip=_comfy_load_clip,
                    emit_convert_hint=False,
                ),
            )

        lib = _try_resolve_clip_lib(_lib)
        if lib is None or not _qfe.has_native_clip_api(lib):
            if is_std:
                return (
                    _fallback_stock_clip(
                        real_path=fallback_path,
                        resolved_type=resolved_type,
                        device_choice=device,
                        embedding_directory=emb_dir,
                        comfy_load_clip=_comfy_load_clip,
                        emit_convert_hint=True,
                    ),
                )
            raise RuntimeError(
                f"QuantFuncFastCLIP: quantized checkpoint {os.path.basename(real_path)!r} requires "
                "QuantFunc PC Engine (>= 0.0.28) with native text-encoder support (run 'python update.py --engine-only')."
            )

        dev_id = 0
        try:
            import comfy.model_management as cmm  # noqa: PLC0415

            tdev = cmm.text_encoder_device()
            if getattr(tdev, "type", None) == "cuda" and getattr(tdev, "index", None) is not None:
                dev_id = int(tdev.index)
        except Exception:  # noqa: BLE001
            dev_id = 0

        arch_hint = _resolve_clip_arch_hint(resolved_type, hdr_info["tensors"])
        config_json_bytes = _build_clip_config_json(resolved_type, hdr_info["tensors"], arch_hint)
        cfg = _build_clip_config(
            device_id=dev_id,
            attn_backend=attention_backend,
            sparse_attn=sparse_attn,
            vram_budget_mb=vram_budget_mb,
            enable_cuda_graph=enable_cuda_graph,
            arch_hint=arch_hint,
            config_json_bytes=config_json_bytes,
        )
        _qfe._sync_native_auth_config(lib, device_id=max(0, int(dev_id)))  # noqa: SLF001
        info = _qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(_qf_capi.QFClipInfo)
        st_probe = int(lib.qf_clip_probe(real_path.encode("utf-8"), ctypes.byref(cfg), ctypes.byref(info)))
        if st_probe == _qf_capi.QF_ERR_AUTH:
            raise RuntimeError(
                _qfe._format_license_auth_error(  # noqa: SLF001
                    _qfe.last_err(lib),
                    f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                    emit_event=True,
                )
            )
        if st_probe != _qf_capi.QF_OK or int(info.supports_current_sm) == 0:
            diag = _format_diag(lib, "QuantFuncFastCLIP: qf_clip_probe rejected checkpoint", st_probe)
            is_unsup_or_sm = (
                int(info.supports_current_sm) == 0
                or st_probe == _qf_capi.QF_ERR_UNSUPPORTED
                or "TE_FMT_UNSUP" in diag
                or "TE_ARCH_UNSUP" in diag
                or "K_NVFP4_SM" in diag
            )
            q_fmts = set(hdr_info.get("quant_formats") or ())
            is_comfy_nvfp4_sm_fallback = (
                "nvfp4" in q_fmts
                and q_fmts <= _COMFY_EMULATED_NVFP4_FORMATS
                and not bool(hdr_info.get("has_bare_int_linear"))
                and is_unsup_or_sm
                and st_probe not in (_qf_capi.QF_ERR_IO, _qf_capi.QF_ERR_INVALID_ARG)
            )
            if (is_std and is_unsup_or_sm) or is_comfy_nvfp4_sm_fallback:
                if is_comfy_nvfp4_sm_fallback:
                    _LOG.info(
                        "[qf_native] QuantFuncFastCLIP: %r uses NVFP4 (native FP4 Tensor Cores require SM120+); "
                        "falling back to ComfyUI emulated NVFP4 on this GPU. "
                        "For native QuantFunc acceleration on RTX 20/30/40 (SM75/SM86/SM89), use int8_convrot.",
                        os.path.basename(real_path),
                    )
                return (
                    _fallback_stock_clip(
                        real_path=fallback_path,
                        resolved_type=resolved_type,
                        device_choice=device,
                        embedding_directory=emb_dir,
                        comfy_load_clip=_comfy_load_clip,
                        emit_convert_hint=is_std,
                    ),
                )
            raise RuntimeError(
                f"{diag}; formats={hdr_info['quant_formats'] or 'raw'}. "
                "Quantized checkpoint is incompatible with this device or runtime whitelist."
            )

        try:
            import comfy.model_management as cmm  # noqa: PLC0415
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                lim = _clip_limits()
                load_dev = torch.device("cuda", int(dev_id))
                est_bytes = max(0, int(info.estimated_weight_bytes))
                if int(vram_budget_mb) > 0:
                    budget_bytes = int(vram_budget_mb) * int(lim.mib_bytes)
                    target_bytes = min(est_bytes, budget_bytes) if est_bytes > 0 else budget_bytes
                else:
                    target_bytes = est_bytes
                if target_bytes > 0:
                    cmm.free_memory(target_bytes, load_dev)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("QuantFuncFastCLIP: pre-create free_memory skipped: %s", exc)

        _qfe._sync_native_auth_config(lib, device_id=max(0, int(dev_id)))  # noqa: SLF001
        clip_handle = ctypes.c_void_p()
        st_crt = int(lib.qf_clip_create(real_path.encode("utf-8"), ctypes.byref(cfg), ctypes.byref(clip_handle)))
        del config_json_bytes
        if st_crt == _qf_capi.QF_ERR_AUTH:
            raise RuntimeError(
                _qfe._format_license_auth_error(  # noqa: SLF001
                    _qfe.last_err(lib),
                    f"bin/{_qfe._BIN_SUBDIR}/{_qfe._KEYFILE_BASENAME}",  # noqa: SLF001
                    emit_event=True,
                )
            )
        if st_crt != _qf_capi.QF_OK or not clip_handle.value:
            raise RuntimeError(_format_diag(lib, "QuantFuncFastCLIP: qf_clip_create failed", st_crt))

        holder = _FastClipHandleHolder(
            lib=lib,
            clip_handle=clip_handle.value,
            info=info,
            device_id=dev_id,
            unload_after_encode=unload_after_encode,
        )
        try:
            builder = _native_builder if callable(_native_builder) else _build_native_fast_clip
            clip_obj = builder(
                real_path=real_path,
                hdr_info=hdr_info,
                holder=holder,
                embedding_directory=emb_dir,
                device_id=dev_id,
            )
            return (clip_obj,)
        except Exception:
            holder.close()
            raise
