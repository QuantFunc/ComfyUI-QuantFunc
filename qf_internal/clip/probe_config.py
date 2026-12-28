"""L2 FastCLIP submodule `probe_config`."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import contextlib
import copy
from ..capi import abi_helpers as _cabi
from ..capi import vram_budget as _qf_vb
import json
import mmap
import os
import re
import stat
import threading
from types import SimpleNamespace
from typing import Any
import weakref

from ..runtime_policy import _engine_facade as _qfe
from ..introspection import safetensors_header as _qfh
from .. import _facade as _qf_fac_c
_qf_capi = _qf_fac_c.import_root_module('qf_capi', __name__)
from .. import _facade as _qf_fac_ak
_qf_api_key = _qf_fac_ak.import_root_module('qf_api_key', __name__)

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
_DEFAULT_ATTN_BACKEND = "int8"
_INT8_ATTN_MAX_HEAD_DIM = 128
_UNSUP_INT8_DIAG_RE = re.compile(r"(?:^|QF:|[^A-Z0-9_])(TE_ATTN_D|TE_ATTN_BIAS)(?:$|[^A-Z0-9_])")
_INT8_UNSUPPORTED_CLIP_ARCHS = frozenset(
    {
        _qf_capi.QF_CLIP_ARCH_GEMMA3,
        _qf_capi.QF_CLIP_ARCH_GEMMA4,
        _qf_capi.QF_CLIP_ARCH_UMT5,
    }
)
_INT8_UNSUPPORTED_CLIP_TYPES = frozenset({"ltxv", "gemma3", "gemma4", "wan", "umt5"})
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
    "_qweight",
    "_wscales",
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
    "language_model.model.embed_tokens",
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
_AUX_QUANT_COMPANION_SUFFIXES = (
    ".weight_scale",
    ".scale_weight",
    ".weight_scale_inv",
    ".weight_scale_2",
    ".pre_quant_scale",
)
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
        max_vram_budget_mb=_qf_vb.MAX_CLIP_VRAM_BUDGET_MB,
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
        qwen3_vl_deepstack_indexes=(8, 16, 24),
        max_deepstack_indexes=3,
        max_vision_depth=128,
        max_sibling_config_bytes=1024 * 1024,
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
    has_q_norm = _has_q_norm(tensors)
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
    has_gemma_post_ffn = _has_post_ffn_norm(tensors)
    has_l5_vproj = _has_l5_vproj(tensors)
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


def _is_embed_weight_base(name: str) -> bool:
    base = str(name)
    if base.endswith(".comfy_quant"):
        base = base[: -len(".comfy_quant")]
    if base.endswith(".weight"):
        base = base[: -len(".weight")]
    return base in _EMBED_WEIGHT_PREFIXES


_CLIP_INSPECT_CACHE_MAX_ENTRIES = 8
_CLIP_INSPECT_CACHE_MAX_BYTES = 10 << 20
_CLIP_INSPECT_CACHE: OrderedDict[tuple[Any, ...], tuple[dict[str, Any], int]] = OrderedDict()
_CLIP_INSPECT_CACHE_LOCK = threading.Lock()
_CLIP_INSPECT_CACHE_STATE = SimpleNamespace(cur_bytes=0)


def _clip_canon_path(path: str) -> str:
    return _qfh._canon_cache_path(path)  # noqa: SLF001


def _clip_stat4_from_stat(st: os.stat_result | Any) -> tuple[int, int, int, int] | None:
    if st is None or not stat.S_ISREG(st.st_mode) or int(st.st_ino) == 0:
        return None
    return (int(st.st_size), int(st.st_mtime_ns), int(st.st_ino), int(st.st_dev))


def _clip_stat4_regular(path: str) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return _clip_stat4_from_stat(st)


def clear_clip_inspect_cache() -> None:
    """Clear the bounded ``stat4``-keyed CLIP safetensors inspect metadata LRU."""
    with _CLIP_INSPECT_CACHE_LOCK:
        _CLIP_INSPECT_CACHE.clear()
        _CLIP_INSPECT_CACHE_STATE.cur_bytes = 0


def _release_clip_inspect_cache(ctx: Any) -> int:
    if ctx is not None:
        if getattr(ctx, "device_id", None) is not None:
            return 0
        if bool(getattr(ctx, "preserve_small_cpu_caches", False)):
            return 0
    clear_clip_inspect_cache()
    return 0


_qfe._qf_cache_reg.CACHE_REGISTRY.register_cache(  # noqa: SLF001
    "qf_fast_clip.inspect_cache",
    offload_vram=None,
    release_all=_release_clip_inspect_cache,
    holds_gpu_resources=False,
    symbols=("_CLIP_INSPECT_CACHE",),
)


def peek_cached_clip_resolved_type(
    real_path: str,
    type_name: str = "auto",
    *,
    stat4: tuple[int, int, int, int] | None = None,
) -> str | None:
    """Return cached ``resolved_type`` for a verified regular file without opening it, or ``None``."""
    if stat4 is not None:
        if len(stat4) != 4 or int(stat4[2]) == 0:
            return None
        s4 = (int(stat4[0]), int(stat4[1]), int(stat4[2]), int(stat4[3]))
    else:
        s4 = _clip_stat4_regular(real_path)
    if s4 is None:
        return None
    ckey = (_clip_canon_path(real_path), s4, str(type_name))
    with _CLIP_INSPECT_CACHE_LOCK:
        entry = _CLIP_INSPECT_CACHE.get(ckey)
        if entry is None:
            return None
        _CLIP_INSPECT_CACHE.move_to_end(ckey)
        res = entry[0].get("resolved_type")
        return str(res) if res is not None else None


def _get_cached_clip_inspect(ckey: tuple[Any, ...]) -> dict[str, Any] | None:
    with _CLIP_INSPECT_CACHE_LOCK:
        entry = _CLIP_INSPECT_CACHE.get(ckey)
        if entry is None:
            return None
        _CLIP_INSPECT_CACHE.move_to_end(ckey)
        return copy.deepcopy(entry[0])


def _put_cached_clip_inspect(ckey: tuple[Any, ...], result: dict[str, Any]) -> None:
    cloned = copy.deepcopy(result)
    est_bytes = _qfe.estimate_python_object_bytes(cloned)
    if est_bytes <= 0 or est_bytes > _CLIP_INSPECT_CACHE_MAX_BYTES:
        return
    with _CLIP_INSPECT_CACHE_LOCK:
        old = _CLIP_INSPECT_CACHE.pop(ckey, None)
        if old is not None:
            _CLIP_INSPECT_CACHE_STATE.cur_bytes = max(0, _CLIP_INSPECT_CACHE_STATE.cur_bytes - old[1])
        while _CLIP_INSPECT_CACHE and (
            len(_CLIP_INSPECT_CACHE) >= _CLIP_INSPECT_CACHE_MAX_ENTRIES
            or _CLIP_INSPECT_CACHE_STATE.cur_bytes + est_bytes > _CLIP_INSPECT_CACHE_MAX_BYTES
        ):
            _, evicted = _CLIP_INSPECT_CACHE.popitem(last=False)
            _CLIP_INSPECT_CACHE_STATE.cur_bytes = max(0, _CLIP_INSPECT_CACHE_STATE.cur_bytes - evicted[1])
        if _CLIP_INSPECT_CACHE_STATE.cur_bytes + est_bytes <= _CLIP_INSPECT_CACHE_MAX_BYTES:
            _CLIP_INSPECT_CACHE[ckey] = (cloned, est_bytes)
            _CLIP_INSPECT_CACHE_STATE.cur_bytes += est_bytes


def inspect_clip_checkpoint(clip_path: str, *, type_name: str = "auto") -> dict[str, Any]:
    """Perform bounded header-only inspection of a CLIP safetensors checkpoint."""
    lim = _clip_limits()
    real_path = _resolve_regular_clip_path(clip_path)
    pre_s4 = _clip_stat4_regular(real_path)
    ckey = (_clip_canon_path(real_path), pre_s4, str(type_name)) if pre_s4 is not None else None
    if ckey is not None:
        cached_res = _get_cached_clip_inspect(ckey)
        if cached_res is not None:
            return cached_res
    fh, file_size = _open_regular_ro(real_path)
    fst_pre = None
    fst_post = None
    try:
        try:
            fst_pre = os.fstat(fh.fileno())
        except (AttributeError, OSError, ValueError):
            fst_pre = None
        try:
            tensors, metadata, data_start = _qfh.read_safetensors_header_entries(  # noqa: SLF001
                fh, file_size, path=real_path, max_bytes=lim.max_header_bytes
            )
        except ValueError as exc:
            raise RuntimeError(f"QuantFuncFastCLIP: {exc}") from exc

        if _qfh.is_sealed_quantfunc_stub(metadata, tensors):
            resolved_type = str(type_name or "auto").strip().lower() or "auto"
            try:
                fst_post = os.fstat(fh.fileno())
            except (AttributeError, OSError, ValueError):
                fst_post = None
            sealed_res = {
                "path": real_path,
                "real_path": real_path,
                "file_size": file_size,
                "resolved_type": resolved_type,
                "tensors": tensors,
                "metadata": metadata,
                "data_start": data_start,
                "quant_formats": ["sealed"],
                "embed_quant_format": None,
                "linear_quant_formats": ["sealed"],
                "comfy_quant_entries": [],
                "has_packed_legacy": False,
                "has_bare_int_linear": False,
                "is_standard_fp_or_fp8": False,
                "is_sealed_stub": True,
                "hidden_size": 0,
                "intermediate_size": 0,
            }
            if (
                ckey is not None
                and pre_s4 is not None
                and _clip_stat4_from_stat(fst_pre) == pre_s4
                and _clip_stat4_from_stat(fst_post) == pre_s4
                and _clip_stat4_regular(real_path) == pre_s4
            ):
                _put_cached_clip_inspect(ckey, sealed_res)
            return copy.deepcopy(sealed_res)

        quant_formats: set[str] = set()
        embed_quant_formats: set[str] = set()
        linear_quant_formats: set[str] = set()
        comfy_quant_entries: list[tuple[str, dict[str, Any]]] = []
        qmeta_layer_keys: set[str] = set()
        nvfp4_bases: set[str] = set()
        packed_legacy_candidates: list[str] = []
        has_bare_int_linear = False
        cq_payload_cache: dict[bytes, tuple[str, dict[str, Any]]] = {}
        cq_items: list[tuple[int, int, str, dict[str, Any]]] = []
        for name, info in tensors.items():
            if name.endswith(_PACKED_LEGACY_SUFFIXES):
                packed_legacy_candidates.append(name)
            if name.endswith(".comfy_quant"):
                lo, hi = info["data_offsets"]
                cq_items.append((int(lo), int(hi), name, info))
        cq_items.sort(key=lambda item: (item[0], item[1]))
        mm = None
        mm_tried = False
        try:
            for lo, hi, name, info in cq_items:
                nbytes = hi - lo
                if nbytes < 2 or nbytes > lim.max_comfy_quant_bytes or info["dtype"] not in ("U8", "I8"):
                    raise RuntimeError(f"QuantFuncFastCLIP: invalid .comfy_quant tensor {name!r}")
                if lo < 0 or data_start + hi > file_size:
                    raise RuntimeError(f"QuantFuncFastCLIP: truncated .comfy_quant tensor {name!r}")
                if not mm_tried:
                    mm = _open_mmap_ro(fh, file_size)
                    mm_tried = True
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
                if fmt == "nvfp4":
                    nvfp4_bases.add(name[: -len(".comfy_quant")])
                if _is_embed_weight_base(name):
                    embed_quant_formats.add(fmt)
                else:
                    linear_quant_formats.add(fmt)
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
                    lname_s = str(lname)
                    lfmt = str(lentry["format"]).strip().lower()
                    qmeta_layer_keys.add(lname_s)
                    quant_formats.add(lfmt)
                    if lfmt == "nvfp4":
                        nvfp4_bases.add(lname_s)
                        if lname_s.endswith(".weight"):
                            nvfp4_bases.add(lname_s[: -len(".weight")])
                    if _is_embed_weight_base(lname_s):
                        embed_quant_formats.add(lfmt)
                    else:
                        linear_quant_formats.add(lfmt)

        has_packed_legacy = any(
            not (n.endswith(".weight_scale_2") and n[: -len(".weight_scale_2")] in nvfp4_bases)
            for n in packed_legacy_candidates
        )
        cq_prefixes = {n[: -len(".comfy_quant")] for n, _ in comfy_quant_entries}
        for name, info in tensors.items():
            if info["dtype"] not in ("I8", "U8", "I4", "U4"):
                continue
            if name.endswith(".weight"):
                base = name[: -len(".weight")]
                if base not in cq_prefixes and base not in qmeta_layer_keys and name not in qmeta_layer_keys:
                    has_bare_int_linear = True
                    break
            elif (
                len(info.get("shape") or ()) == 2
                and not name.endswith(".comfy_quant")
                and name not in _TINY_STRING_TENSORS
                and not name.endswith(_EMBED_SCALE_SUFFIXES)
                and not name.endswith(_AUX_FP8_SCALE_SUFFIXES)
                and not name.endswith(_AUX_QUANT_DROP_SUFFIXES)
                and not name.endswith(_AUX_QUANT_COMPANION_SUFFIXES)
                and not _is_embed_weight_base(name)
            ):
                base = name.rsplit(".", 1)[0] if "." in name else name
                if (
                    name not in cq_prefixes
                    and base not in cq_prefixes
                    and name not in qmeta_layer_keys
                    and base not in qmeta_layer_keys
                ):
                    has_bare_int_linear = True
                    break
        try:
            fst_post = os.fstat(fh.fileno())
        except (AttributeError, OSError, ValueError):
            fst_post = None
    finally:
        fh.close()

    resolved_type = _resolve_auto_clip_type(tensors) if type_name == "auto" else str(type_name)
    is_standard_fp_or_fp8 = (
        (not quant_formats and not has_packed_legacy and not has_bare_int_linear)
        or (bool(quant_formats) and not has_packed_legacy and not has_bare_int_linear and quant_formats <= _STANDARD_FP8_FORMATS)
    )
    hidden, inter = _infer_dims(tensors)
    if len(embed_quant_formats) == 1:
        embed_quant_format: str | None = next(iter(embed_quant_formats))
    elif embed_quant_formats:
        embed_quant_format = "mixed"
    else:
        embed_quant_format = None
    result = {
        "real_path": real_path,
        "resolved_type": resolved_type,
        "tensors": tensors,
        "metadata": metadata,
        "data_start": data_start,
        "quant_formats": sorted(quant_formats),
        "embed_quant_format": embed_quant_format,
        "linear_quant_formats": sorted(linear_quant_formats),
        "comfy_quant_entries": comfy_quant_entries,
        "has_packed_legacy": has_packed_legacy,
        "has_bare_int_linear": has_bare_int_linear,
        "is_standard_fp_or_fp8": is_standard_fp_or_fp8,
        "hidden_size": hidden,
        "intermediate_size": inter,
    }
    if (
        ckey is not None
        and pre_s4 is not None
        and _clip_stat4_from_stat(fst_pre) == pre_s4
        and _clip_stat4_from_stat(fst_post) == pre_s4
        and _clip_stat4_regular(real_path) == pre_s4
    ):
        _put_cached_clip_inspect(ckey, result)
    return copy.deepcopy(result)


def _format_legacy_packed_error(real_path: str) -> str:
    return (
        f"QuantFuncFastCLIP: obsolete or unsupported raw packed integer text-encoder checkpoint "
        f"{os.path.basename(real_path)!r} cannot be loaded. "
        "Re-download a standard QuantFunc text-encoder checkpoint or convert the source weights using "
        "scripts/qf_clip_convert.py."
    )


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


def _resolve_device_sm_arch(lib: Any, dev_id: int) -> int:
    if lib is not None and callable(getattr(lib, "qf_device_query_caps", None)):
        try:
            caps = _qfe.query_device_caps(lib, int(dev_id))
            arch_code = int(getattr(caps, "arch_code", 0) or 0)
            if arch_code > 0:
                return arch_code
        except Exception:  # noqa: BLE001
            pass
    if lib is not None and callable(getattr(lib, "qf_query_device_caps", None)):
        try:
            caps = _qf_capi.QFDeviceCaps()
            _cabi.memset(_cabi.byref(caps), 0, _cabi.sizeof(caps))
            caps.struct_size = _cabi.sizeof(_qf_capi.QFDeviceCaps)
            st = int(lib.qf_query_device_caps(int(dev_id), _cabi.byref(caps)))
            if st == _qf_capi.QF_OK and int(caps.arch_code) > 0:
                return int(caps.arch_code)
        except Exception:  # noqa: BLE001
            pass
    sm = _qfe._gpu_sm(int(dev_id))  # noqa: SLF001
    return int(sm) if sm else 0


def _checkpoint_max_qk_norm_head_dim(tensors: Mapping[str, Any] | None) -> int:
    if not tensors:
        return 0
    max_d = 0
    for key, info in tensors.items():
        if not isinstance(key, str) or not key.endswith(".self_attn.q_norm.weight"):
            continue
        if (
            key.startswith(_VISION_AUX_PREFIXES)
            or ".vision_tower." in key
            or ".vision_model." in key
            or ".visual." in key
        ):
            continue
        shape = info.get("shape") if isinstance(info, Mapping) else None
        if shape and isinstance(shape[0], int) and not isinstance(shape[0], bool) and shape[0] > max_d:
            max_d = int(shape[0])
    return max_d


def _is_unsupported_int8_attn_diag(status: int, diag: str) -> bool:
    return int(status) == _qf_capi.QF_ERR_UNSUPPORTED and bool(_UNSUP_INT8_DIAG_RE.search(str(diag or "")))


def _resolve_effective_clip_attn_backend(
    attention_backend: str,
    resolved_type: str,
    arch_hint: int,
    tensors: Mapping[str, Any] | None,
    dev_id: int,
    *,
    lib: Any = None,
    info: Any = None,
    probed_caps: Mapping[str, Any] | None = None,
) -> str:
    """Resolve effective attention_backend, downgrading 'int8' -> 'auto' ONLY on unsupported arch/head_dim."""
    del dev_id, lib
    _attn_backend_to_enum(attention_backend)
    if attention_backend != "int8":
        return attention_backend

    norm_type = str(resolved_type or "auto").strip().lower()
    info_arch = (
        int(getattr(info, "arch", _qf_capi.QF_CLIP_ARCH_UNKNOWN) or 0)
        if info is not None
        else _qf_capi.QF_CLIP_ARCH_UNKNOWN
    )
    info_head_dim = int(getattr(info, "head_dim", 0) or 0) if info is not None else 0

    downgrade_reason: str | None = None
    if (
        int(arch_hint) in _INT8_UNSUPPORTED_CLIP_ARCHS
        or info_arch in _INT8_UNSUPPORTED_CLIP_ARCHS
        or norm_type in _INT8_UNSUPPORTED_CLIP_TYPES
    ):
        downgrade_reason = f"architecture type={norm_type!r} arch_hint={int(arch_hint)} info_arch={info_arch}"
    elif info_head_dim > _INT8_ATTN_MAX_HEAD_DIM:
        downgrade_reason = f"head_dim={info_head_dim} > {_INT8_ATTN_MAX_HEAD_DIM}"
    elif isinstance(probed_caps, Mapping) and str(probed_caps.get("default_clip_attn_backend") or "").strip().lower() == "auto":
        downgrade_reason = "engine #95 policy default_clip_attn_backend='auto'"
    else:
        max_qkn = _checkpoint_max_qk_norm_head_dim(tensors)
        if max_qkn > _INT8_ATTN_MAX_HEAD_DIM:
            downgrade_reason = f"q_norm head_dim={max_qkn} > {_INT8_ATTN_MAX_HEAD_DIM}"

    if downgrade_reason is not None:
        _LOG.info(
            "[qf_native] QuantFuncFastCLIP: downgrading attention_backend 'int8' -> 'auto' (%s).",
            downgrade_reason,
        )
        return "auto"
    return "int8"


def _can_truncate_right_pad_vlm_b1(
    mask_cpu: Any,
    vis_mask: Any,
    is_left_padded: bool,
) -> bool:
    """Return True when a B==1 multimodal VLM prompt is strictly right-padded past all visual tokens."""
    if is_left_padded or mask_cpu is None:
        return False
    if int(mask_cpu.ndim) == 2:
        if int(mask_cpu.shape[0]) != 1:
            return False
        m1d = mask_cpu[0]
    elif int(mask_cpu.ndim) == 1:
        m1d = mask_cpu
    else:
        return False
    seq_len = int(m1d.numel())
    if seq_len <= 0:
        return False
    nz = (m1d != 0).nonzero(as_tuple=False)
    if int(nz.numel()) <= 0:
        return False
    s_valid_end = int(nz[-1].item()) + 1
    if int((m1d[:s_valid_end] == 0).sum().item()) != 0:
        return False
    if vis_mask is not None:
        vm = vis_mask.detach().to(device="cpu")
        if int(vm.ndim) == 2:
            if int(vm.shape[0]) != 1:
                return False
            v1d = vm[0]
        elif int(vm.ndim) == 1:
            v1d = vm
        else:
            return False
        vnz = (v1d != 0).nonzero(as_tuple=False)
        if int(vnz.numel()) > 0:
            max_vis_idx = int(vnz[-1].item())
            if s_valid_end <= max_vis_idx:
                return False
    return True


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


_DEEPSTACK_MERGER_IDX_RE = re.compile(r"(?:^|\.)deepstack_merger_list\.(\d+)\.")


def _normalize_deepstack_indexes(raw: Any) -> tuple[int, ...] | None:
    """Validate 1..3 strictly increasing vision layer indexes in [0, 128)."""
    if raw is None or isinstance(raw, (str, bytes, bytearray, Mapping)):
        return None
    if not isinstance(raw, (list, tuple)):
        return None
    lim = _clip_limits()
    if not (1 <= len(raw) <= lim.max_deepstack_indexes):
        return None
    vals: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        if not (0 <= item < lim.max_vision_depth):
            return None
        if vals and item <= vals[-1]:
            return None
        vals.append(int(item))
    return tuple(vals)


def _count_detected_deepstack_mergers(tensors: Mapping[str, Any] | None) -> int:
    if not isinstance(tensors, Mapping):
        return 0
    seen: set[int] = set()
    for key in tensors:
        if not isinstance(key, str):
            continue
        m = _DEEPSTACK_MERGER_IDX_RE.search(key)
        if m is not None:
            seen.add(int(m.group(1)))
    return len(seen)


def _extract_deepstack_indexes_from_obj(obj: Any) -> tuple[int, ...] | None:
    if isinstance(obj, str):
        lim = _clip_limits()
        if len(obj.encode("utf-8")) > lim.max_sibling_config_bytes:
            return None
        try:
            obj = json.loads(obj)
        except Exception:  # noqa: BLE001
            return None
    if isinstance(obj, (list, tuple)):
        return _normalize_deepstack_indexes(obj)
    if not isinstance(obj, Mapping):
        return None
    vc = obj.get("vision_config")
    if isinstance(vc, str):
        res_vc = _extract_deepstack_indexes_from_obj(vc)
        if res_vc is not None:
            return res_vc
    elif isinstance(vc, Mapping):
        res_vc = _normalize_deepstack_indexes(vc.get("deepstack_visual_indexes"))
        if res_vc is not None:
            return res_vc
    return _normalize_deepstack_indexes(obj.get("deepstack_visual_indexes"))


def _read_sibling_config_deepstack_indexes(real_path: str | None) -> tuple[int, ...] | None:
    if not real_path or not isinstance(real_path, str):
        return None
    cfg_path = os.path.join(os.path.dirname(real_path), "config.json")
    try:
        if not os.path.isfile(cfg_path):
            return None
        lim = _clip_limits()
        if os.path.getsize(cfg_path) > lim.max_sibling_config_bytes:
            return None
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw_obj = json.load(fh)
    except Exception:  # noqa: BLE001
        return None
    return _extract_deepstack_indexes_from_obj(raw_obj)


def _resolve_deepstack_visual_indexes(
    *,
    metadata: Mapping[str, Any] | None = None,
    real_path: str | None = None,
    wrapped_indexes: Any = None,
    tensors: Mapping[str, Any] | None = None,
    arch_hint: int = _qf_capi.QF_CLIP_ARCH_UNKNOWN,
    allow_fallback: bool = True,
) -> tuple[tuple[int, ...] | None, str]:
    """4-tier deepstack_visual_indexes resolution: (1) __metadata__ -> (2) sibling config.json -> (3) wrapped.visual -> (4) Qwen3-VL default."""
    if isinstance(metadata, Mapping):
        for mkey in ("vision_config", "deepstack_visual_indexes", "config", "hf_config"):
            if mkey in metadata:
                cand = _extract_deepstack_indexes_from_obj(metadata.get(mkey))
                if cand is not None:
                    return cand, "metadata"
    sib = _read_sibling_config_deepstack_indexes(real_path)
    if sib is not None:
        return sib, "sibling_config"
    wrapped_norm = _normalize_deepstack_indexes(wrapped_indexes)
    if wrapped_norm is not None:
        return wrapped_norm, "wrapped_visual"
    if allow_fallback and isinstance(tensors, Mapping):
        lim = _clip_limits()
        n_mergers = _count_detected_deepstack_mergers(tensors)
        if (
            n_mergers == len(lim.qwen3_vl_deepstack_indexes)
            and _has_q_norm(tensors)
            and arch_hint in (_qf_capi.QF_CLIP_ARCH_UNKNOWN, _qf_capi.QF_CLIP_ARCH_QWEN3)
        ):
            return lim.qwen3_vl_deepstack_indexes, "default_qwen3_vl"
    return None, ""


def _engine_supports_clip_vision_config(lib: Any) -> bool:
    """Return True iff loaded engine supports v0.0.31 `vision_config` in clip config_json.

    Real CDLLs and versioned engine handles must report version >= 0.0.31 so pairing newer
    ComfyUI-QuantFunc with a v0.0.30 engine DLL omits `vision_config` (avoiding `QF:CA_CLP_CFG_KEY`).
    Unversioned synthetic test doubles remain eligible so unit tests exercise v0.0.31 paths.
    """
    if lib is None:
        return False
    is_ver_fn = getattr(_qfe, "is_real_or_versioned_engine_lib", None)
    sup_v031_fn = getattr(_qfe, "engine_supports_v031", None)
    if callable(is_ver_fn) and is_ver_fn(lib):
        return bool(callable(sup_v031_fn) and sup_v031_fn(lib))
    return True


def _sanitize_clip_config_json_for_lib(config_json_bytes: bytes | None, lib: Any) -> bytes | None:
    """Strip v0.0.31-only `vision_config` key when targeting an engine library < 0.0.31."""
    if not config_json_bytes or _engine_supports_clip_vision_config(lib):
        return config_json_bytes
    try:
        parsed = json.loads(config_json_bytes.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return config_json_bytes
    if not isinstance(parsed, dict) or "vision_config" not in parsed:
        return config_json_bytes
    cleaned = {k: v for k, v in parsed.items() if k != "vision_config"}
    if not cleaned:
        return None
    return json.dumps(cleaned, separators=(",", ":")).encode("utf-8")


def _build_clip_config_json(
    resolved_type: str,
    tensors: Mapping[str, Any],
    arch_hint: int,
    *,
    metadata: Mapping[str, Any] | None = None,
    real_path: str | None = None,
    wrapped_indexes: Any = None,
    vision_config: Mapping[str, Any] | None = None,
    include_vision_config: bool = True,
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

    eff_vision_cfg: dict[str, Any] | None = None
    if include_vision_config:
        if isinstance(vision_config, Mapping):
            ds_from_vc = _normalize_deepstack_indexes(vision_config.get("deepstack_visual_indexes"))
            if ds_from_vc is not None:
                eff_vision_cfg = {"deepstack_visual_indexes": list(ds_from_vc)}
        else:
            ds_resolved, _ds_src = _resolve_deepstack_visual_indexes(
                metadata=metadata,
                real_path=real_path,
                wrapped_indexes=wrapped_indexes,
                tensors=tensors,
                arch_hint=arch_hint,
            )
            if ds_resolved is not None:
                eff_vision_cfg = {"deepstack_visual_indexes": list(ds_resolved)}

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
        if eff_vision_cfg is not None:
            payload["vision_config"] = eff_vision_cfg
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    if arch_hint == _qf_capi.QF_CLIP_ARCH_GEMMA4 or has_post_ffn:
        if eff_vision_cfg is not None:
            return json.dumps({"vision_config": eff_vision_cfg}, separators=(",", ":")).encode("utf-8")
        return None

    if has_q_norm and has_visual and arch_hint in (_qf_capi.QF_CLIP_ARCH_UNKNOWN, _qf_capi.QF_CLIP_ARCH_QWEN3):
        q3_payload: dict[str, Any] = {"rope_theta": lim.qwen3_vl_rope_theta}
        if eff_vision_cfg is not None:
            q3_payload["vision_config"] = eff_vision_cfg
        return json.dumps(q3_payload, separators=(",", ":")).encode("utf-8")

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
        if eff_vision_cfg is not None:
            mistral_payload["vision_config"] = eff_vision_cfg
        return json.dumps(mistral_payload, separators=(",", ":")).encode("utf-8")

    if eff_vision_cfg is not None:
        return json.dumps({"vision_config": eff_vision_cfg}, separators=(",", ":")).encode("utf-8")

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
    cfg.struct_size = _cabi.sizeof(_qf_capi.QFClipConfig)
    cfg.device_id = int(device_id)
    cfg.attn_mode = _attn_backend_to_enum(attn_backend)
    cfg.sparse_mode = _sparse_mode_to_enum(sparse_attn)
    cfg.vram_budget_mb = _qf_vb.validate_vram_budget_mb(
        vram_budget_mb,
        max_mb=_qf_vb.MAX_CLIP_VRAM_BUDGET_MB,
        prefix="QuantFuncFastCLIP",
    )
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


_LIVE_CLIP_HOLDERS: weakref.WeakSet[Any] = weakref.WeakSet()
_LIVE_CLIP_HOLDERS_LOCK = threading.RLock()


def live_clip_holders() -> list[_FastClipHandleHolder]:
    """Return a thread-safe snapshot of live native FastCLIP handle holders."""
    drain_fn = getattr(_qfe, "_drain_deferred_raw_c_destroys", None)
    if callable(drain_fn):
        drain_fn()
    with _LIVE_CLIP_HOLDERS_LOCK:
        return [h for h in _LIVE_CLIP_HOLDERS if not getattr(h, "_closed", True)]


_qfe._qf_cache_reg.CACHE_REGISTRY.register_handle_provider(  # noqa: SLF001
    "qf_fast_clip.clip_holders",
    lambda: live_clip_holders(),
    kind="clip",
)


def _non_inference_ctx(torch_mod: Any) -> contextlib.ExitStack:
    return _qfe._non_inference_ctx_l1(torch_mod)  # noqa: SLF001
