"""Anti-spoof sealed QuantFunc checkpoint detection and unified Tier-1/2/3 preflight (L1).

Implements Sec.4.1.1 of Track 3 v2.2:
  - `is_sealed_quantfunc_stub(meta, tensors)`:
      * Rejects GPTQ/AWQ `.qzeros`/`.g_idx` tensors and plaintext `qf_key_schema`.
      * Accepts true 2-key opaque slab stubs (`__qf_opaque_slab__`, U8/I8, non-empty offsets, <= 4 tensors).
      * For managed-KV headers (`quantfunc_metadata_kv="1"` / `qf_sealed`), enforces physical
        packed low-bit payload proof (`>= 1` tensor with dtype in `{"U8", "I8", "I32", "U32"}`) so
        dense BF16/FP16/FP32 spoof files (`fibo2_kv_spoof`) are rejected fail-closed.
  - `probe_or_verify_sealed_family_header(...)`:
      * Tier 1: live Engine >= 0.0.30 exporting `#95 qf_probe_checkpoint_capabilities_json`.
      * Tier 2: `#95`-absent / legacy / mock lib when `is_sealed_quantfunc_stub` is True.
      * Tier 3: returns `None` so caller executes canonical plaintext header validation.
"""
from __future__ import annotations

from collections.abc import Mapping
import os
import re
from typing import Any, Callable

from collections import OrderedDict
import copy
import fnmatch
import hashlib
import json
import stat
import struct
import sys
import threading

from .._facade import PLUGIN_ROOT as _PLUGIN_ROOT
import types

from ..capi import runtime_state as _rs
from ..runtime_policy import cache_registry as _qf_cache_reg
from . import engine_query as _eq

_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
_VALID_SEALED_VERS = frozenset({"1", "2", "2.1", "2.2", "v1", "v2", "v2.1", "v2.2"})
_PACKED_LOWBIT_DTYPES = frozenset({"U8", "I8", "I32", "U32"})
_SLAB_MAX_TENSORS = 4
_SEALED_LORA_PREFIXES = ("lora_", "lora.", "lycoris_", "diffusion_model.lora")
_SEALED_LORA_SUBSTRS = (".lora_a.", ".lora_b.", ".lora_up.", ".lora_down.", ".lora_a.weight", ".lora_b.weight")

_CANONICAL_FAMILY_MAP: dict[str, str] = {
    "ltx": "ltx25",
    "ltx-av": "ltx25",
    "ltx2": "ltx25",
    "ltx25": "ltx25",
    "ltx25_av": "ltx25",
    "ltx25_video": "ltx25",
    "ltx-2": "ltx25",
    "ltx-2.5": "ltx25",
    "ltx2_5": "ltx25",
    "ltx2-2.5-22b": "ltx25",
    "h3": "minimax_h3",
    "minimax_h3": "minimax_h3",
    "minimax_h3_video": "minimax_h3",
    "minimax-h3": "minimax_h3",
    "minimax-h3-fl2va": "minimax_h3",
    "minimax_h3_fl2va": "minimax_h3",
    "h3_image": "minimax_h3_image",
    "minimax_h3_image": "minimax_h3_image",
    "minimax-h3-image": "minimax_h3_image",
    "qwenimage21": "qwen_image_21",
    "qwen_image_21": "qwen_image_21",
    "qwen-image-2.1": "qwen_image_21",
    "qwen-image-2.1-int4": "qwen_image_21",
    "qwen_image": "qwen_image",
    "qwen_image_2511": "qwen_image",
    "qwen-image": "qwen_image",
    "moss": "moss",
    "moss_image": "moss",
    "moss-image": "moss",
    "flux2": "flux2",
    "flux2_dev": "flux2",
    "flux2_klein": "flux2",
    "flux-2": "flux2",
    "flux3": "flux3",
    "flux-3": "flux3",
    "fibo2": "fibo2",
    "fibo-2": "fibo2",
    "ideogram46": "ideogram46",
    "ideogram-4.6": "ideogram46",
    "ideogram_46": "ideogram46",
    "wan": "wan",
    "wan21": "wan",
    "wan22": "wan",
    "wan2.2": "wan",
    "wan2_2": "wan",
    "scail2": "scail2",
    "scail-2": "scail2",
    "scail_2": "scail2",
    "krea2": "krea2",
    "krea-2": "krea2",
    "krea2-turbo-int4": "krea2",
    "zimage": "zimage",
    "z-image": "zimage",
    "z_image": "zimage",
}

_ENGINE_POLICY_ARCH_MAP: dict[str, str] = {
    "ltx-av": "ltx25_av",
    "ltx25_av": "ltx25_av",
    "ltx": "ltx25",
    "ltx2": "ltx25",
    "ltx25": "ltx25",
    "h3": "minimax_h3",
    "minimax_h3": "minimax_h3",
    "minimax_h3_image": "minimax_h3_image",
    "h3_image": "minimax_h3_image",
    "moss": "moss_image",
    "moss_image": "moss_image",
    "moss-image": "moss_image",
    "qwenimage21": "qwen_image_21",
    "qwen_image_21": "qwen_image_21",
}


def canonical_family(name: Any) -> str:
    raw = str(name or "").strip().lower()
    return _CANONICAL_FAMILY_MAP.get(raw, raw)


def engine_policy_arch_id(name: Any) -> str:
    """Resolve display tags or canonical family names to live Engine #96 kModelPolicyManifest arch_id."""
    raw = str(name or "").strip().lower()
    if raw in _ENGINE_POLICY_ARCH_MAP:
        return _ENGINE_POLICY_ARCH_MAP[raw]
    canon = canonical_family(raw)
    return _ENGINE_POLICY_ARCH_MAP.get(canon, canon)


def is_sealed_quantfunc_stub(meta: Mapping[str, Any] | None, tensors: Mapping[str, Any]) -> bool:
    """Detect authentic Layer-1 sealed QuantFunc checkpoints while rejecting dense float spoofs."""
    if not tensors:
        return False
    if any(isinstance(k, str) and k.endswith((".qzeros", ".g_idx")) for k in tensors):
        raise ValueError("unsupported GPTQ/AWQ checkpoint (.qzeros/.g_idx tensors are not supported)")
    if isinstance(meta, Mapping) and "qf_key_schema" in meta:
        raise ValueError("unsupported plaintext header metadata key in safetensors checkpoint")

    has_valid_meta_seal = False
    bad_model_id: str | None = None
    if isinstance(meta, Mapping):
        kv_flag = str(meta.get("quantfunc_metadata_kv", "")).strip()
        sealed_ver = str(meta.get("qf_sealed", "")).strip().lower()
        if kv_flag == "1":
            mid = str(meta.get("quantfunc_model_id", "")).strip()
            if not mid:
                # Empty model_id is never a sealed stub; let Tier-3 canonical validation reject fail-closed.
                return False
            if not _SAFE_MODEL_ID_RE.fullmatch(mid):
                bad_model_id = mid
            has_valid_meta_seal = True
        elif sealed_ver:
            if sealed_ver not in _VALID_SEALED_VERS:
                raise ValueError(f"unsupported qf_sealed version: {sealed_ver!r}")
            has_valid_meta_seal = True

    slab = tensors.get("__qf_opaque_slab__")
    if isinstance(slab, Mapping):
        slab_dt = str(slab.get("dtype", "")).upper()
        offs = slab.get("data_offsets")
        if (
            slab_dt not in ("U8", "I8")
            or not isinstance(offs, (list, tuple))
            or len(offs) != 2
            or int(offs[1]) <= int(offs[0])
            or len(tensors) > _SLAB_MAX_TENSORS
        ):
            raise ValueError("malformed sealed checkpoint stub tensor descriptor")
        if bad_model_id is not None:
            raise ValueError(f"sealed checkpoint has invalid or empty quantfunc_model_id={bad_model_id!r}")
        return True

    if not has_valid_meta_seal:
        return False

    has_packed_lowbit = any(
        isinstance(desc, Mapping) and str(desc.get("dtype", "")).upper() in _PACKED_LOWBIT_DTYPES
        for desc in tensors.values()
    )
    if not has_packed_lowbit:
        raise ValueError(
            "unquantized/dense floating-point checkpoint with spoofed quantfunc_metadata_kv='1' rejected"
        )
    if bad_model_id is not None:
        raise ValueError(f"sealed checkpoint has invalid or empty quantfunc_model_id={bad_model_id!r}")
    return True


def _validate_sealed_offsets_and_no_lora(
    tensors: Mapping[str, Any],
    *,
    data_start: int | None = None,
    file_size: int | None = None,
) -> None:
    payload_size = None
    if file_size is not None:
        payload_size = max(0, int(file_size) - int(data_start or 0))
    for key, desc in tensors.items():
        if not isinstance(key, str):
            continue
        kl = key.lower()
        if any(kl.startswith(p) for p in _SEALED_LORA_PREFIXES) or any(s in kl for s in _SEALED_LORA_SUBSTRS):
            raise ValueError(f"checkpoint contains LoRA adapter weights ({key!r}), not a base model")
        if isinstance(desc, Mapping):
            offs = desc.get("data_offsets")
            if isinstance(offs, (list, tuple)) and len(offs) == 2:
                lo, hi = int(offs[0]), int(offs[1])
                if lo < 0 or hi < lo:
                    raise ValueError(f"invalid safetensors data_offsets {offs!r} for {key!r}")
                if payload_size is not None and hi > payload_size:
                    raise ValueError(
                        f"truncated safetensors tensor {key!r}: offset {hi} exceeds payload size {payload_size}"
                    )


def probe_or_verify_sealed_family_header(
    weights_path: str,
    expected_family: str,
    *,
    hdr: Mapping[str, Any] | None = None,
    data_start: int | None = None,
    file_size: int | None = None,
    lib: Any = None,
    detected_family_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> dict[str, Any] | None:
    """Unified Tier-1 (#95) and Tier-2 (anti-spoof sealed stub) checkpoint family verifier.

    Returns a probed metadata dict when the checkpoint was verified by Tier 1 (#95) or
    admitted as an authentic sealed stub by Tier 2; returns `None` for Tier 3 so the caller
    proceeds with standard plaintext family/quant validation.
    Raises `ValueError` / `RuntimeError` fail-closed on any spoof, mismatch, or malformed file.
    """
    want_fam = canonical_family(expected_family)

    # First check plaintext header spoofs / malformed stubs when hdr is already parsed
    meta = hdr.get("__metadata__") if isinstance(hdr, Mapping) else None
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"} if isinstance(hdr, Mapping) else {}
    sealed_flag: bool | None = None
    if isinstance(hdr, Mapping):
        if not tensors:
            raise ValueError("safetensors header contains no tensors")
        sealed_flag = is_sealed_quantfunc_stub(meta if isinstance(meta, Mapping) else None, tensors)

    # Tier 1: live Engine >= 0.0.30 exporting #95 qf_probe_checkpoint_capabilities_json
    # Pass hint_arch=None so Engine #95 runs true cache-backed detection (VerifiedHeaderLeaseCache)
    # and never overrides MOSS/Qwen2.1 or echoes a wrong-family/VAE file!
    if lib is not None and _eq.has_introspection_capi(lib, "qf_probe_checkpoint_capabilities_json"):
        probed = _eq.probe_checkpoint_capabilities_json(
            lib,
            weights_path,
            hint_arch=None,
            last_err_fn=last_err_fn,
            make_err_fn=make_err_fn,
        )
        if isinstance(probed, dict):
            comp_kind = str(probed.get("component_kind") or "unknown").strip().lower()
            if comp_kind != "dit":
                raise ValueError(
                    f"checkpoint component_kind is {comp_kind!r}, expected 'dit' for family '{expected_family}'"
                )
            got_fam = canonical_family(probed.get("family"))
            if got_fam != want_fam:
                raise ValueError(
                    f"checkpoint family is '{probed.get('family')}' (canonical '{got_fam}'), "
                    f"expected '{expected_family}' (canonical '{want_fam}')"
                )
            return probed

    # Tier 2: #95 unavailable -- admit ONLY verified sealed QuantFunc stubs (opaque slab or obfuscated low-bit)
    if sealed_flag is True:
        is_opaque_slab = "__qf_opaque_slab__" in tensors
        if not is_opaque_slab and callable(detected_family_fn):
            det = detected_family_fn(tensors)
            if det is not None:
                if canonical_family(det) != want_fam:
                    raise ValueError(
                        f"checkpoint architecture is '{det}', expected '{expected_family}'"
                    )
                # Plaintext-named managed-KV header for the matching family: let Tier 3 validate geometry.
                return None
        eff_data_start = data_start
        eff_file_size = file_size
        if (eff_data_start is None or eff_file_size is None) and weights_path and os.path.isfile(weights_path):
            try:
                st_info = os.stat(weights_path)
                eff_file_size = int(st_info.st_size)
                with open(weights_path, "rb") as _fh:
                    raw_len = _fh.read(8)
                    if len(raw_len) == 8:
                        eff_data_start = 8 + struct.unpack("<Q", raw_len)[0]
            except OSError:
                pass
        _validate_sealed_offsets_and_no_lora(tensors, data_start=eff_data_start, file_size=eff_file_size)
        return {
            "schema_version": 1,
            "family": want_fam,
            "component_kind": "dit",
            "is_sealed_envelope": True,
            "tier": "tier2_sealed_stub",
        }

    # Tier 3: plaintext checkpoint -- caller runs canonical family & quant checks
    return None


def resolve_ltx_connectors_probed(
    transformer1_path: str,
    *,
    lib: Any = None,
    read_header_fn: Callable[[str], Mapping[str, Any] | None] | None = None,
    last_err_fn: Callable[[Any], str] | None = None,
    make_err_fn: Callable[[str, int], Exception] | None = None,
) -> str | None:
    """Resolve LTX-2.5 connectors via Tier-1 #95 or Tier-2 sealed-stub fallback.

    Returns resolved connector path if handled by Tier 1 / Tier 2, or `None` to fall back
    to plaintext prefix scanning.
    """
    resolved_main = str(os.path.realpath(transformer1_path))
    parent = os.path.dirname(transformer1_path)

    def _sibling_connectors() -> list[str]:
        try:
            sibs = sorted(
                f for f in os.listdir(parent)
                if f.lower().endswith(".safetensors") and "connector" in f.lower()
            )
        except OSError:
            return []
        return [os.path.join(parent, f) for f in sibs if os.path.join(parent, f) != transformer1_path]

    # Tier 1: #95 introspection (hint_arch=None for cache-backed authoritative detection)
    if lib is not None and _eq.has_introspection_capi(lib, "qf_probe_checkpoint_capabilities_json"):
        probed = _eq.probe_checkpoint_capabilities_json(
            lib,
            transformer1_path,
            hint_arch=None,
            last_err_fn=last_err_fn,
            make_err_fn=make_err_fn,
        )
        if isinstance(probed, dict):
            if bool(probed.get("has_embedded_connector")) or (
                bool(probed.get("has_video_connector")) and bool(probed.get("has_audio_connector"))
            ):
                return resolved_main
            for cand in _sibling_connectors():
                c_probe = _eq.probe_checkpoint_capabilities_json(
                    lib,
                    cand,
                    hint_arch=None,
                    last_err_fn=last_err_fn,
                    make_err_fn=make_err_fn,
                )
                if isinstance(c_probe, dict):
                    kind = str(c_probe.get("component_kind") or "").strip().lower()
                    if (
                        kind in ("connector", "dit")
                        and (
                            bool(c_probe.get("has_embedded_connector"))
                            or (bool(c_probe.get("has_video_connector")) and bool(c_probe.get("has_audio_connector")))
                            or kind == "connector"
                        )
                    ):
                        return str(os.path.realpath(cand))
            # Tier-1 #95 authoritatively reported no embedded or sibling connector: NEVER fall through to Tier-2!
            return None

    # Tier 2: #95 unavailable -- check whether transformer1_path is a sealed stub
    if callable(read_header_fn):
        try:
            raw_hdr = read_header_fn(transformer1_path)
        except Exception:  # noqa: BLE001
            raw_hdr = None
        if isinstance(raw_hdr, tuple) and raw_hdr:
            hdr = raw_hdr[0]
        else:
            hdr = raw_hdr
        if isinstance(hdr, Mapping):
            meta = hdr.get("__metadata__")
            tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
            if tensors and is_sealed_quantfunc_stub(meta if isinstance(meta, Mapping) else None, tensors):
                sibs = _sibling_connectors()
                if sibs:
                    return str(os.path.realpath(sibs[0]))
                return resolved_main
    return None


_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024
_MAX_COMFY_QUANT_PAYLOAD_BYTES = 16384
_SUPPORTED_CONVROT_GROUPSIZE = 256
_ST_HEADER_CACHE_MAX_ENTRIES = 64
_ST_HEADER_CACHE_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_ST_HEADER_CACHE_MAX_ENTRY_BYTES = 8 * 1024 * 1024

_ST_HEADER_CACHE = OrderedDict()
_ST_HEADER_CACHE_LOCK = threading.Lock()
_ST_HEADER_CACHE_STATE = types.SimpleNamespace(cur_bytes=0)


def _canon_cache_path(path):
    try:
        return os.path.normcase(os.path.realpath(path))
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def _stat4(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _clone_safetensors_header(hdr):
    out = {}
    for k, v in hdr.items():
        if isinstance(v, dict):
            if k == "__metadata__":
                out[k] = copy.deepcopy(v)
            else:
                entry = {}
                for ek, ev in v.items():
                    if isinstance(ev, list):
                        entry[ek] = list(ev) if all(not isinstance(x, (dict, list)) for x in ev) else copy.deepcopy(ev)
                    elif isinstance(ev, dict):
                        entry[ek] = copy.deepcopy(ev)
                    else:
                        entry[ek] = ev
                out[k] = entry
        elif isinstance(v, list):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = v
    return out


def clear_safetensors_header_cache(_ctx=None):
    """Clear the bounded in-process safetensors header cache."""
    with _ST_HEADER_CACHE_LOCK:
        n = len(_ST_HEADER_CACHE)
        _ST_HEADER_CACHE.clear()
        _ST_HEADER_CACHE_STATE.cur_bytes = 0
    return n


_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_file_hints.st_header_cache",
    offload_vram=None,
    release_all=clear_safetensors_header_cache,
    holds_gpu_resources=False,
    symbols=("_ST_HEADER_CACHE",),
)


def _lookup_cached_header(canon_path, st_sig, strict):
    keys = ((canon_path, *st_sig, True),) if strict else (
        (canon_path, *st_sig, False),
        (canon_path, *st_sig, True),
    )
    with _ST_HEADER_CACHE_LOCK:
        for k in keys:
            val = _ST_HEADER_CACHE.get(k)
            if val is not None:
                _ST_HEADER_CACHE.move_to_end(k)
                return val
    return None


def _store_cached_header(canon_path, st_sig, strict, hdr, data_start, file_size, raw_hdr_len):
    if raw_hdr_len <= 0 or raw_hdr_len > _ST_HEADER_CACHE_MAX_ENTRY_BYTES:
        return
    if st_sig[1] == 0:
        return
    key = (canon_path, *st_sig, bool(strict))
    hdr_copy = _clone_safetensors_header(hdr)
    with _ST_HEADER_CACHE_LOCK:
        if strict:
            loose_key = (canon_path, *st_sig, False)
            old_loose = _ST_HEADER_CACHE.pop(loose_key, None)
            if old_loose is not None:
                _ST_HEADER_CACHE_STATE.cur_bytes = max(0, _ST_HEADER_CACHE_STATE.cur_bytes - old_loose[3])
        old = _ST_HEADER_CACHE.pop(key, None)
        if old is not None:
            _ST_HEADER_CACHE_STATE.cur_bytes = max(0, _ST_HEADER_CACHE_STATE.cur_bytes - old[3])
        while _ST_HEADER_CACHE and (
            len(_ST_HEADER_CACHE) >= _ST_HEADER_CACHE_MAX_ENTRIES
            or _ST_HEADER_CACHE_STATE.cur_bytes + raw_hdr_len > _ST_HEADER_CACHE_MAX_TOTAL_BYTES
        ):
            _, evicted = _ST_HEADER_CACHE.popitem(last=False)
            _ST_HEADER_CACHE_STATE.cur_bytes = max(0, _ST_HEADER_CACHE_STATE.cur_bytes - evicted[3])
        if _ST_HEADER_CACHE_STATE.cur_bytes + raw_hdr_len <= _ST_HEADER_CACHE_MAX_TOTAL_BYTES:
            _ST_HEADER_CACHE[key] = (hdr_copy, data_start, file_size, raw_hdr_len)
            _ST_HEADER_CACHE_STATE.cur_bytes += raw_hdr_len

_STRIP_CKPT_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_SUPPORTED_QUANT_FORMATS = frozenset({
    "int8_tensorwise",
    "asym_w4a8_int8",
    "asym_w4a8",
    "nvfp4",
})
_CONVROT_MIXED_FMT_HASH = "05fd57d66f96f870e282f42a00df88f472c07531ff92984aedcc9b8fcc0e5e75"
_V3_QUANT_FMT_HASHES = frozenset({
    "84e86d0f6ee92e4dfee80c9e3d898943b3ad8e1fe95955078e6dcd8fd904c938",
    "f183ca63ed2908b3e31bdfc2bb3179505f4a3b6a9715a9e53678d69f382bb35b",
})
_SUPPORTED_CONVROT_LINEAR_DTYPES = frozenset({"int8", "int4"})
_QUANT_INT_DTYPES = frozenset({"I8", "U8"})
PACKED_4BIT_WEIGHT_SUFFIXES = (".qweight", ".qweight_n64", ".qw_i4_packed", ".qw_fp4_packed")
LINEAR_WEIGHT_SUFFIXES = (".weight",) + PACKED_4BIT_WEIGHT_SUFFIXES
INT4_SCALE_SUFFIXES = (
    ".wscales",
    ".wcscales",
    ".wtscale",
    ".sw_i4",
    ".wscales_ue4m3_u8",
    ".wscales_ue4m3",
    ".wscales_f16",
    ".wtscale_f32",
)
_PACKED_4BIT_WEIGHT_SUFFIXES = PACKED_4BIT_WEIGHT_SUFFIXES
_INT4_SCALE_SUFFIXES = INT4_SCALE_SUFFIXES
_GPTQ_AWQ_FORBIDDEN_SUFFIXES = (".qzeros", ".g_idx")
_FP8_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
_DENSE_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})
_LORA_KEY_PREFIXES = (
    "lora_unet_",
    "lora_transformer_",
    "lora_te_",
    "lora_te1_",
    "lora_te2_",
    "lora_a.",
    "lora_b.",
    "lora_down.",
    "lora_up.",
)
_LORA_KEY_SUBSTRS = (".lora_a.", ".lora_b.", ".lora_down.", ".lora_up.", ".hada_", ".lokr_", ".oft_", ".boft_")
_UNCONDITIONAL_LEGACY_PREFIXES = (
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
)
_WAN21_EXCLUDED_HINTS = (
    "img_emb.",
    ".k_img.",
    ".v_img.",
    ".norm_k_img.",
    "condition_embedder.image_embedder.",
    ".attn2.add_k_proj.",
    ".attn2.add_v_proj.",
    ".attn2.norm_added_k.",
    "vace_blocks.",
    "vace_",
    "control_adapter.",
    "casual_audio_encoder.",
    "audio_proj.",
    "face_adapter.",
    "patch_embedding_pose.",
    "patch_embedding_mask.",
    "patch_embedding_global.",
    "lq_proj_in.",
    "ref_conv.",
)
_LEGACY_KEY_SUBSTRS = (".txt_mlp.", ".to_add_out.", ".img_mod.", ".txt_mod.")
_LEGACY_KEY_PREFIXES = (
    "double_blocks.",
    "single_blocks.",
    "blocks.0.self_attn.",
    "blocks.0.cross_attn.",
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
)
_WAN22_DIMS_CACHE = None
_SCAIL2_SPEC_CACHE = None
_SCAIL2_FORBIDDEN_EXT_HINTS = (
    "vace_",
    "control_adapter.",
    "casual_audio_encoder.",
    "audio_proj.",
    "face_adapter.",
    "patch_embedding_global.",
    "lq_proj_in.",
    "ref_conv.",
    "condition_embedder.image_embedder.",
    ".attn2.add_k_proj.",
    ".attn2.add_v_proj.",
    ".attn2.norm_added_k.",
    "double_blocks.",
    "single_blocks.",
    "input_blocks.",
    "middle_block.",
    "output_blocks.",
)
_SCAIL2_REQUIRED_ANCHORS = (
    "patch_embedding_mask.weight",
    "patch_embedding_pose.weight",
    "patch_embedding.weight",
    "head.modulation",
    "img_emb.proj.1.weight",
)
_SCAIL2_BLOCK_IDX_RE = re.compile(r"^blocks\.(\d+)\.")
_PLAIN_FLOAT_SCALE_DTYPES = frozenset({"F16", "BF16", "F32"})
_PACKED_8BIT_DTYPES = frozenset({"I8", "U8"})
_PACKED_32BIT_DTYPES = frozenset({"I32", "U32"})


def valid_packed_linear_in_dims(key, expected_dim, dtype=""):
    """Return allowed dim-1 input sizes for a 2-D linear weight (accounting for 4-bit packing)."""
    dim = int(expected_dim)
    dt = str(dtype or "").upper()
    if str(key).endswith(".weight"):
        return (dim,) if (dt and dt != "U8") else (dim, dim // 2)
    if dt in _PACKED_8BIT_DTYPES:
        return (dim, dim // 2)
    if not dt or dt in _PACKED_32BIT_DTYPES:
        return (dim, dim // 2, dim // 8)
    return (dim,)


def _scail2_allowed_geometry():
    global _SCAIL2_SPEC_CACHE
    if _SCAIL2_SPEC_CACHE is not None:
        return _SCAIL2_SPEC_CACHE
    mf_path = os.path.join(_PLUGIN_ROOT, "configs", "scail2", "qf_native.json")
    try:
        with open(mf_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        allowed = doc.get("allowed_geometries") or ()
        spec = dict(allowed[0]) if allowed and isinstance(allowed[0], dict) else {}
    except (OSError, ValueError, TypeError, KeyError):
        spec = {}
    _SCAIL2_SPEC_CACHE = spec
    return spec


def _wan22_allowed_dims():
    global _WAN22_DIMS_CACHE
    if _WAN22_DIMS_CACHE is not None:
        return _WAN22_DIMS_CACHE
    mf_path = os.path.join(_PLUGIN_ROOT, "configs", "wan-2.2", "qf_native.json")
    try:
        with open(mf_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        dims = frozenset(
            int(g["dim"])
            for g in (doc.get("allowed_geometries") or ())
            if isinstance(g, dict) and isinstance(g.get("dim"), int)
        )
    except (OSError, ValueError, TypeError, KeyError):
        dims = frozenset()
    _WAN22_DIMS_CACHE = dims
    return dims


def name_matches_hints(path, patterns, exclude=()):
    """True when basename(path) matches one of `patterns` and none of `exclude` (fnmatch, case-insensitive)."""
    base = os.path.basename(path).lower()
    if exclude and any(fnmatch.fnmatch(base, str(e).lower()) for e in exclude):
        return False
    return any(fnmatch.fnmatch(base, str(p).lower()) for p in patterns)


def _strip_ckpt_prefix(key):
    """Strip leading wrapper prefix once, longest-first."""
    for pfx in _STRIP_CKPT_PREFIXES:
        if key.startswith(pfx):
            return key[len(pfx):]
    return key


def _no_dup_hook(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key in safetensors header: {k!r}")
        out[k] = v
    return out


def _reject_const(val):
    raise ValueError(f"non-standard JSON constant {val!r} in safetensors header")


def _reject_nul_in_json_strings(obj, context):
    """Recursively reject NUL characters inside parsed JSON string keys or values."""
    if isinstance(obj, str):
        if "\x00" in obj:
            raise ValueError(f"JSON string contains NUL character in {context}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and "\x00" in k:
                raise ValueError(f"JSON key contains NUL character in {context}")
            _reject_nul_in_json_strings(v, context)
    elif isinstance(obj, list):
        for item in obj:
            _reject_nul_in_json_strings(item, context)


def strict_json_loads(text, *, context="JSON"):
    """Parse JSON rejecting NUL bytes (including \\u0000 escapes), duplicate keys, and NaN/Inf."""
    if "\x00" in text:
        raise ValueError(f"NUL byte inside {context}")
    obj = json.loads(text, object_pairs_hook=_no_dup_hook, parse_constant=_reject_const)
    if "\\u0000" in text:
        _reject_nul_in_json_strings(obj, context)
    return obj


def _open_regular_safetensors_stat(path):
    """Open path non-blockingly and verify S_ISREG via fstat, returning ``(fh, fst)``."""
    if not path or not isinstance(path, (str, bytes, os.PathLike)):
        raise ValueError(f"invalid checkpoint path: {path!r}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            raise ValueError(f"checkpoint path is not a regular file: {path!r}")
        fh = os.fdopen(fd, "rb")
        fd = -1
        return fh, st_fd
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _open_regular_safetensors(path):
    """Open path non-blockingly and verify S_ISREG via fstat (prevents FIFO/device DoS)."""
    fh, st_fd = _open_regular_safetensors_stat(path)
    return fh, st_fd.st_size


def _read_safetensors_header_from_fh(fh, file_size, max_bytes=_MAX_SAFETENSORS_HEADER_BYTES, *, strict=True):
    """Read and validate safetensors JSON header from an open regular file handle without oversized allocs."""
    limit = int(max_bytes)
    prefix_size = struct.calcsize("<Q")
    len_buf = fh.read(prefix_size)
    if len_buf[:4] == b"GGUF":
        raise ValueError("GGUF checkpoints are not supported (expected canonical quantized .safetensors)")
    if len(len_buf) < prefix_size:
        raise ValueError("file is too small to be a valid .safetensors checkpoint")
    hdr_len = struct.unpack("<Q", len_buf)[0]
    if hdr_len == 0:
        raise ValueError("safetensors header length is 0")
    if hdr_len > limit:
        raise ValueError(f"safetensors header length {hdr_len} exceeds {limit} byte limit")
    avail = file_size - prefix_size
    if hdr_len > avail:
        raise ValueError(f"truncated safetensors header ({hdr_len} > {avail} available bytes)")
    raw = fh.read(hdr_len)
    if len(raw) != hdr_len:
        raise ValueError(f"truncated safetensors header ({len(raw)} < {hdr_len} bytes)")
    if strict:
        if b"\x00" in raw:
            raise ValueError("NUL byte inside safetensors header")
        try:
            hdr = strict_json_loads(raw.decode("utf-8"), context="safetensors header")
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid safetensors header JSON: {exc}") from exc
    else:
        try:
            hdr = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid safetensors header JSON: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError("safetensors header must be a JSON object")
    return hdr, prefix_size + hdr_len


def read_safetensors_header_cached(path, *, max_bytes=_MAX_SAFETENSORS_HEADER_BYTES, strict=True):
    """Read and validate a safetensors header using bounded stat-keyed LRU cache; returns cloned (hdr, data_start, file_size)."""
    if not path or not isinstance(path, (str, bytes, os.PathLike)):
        raise ValueError(f"invalid checkpoint path: {path!r}")
    limit = int(max_bytes)
    st_pre = None
    try:
        st_pre = os.stat(path)
    except OSError:
        st_pre = None
    if st_pre is not None and stat.S_ISREG(st_pre.st_mode) and st_pre.st_ino != 0:
        canon_path = _canon_cache_path(path)
        cached = _lookup_cached_header(canon_path, _stat4(st_pre), strict)
        if cached is not None:
            hdr_tpl, data_start, file_size, raw_hdr_len = cached
            if raw_hdr_len > limit:
                raise ValueError(f"safetensors header length {raw_hdr_len} exceeds {limit} byte limit")
            return _clone_safetensors_header(hdr_tpl), data_start, file_size
    fh, fst_pre = _open_regular_safetensors_stat(path)
    with fh:
        file_size = fst_pre.st_size
        hdr, data_start = _read_safetensors_header_from_fh(fh, file_size, max_bytes=limit, strict=strict)
        fst_post = os.fstat(fh.fileno())
    raw_hdr_len = data_start - struct.calcsize("<Q")
    if (
        fst_pre.st_ino != 0
        and st_pre is not None
        and _stat4(st_pre) == _stat4(fst_pre)
        and _stat4(fst_pre) == _stat4(fst_post)
    ):
        _store_cached_header(_canon_cache_path(path), _stat4(fst_pre), strict, hdr, data_start, file_size, raw_hdr_len)
    return _clone_safetensors_header(hdr), data_start, file_size


def read_safetensors_header_entries(fh, file_size, *, path="", max_bytes=_MAX_SAFETENSORS_HEADER_BYTES):
    """Parse safetensors header and validate tensor entries, returning ``(tensors, metadata, data_start)``."""
    limit = int(max_bytes)
    fst_pre = None
    if path:
        try:
            fst_pre = os.fstat(fh.fileno())
        except (AttributeError, OSError, ValueError):
            fst_pre = None
    cacheable = (
        bool(path)
        and fst_pre is not None
        and stat.S_ISREG(fst_pre.st_mode)
        and fst_pre.st_ino != 0
        and int(file_size) == fst_pre.st_size
    )
    canon_path = _canon_cache_path(path) if cacheable else ""
    hdr = None
    data_start = 0
    if cacheable:
        cached = _lookup_cached_header(canon_path, _stat4(fst_pre), True)
        if cached is not None:
            hdr_tpl, data_start, _cached_fsize, raw_hdr_len = cached
            if raw_hdr_len > limit:
                raise ValueError(f"safetensors header length {raw_hdr_len} exceeds {limit} byte limit")
            hdr = hdr_tpl
    if hdr is None:
        hdr, data_start = _read_safetensors_header_from_fh(fh, file_size, max_bytes=limit, strict=True)
        if cacheable:
            try:
                fst_post = os.fstat(fh.fileno())
            except (AttributeError, OSError, ValueError):
                fst_post = None
            if fst_post is not None and _stat4(fst_pre) == _stat4(fst_post):
                _store_cached_header(
                    canon_path,
                    _stat4(fst_pre),
                    True,
                    hdr,
                    data_start,
                    file_size,
                    data_start - struct.calcsize("<Q"),
                )
    payload_len = file_size - data_start
    metadata = {}
    tensors = {}
    label = path or "<safetensors>"
    for k, v in hdr.items():
        if k == "__metadata__":
            if isinstance(v, dict):
                metadata = copy.deepcopy(v)
            continue
        if not isinstance(v, dict) or "dtype" not in v or "shape" not in v or "data_offsets" not in v:
            raise ValueError(f"malformed tensor entry {k!r} in {label!r}")
        shape = v["shape"]
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise ValueError(f"invalid shape for {k!r} in {label!r}")
        offs = v["data_offsets"]
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offs)
        ):
            raise ValueError(f"invalid data_offsets for {k!r} in {label!r}")
        lo, hi = int(offs[0]), int(offs[1])
        if lo < 0 or hi < lo or hi > payload_len:
            raise ValueError(f"out-of-range offsets for {k!r} in {label!r}")
        tensors[str(k)] = {"dtype": str(v["dtype"]), "shape": [int(d) for d in shape], "data_offsets": (lo, hi)}
    return tensors, metadata, data_start


def read_safetensors_header_safe(path, max_bytes=_MAX_SAFETENSORS_HEADER_BYTES):
    """Read and validate a safetensors header safely (bounded <= 128 MiB); returns (hdr, data_start, file_size)."""
    return read_safetensors_header_cached(path, max_bytes=max_bytes, strict=True)


def has_any_linear_weight(tensors, stems):
    """Return True if any stem has a dense or packed linear weight tensor key in `tensors`."""
    return any(f"{stem}{suf}" in tensors for stem in stems for suf in LINEAR_WEIGHT_SUFFIXES)


def has_valid_managed_kv_quant(meta, tensors, *, err_prefix=""):
    """Validate managed-kv quantized checkpoint metadata and quantized weight/scale presence."""
    if not (isinstance(meta, dict) and str(meta.get("quantfunc_metadata_kv", "")).strip() == "1"):
        return False
    if any(k.endswith(_GPTQ_AWQ_FORBIDDEN_SUFFIXES) for k in tensors):
        raise ValueError(f"{err_prefix}unsupported GPTQ/AWQ checkpoint (.qzeros/.g_idx tensors are not supported)")
    model_id = str(meta.get("quantfunc_model_id", "")).strip()
    has_quant_w = any(
        k.endswith(".weight") and isinstance(info, dict) and info.get("dtype") in _QUANT_INT_DTYPES
        for k, info in tensors.items()
    )
    has_w_scale = any(k.endswith(".weight_scale") for k in tensors)
    return bool(model_id and has_quant_w and has_w_scale)


def validate_quant_entry(obj, source, *, expected_convrot_groupsize=_SUPPORTED_CONVROT_GROUPSIZE):
    """Validate one quantization descriptor dict (from _quantization_metadata or .comfy_quant)."""
    if not isinstance(obj, dict):
        raise ValueError(f"malformed quant metadata entry in {source}")
    fmt = obj.get("format")
    if not isinstance(fmt, str) or not fmt:
        raise ValueError(f"missing quant 'format' in {source}")
    fmt_hash = hashlib.sha256(fmt.encode("utf-8")).hexdigest()
    is_convrot_mixed = fmt_hash == _CONVROT_MIXED_FMT_HASH
    is_v3_quant = fmt_hash in _V3_QUANT_FMT_HASHES
    if fmt not in _SUPPORTED_QUANT_FORMATS and not is_convrot_mixed and not is_v3_quant:
        raise ValueError(f"unsupported quant format {fmt!r} in {source}")
    if is_convrot_mixed:
        ld = obj.get("linear_dtype")
        if ld is not None and ld != "" and ld not in _SUPPORTED_CONVROT_LINEAR_DTYPES:
            raise ValueError(f"unsupported linear_dtype {ld!r} in {source}")
    if obj.get("convrot") is True and "convrot_groupsize" in obj:
        gs = obj["convrot_groupsize"]
        exp = int(expected_convrot_groupsize)
        if type(gs) is not int or gs != exp:
            raise ValueError(f"unsupported convrot_groupsize {gs!r} in {source} (expected {exp})")


def _validate_quant_entry(obj, source):
    validate_quant_entry(obj, source)


def detect_family_from_keys(stripped_keys, *, tensor_shapes=None, tensor_dtypes=None):
    """Identify target QuantFunc transformer family from stripped tensor keys, or None if foreign/unknown."""
    keys = set(stripped_keys)
    if not keys:
        return None

    for k in keys:
        kl = k.lower()
        if any(kl.startswith(p) for p in _LORA_KEY_PREFIXES) or any(s in kl for s in _LORA_KEY_SUBSTRS):
            raise ValueError("file contains LoRA adapter weights, not a base transformer checkpoint")

    def has_exact(name):
        return name in keys

    def has_prefix(pfx):
        return any(k.startswith(pfx) for k in keys)

    def has_substr(sub):
        return any(sub in k for k in keys)

    # Stage 0: Unconditional hard rejections (Legacy UNet, Wan 2.1 CLIP/VACE, Ideogram 4.0, Lumina-2.0, FLUX.1)
    if any(has_prefix(p) for p in _UNCONDITIONAL_LEGACY_PREFIXES):
        raise ValueError("legacy or non-QuantFunc model architecture detected")

    # SCAIL-2 (6-anchor conjunction) MUST run strictly BEFORE the generic Wan 2.1/extension
    # rejection below so SCAIL-2 checkpoints carrying patch_embedding_pose/mask are recognized
    # instead of being refused as generic Wan 2.1. Legacy SCAIL-Preview (missing
    # patch_embedding_mask.weight) and mixed extension checkpoints still fall through and fail closed.
    if (
        all(has_exact(k) for k in _SCAIL2_REQUIRED_ANCHORS)
        and has_any_linear_weight(keys, ("blocks.0.cross_attn.k_img",))
        and not any(has_substr(h) for h in _SCAIL2_FORBIDDEN_EXT_HINTS)
    ):
        if isinstance(tensor_shapes, dict):
            spec = _scail2_allowed_geometry()
            if spec:
                exp_dim = int(spec["dim"])
                exp_in = int(spec["in_dim"])
                exp_mask = int(spec["mask_dim"])
                exp_out = int(spec["out_dim"])
                exp_patch = [int(v) for v in spec["patch_size"]]
                patch_area = 1
                for pv in exp_patch:
                    patch_area *= pv
                for pkey, exp_c in (
                    ("patch_embedding.weight", exp_in),
                    ("patch_embedding_pose.weight", exp_in),
                    ("patch_embedding_mask.weight", exp_mask),
                ):
                    pshape = tensor_shapes.get(pkey)
                    if isinstance(pshape, (list, tuple)) and pshape:
                        if (
                            len(pshape) != 5
                            or int(pshape[0]) != exp_dim
                            or int(pshape[1]) != exp_c
                            or [int(v) for v in pshape[2:]] != exp_patch
                        ):
                            raise ValueError(
                                f"unsupported SCAIL-2 geometry on {pkey!r}: shape={list(pshape)}"
                            )
                hshape = tensor_shapes.get("head.head.weight")
                if isinstance(hshape, (list, tuple)) and hshape:
                    if (
                        len(hshape) != 2
                        or int(hshape[0]) != exp_out * patch_area
                        or int(hshape[1]) != exp_dim
                    ):
                        raise ValueError(
                            f"unsupported SCAIL-2 geometry on 'head.head.weight': shape={list(hshape)}"
                        )
                exp_layers = int(spec["num_layers"]) if "num_layers" in spec else None
                if exp_layers is not None:
                    blk_indices = {
                        int(m.group(1))
                        for k in keys
                        if (m := _SCAIL2_BLOCK_IDX_RE.match(k)) is not None
                    }
                    if blk_indices != set(range(exp_layers)):
                        raise ValueError(
                            f"unsupported SCAIL-2 geometry: block indices must be contiguous 0..{exp_layers - 1} "
                            f"(found {len(blk_indices)} blocks)"
                        )
                exp_ffn = int(spec["ffn_dim"]) if "ffn_dim" in spec else None
                if exp_ffn is not None:
                    ffn_layers = range(exp_layers) if exp_layers is not None else (0,)
                    for blk_i in ffn_layers:
                        ffn_key = next(
                            (
                                f"blocks.{blk_i}.ffn.0{suf}"
                                for suf in LINEAR_WEIGHT_SUFFIXES
                                if f"blocks.{blk_i}.ffn.0{suf}" in tensor_shapes
                            ),
                            None,
                        )
                        if ffn_key is None:
                            raise ValueError(
                                f"unsupported SCAIL-2 geometry: missing 'blocks.{blk_i}.ffn.0' linear weight"
                            )
                        fshape = tensor_shapes.get(ffn_key)
                        fdtype = str((tensor_dtypes or {}).get(ffn_key) or "")
                        valid_ffn_in = valid_packed_linear_in_dims(ffn_key, exp_dim, fdtype)
                        if (
                            not isinstance(fshape, (list, tuple))
                            or len(fshape) != 2
                            or int(fshape[0]) != exp_ffn
                            or int(fshape[1]) not in valid_ffn_in
                        ):
                            raise ValueError(
                                f"unsupported SCAIL-2 geometry on {ffn_key!r}: shape={list(fshape) if isinstance(fshape, (list, tuple)) else fshape}"
                            )
        return "scail2"

    if any(has_substr(h) for h in _WAN21_EXCLUDED_HINTS):
        raise ValueError("legacy or unsupported Wan 2.1 / extension checkpoint architecture detected")

    if has_prefix("input_proj.") and has_prefix("llm_cond_proj.") and not (
        has_prefix("ref_latent_proj.") and has_prefix("reference_latent_indicator.")
    ):
        raise ValueError("unsupported Ideogram 4.0 checkpoint architecture detected (only Ideogram 4.6 dev is supported)")

    if (
        has_exact("dec_net.cond_embed.weight")
        or has_exact("clip_text_pooled_proj.0.weight")
        or has_substr("__ming_image__")
    ):
        raise ValueError("unsupported Lumina/PixelSpace/NewBie/MingImage variant detected")

    # Qwen-Image family MUST run BEFORE the Stage 0 FLUX.1 `time_text_embed.` probe because
    # real Diffusers Qwen-Image (60L) and Qwen-Image-2.1 checkpoints legitimately carry
    # `time_text_embed.timestep_embedder.*` and `time_text_embed.addition_t_embedding.*`.
    # Guard strictly against FLUX-exclusive keys so FLUX.1/2/3 & mixed FLUX layouts still
    # route deterministically to the FLUX.1 fail-closed rejection and FLUX.2/3 probes.
    has_flux_exclusive_block = (
        has_prefix("double_blocks.")
        or has_prefix("single_blocks.")
        or has_prefix("single_transformer_blocks.")
        or has_prefix("double_stream_modulation_img.")
        or has_prefix("double_stream_modulation_txt.")
        or has_prefix("single_stream_modulation.")
        or has_prefix("content_mode_blocks.")
        or has_prefix("vector_in.")
        or has_substr(".norm1.linear.")
    )
    if not has_flux_exclusive_block:
        # Qwen-Image-2.1 (single-stream MMDiT)
        if has_prefix("txt_in.text_norm.") and (
            has_prefix("modulation.1.") or has_prefix("transformer_blocks.0.img_mlp.gate_up.")
        ):
            return "qwenimage21"
        # Qwen-Image / Qwen-Image-Edit (60L dual-stream MMDiT; distinct from Qwen-Image-2.1)
        if (
            has_prefix("img_in.")
            and has_prefix("txt_norm.")
            and has_prefix("txt_in.")
            and (
                has_substr(".img_mod.")
                or has_substr(".txt_mod.")
                or has_substr(".attn.add_q_proj.")
                or has_prefix("transformer_blocks.0.img_mod.")
            )
            and not (has_prefix("txt_in.text_norm.") or has_prefix("modulation.1."))
        ):
            return "qwen-image"

    has_flux2_anchors = (
        (has_prefix("double_stream_modulation_img.lin.") or has_prefix("double_stream_modulation_img.linear."))
        and (has_prefix("double_stream_modulation_txt.lin.") or has_prefix("double_stream_modulation_txt.linear."))
        and (has_prefix("single_stream_modulation.lin.") or has_prefix("single_stream_modulation.linear."))
    )
    if (
        has_prefix("vector_in.")
        or has_prefix("single_blocks.0.modulation.")
        or (has_prefix("double_blocks.") and (has_substr(".img_mod.") or has_substr(".txt_mod.")))
        or has_prefix("transformer_blocks.0.norm1.linear.")
        or has_prefix("single_transformer_blocks.0.norm.linear.")
        or has_prefix("time_text_embed.")
    ) and not has_flux2_anchors:
        raise ValueError("legacy FLUX.1 or non-QuantFunc model architecture detected")

    # Stage 1: v0.0.27 7 new families in strict priority order
    # 1a. FLUX.3 Image (3-anchor conjunction; checked before FLUX.2)
    if (
        has_prefix("content_mode_blocks.image.0.")
        and has_prefix("txt_mode_blocks.0.")
        and has_prefix("single_stream_modulations.txt.")
        and not has_prefix("double_stream_modulation_img.")
    ):
        return "flux3"

    # 1b. FLUX.2 (Klein 4B/9B & Dev 32B; 3-anchor conjunction; allows Diffusers .to_add_out.)
    if has_flux2_anchors and not (
        has_prefix("vector_in.")
        or has_substr(".img_mod.")
        or has_substr(".txt_mod.")
        or has_prefix("single_blocks.0.modulation.")
        or has_prefix("transformer_blocks.0.norm1.linear.")
        or has_prefix("single_transformer_blocks.0.norm.linear.")
        or has_prefix("time_text_embed.")
    ):
        return "flux2"

    # 1c. FIBO 2.0 (Dev & Edit-Turbo)
    if (
        has_exact("perceiver.latent_queries")
        and (has_prefix("layers.0.attention.qkv.") or has_prefix("layers.0.attention.to_q."))
        and has_prefix("final_layer.linear.")
        and not (
            has_prefix("cap_embedder.")
            or has_exact("cap_pad_token")
            or has_exact("x_pad_token")
            or has_prefix("context_refiner.")
            or has_prefix("shared_block_modulation.")
            or has_prefix("video_head_modulation.")
        )
    ):
        return "fibo2"

    # 1d. Ideogram 4.6 dev (4-key conjunction)
    if (
        has_exact("ref_latent_proj.weight")
        and has_exact("reference_latent_indicator.weight")
        and has_exact("embed_image_indicator.weight")
        and has_exact("input_proj.weight")
    ):
        return "ideogram46"

    # 1e. Z-Image (Turbo / Base / Omni; excludes Lumina-2.0 lacking refiners)
    if has_exact("cap_pad_token") and has_exact("x_pad_token"):
        if (
            has_prefix("noise_refiner.0.")
            and has_prefix("context_refiner.0.")
            and (has_prefix("layers.0.attention.qkv.") or has_prefix("layers.0.attention.to_q."))
        ):
            return "zimage"
        raise ValueError("unsupported Lumina-2.0 / non-Z-Image checkpoint architecture detected")

    # 1f. Wan 2.2 (A14B T2V/I2V & TI2V-5B; excludes Wan 2.1; Qwen-Image handled before Stage 0 FLUX.1 probe)
    if (has_exact("head.modulation") or has_exact("scale_shift_table")) and (
        has_prefix("blocks.0.self_attn.") or has_prefix("blocks.0.attn1.")
    ):
        if isinstance(tensor_shapes, dict):
            allowed_dims = _wan22_allowed_dims()
            if allowed_dims:
                for dim_key in (
                    "patch_embedding.weight",
                    *(
                        f"{stem}{suf}"
                        for stem in ("blocks.0.self_attn.q", "blocks.0.attn1.to_q")
                        for suf in LINEAR_WEIGHT_SUFFIXES
                    ),
                ):
                    dim_shape = tensor_shapes.get(dim_key)
                    if isinstance(dim_shape, (list, tuple)) and dim_shape:
                        if int(dim_shape[0]) not in allowed_dims:
                            raise ValueError(
                                f"legacy or unsupported Wan geometry dim={int(dim_shape[0])} "
                                f"on {dim_key!r} (only Wan 2.2 is supported)"
                            )
                        break
        return "wan"

    # Stage 2: Existing 6 families in original priority order
    # 2a. LTX-2.5 (audio+video DiT: requires LTX-2.5 audio keys alongside transformer blocks)
    has_ltx_audio = (
        has_substr(".audio_attn1.")
        or has_substr(".audio_to_video_attn.")
        or has_substr(".video_to_audio_attn.")
        or has_prefix("av_cross_attn_video_scale_shift.")
        or has_prefix("av_ca_video_scale_shift_adaln_single.")
        or has_prefix("audio_patchify_proj.")
        or has_prefix("audio_proj_in.")
    )
    if has_prefix("transformer_blocks.0.") and has_ltx_audio:
        return "ltx2"

    # 2b. MiniMax-H3 (AV vs Image-only)
    has_h3 = (
        has_exact("adaln_t_table")
        or has_prefix("token_refiner.")
        or has_prefix("adaln_fold_basis.")
        or (
            has_prefix("blocks.0.attn.qkv_proj.")
            and (has_prefix("blocks.0.adaln_proj.") or has_prefix("blocks.0.mlp.fc1."))
        )
        or (
            has_prefix("transformer_blocks.0.attn.qkv_proj.")
            and (has_prefix("transformer_blocks.0.adaln_proj.") or has_prefix("transformer_blocks.0.mlp.fc1."))
        )
    )
    if has_h3:
        has_h3_audio = (
            has_prefix("audio_patch_proj.")
            or has_exact("final_layer.audio_out.weight")
            or has_prefix("final_layer.audio_out.")
        )
        return "minimax-h3" if has_h3_audio else "minimax-h3-image"

    # 2c. MOSS-Image
    if has_exact("shared_block_modulation.weight") and (
        has_exact("video_head_modulation.weight") or has_prefix("layers.0.proj.ffn_up_gate.")
    ):
        return "moss-image"

    # 2d. Krea-2
    if (
        has_prefix("text_fusion.projector.")
        or has_prefix("text_fusion.layerwise_blocks.")
        or has_prefix("txtfusion.projector.")
        or has_prefix("txtfusion.layerwise_blocks.")
        or (
            has_prefix("transformer_blocks.0.attn.to_gate.")
            and has_prefix("transformer_blocks.0.ff.gate.")
        )
        or (
            (has_prefix("blocks.0.attn.wq.") or has_prefix("blocks.0.attn.gate."))
            and has_prefix("blocks.0.mlp.gate.")
        )
    ):
        return "krea2"

    # Stage 3: Fallback legacy architecture rejection (protects bare FLUX.1 / bare Wan / old Qwen)
    if any(has_substr(s) for s in _LEGACY_KEY_SUBSTRS) or any(has_prefix(p) for p in _LEGACY_KEY_PREFIXES):
        raise ValueError("legacy or non-QuantFunc model architecture detected")

    return None


def _is_valid_scail2_plaintext_format(meta, tensors):
    """Allow standard plaintext FP16/BF16 and scalar-scaled FP8 (E4M3) for verified SCAIL-2 headers only."""
    if isinstance(meta, dict) and (
        "quantfunc_metadata_kv" in meta
        or "qf_sealed" in meta
        or "_quantization_metadata" in meta
        or "qf_key_schema" in meta
    ):
        return False
    if any(
        k.endswith(".comfy_quant")
        or k.endswith(_PACKED_4BIT_WEIGHT_SUFFIXES)
        or k.endswith(_GPTQ_AWQ_FORBIDDEN_SUFFIXES)
        for k in tensors
    ):
        return False
    # Block-scaled / non-scalar weight_scale tensors (e.g. U8 MXFP8 or 2D F32 [40, 40]) are not plaintext.
    for k, info in tensors.items():
        if not k.endswith(".weight_scale"):
            continue
        if not isinstance(info, dict) or info.get("dtype") not in _PLAIN_FLOAT_SCALE_DTYPES:
            return False
        ws_shape = info.get("shape")
        if not isinstance(ws_shape, list) or len(ws_shape) >= 1:
            return False

    weight_items = [
        (k, info)
        for k, info in tensors.items()
        if k.endswith(".weight") and isinstance(info, dict) and info.get("dtype")
    ]
    if not weight_items:
        return False

    scale_keys = {k for k in tensors if k.endswith(".scale_weight")}
    dtypes = {str(info["dtype"]) for _k, info in weight_items}
    if dtypes.issubset(_PLAIN_FLOAT_SCALE_DTYPES):
        return not scale_keys

    if "F8_E4M3" not in dtypes:
        return False
    if any(k.endswith(".weight_scale") for k in tensors):
        return False
    if not dtypes.issubset(_PLAIN_FLOAT_SCALE_DTYPES | {"F8_E4M3"}):
        return False
    expected_scale_keys = set()
    for wkey, info in weight_items:
        if info["dtype"] != "F8_E4M3":
            continue
        scale_key = f"{wkey[:-len('.weight')]}.scale_weight"
        expected_scale_keys.add(scale_key)
        scale_info = tensors.get(scale_key)
        scale_shape = scale_info.get("shape") if isinstance(scale_info, dict) else None
        is_scalar = isinstance(scale_shape, list) and (
            scale_shape == []
            or (len(scale_shape) == 1 and type(scale_shape[0]) is int and scale_shape[0] == 1)
        )
        if (
            not isinstance(scale_info, dict)
            or scale_info.get("dtype") not in _PLAIN_FLOAT_SCALE_DTYPES
            or not is_scalar
        ):
            return False
    return scale_keys == expected_scale_keys


def _check_canonical_weight_format(fh, hdr, data_start, file_size, tensors, *, expect_family=None):
    """Fail-closed validation of canonical quantization metadata/tensors using open file handle `fh`."""
    meta = hdr.get("__metadata__")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("safetensors __metadata__ must be a JSON object")

    allow_scail2_plaintext = canonical_family(expect_family) == "scail2"
    if allow_scail2_plaintext and _is_valid_scail2_plaintext_format(meta, tensors):
        return

    fp8_weights = sorted({
        str(info.get("dtype"))
        for k, info in tensors.items()
        if k.endswith(".weight") and isinstance(info, dict) and info.get("dtype") in _FP8_DTYPES
    })
    if fp8_weights:
        raise ValueError(
            f"unsupported FP8 weights (dtypes {fp8_weights}; only canonical quantized checkpoints are supported)"
        )

    has_valid_qmeta = False
    if isinstance(meta, dict) and "_quantization_metadata" in meta:
        raw_qm = meta["_quantization_metadata"]
        try:
            qm = json.loads(raw_qm) if isinstance(raw_qm, str) else raw_qm
        except ValueError as exc:
            raise ValueError(f"invalid _quantization_metadata JSON: {exc}") from exc
        layers = qm.get("layers") if isinstance(qm, dict) else None
        if not isinstance(layers, dict) or not layers:
            raise ValueError("empty or malformed _quantization_metadata.layers")
        for layer_name, layer_cfg in layers.items():
            _validate_quant_entry(layer_cfg, f"_quantization_metadata[{layer_name!r}]")
        has_valid_qmeta = True

    has_valid_qweight = False
    qw_keys = [k for k in tensors if k.endswith(_PACKED_4BIT_WEIGHT_SUFFIXES)]
    if qw_keys:
        if any(k.endswith(_GPTQ_AWQ_FORBIDDEN_SUFFIXES) for k in tensors):
            raise ValueError("unsupported GPTQ/AWQ checkpoint (.qzeros/.g_idx tensors are not supported)")
        bad_qw = sorted({
            str(info.get("dtype")) if isinstance(info, dict) else type(info).__name__
            for k in qw_keys
            for info in (tensors[k],)
            if not isinstance(info, dict) or info.get("dtype") not in _QUANT_INT_DTYPES
        })
        if bad_qw:
            raise ValueError(f"unsupported qweight dtype(s) {bad_qw} (expected QuantFunc INT4 I8/U8)")
        if not any(k.endswith(_INT4_SCALE_SUFFIXES) for k in tensors):
            raise ValueError("qweight checkpoint lacks required QuantFunc INT4 scale tensors")
        has_valid_qweight = True

    has_valid_managed_kv = has_valid_managed_kv_quant(meta, tensors)

    has_valid_comfy_quant = False
    cq_keys = [k for k in tensors if k.endswith(".comfy_quant")]
    if cq_keys:
        has_payload = file_size > data_start
        cq_reads = []
        for k in cq_keys:
            info = tensors.get(k)
            if not isinstance(info, dict):
                raise ValueError(f"malformed tensor entry for {k!r}")
            sib_key = f"{k[:-len('.comfy_quant')]}.weight"
            sib_info = tensors.get(sib_key)
            if sib_info is not None:
                sib_dt = sib_info.get("dtype") if isinstance(sib_info, dict) else None
                if sib_dt not in _QUANT_INT_DTYPES:
                    raise ValueError(
                        f"unsupported sibling weight dtype {sib_dt!r} for {k!r} (expected I8/U8 quantized weight)"
                    )
            elif not has_payload:
                raise ValueError(f"header-only .comfy_quant entry {k!r} lacks quantized sibling .weight")

            offsets = info.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"malformed data_offsets for {k!r}")
            begin, end = offsets[0], offsets[1]
            if isinstance(begin, bool) or isinstance(end, bool) or not (isinstance(begin, int) and isinstance(end, int)):
                raise ValueError(f"non-integer data_offsets for {k!r}")
            if begin < 0 or end <= begin or (end - begin) > _MAX_COMFY_QUANT_PAYLOAD_BYTES:
                raise ValueError(f"invalid .comfy_quant byte range [{begin}, {end}] for {k!r}")
            if has_payload:
                if info.get("dtype") != "U8":
                    raise ValueError(f"invalid .comfy_quant dtype {info.get('dtype')!r} for {k!r}")
                if data_start + end > file_size:
                    raise ValueError(f"truncated .comfy_quant tensor payload for {k!r}")
                cq_reads.append((begin, end, k))

        if has_payload:
            cq_reads.sort(key=lambda item: item[0])
            for begin, end, k in cq_reads:
                fh.seek(data_start + begin)
                raw_cq = fh.read(end - begin)
                if len(raw_cq) != end - begin:
                    raise ValueError(f"truncated .comfy_quant payload read for {k!r}")
                stripped_cq = raw_cq.strip(b"\x00")
                if not stripped_cq:
                    raise ValueError(f"empty or zero-filled .comfy_quant payload for {k!r}")
                try:
                    cq_obj = json.loads(stripped_cq.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise ValueError(f"invalid .comfy_quant JSON in {k!r}: {exc}") from exc
                _validate_quant_entry(cq_obj, k)
        has_valid_comfy_quant = True

    if has_valid_qweight or has_valid_qmeta or has_valid_comfy_quant or has_valid_managed_kv:
        return

    weight_dtypes = sorted({
        str(info.get("dtype"))
        for k, info in tensors.items()
        if k.endswith(".weight") and isinstance(info, dict) and info.get("dtype")
    })
    if weight_dtypes and all(dt in _DENSE_FLOAT_DTYPES for dt in weight_dtypes):
        raise ValueError(
            f"unquantized/dense checkpoint weights (dtypes {weight_dtypes}) are not supported"
        )
    raise ValueError("checkpoint lacks canonical QuantFunc / ConvRot / INT4 quantization metadata or tensors")


def _active_loaded_engine_lib(explicit_lib=None):
    if explicit_lib is not None:
        return explicit_lib
    if _rs._LIB is not None:
        return _rs._LIB
    _root_pkg = __package__.split(".qf_internal", 1)[0] if (__package__ and ".qf_internal" in __package__) else ""
    for mod_name in (f"{_root_pkg}.qf_engine" if _root_pkg else "qf_engine", "qf_engine"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            lib = getattr(mod, "_LIB", None)
            if lib is not None:
                return lib
    return None


def _detect_family_from_tensors_dict(tensors):
    stripped = [_strip_ckpt_prefix(k) for k in tensors]
    tensor_shapes = {
        _strip_ckpt_prefix(k): v.get("shape")
        for k, v in tensors.items()
        if isinstance(v, dict) and isinstance(v.get("shape"), list)
    }
    tensor_dtypes = {
        _strip_ckpt_prefix(k): v.get("dtype")
        for k, v in tensors.items()
        if isinstance(v, dict) and isinstance(v.get("dtype"), str)
    }
    return detect_family_from_keys(stripped, tensor_shapes=tensor_shapes, tensor_dtypes=tensor_dtypes)


def verify_checkpoint_header_for_family(
    path,
    expect_family,
    *,
    model_config="",
    transformer_name="",
    expected_patterns=(),
    lib=None,
):
    """Fail-closed header preflight verifying target family signature and supported canonical quant format."""
    label = transformer_name or os.path.basename(str(path or ""))
    try:
        fh, fst_pre = _open_regular_safetensors_stat(path)
        file_size = fst_pre.st_size
        with fh:
            hdr = None
            data_start = 0
            canon_path = _canon_cache_path(path) if fst_pre.st_ino != 0 else ""
            if fst_pre.st_ino != 0:
                cached = _lookup_cached_header(canon_path, _stat4(fst_pre), True)
                if cached is not None:
                    hdr_tpl, data_start, _cached_fsize, raw_hdr_len = cached
                    if raw_hdr_len > _MAX_SAFETENSORS_HEADER_BYTES:
                        raise ValueError(
                            f"safetensors header length {raw_hdr_len} exceeds {_MAX_SAFETENSORS_HEADER_BYTES} byte limit"
                        )
                    hdr = _clone_safetensors_header(hdr_tpl)
            if hdr is None:
                hdr, data_start = _read_safetensors_header_from_fh(fh, file_size)
                fst_post = os.fstat(fh.fileno())
                if fst_pre.st_ino != 0 and _stat4(fst_pre) == _stat4(fst_post):
                    _store_cached_header(
                        canon_path,
                        _stat4(fst_pre),
                        True,
                        hdr,
                        data_start,
                        file_size,
                        data_start - struct.calcsize("<Q"),
                    )
            tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
            if not tensors:
                raise ValueError("safetensors header contains no tensors")
            probed = probe_or_verify_sealed_family_header(
                path,
                expect_family,
                hdr=hdr,
                data_start=data_start,
                file_size=file_size,
                lib=_active_loaded_engine_lib(lib),
                detected_family_fn=_detect_family_from_tensors_dict,
            )
            if probed is not None:
                return probed
            detected = _detect_family_from_tensors_dict(tensors)
            if detected is None:
                raise ValueError(
                    f"tensor keys do not match target family '{expect_family}' "
                    f"(refusing VAE, TextEncoder/CLIP, or unrecognized model)"
                )
            if detected != expect_family:
                raise ValueError(
                    f"checkpoint architecture is '{detected}', expected '{expect_family}'"
                )
            _check_canonical_weight_format(
                fh, hdr, data_start, file_size, tensors, expect_family=detected
            )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"qf_native: transformer1={label!r} does not look like a '{model_config}' "
            f"transformer1 weight ({exc}; expected a name matching {list(expected_patterns)} or a valid "
            f"'{expect_family}' canonical checkpoint header)."
        ) from exc
