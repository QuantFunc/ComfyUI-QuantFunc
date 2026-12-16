"""Transformer file hints & canonical checkpoint header preflight.

Shared by the loader core (`__init__._run_family_load`) and `tests/published_names_test.py`, so the test that pins
every file we PUBLISH on ModelScope to its preset exercises exactly the production filename match, while renamed
community canonical checkpoints that miss filename hints are validated strictly against their safetensors header
(architecture tensor-key signature + supported canonical weight format) before reaching the C engine.
Dependency-free on purpose (stdlib only; tests import it without ComfyUI)."""
import fnmatch
import hashlib
import json
import os
import stat
import struct

_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024
_MAX_COMFY_QUANT_PAYLOAD_BYTES = 16384
_SUPPORTED_CONVROT_GROUPSIZE = 256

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


def _wan22_allowed_dims():
    global _WAN22_DIMS_CACHE
    if _WAN22_DIMS_CACHE is not None:
        return _WAN22_DIMS_CACHE
    mf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "wan-2.2", "qf_native.json")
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
    _reject_nul_in_json_strings(obj, context)
    return obj


def _open_regular_safetensors(path):
    """Open path non-blockingly and verify S_ISREG via fstat (prevents FIFO/device DoS)."""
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
        return fh, st_fd.st_size
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_safetensors_header_from_fh(fh, file_size, max_bytes=_MAX_SAFETENSORS_HEADER_BYTES):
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
    if b"\x00" in raw:
        raise ValueError("NUL byte inside safetensors header")
    try:
        hdr = strict_json_loads(raw.decode("utf-8"), context="safetensors header")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid safetensors header JSON: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError("safetensors header must be a JSON object")
    return hdr, prefix_size + hdr_len


def read_safetensors_header_entries(fh, file_size, *, path="", max_bytes=_MAX_SAFETENSORS_HEADER_BYTES):
    """Parse safetensors header and validate tensor entries, returning ``(tensors, metadata, data_start)``."""
    hdr, data_start = _read_safetensors_header_from_fh(fh, file_size, max_bytes=max_bytes)
    payload_len = file_size - data_start
    metadata = {}
    tensors = {}
    label = path or "<safetensors>"
    for k, v in hdr.items():
        if k == "__metadata__":
            if isinstance(v, dict):
                metadata = dict(v)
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
    fh, file_size = _open_regular_safetensors(path)
    with fh:
        hdr, data_start = _read_safetensors_header_from_fh(fh, file_size, max_bytes=max_bytes)
        return hdr, data_start, file_size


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


def detect_family_from_keys(stripped_keys, *, tensor_shapes=None):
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


def _check_canonical_weight_format(fh, hdr, data_start, file_size, tensors):
    """Fail-closed validation of canonical quantization metadata/tensors using open file handle `fh`."""
    meta = hdr.get("__metadata__")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("safetensors __metadata__ must be a JSON object")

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


def verify_checkpoint_header_for_family(
    path,
    expect_family,
    *,
    model_config="",
    transformer_name="",
    expected_patterns=(),
):
    """Fail-closed header preflight verifying target family signature and supported canonical quant format."""
    label = transformer_name or os.path.basename(str(path or ""))
    try:
        fh, file_size = _open_regular_safetensors(path)
        with fh:
            hdr, data_start = _read_safetensors_header_from_fh(fh, file_size)
            tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
            if not tensors:
                raise ValueError("safetensors header contains no tensors")
            stripped = [_strip_ckpt_prefix(k) for k in tensors]
            tensor_shapes = {
                _strip_ckpt_prefix(k): v.get("shape")
                for k, v in tensors.items()
                if isinstance(v, dict) and isinstance(v.get("shape"), list)
            }
            detected = detect_family_from_keys(stripped, tensor_shapes=tensor_shapes)
            if detected is None:
                raise ValueError(
                    f"tensor keys do not match target family '{expect_family}' "
                    f"(refusing VAE, TextEncoder/CLIP, or unrecognized model)"
                )
            if detected != expect_family:
                raise ValueError(
                    f"checkpoint architecture is '{detected}', expected '{expect_family}'"
                )
            _check_canonical_weight_format(fh, hdr, data_start, file_size, tensors)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"qf_native: transformer1={label!r} does not look like a '{model_config}' "
            f"transformer1 weight ({exc}; expected a name matching {list(expected_patterns)} or a valid "
            f"'{expect_family}' canonical checkpoint header)."
        ) from exc
