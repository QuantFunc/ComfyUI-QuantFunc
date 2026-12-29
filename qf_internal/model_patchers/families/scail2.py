"""qf_scail2_modelpatcher -- SCAIL-2 (14B Animation & Character Replacement) family seam.

Supports SCAIL-2 video-only animation and character replacement checkpoints (single/multi-reference,
optional half-resolution pose guide, binary identity masks, and long-video chunk continuation).
All numeric geometry and validation bounds are loaded from configs/scail2/qf_native.json.
Legacy SCAIL-Preview and Wan 2.1 variants are refused fail-closed.
"""
import math
import os
import re
import weakref

import torch
import torch.nn.functional as F
import comfy.conds
import comfy.model_base
import comfy.supported_models
import comfy.utils

from ...runtime_policy import _engine_facade as qfe
from ...introspection import safetensors_header as qfh
from .. import _facade_ns as qfmp
from .._facade_ns import _qf_dtype, QFSessionModelMixin

FAMILY = "scail2"

_CONFIG_RELDIR = os.path.join("configs", "scail2")
_MANIFEST_FILENAME = "qf_native.json"
_TRANSFORMER_DIR = "transformer"
_CONFIG_FILENAME = "config.json"
_DEFAULT_MIN_ENGINE_VERSION = "0.0.31"
_STRIP_PREFIXES = (
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_ROPE_OPTION_KEYS = ("scale_t", "scale_x", "scale_y", "shift_t", "shift_y", "shift_x")
_ROPE_SCALE_KEYS = ("scale_t", "scale_x", "scale_y")
_BLOCK_IDX_RE = re.compile(r"^blocks\.(\d+)\.")
_COND_TENSOR_KINDS = ("ref_latent", "pose_latent", "ref_mask", "driving_mask", "clip_vision_fea")
_CFG_PARALLEL_ONLY_STRATEGIES = ("auto", "cfg_parallel")
_UNSUPPORTED_PARALLEL_STRATEGIES = ("hybrid_cfg_sp",)


def matches(pipeline_class, transformer_class=""):
    p = str(pipeline_class)
    t = str(transformer_class)
    low_p = p.lower()
    low_t = t.lower()
    if any(tok in low_p for tok in ("scail2", "scail-2", "scail_2")):
        return True
    if any(tok in low_t for tok in ("scail2", "scail-2", "scail_2")):
        return True
    return p in ("QuantFuncScail2Pipeline",) or t in (
        "SCAIL2WanModel",
        "WanSCAILModel",
        "QuantFuncScail2Transformer3DModel",
    )


def _default_bundle_dir():
    return qfmp.default_bundle_dir(_CONFIG_RELDIR)


def _load_scail2_manifest(bundle_dir=None):
    return qfmp.load_family_manifest(FAMILY, _CONFIG_RELDIR, bundle_dir, filename=_MANIFEST_FILENAME)


def _load_scail2_transformer_config(bundle_dir=None):
    return qfmp.load_family_manifest(
        FAMILY,
        _CONFIG_RELDIR,
        bundle_dir,
        filename=os.path.join(_TRANSFORMER_DIR, _CONFIG_FILENAME),
        label="transformer config",
    )


def _primary_geometry(manifest):
    allowed = list((manifest or {}).get("allowed_geometries") or ())
    if not allowed or not isinstance(allowed[0], dict):
        raise RuntimeError(f"qf_native {FAMILY}: manifest lacks allowed_geometries")
    return dict(allowed[0])


def _parse_version_tuple(ver_str):
    parts = str(ver_str or "").strip().split(".")
    if not parts or any(not p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _assert_scail2_min_engine_version(lib, manifest):
    if lib is None:
        return
    is_ver_fn = getattr(qfe, "is_real_or_versioned_engine_lib", None)
    if callable(is_ver_fn) and not is_ver_fn(lib):
        return
    min_str = str((manifest or {}).get("min_engine_version") or _DEFAULT_MIN_ENGINE_VERSION).strip()
    min_ver = _parse_version_tuple(min_str)
    if min_ver is None:
        raise RuntimeError(f"qf_native {FAMILY}: invalid min_engine_version {min_str!r}")
    assert_v031 = getattr(qfe, "assert_engine_supports_v031", None)
    if callable(assert_v031) and min_str == _DEFAULT_MIN_ENGINE_VERSION:
        assert_v031(lib, "SCAIL-2 model sessions")
        return
    ver_fn = getattr(qfe, "engine_version_tuple", None)
    ver = ver_fn(lib) if callable(ver_fn) else None
    if ver is None or tuple(ver) == (0, 0, 0) or tuple(ver) < min_ver:
        got = "unknown" if ver is None else ".".join(str(x) for x in ver)
        raise RuntimeError(
            f"qf_native {FAMILY}: QuantFunc PC Engine {got} does not support SCAIL-2; "
            f"upgrade QuantFunc PC Engine to >= {min_str}."
        )


def _require_scail2_checkpoint(weights_path, manifest=None, *, lib=None):
    """Fail-closed safetensors header validation: accepts only SCAIL-2 14B checkpoints."""
    doc = manifest if isinstance(manifest, dict) else _load_scail2_manifest()
    spec = _primary_geometry(doc)
    expected_dim = int(spec["dim"])
    expected_in = int(spec["in_dim"])
    expected_mask = int(spec["mask_dim"])
    expected_out = int(spec["out_dim"])
    expected_ffn = int(spec["ffn_dim"])
    expected_layers = int(spec["num_layers"])
    expected_clip = int(spec["clip_dim"])
    expected_patch = [int(v) for v in spec["patch_size"]]
    patch_area = 1
    for pv in expected_patch:
        patch_area *= pv

    hdr, data_start, file_size = qfh.read_safetensors_header_safe(weights_path)
    if not hdr:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint header could not be read or is empty: {weights_path}"
        )
    tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
    if not tensors:
        raise RuntimeError(f"qf_native {FAMILY}: checkpoint contains no tensors: {weights_path}")

    probed_sealed = qfh.probe_or_verify_sealed_family_header(
        weights_path,
        FAMILY,
        hdr=hdr,
        data_start=data_start,
        file_size=file_size,
        lib=qfh._active_loaded_engine_lib(lib),
        detected_family_fn=qfh._detect_family_from_tensors_dict,
    )
    if probed_sealed is not None:
        return {
            "variant": str(spec["variant"]),
            "dim": expected_dim,
            "num_heads": int(spec["num_heads"]),
            "head_dim": int(spec["head_dim"]),
            "in_dim": expected_in,
            "mask_dim": expected_mask,
            "out_dim": expected_out,
            "ffn_dim": expected_ffn,
            "num_layers": expected_layers,
            "clip_dim": expected_clip,
            "text_dim": int(spec["text_dim"]),
            "naming": "sealed",
            "sealed": True,
        }

    stripped = {}
    for k, v in tensors.items():
        stripped[qfmp.strip_tensor_prefix(k, _STRIP_PREFIXES)] = v

    for sk in stripped:
        kl = sk.lower()
        if any(kl.startswith(p) for p in qfh._LORA_KEY_PREFIXES) or any(s in kl for s in qfh._LORA_KEY_SUBSTRS):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint contains LoRA adapter weights ({sk!r}), not a base model: {weights_path}"
            )

    excluded = tuple(doc.get("exclude_tensor_hints") or ())
    for hint in excluded:
        if hint in stripped or any(hint in sk for sk in stripped):
            raise RuntimeError(
                f"qf_native {FAMILY}: checkpoint matches unsupported architecture hint {hint!r}: {weights_path}"
            )

    required_anchors = tuple(doc.get("required_anchors") or ())
    missing_anchors = [key for key in required_anchors if key not in stripped]
    if missing_anchors:
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks required SCAIL-2 anchor tensor(s) {missing_anchors} "
            f"(legacy SCAIL-Preview and generic Wan 2.1/2.2 checkpoints are refused fail-closed): {weights_path}"
        )

    block0_stems = tuple(doc.get("required_block0_linear_stems") or ())
    if block0_stems and not qfh.has_any_linear_weight(stripped, block0_stems):
        raise RuntimeError(
            f"qf_native {FAMILY}: checkpoint lacks required blocks.0 image cross-attention weight(s) "
            f"{list(block0_stems)}: {weights_path}"
        )

    patch_rank = len(expected_patch) + len(("dim", "in_dim"))
    for key_name, exp_c in (
        ("patch_embedding.weight", expected_in),
        ("patch_embedding_pose.weight", expected_in),
        ("patch_embedding_mask.weight", expected_mask),
    ):
        entry = stripped.get(key_name)
        if not isinstance(entry, dict):
            raise RuntimeError(f"qf_native {FAMILY}: missing {key_name} in {weights_path}")
        shape = qfmp.validate_shape_dims(entry.get("shape"), patch_rank, f"{FAMILY} {key_name}", weights_path)
        if int(shape[0]) != expected_dim or int(shape[1]) != exp_c or [int(d) for d in shape[2:]] != expected_patch:
            raise RuntimeError(
                f"qf_native {FAMILY}: {key_name} shape {shape} != expected "
                f"{[expected_dim, exp_c] + expected_patch}: {weights_path}"
            )

    head_entry = stripped.get("head.head.weight")
    if not isinstance(head_entry, dict):
        raise RuntimeError(f"qf_native {FAMILY}: missing head.head.weight in {weights_path}")
    head_shape = qfmp.validate_shape_dims(
        head_entry.get("shape"), len(("out", "in")), f"{FAMILY} head.head.weight", weights_path
    )
    if int(head_shape[1]) != expected_dim or int(head_shape[0]) != expected_out * patch_area:
        raise RuntimeError(
            f"qf_native {FAMILY}: head.head.weight shape {head_shape} != expected "
            f"{[expected_out * patch_area, expected_dim]}: {weights_path}"
        )

    img_proj_entry = stripped.get("img_emb.proj.1.weight")
    if isinstance(img_proj_entry, dict) and isinstance(img_proj_entry.get("shape"), list):
        ip_shape = qfmp.validate_shape_dims(
            img_proj_entry.get("shape"), len(("out", "in")), f"{FAMILY} img_emb.proj.1.weight", weights_path
        )
        if int(ip_shape[0]) != expected_clip or int(ip_shape[1]) != expected_clip:
            raise RuntimeError(
                f"qf_native {FAMILY}: img_emb.proj.1.weight shape {ip_shape} != expected "
                f"{[expected_clip, expected_clip]}: {weights_path}"
            )

    block_indices = set()
    for sk in stripped:
        m = _BLOCK_IDX_RE.match(sk)
        if m is not None:
            block_indices.add(int(m.group(1)))
    expected_blocks = set(range(expected_layers))
    if block_indices != expected_blocks:
        missing = sorted(expected_blocks - block_indices)
        extra = sorted(block_indices - expected_blocks)
        raise RuntimeError(
            f"qf_native {FAMILY}: invalid block count/indices (found {len(block_indices)}, "
            f"expected contiguous 0..{expected_layers - 1}, missing={missing[:4]}, extra={extra[:4]}): {weights_path}"
        )

    for blk_i in range(expected_layers):
        ffn_cands = tuple(f"blocks.{blk_i}.ffn.0{suf}" for suf in qfh.LINEAR_WEIGHT_SUFFIXES)
        ffn_key, ffn_entry = next(((k, stripped[k]) for k in ffn_cands if k in stripped), (None, None))
        if not isinstance(ffn_entry, dict):
            raise RuntimeError(f"qf_native {FAMILY}: missing blocks.{blk_i}.ffn.0 weight in {weights_path}")
        ffn_shape = qfmp.validate_shape_dims(
            ffn_entry.get("shape"), len(("out", "in")), f"{FAMILY} {ffn_key}", weights_path
        )
        ffn_dtype = str(ffn_entry.get("dtype") or "")
        valid_ffn_in = qfh.valid_packed_linear_in_dims(ffn_key, expected_dim, ffn_dtype)
        if int(ffn_shape[0]) != expected_ffn or int(ffn_shape[1]) not in valid_ffn_in:
            raise RuntimeError(
                f"qf_native {FAMILY}: {ffn_key} shape {ffn_shape} != expected "
                f"[{expected_ffn}, {expected_dim}] (allowed in_dims={list(valid_ffn_in)}): {weights_path}"
            )

    fh, fst_pre = qfh._open_regular_safetensors_stat(weights_path)
    try:
        with fh:
            qfh._check_canonical_weight_format(
                fh, hdr, data_start, fst_pre.st_size, tensors, expect_family=FAMILY
            )
    except ValueError as exc:
        raise RuntimeError(f"qf_native {FAMILY}: unsupported checkpoint format in {weights_path}: {exc}") from exc

    return {
        "variant": str(spec["variant"]),
        "dim": expected_dim,
        "num_heads": int(spec["num_heads"]),
        "head_dim": int(spec["head_dim"]),
        "in_dim": expected_in,
        "mask_dim": expected_mask,
        "out_dim": expected_out,
        "ffn_dim": expected_ffn,
        "num_layers": expected_layers,
        "clip_dim": expected_clip,
        "text_dim": int(spec["text_dim"]),
        "naming": "comfy",
    }


def _validate_scail2_rope_options(raw_opts, manifest):
    if raw_opts is None:
        return None
    if not isinstance(raw_opts, dict):
        raise RuntimeError(
            f"qf_native {FAMILY}: rope_options must be a dict (got {type(raw_opts).__name__})"
        )
    scale_min = float(manifest["rope_scale_min"])
    scale_max = float(manifest["rope_scale_max"])
    clean = {}
    for k, raw_v in raw_opts.items():
        if k not in _ROPE_OPTION_KEYS:
            raise RuntimeError(
                f"qf_native {FAMILY}: unsupported rope_options key {k!r}; allowed: {_ROPE_OPTION_KEYS}"
            )
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise RuntimeError(
                f"qf_native {FAMILY}: rope_options[{k!r}] must be numeric (got {raw_v!r})"
            )
        v = float(raw_v)
        if not math.isfinite(v):
            raise RuntimeError(f"qf_native {FAMILY}: rope_options[{k!r}]={v!r} must be finite")
        if k in _ROPE_SCALE_KEYS and (v <= 0.0 or v < scale_min or v > scale_max):
            raise RuntimeError(
                f"qf_native {FAMILY}: rope_options[{k!r}]={v} must be in [{scale_min}, {scale_max}] (> 0.0)"
            )
        clean[k] = v
    return clean or None


def _validate_ref_mask_flag(raw_flag, tag):
    if raw_flag is None:
        return True
    if not isinstance(raw_flag, bool):
        raise RuntimeError(
            f"qf_native {tag}: ref_mask_flag must be a boolean (got {type(raw_flag).__name__}: {raw_flag!r})"
        )
    return raw_flag


def _unwrap_cond_value(val):
    if val is not None and hasattr(val, "cond") and not torch.is_tensor(val):
        return val.cond
    return val


@qfe.console_safe_methods
class _Scail2Supported(comfy.supported_models.WAN21_SCAIL2):
    def __init__(self, unet_config):
        super().__init__(unet_config)
        manifest = unet_config.get("_qf_manifest") if isinstance(unet_config, dict) else None
        if isinstance(manifest, dict) and isinstance(manifest.get("sampling_settings"), dict):
            self.sampling_settings = dict(manifest["sampling_settings"])


@qfe.console_safe_methods
class QFScail2Model(QFSessionModelMixin, comfy.model_base.WAN21_SCAIL2):
    """SCAIL-2 video-only model wrapper driving qf_xfm_session_begin + qf_xfm_step."""

    _TAG = "scail2"
    _SUPPORTS_COND_SELECT = False
    _SUPPORTS_STAGE_SPLIT_ODD_WORLD = True
    _NO_COND_HINT = "wire a Wan UMT5 text encoder node"
    _REFUSED_HINT = (
        " (time_dim_concat, context_latents, concat_latent_image, concat_mask_index, "
        "vace_context, camera_conditions, audio_embed, controlnet, and hooks are unsupported on SCAIL-2)"
    )
    _ENGINE_IGNORED_COND_KEYS = (
        "time_dim_concat",
        "context_latents",
        "concat_latent_image",
        "concat_mask_index",
        "vace_context",
        "vace_strength",
        "camera_conditions",
        "audio_embed",
        "control",
        "cross_attn_controlnet",
        "noise_concat",
        "hooks",
        "face_video_pixels",
        "context_attention_bias",
        "reference_motion",
        "lq_images",
    )
    _ALLOWED_APPLY_KWARGS = frozenset({
        "reference_latent",
        "pose_latents",
        "ref_mask_latents",
        "sam_latents",
        "clip_fea",
        "ref_mask_flag",
        "context",
        "c_crossattn",
        "c_concat",
        "y",
        "control",
        "transformer_options",
        "ref_latents",
        "driving_mask",
        "c_crossattn_lens",
        "c_crossattn_mask",
        "cross_attn_lens",
        "cross_attn_mask",
        "attention_mask",
        "c_adm",
        "pooled_output",
        "guidance",
        "denoise_mask",
        "concat_mask",
        "batch_index",
        "uuids",
        "model_conds",
    })

    def __init__(self, model_config, engine, device=None):
        comfy.model_base.WAN21_SCAIL2.__init__(self, model_config, image_to_video=False, device=device)
        self._init_scail2_state(model_config, engine)

    def _init_scail2_state(self, model_config, engine):
        unet_cfg = model_config.unet_config if isinstance(model_config.unet_config, dict) else {}
        manifest = unet_cfg.get("_qf_manifest")
        if not isinstance(manifest, dict):
            manifest = _load_scail2_manifest()
        geom = _primary_geometry(manifest)
        self._manifest = manifest
        self._geom = geom
        self._concat_mask_channels = int(manifest["concat_mask_channels"])
        self._max_av_conds = int(manifest["max_av_conds"])
        self._max_clip_seq_len = int(manifest["max_clip_seq_len"])
        self._latent_channels = int(model_config.latent_format.latent_channels)
        self._in_channels = int(unet_cfg.get("in_dim", geom["in_dim"]))
        self._mask_channels = int(unet_cfg.get("mask_dim", geom["mask_dim"]))
        self._out_channels = int(unet_cfg.get("out_dim", geom["out_dim"]))
        self._clip_dim = int(unet_cfg.get("clip_dim", geom["clip_dim"]))
        self._init_session_state(engine, arm_concat_channels=self._in_channels)
        self._num_frames = 0

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_rope_options = None
        self._run_batch = 1
        self._bound_cond_state = None
        self._bound_has_pose = None
        self._scail2_keep = []

    def _release_run_tensor_refs(self):
        super()._release_run_tensor_refs()
        self._bound_cond_state = None
        self._scail2_keep = []

    def _effective_cat_ratio(self, quality_enhance):
        if quality_enhance or getattr(self, "_run_batch", 1) != 1:
            return 1.0
        return qfmp._CAT_KEEP_DEFAULT

    def _reject_scail2_unsupported(self, kwargs, *, check_unknown=False):
        self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
        if check_unknown:
            unknown = sorted(
                k for k, v in kwargs.items()
                if v is not None and k not in self._ALLOWED_APPLY_KWARGS
            )
            if unknown:
                raise RuntimeError(
                    f"qf_native {self._TAG}: unknown/unsupported conditioning kwarg(s) {unknown!r} "
                    "would be silently ignored (expected SCAIL-2 cond keys: reference_latent, "
                    "pose_latents, ref_mask_latents, sam_latents, clip_fea, ref_mask_flag)."
                )

    def _validate_parallel_policy(self, batch):
        strat = self._parallel_strategy()
        devs = self._parallel_devices()
        world = len(devs)
        if strat in _UNSUPPORTED_PARALLEL_STRATEGIES:
            raise RuntimeError(
                f"qf_native {self._TAG}: parallel strategy {strat!r} is unsupported for SCAIL-2 "
                "(only 2-GPU cfg_parallel, ulysses_sp, and stage_split are supported)"
            )
        if strat == "cfg_parallel" and world != len(("rank0", "rank1")):
            raise RuntimeError(
                f"qf_native {self._TAG}: cfg_parallel requires exactly 2 GPUs for SCAIL-2 (got world={world})"
            )
        if batch < 1:
            raise RuntimeError(f"qf_native {self._TAG}: invalid batch size {batch} (expected >= 1)")

    def _can_cfg_parallel_b2(self, batch, sig_vals, *, symmetric=True, transformer_options=None):
        """SCAIL-2 allows B=2 CFG-Parallel ONLY on exactly 2 GPUs (no HybridCfgSp, no odd world)."""
        pair_size = len(("rank0", "rank1"))
        if batch != pair_size or not symmetric:
            return False
        if transformer_options is not None:
            _, _, is_true_b2_cfg = self._resolve_batch_chunk_mapping(batch, transformer_options)
            if not is_true_b2_cfg:
                return False
        if self._parallel_strategy() not in _CFG_PARALLEL_ONLY_STRATEGIES:
            return False
        if len(self._parallel_devices()) != pair_size:
            return False
        return len(sig_vals) < pair_size or abs(float(sig_vals[0]) - float(sig_vals[1])) <= 1e-6

    def _make_cfg_crossattn_cond(self, cross_attn):
        pair_size = len(("rank0", "rank1"))
        if self._parallel_strategy() in _UNSUPPORTED_PARALLEL_STRATEGIES:
            raise RuntimeError(
                f"qf_native {self._TAG}: parallel strategy {self._parallel_strategy()!r} is unsupported for SCAIL-2"
            )
        if self._parallel_strategy() == "cfg_parallel" and len(self._parallel_devices()) != pair_size:
            raise RuntimeError(
                f"qf_native {self._TAG}: cfg_parallel requires exactly 2 GPUs for SCAIL-2 "
                f"(got world={len(self._parallel_devices())})"
            )
        if len(self._parallel_devices()) != pair_size:
            return {"c_crossattn": comfy.conds.CONDRegular(cross_attn)}
        return super()._make_cfg_crossattn_cond(cross_attn)

    def _prepare_scail2_xin(self, x_act, c_concat, dev):
        if c_concat is not None:
            cc = c_concat.to(device=dev, dtype=x_act.dtype)
            if (
                cc.ndim != x_act.ndim
                or int(cc.shape[0]) != int(x_act.shape[0])
                or tuple(cc.shape[2:]) != tuple(x_act.shape[2:])
                or int(x_act.shape[1]) + int(cc.shape[1]) != self._in_channels
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: c_concat shape {tuple(cc.shape)} incompatible with "
                    f"x={tuple(x_act.shape)} and in_channels={self._in_channels}"
                )
            return torch.cat([x_act, cc], dim=1)
        if int(x_act.shape[1]) != self._in_channels:
            raise RuntimeError(
                f"qf_native {self._TAG}: latent channels={int(x_act.shape[1])} != "
                f"in_channels={self._in_channels}; wire history mask c_concat for SCAIL-2"
            )
        return x_act

    @staticmethod
    def _all_batch_rows_equal(t):
        if t is None or int(t.shape[0]) <= 1:
            return True
        row0 = t[0:1]
        for idx in range(1, int(t.shape[0])):
            if not bool(torch.equal(row0, t[idx:idx + 1])):
                return False
        return True

    @staticmethod
    def _slice_cond_row(t, row_idx):
        if t is None:
            return None
        if int(t.shape[0]) == 1:
            return t
        return t[row_idx:row_idx + 1]

    @staticmethod
    def _capture_cond_entry(t):
        if t is None:
            return None
        snap = t.detach().clone()
        wref = None
        ver = -1
        if not t.is_inference():
            try:
                wref = weakref.ref(t)
                ver = int(getattr(t, "_version", 0))
            except TypeError:
                wref = None
                ver = -1
        return {
            "shape": tuple(int(d) for d in snap.shape),
            "dtype": snap.dtype,
            "device": snap.device,
            "snap": snap,
            "wref": wref,
            "ver": ver,
        }

    @staticmethod
    def _cond_entry_matches(t, bound_entry):
        if t is None and bound_entry is None:
            return True
        if t is None or bound_entry is None:
            return False
        if (
            tuple(int(d) for d in t.shape) != bound_entry["shape"]
            or t.dtype != bound_entry["dtype"]
            or t.device != bound_entry["device"]
        ):
            return False
        wref = bound_entry["wref"]
        if (
            wref is not None
            and (not t.is_inference())
            and wref() is t
            and int(getattr(t, "_version", 0)) == bound_entry["ver"]
        ):
            return True
        return bool(torch.equal(t, bound_entry["snap"]))

    @classmethod
    def _capture_bound_cond_state(cls, row_bundle):
        return {
            "ref_mask_flag": bool(row_bundle["ref_mask_flag"]),
            "entries": {kind: cls._capture_cond_entry(row_bundle.get(kind)) for kind in _COND_TENSOR_KINDS},
        }

    def _cond_bundle_matches_bound(self, row_bundle):
        bound = getattr(self, "_bound_cond_state", None)
        if not isinstance(bound, dict):
            return False
        if bool(bound.get("ref_mask_flag")) != bool(row_bundle["ref_mask_flag"]):
            return False
        entries = bound.get("entries") or {}
        for kind in _COND_TENSOR_KINDS:
            if not self._cond_entry_matches(row_bundle.get(kind), entries.get(kind)):
                return False
        return True

    @classmethod
    def _slice_cond_bundle(cls, batch_bundle, row_idx):
        row = {
            kind: cls._slice_cond_row(batch_bundle.get(kind), row_idx)
            for kind in _COND_TENSOR_KINDS
        }
        row["ref_mask_flag"] = bool(batch_bundle["ref_mask_flag"])
        row["has_pose"] = row["pose_latent"] is not None
        return row

    def _normalize_cond_bundle(
        self,
        x_shape,
        *,
        reference_latent=None,
        pose_latents=None,
        ref_mask_latents=None,
        sam_latents=None,
        clip_fea=None,
        ref_mask_flag=None,
    ):
        """Validate SCAIL-2 conditioning tensors for B>=1 (broadcasting B=1 or matching B), stripping driving_mask when pose_latents is None."""
        rank_5d = len(("b", "c", "t", "h", "w"))
        rank_3d = len(("b", "s", "d"))
        batch = int(x_shape[0])
        t_lat = int(x_shape[2])
        h_lat = int(x_shape[-2])
        w_lat = int(x_shape[-1])
        valid_batches = (1, batch)
        rmf = _validate_ref_mask_flag(_unwrap_cond_value(ref_mask_flag), self._TAG)

        ref_t = _unwrap_cond_value(reference_latent)
        pose_t = _unwrap_cond_value(pose_latents)
        ref_mask_t = _unwrap_cond_value(ref_mask_latents)
        sam_raw_t = _unwrap_cond_value(sam_latents)
        clip_t = _unwrap_cond_value(clip_fea)

        n_ref = 0
        if ref_t is not None:
            if not torch.is_tensor(ref_t) or ref_t.ndim != rank_5d:
                raise RuntimeError(f"qf_native {self._TAG}: reference_latent must be a 5-D tensor")
            if (
                int(ref_t.shape[0]) not in valid_batches
                or int(ref_t.shape[1]) != self._in_channels
                or int(ref_t.shape[2]) < 1
                or int(ref_t.shape[-2]) != h_lat
                or int(ref_t.shape[-1]) != w_lat
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: reference_latent shape {tuple(ref_t.shape)} incompatible with "
                    f"video latent {tuple(x_shape)} and in_channels={self._in_channels}"
                )
            n_ref = int(ref_t.shape[2])

        if ref_mask_t is not None:
            if not torch.is_tensor(ref_mask_t) or ref_mask_t.ndim != rank_5d:
                raise RuntimeError(f"qf_native {self._TAG}: ref_mask_latents must be a 5-D tensor")
            if (
                int(ref_mask_t.shape[0]) not in valid_batches
                or int(ref_mask_t.shape[1]) != self._mask_channels
                or int(ref_mask_t.shape[2]) != n_ref + t_lat
                or int(ref_mask_t.shape[-2]) != h_lat
                or int(ref_mask_t.shape[-1]) != w_lat
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: ref_mask_latents shape {tuple(ref_mask_t.shape)} incompatible with "
                    f"expected [1|{batch}, {self._mask_channels}, {n_ref + t_lat}, {h_lat}, {w_lat}]"
                )

        if pose_t is not None:
            if not torch.is_tensor(pose_t) or pose_t.ndim != rank_5d:
                raise RuntimeError(f"qf_native {self._TAG}: pose_latents must be a 5-D tensor")
            if (
                int(pose_t.shape[0]) not in valid_batches
                or int(pose_t.shape[1]) != self._in_channels
                or int(pose_t.shape[2]) < 1
                or int(pose_t.shape[-2]) < 1
                or int(pose_t.shape[-1]) < 1
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: pose_latents shape {tuple(pose_t.shape)} invalid for "
                    f"in_channels={self._in_channels} and batch={batch}"
                )

        # Timestep-range guard: pose_start > 0 or pose_end < 1 removes pose_latents outside its range,
        # so driving_mask MUST be stripped whenever pose_latents is None.
        sam_eff = sam_raw_t if pose_t is not None else None
        if sam_eff is not None:
            if not torch.is_tensor(sam_eff) or sam_eff.ndim != rank_5d:
                raise RuntimeError(f"qf_native {self._TAG}: sam_latents must be a 5-D tensor")
            if (
                int(sam_eff.shape[0]) not in valid_batches
                or int(sam_eff.shape[1]) != self._mask_channels
                or tuple(int(d) for d in sam_eff.shape[2:]) != tuple(int(d) for d in pose_t.shape[2:])
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: sam_latents shape {tuple(sam_eff.shape)} incompatible with "
                    f"pose_latents shape {tuple(pose_t.shape)} and mask_channels={self._mask_channels}"
                )

        if clip_t is not None:
            if not torch.is_tensor(clip_t) or clip_t.ndim != rank_3d:
                raise RuntimeError(f"qf_native {self._TAG}: clip_fea must be a 3-D tensor")
            if (
                int(clip_t.shape[0]) not in valid_batches
                or int(clip_t.shape[1]) < 1
                or int(clip_t.shape[1]) > self._max_clip_seq_len
                or int(clip_t.shape[2]) != self._clip_dim
            ):
                raise RuntimeError(
                    f"qf_native {self._TAG}: clip_fea shape {tuple(clip_t.shape)} invalid "
                    f"(expected [1|{batch}, 1..{self._max_clip_seq_len}, {self._clip_dim}])"
                )

        batch_uniform = all(
            self._all_batch_rows_equal(t) for t in (ref_t, pose_t, ref_mask_t, sam_eff, clip_t)
        )
        return {
            "ref_latent": ref_t,
            "pose_latent": pose_t,
            "ref_mask": ref_mask_t,
            "driving_mask": sam_eff,
            "clip_vision_fea": clip_t,
            "ref_mask_flag": rmf,
            "has_pose": pose_t is not None,
            "batch_uniform": batch_uniform,
        }

    def _serialize_av_conds(self, bundle, dev, act_dtype):
        conds = []
        keep = []
        for kind in _COND_TENSOR_KINDS:
            tensor = bundle.get(kind)
            if tensor is None:
                continue
            if kind == "driving_mask" and bundle.get("pose_latent") is None:
                continue
            if int(tensor.shape[0]) != 1:
                raise RuntimeError(
                    f"qf_native {self._TAG}: av_conds[{kind!r}] must be reduced to batch=1 before session bind "
                    f"(got {tuple(tensor.shape)})"
                )
            t_work = tensor
            if t_work.device != dev or (kind != "clip_vision_fea" and t_work.dtype != act_dtype):
                target_dtype = act_dtype if kind != "clip_vision_fea" else t_work.dtype
                t_work = t_work.to(device=dev, dtype=target_dtype)
            t_work = t_work.contiguous()
            keep.append(t_work)
            conds.append({
                "kind": kind,
                "latent_ptr": hex(t_work.data_ptr()),
                "latent_dims": [int(d) for d in t_work.shape],
                "latent_dtype": int(_qf_dtype(t_work.dtype)),
            })
        if len(conds) > self._max_av_conds:
            raise RuntimeError(
                f"qf_native {self._TAG}: av_conds count {len(conds)} exceeds max {self._max_av_conds}"
            )
        return conds, keep

    def _begin(self, x_group, ctx_group, *, cond_bundle=None, preserve_step_state=False):
        _assert_scail2_min_engine_version(getattr(self._qf, "lib", None), self._manifest)
        scale = int(self.latent_format.spacial_downscale_ratio)
        t_scale = int(self.latent_format.temporal_downscale_ratio)
        t_lat = int(x_group.shape[2])
        self._num_frames = (t_lat - 1) * t_scale + 1
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        bundle = cond_bundle if isinstance(cond_bundle, dict) else self._slice_cond_bundle(
            self._normalize_cond_bundle(x_group.shape), 0
        )
        opts = {
            "num_frames": int(self._num_frames),
            "ref_mask_flag": bool(bundle["ref_mask_flag"]),
            **self.residency_opts(),
        }
        if self._run_rope_options is not None:
            opts["rope_options"] = dict(self._run_rope_options)

        self._scail2_keep = []
        try:
            conds, keep = self._serialize_av_conds(bundle, x_group.device, x_group.dtype)
            self._scail2_keep = keep
            if conds:
                opts["av_conds"] = conds
            session = self._open_native_session(
                self._TAG,
                (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
                _qf_dtype(ctx_group.dtype),
                int(x_group.shape[-1]) * scale,
                int(x_group.shape[-2]) * scale,
                opts,
                preserve_step_state=preserve_step_state,
                latent_dims=tuple(int(d) for d in x_group.shape),
            )
        finally:
            self._scail2_keep = []
        self._bound_cond_state = self._capture_bound_cond_state(bundle)
        self._bound_has_pose = bool(bundle["has_pose"])
        qfe.info(
            f"[qf_native] SCAIL2 SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
            f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)} frames={self._num_frames} "
            f"has_pose={self._bound_has_pose} ref_mask_flag={bundle['ref_mask_flag']}"
        )

    def _reopen_with_preserved_state(
        self, xin, ctx, batch, transformer_options, kwargs, sig_vals, cond_bundle, *, symmetric=True, row_idx=0
    ):
        prev_sess_pairs = dict(getattr(self, "_sess_cfg_pairs", None) or {})
        prev_bound_pairs = dict(getattr(self, "_bound_cfg_pairs", None) or {})
        prev_sess_biases = dict(getattr(self, "_sess_cfg_biases", None) or {})
        prev_sess_bias_digests = dict(getattr(self, "_sess_cfg_bias_digests", None) or {})
        prev_max_ctx = max(
            int(getattr(self, "_max_ctx_seq", 0) or 0),
            int(getattr(self, "_sess_max_context_seq", 0) or 0),
            int(ctx.shape[1]),
        )
        pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
            batch,
            ctx,
            transformer_options,
            kwargs,
            sig_vals=sig_vals,
            symmetric=(bool(symmetric) and int(ctx.shape[0]) in (1, len(("cond", "uncond")))),
            trim_by_mask=True,
            reset_existing=False,
            preserve_step_state=True,
        )
        if prev_sess_pairs and not getattr(self, "_pending_cfg_begin_pairs", None):
            rebuilt_pairs = self._build_pending_cfg_begin_pairs(prev_sess_pairs)
            if rebuilt_pairs:
                self._pending_cfg_begin_pairs = rebuilt_pairs
                self._pending_cfg_begin_pairs_map = dict(prev_sess_pairs)
            elif prev_bound_pairs:
                self._pending_cfg_begin_pairs_map = prev_bound_pairs
            if prev_sess_biases:
                self._pending_cfg_begin_biases = [
                    {"cfg_context_key": int(k), "bias": list(v)}
                    for k, v in sorted(prev_sess_biases.items())
                ]
                self._pending_cfg_begin_bias_digests = prev_sess_bias_digests
            self._pending_cfg_max_ctx_seq = prev_max_ctx
            self._pending_cfg_keep_keys = True
            self._pending_cfg_preserve_step_state = True
        self._begin(
            xin[row_idx:row_idx + 1],
            self._slice_ctx_row(ctx, row_idx, kwargs),
            cond_bundle=cond_bundle,
            preserve_step_state=True,
        )
        return pre_parsed, step0_b2_refused

    def concat_cond(self, **kwargs):
        # The extra channels are the 4-channel history_mask (1 at clean-anchor frames, 0 at generated frames).
        noise = kwargs.get("noise", None)
        if noise is None:
            return None
        extra_channels = self._in_channels - int(noise.shape[1])
        if extra_channels != self._concat_mask_channels:
            raise RuntimeError(
                f"qf_native {self._TAG}: expected {self._concat_mask_channels} history-mask channels "
                f"(in_channels={self._in_channels}, noise_channels={int(noise.shape[1])})"
            )
        mask = kwargs.get("concat_mask", kwargs.get("denoise_mask", None))
        if mask is None:
            return torch.zeros_like(noise)[:, :extra_channels]
        dev = kwargs.get("device", noise.device)
        if int(mask.shape[1]) != extra_channels:
            mask = torch.mean(mask, dim=1, keepdim=True)
        mask = 1.0 - mask
        mask = comfy.utils.common_upscale(
            mask.to(dev), noise.shape[-1], noise.shape[-2], "bilinear", "center"
        )
        if int(mask.shape[-3]) < int(noise.shape[-3]):
            mask = F.pad(
                mask,
                (0, 0, 0, 0, 0, int(noise.shape[-3]) - int(mask.shape[-3])),
                mode="constant",
                value=0,
            )
        if int(mask.shape[1]) == 1:
            mask = mask.repeat(1, extra_channels, 1, 1, 1)
        return comfy.utils.resize_to_batch_size(mask, noise.shape[0])

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_scail2_unsupported(kwargs)
            if "ref_mask_flag" in kwargs and kwargs["ref_mask_flag"] is not None:
                _validate_ref_mask_flag(kwargs["ref_mask_flag"], self._TAG)
            out = comfy.model_base.WAN21_SCAIL2.extra_conds(self, **kwargs)
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if getattr(cross_attn, "ndim", 0) != len(("b", "s", "d")):
                    raise RuntimeError(
                        f"qf_native {self._TAG}: cross_attn must be 3-D [B, S, D] "
                        f"(got {tuple(getattr(cross_attn, 'shape', ()))})"
                    )
                out.update(self._make_cfg_crossattn_cond(cross_attn))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _apply_model(
        self,
        x,
        t,
        c_concat=None,
        c_crossattn=None,
        control=None,
        transformer_options={},
        **kwargs,
    ):
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused."
            )
        self._reject_scail2_unsupported(kwargs, check_unknown=True)
        rank_5d = len(("b", "c", "t", "h", "w"))
        rank_3d = len(("b", "s", "d"))
        if x.ndim != rank_5d:
            raise RuntimeError(
                f"qf_native {self._TAG}: video latent must be 5-D [B,C,F,H,W] (got {tuple(x.shape)})"
            )
        if ctx.ndim != rank_3d:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_crossattn must be 3-D [B,S,D] (got {tuple(ctx.shape)})"
            )
        try:
            dev = x.device
            act_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            x_act = x if x.dtype == act_dtype else x.to(act_dtype)
            if ctx.dtype != act_dtype or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=act_dtype)
            xin = self._prepare_scail2_xin(x_act, c_concat, dev)

            batch = int(xin.shape[0])
            self._validate_parallel_policy(batch)
            self._run_batch = batch
            self._max_ctx_seq = max(self._max_ctx_seq, int(ctx.shape[1]))

            cond_batch = self._normalize_cond_bundle(
                xin.shape,
                reference_latent=kwargs.get("reference_latent"),
                pose_latents=kwargs.get("pose_latents"),
                ref_mask_latents=kwargs.get("ref_mask_latents"),
                sam_latents=kwargs.get("sam_latents"),
                clip_fea=kwargs.get("clip_fea"),
                ref_mask_flag=kwargs.get("ref_mask_flag"),
            )
            batch_uniform = bool(cond_batch["batch_uniform"])
            row0_bundle = self._slice_cond_bundle(cond_batch, 0)

            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_cur=sig_vals[0])
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            pre_parsed = None
            step0_b2_refused = False
            needs_open = getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None
            if needs_open:
                self._stage_schedule(transformer_options, self._TAG)
                ro = transformer_options.get("rope_options") if isinstance(transformer_options, dict) else None
                self._run_rope_options = _validate_scail2_rope_options(ro, self._manifest)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    symmetric=(batch_uniform and int(ctx.shape[0]) in (1, len(("cond", "uncond")))),
                    trim_by_mask=True,
                    reset_existing=True,
                )
                self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs), cond_bundle=row0_bundle)
                self._qf_needs_begin = False
            elif not self._cond_bundle_matches_bound(row0_bundle):
                pre_parsed, step0_b2_refused = self._reopen_with_preserved_state(
                    xin, ctx, batch, transformer_options, kwargs, sig_vals, row0_bundle,
                    symmetric=batch_uniform,
                    row_idx=0,
                )

            out_shape = (batch, self._out_channels) + tuple(int(d) for d in x.shape[2:])
            self._out = self._ensure_scratch("_out", out_shape, act_dtype, dev)
            dispatched = (
                batch_uniform
                and int(ctx.shape[0]) in (1, len(("cond", "uncond")))
                and (not step0_b2_refused)
                and self._dispatch_cfg_parallel_b2(
                    xin,
                    self._out,
                    ctx,
                    sig_vals[0],
                    step_index,
                    dev,
                    transformer_options=transformer_options,
                    kwargs=kwargs,
                    sig_vals=sig_vals,
                    trim_by_mask=True,
                    squeeze_t1=False,
                    reopen_begin_fn=lambda: self._begin(
                        xin[0:1],
                        self._slice_ctx_row(ctx, 0, kwargs),
                        cond_bundle=row0_bundle,
                        preserve_step_state=True,
                    ),
                    pre_parsed=pre_parsed,
                )
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    qfmp._interrupt_poll_end_session_on_raise(self._qf)
                    if not batch_uniform:
                        row_bundle = self._slice_cond_bundle(cond_batch, i)
                        if not self._cond_bundle_matches_bound(row_bundle):
                            self._reopen_with_preserved_state(
                                xin, ctx, batch, transformer_options, kwargs, sig_vals, row_bundle,
                                symmetric=False,
                                row_idx=i,
                            )
                    xi = xin[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    p = self.build_step_params(xi, oi, ci, step_index, ctx_key, sig_i, dev)
                    self._call_denoise_step(
                        p, f"{self._TAG} qf_xfm_step[step={step_index},group={i},key={ctx_key}]"
                    )
                    self._qf.step_count += 1
                    self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        return super().process_latent_out(latent)


def register(deps):
    def build(transformer1_path, bundle_dir=None, lora_entries=(), pinned_memory=False, weight_bit_mode="auto"):
        eff_bundle = bundle_dir or _default_bundle_dir()
        config_path = os.path.join(eff_bundle, _TRANSFORMER_DIR, _CONFIG_FILENAME)
        if not os.path.isfile(config_path):
            raise RuntimeError(f"qf_native {FAMILY}: transformer config missing: {config_path}")
        manifest = _load_scail2_manifest(eff_bundle)
        info = _require_scail2_checkpoint(transformer1_path, manifest=manifest)
        unet_cfg = {
            "image_model": "wan2.1",
            "model_type": "scail2",
            "dim": info["dim"],
            "in_dim": info["in_dim"],
            "mask_dim": info["mask_dim"],
            "out_dim": info["out_dim"],
            "clip_dim": info["clip_dim"],
            "disable_unet_model_creation": True,
            "_qf_manifest": manifest,
        }
        return qfmp.family_build(
            deps,
            transformer1_path,
            {"model_arch": FAMILY, "config_path": config_path},
            _Scail2Supported,
            unet_cfg,
            QFScail2Model,
            f"[qf_native] loaded QuantFuncScail2Loader variant={info['variant']} "
            f"package={os.path.basename(transformer1_path)} (create deferred)",
            pinned_memory=pinned_memory,
            weight_bit_mode=weight_bit_mode,
        )(list(lora_entries))

    return build
