"""L4 QuantFuncNativeLoRA ComfyUI node."""
import json
import os
import struct
import sys

from .. import _facade as _qf_fac_n
from . import utility_nodes as _util

if _util._IMPORT_OK:
    class QuantFuncNativeLoRA:
        """Unified in-place LoRA stacker via qf_xfm_set_loras (no rebuild)."""

        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {
                    "model": ("MODEL",),
                    "lora_name": (_util._lora_choices(),),
                    "strength": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
                },
                "optional": {
                    "scope": (
                        ["auto", "all", "ref_visual_only", "ref_audio_only"],
                        {
                            "default": "auto",
                            "tooltip": "Modules receiving this LoRA: auto follows the default session routing; ref_visual_only restricts updates to reference image/video keys and values; ref_audio_only restricts updates to reference audio keys and values on MiniMax-H3.",
                        },
                    ),
                },
            }

        RETURN_TYPES = ("MODEL",)
        FUNCTION = "apply"
        CATEGORY = "model/loaders"
        DESCRIPTION = (
            "Applies a LoRA to a QuantFunc model with instant in-place hot-swap (no model reload; "
            "connect after a QuantFunc loader and chain several to stack them).")

        @staticmethod
        def _read_lora_header_safe(path):
            """Read and validate safetensors header with 128 MiB cap, fstat bounds, and dict[str, str] metadata."""
            import json as _json  # noqa: PLC0415
            import os as _os  # noqa: PLC0415
            import struct as _struct  # noqa: PLC0415
            max_bytes = getattr(_util, "_MAX_LORA_HEADER_BYTES", 128 * 1024 * 1024)
            _qfh_mod = getattr(_util, "_qfh", None)
            if _qfh_mod is None:
                try:
                    if _qf_fac_n.root_package(__package__):
                        from ..introspection import safetensors_header as _qfh_mod  # noqa: PLC0415
                    else:
                        from ..introspection import safetensors_header as _qfh_mod  # noqa: PLC0415
                except Exception:  # noqa: BLE001
                    _qfh_mod = None
            if _qfh_mod is not None and callable(getattr(_qfh_mod, "read_safetensors_header_cached", None)):
                try:
                    parsed, _data_start, _file_size = _qfh_mod.read_safetensors_header_cached(
                        path, max_bytes=max_bytes, strict=False
                    )
                except ValueError as _exc:
                    _msg = str(_exc)
                    if "too small" in _msg:
                        raise ValueError(f"file too small for safetensors header ({_msg})") from _exc
                    if "header length is 0" in _msg or ("exceeds" in _msg and "byte limit" in _msg):
                        raise ValueError(f"implausible safetensors header size ({_msg})") from _exc
                    if "truncated safetensors header" in _msg:
                        if ">" in _msg:
                            raise ValueError(f"safetensors header length exceeds file size ({_msg})") from _exc
                        raise ValueError(f"truncated safetensors header ({_msg})") from _exc
                    raise
            else:
                _lp_mod = getattr(_util, "_qf_lora_pre", None)
                if _lp_mod is not None and callable(getattr(_lp_mod, "read_lora_header_bounded", None)):
                    parsed = _lp_mod.read_lora_header_bounded(path, max_bytes=max_bytes, strict=False)
                else:
                    with open(path, "rb") as f:
                        st = _os.fstat(f.fileno())
                        if st.st_size < 8:
                            raise ValueError(f"file too small for safetensors header ({st.st_size} bytes)")
                        raw_len = f.read(8)
                        if len(raw_len) != 8:
                            raise ValueError("truncated safetensors header length prefix")
                        n = _struct.unpack("<Q", raw_len)[0]
                        if n == 0 or n > max_bytes:
                            raise ValueError(f"implausible safetensors header size ({n} bytes)")
                        if n > st.st_size - 8:
                            raise ValueError(f"safetensors header length ({n}) exceeds file size ({st.st_size})")
                        hdr = f.read(n)
                        if len(hdr) != n:
                            raise ValueError(f"truncated safetensors header (read {len(hdr)} of {n} bytes)")
                    parsed = _json.loads(hdr.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError(f"safetensors header must be a JSON object, got {type(parsed).__name__}")
            raw_meta = parsed.get("__metadata__")
            if raw_meta is None:
                meta = {}
            elif isinstance(raw_meta, dict) and all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
            ):
                meta = raw_meta
            else:
                raise ValueError("safetensors __metadata__ must be a dict[str, str]")
            keys = [k for k in parsed if k != "__metadata__"]
            return keys, meta

        @classmethod
        def _preflight_lora_compatibility(cls, path, model):
            """Non-crashing header preflight warning on malformed headers or family/trunk mismatches."""
            import os as _os  # noqa: PLC0415
            lg = getattr(_util, "_log", None)
            bname = _os.path.basename(str(path))
            warnings_out = []

            def _warn(msg, *args):
                formatted = msg % args if args else msg
                warnings_out.append(formatted)
                if lg is not None:
                    lg.warning(formatted)

            try:
                _keys, meta = cls._read_lora_header_safe(path)
            except Exception as exc:  # noqa: BLE001
                _warn("[qf_native] QuantFuncNativeLoRA: header preflight skipped for '%s': %s", bname, exc)
                return warnings_out

            sig = getattr(getattr(model, "model", None), "_qf_loader_sig", None)
            if not (isinstance(sig, tuple) and len(sig) >= 2):
                return warnings_out
            model_family = str(sig[0] or "").lower()
            xfm_name = str(sig[1] or "").lower()

            family_fields = " ".join(
                meta.get(k, "")
                for k in ("ss_base_model_version", "base_model", "target_format", "modelspec.architecture")
            ).lower()
            lora_families = set()
            if any(tok in family_fields for tok in ("minimax-h3-image", "minimax_h3_image", "minimaxh3image")):
                lora_families.add("minimax-h3-image")
            elif any(tok in family_fields for tok in ("minimax-h3", "minimax_h3", "minimaxh3")):
                lora_families.add("minimax-h3")
            if any(tok in family_fields for tok in ("ltx2", "ltx-2", "ltx_2", "ltxv")):
                lora_families.add("ltx2")
            if any(tok in family_fields for tok in ("qwen-image-2.1", "qwen_image_2.1", "qwen-image-21", "qwen_image_21", "qwenimage21")):
                lora_families.add("qwenimage21")
            elif any(tok in family_fields for tok in ("qwen-image", "qwen_image", "qwenimage")):
                lora_families.add("qwen-image")
            if any(tok in family_fields for tok in ("krea2", "krea-2", "krea_2")):
                lora_families.add("krea2")
            if any(tok in family_fields for tok in ("moss-image", "moss_image", "mossimage")):
                lora_families.add("moss-image")
            if any(tok in family_fields for tok in ("flux3", "flux-3", "flux_3")):
                lora_families.add("flux3")
            elif any(tok in family_fields for tok in ("flux2", "flux-2", "flux_2")):
                lora_families.add("flux2")
            if any(tok in family_fields for tok in ("wan2.2", "wan-2.2", "wan_2.2", "wan22", "wan-22", "wan_22")):
                lora_families.add("wan")
            if any(tok in family_fields for tok in ("scail2", "scail-2", "scail_2")):
                lora_families.add("scail2")
            if any(tok in family_fields for tok in ("ideogram-4.6", "ideogram_4.6", "ideogram4.6", "ideogram46")):
                lora_families.add("ideogram46")
            if any(tok in family_fields for tok in ("z-image", "z_image", "zimage")):
                lora_families.add("zimage")
            if any(tok in family_fields for tok in ("fibo2", "fibo-2", "fibo_2")):
                lora_families.add("fibo2")
            if model_family and lora_families and model_family not in lora_families:
                _warn(
                    "[qf_native] QuantFuncNativeLoRA: model family mismatch - LoRA '%s' metadata targets %s, "
                    "but base model family is '%s'.",
                    bname, "/".join(sorted(lora_families)), model_family,
                )

            if model_family == "minimax-h3" or any(tok in xfm_name for tok in ("fl2va", "ref2va", "fl2av", "ref2av")):
                _REF_TOKS = ("ref2va", "ref2av", "transformer_ref", "ref2v_")
                _FL_TOKS = ("fl2va", "fl2av", "fl2v_")
                bname_l = bname.lower()
                bname_ref2va = any(tok in bname_l for tok in _REF_TOKS)
                bname_fl2va = any(tok in bname_l for tok in _FL_TOKS)
                trunk_fields = " ".join(
                    (
                        meta.get("source_file", ""),
                        meta.get("ss_h3_training_mode", ""),
                        meta.get("ss_sd_model_name", ""),
                        meta.get("base_model", ""),
                        meta.get("qf_lora_trunk", ""),
                        meta.get("trunk", ""),
                        bname,
                    )
                ).lower()
                # Unambiguous filename trunk overrides copy-pasted upstream base_model metadata.
                if bname_ref2va != bname_fl2va:
                    lora_ref2va, lora_fl2va = bname_ref2va, bname_fl2va
                else:
                    lora_ref2va = any(tok in trunk_fields for tok in _REF_TOKS)
                    lora_fl2va = any(tok in trunk_fields for tok in _FL_TOKS)
                lora_is_flex = any(
                    tok in trunk_fields for tok in ("flex_ref2av", "flex_fl2av", "flex_ref2va", "flex_fl2va")
                )
                base_ref2va = ("ref2va" in xfm_name or "ref2av" in xfm_name)
                base_fl2va = ("fl2va" in xfm_name or "fl2av" in xfm_name)
                base_distilled = any(tok in xfm_name for tok in ("4step", "8step", "turbo"))
                if lora_ref2va and not lora_fl2va and base_fl2va and not base_ref2va:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - LoRA '%s' targets Ref2VA trunk, "
                        "but base transformer '%s' is FL2VA; output quality may degrade.",
                        bname, xfm_name,
                    )
                elif lora_fl2va and not lora_ref2va and base_ref2va and not base_fl2va:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - LoRA '%s' targets FL2VA trunk, "
                        "but base transformer '%s' is Ref2VA; output quality may degrade.",
                        bname, xfm_name,
                    )
                if lora_is_flex and base_distilled:
                    _warn(
                        "[qf_native] QuantFuncNativeLoRA: trunk mismatch - Flex LoRA '%s' targets an un-distilled "
                        "base checkpoint, but base transformer '%s' appears distilled.",
                        bname, xfm_name,
                    )
            return warnings_out

        _LORA_ROOT_PREFIXES = (
            "diffusion_model.", "transformer.", "lora_unet.", "unet.", "base_model.model.", "model.",
        )
        _BFL_MARKERS = ("txtfusion.", "tmlp.", "txtmlp.", "tproj.")
        _BFL_ATTN_BLOCK_PAT = r"^blocks\.\d+\.attn\.w[qkvo]$"
        _PEFT_ADAPTER_PAT = r"(.+)\.(lora_A|lora_B|lora_down|lora_up)\.(?!weight$)[^.]+\.weight$"

        @classmethod
        def _is_krea2_bfl_key(cls, key):
            import re as _re  # noqa: PLC0415
            for sep in (".lora_A.", ".lora_B.", ".lora_down.", ".lora_up.", ".alpha"):
                idx = key.find(sep)
                if idx > 0:
                    body = key[:idx]
                    changed = True
                    while changed:
                        changed = False
                        for pfx in cls._LORA_ROOT_PREFIXES:
                            if body.startswith(pfx):
                                body = body[len(pfx):]
                                changed = True
                    return body.startswith(cls._BFL_MARKERS) or bool(_re.fullmatch(cls._BFL_ATTN_BLOCK_PAT, body))
            return False

        @classmethod
        def _refuse_foreign_lora_format(cls, path):
            import re as _re  # noqa: PLC0415
            try:
                keys, _meta = cls._read_lora_header_safe(path)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"QuantFuncNativeLoRA: cannot read '{path}' as safetensors ({e!r})")
            conv = os.path.join(_qf_fac_n.PLUGIN_ROOT, "scripts", "qf_lora_convert.py")
            doc_url = getattr(_util.qfmp, "LORA_CONVERT_URL", "https://www.quantfunc.com/docs/lora-convert")
            for kind, marks in (("LyCORIS (LoHa/LoKr)", (".hada_", ".lokr_")),
                                ("DoRA", (".dora_scale", "lora_magnitude_vector")),
                                ("OFT/BOFT", (".oft_", ".boft_"))):
                if any(m in k for k in keys for m in marks):
                    raise RuntimeError(
                        f"QuantFuncNativeLoRA: this is {'an' if kind[0] in 'AEIOU' else 'a'} {kind} file, "
                        f"which is not supported - merge/re-export to a standard (A,B) LoRA first. "
                        f"Guide: {doc_url}")
            if any(k.startswith(("lora_unet_", "lora_transformer_", "lora_te_", "lora_te1_", "lora_te2_"))
                   for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: kohya/ai-toolkit-format LoRA detected. Convert once with:\n"
                    f"  python3 {conv} --in '{path}' --out '<same-dir>/<name>-diff.safetensors'\n"
                    f"then pick the converted file in this node. Guide: {doc_url}")
            if any(_re.match(cls._PEFT_ADAPTER_PAT, k) for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: PEFT adapter-named LoRA keys detected. Convert once with:\n"
                    f"  python3 {conv} --in '{path}' --out '<same-dir>/<name>-diff.safetensors'\n"
                    f"then pick the converted file in this node. Guide: {doc_url}")
            if any(cls._is_krea2_bfl_key(k) for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: Krea-2 BFL-format LoRA keys detected. Convert once with:\n"
                    f"  python3 {conv} --in '{path}' --out '<same-dir>/<name>-diff.safetensors'\n"
                    f"then pick the converted file in this node. Guide: {doc_url}")
            if not any(".lora_A." in k or ".lora_B." in k or ".lora_down." in k or ".lora_up." in k for k in keys):
                raise RuntimeError(
                    "QuantFuncNativeLoRA: no recognizable LoRA keys (lora_A/lora_B/lora_down/lora_up) in this file. "
                    f"If it is a LoRA, convert it: python3 {conv} --in ... --out ... Guide: {doc_url}")

        def apply(self, model, lora_name, strength, scope="auto"):
            if scope not in ("auto", "all", "ref_visual_only", "ref_audio_only"):
                raise ValueError(
                    f"QuantFuncNativeLoRA: invalid scope {scope!r} "
                    "(expected 'auto', 'all', 'ref_visual_only', or 'ref_audio_only')."
                )
            rebuild = _util.qfmp.rebuild_of(model)
            if rebuild is None:
                raise RuntimeError(
                    "QuantFuncNativeLoRA: this MODEL is not a QuantFunc native model - wire it "
                    "downstream of a QuantFunc loader.")
            path = _util._resolve_lora(lora_name)
            try:
                self._refuse_foreign_lora_format(path)
            except RuntimeError:
                _util.qfmp.warn_lora_not_loaded()
                raise
            self._preflight_lora_compatibility(path, model)
            stack = _util.qfmp.lora_stack_of(model)
            entry = {"path": path, "scale": float(strength)}
            if scope != "auto":
                entry["scope"] = scope
            stack.append(entry)
            rebuilt = rebuild(stack)
            return (rebuilt.adopt_comfy_state_from(model),)

