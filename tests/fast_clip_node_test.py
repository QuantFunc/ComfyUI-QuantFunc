"""Pure-CPU unit, contract, security, and wrapper-fidelity tests for QuantFuncFastCLIP and qf_clip_convert."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
from typing import Any

import torch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PLUGIN_DIR = os.path.dirname(_TESTS_DIR)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)
from _source_map import LEGACY_TO_SUBMODULES  # noqa: E402
_SCRIPTS_DIR = os.path.join(_PLUGIN_DIR, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def _ensure_comfy_on_path() -> str | None:
    env_root = os.environ.get("COMFY_ROOT", "").strip()
    if env_root and os.path.isfile(os.path.join(env_root, "comfy", "sd.py")):
        if env_root not in sys.path:
            sys.path.insert(0, env_root)
        return env_root
    cur = _PLUGIN_DIR
    for _ in range(6):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
        if os.path.isfile(os.path.join(cur, "comfy", "sd.py")):
            if cur not in sys.path:
                sys.path.insert(0, cur)
            return cur
    return None


_COMFY_ROOT = _ensure_comfy_on_path()
if _COMFY_ROOT is None:
    raise RuntimeError("COMFY_ROOT is required for fast_clip_node_test")

_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
sys.argv = _saved_argv

import qf_capi  # noqa: E402
import qf_checkpoint_convert as cc  # noqa: E402
import qf_clip_convert  # noqa: E402
import qf_engine  # noqa: E402
import qf_fast_clip  # noqa: E402


def _assert_raises(
    exc_cls: type[BaseException], fn: Any, *args: Any, match: str | None = None, **kwargs: Any
) -> str:
    try:
        fn(*args, **kwargs)
    except exc_cls as exc:
        msg = str(exc)
        if match is not None and match not in msg:
            raise AssertionError(
                f"Expected {exc_cls.__name__} matching {match!r} from {getattr(fn, '__name__', fn)}, got {msg!r}"
            ) from exc
        return msg
    raise AssertionError(f"Expected {exc_cls.__name__} from {getattr(fn, '__name__', fn)}")


def _write_safetensors(
    path: Path | str,
    entries: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    blob = bytearray()
    for name, (dt, shape, raw) in entries.items():
        lo = len(blob)
        blob.extend(raw)
        hi = len(blob)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes = hdr_bytes + (b" " * pad)
    p.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(blob))
    return p


def _tensor_entry(t: torch.Tensor, dt_name: str | None = None) -> tuple[str, list[int], bytes]:
    if dt_name is None:
        dt_map = {
            torch.bfloat16: "BF16",
            torch.float16: "F16",
            torch.float32: "F32",
            torch.int8: "I8",
            torch.uint8: "U8",
            torch.float8_e4m3fn: "F8_E4M3",
        }
        dt_name = dt_map[t.dtype]
    return (dt_name, list(t.shape), cc.tensor_to_bytes(t.contiguous()))


def _cq_entry(obj: dict[str, Any]) -> tuple[str, list[int], bytes]:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return ("U8", [len(raw)], raw)


def _stub_fp(root: Path) -> Any:
    return types.SimpleNamespace(
        get_full_path_or_raise=lambda _cat, name: str(root / name),
        get_folder_paths=lambda _cat: [],
    )


def _read_all_safetensors(path: Path) -> tuple[dict[str, tuple[Any, torch.Tensor]], dict[str, Any]]:
    fh, st = cc.open_regular_file_nonblock(str(path))
    try:
        tensors, meta, data_start = cc.read_safetensors_header(fh, st.st_size, path=str(path))
        out: dict[str, tuple[Any, torch.Tensor]] = {}
        for k, info in tensors.items():
            out[k] = (info, cc._read_full_tensor(fh, data_start, info))  # noqa: SLF001
        return out, meta
    finally:
        fh.close()


def _make_sylvester_h256() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(8):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / 16.0


def test_capi_structs_enums_and_old_engine_compat() -> None:
    """U20/M20: Core 25 signatures frozen, CLIP #86..#94 structs match qf_capi.h, old engines degrade safely."""
    assert len(qf_capi._CAPI_SIGNATURES) == 25  # noqa: SLF001
    assert len(qf_capi.__all__) == 35
    assert len(qf_capi._OPTIONAL_CLIP_CAPI_SIGNATURES) == 9  # noqa: SLF001

    names = [n for n, _, _ in qf_capi._OPTIONAL_CLIP_CAPI_SIGNATURES]  # noqa: SLF001
    assert names == [
        "qf_clip_probe",
        "qf_clip_create",
        "qf_clip_destroy",
        "qf_clip_get_info",
        "qf_clip_encode",
        "qf_clip_set_runtime_options",
        "qf_clip_unload_vram",
        "qf_clip_resident_vram_bytes",
        "qf_clip_get_stats",
    ]
    assert len(qf_capi.QFClipConfig._fields_) == 9
    assert len(qf_capi.QFClipInfo._fields_) == 13
    assert len(qf_capi.QFClipEncodeParams._fields_) == 21
    assert qf_capi.QF_CLIP_FMT_UNKNOWN == 0
    assert qf_capi.QF_CLIP_FMT_NVFP4 == 1
    assert qf_capi.QF_CLIP_FMT_INT8_CONVROT == 2
    assert qf_capi.QF_CLIP_FMT_A8W4 == 3
    assert qf_capi.QF_CLIP_FMT_MIXED == 4
    assert qf_capi.QF_CLIP_FMT_CONVROT_W4A8 == 5
    assert qf_capi.QF_CLIP_FMT_SYM_INT4 == 6
    assert qf_capi.QF_CLIP_FMT_FP8 == 7
    assert qf_capi.QF_CLIP_FMT_DENSE == 8
    assert qf_capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC == 0x2
    assert qf_capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC == 0x4
    assert qf_capi.QF_CLIP_CFG_FLAG_KNOWN_MASK == 0x7
    assert (
        qf_capi.QF_CLIP_CFG_FLAG_RESPECT_FULL_PREC_MM
        | qf_capi.QF_CLIP_CFG_FLAG_NVFP4_W4A16_EXEC
        | qf_capi.QF_CLIP_CFG_FLAG_NVFP4_MXFP8_EXEC
    ) == 0x7
    assert qf_capi.QF_CLIP_FLAG_VISION_ENCODE == 0x80
    assert qf_capi.QF_CLIP_FLAG_KNOWN_MASK == 0xFF
    assert (
        qf_capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
        | qf_capi.QF_CLIP_FLAG_OUTPUT_FP32
        | qf_capi.QF_CLIP_FLAG_RETURN_POOLED
        | qf_capi.QF_CLIP_FLAG_FORCE_DENSE
        | qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D
        | qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK
        | qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD
        | qf_capi.QF_CLIP_FLAG_VISION_ENCODE
    ) == 0xFF
    assert qf_capi.QF_CLIP_SPARSE_OFF == 0 and qf_capi.QF_CLIP_SPARSE_BALANCED == 1 and qf_capi.QF_CLIP_SPARSE_FAST == 2
    assert qf_capi.QF_CLIP_ARCH_GEMMA3 == 7

    # Legacy 0.0.27 engine missing qf_clip_* must return False and NOT crash
    legacy_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.27")
    assert qf_engine._bind_optional_clip(legacy_lib) is False  # noqa: SLF001
    assert qf_engine.has_native_clip_api(legacy_lib) is False

    # Full 0.0.28+ lib binds cleanly
    full_lib = types.SimpleNamespace(**{n: (lambda *_a, **_k: 0) for n in names})
    assert qf_engine._bind_optional_clip(full_lib) is True  # noqa: SLF001
    assert qf_engine.has_native_clip_api(full_lib) is True


def test_ui_schema_33_types_boolean_order_and_zero_api_key() -> None:
    """U20/U21/M06/M18: Node schema preserves 33+auto types, sparse_attn='off', BOOLEAN last, 0 api_key."""
    cls = qf_fast_clip.QuantFuncFastCLIP
    assert not cls.__name__.endswith("Loader")
    assert cls.RETURN_TYPES == ("CLIP",)
    assert cls.FUNCTION == "load_clip"
    assert cls.CATEGORY == "QuantFunc"

    it = cls.INPUT_TYPES()
    req = it["required"]
    opt = it["optional"]
    assert "api_key" not in req and "api_key" not in opt and "api_key" not in it.get("hidden", {})
    assert req["type"][0][0] == "auto" and len(req["type"][0]) == 34
    assert req["type"][1]["default"] == "auto"
    assert req["attention_backend"] == (["auto", "int8", "fp16", "int4"], {"default": "int8", "tooltip": req["attention_backend"][1]["tooltip"]})
    assert req["sparse_attn"][0] == ["off", "balanced", "fast"]
    assert req["sparse_attn"][1]["default"] == "off"

    # Slimmed 5-widget UI: clip_name, type, attention_backend, sparse_attn, device ONLY (no hidden/api_key/vram_budget/graph/unload)
    assert list(req.keys()) == ["clip_name", "type", "attention_backend", "sparse_attn"]
    assert list(opt.keys()) == ["device"]
    assert "hidden" not in it
    for removed in ("vram_budget_mb", "enable_cuda_graph", "unload_after_encode"):
        assert removed not in req and removed not in opt
    ordered = [(k, v[0]) for k, v in list(req.items()) + list(opt.items())]
    assert [k for k, _ in ordered] == ["clip_name", "type", "attention_backend", "sparse_attn", "device"]
    first_bool = next((i for i, (_k, t) in enumerate(ordered) if t == "BOOLEAN"), len(ordered))
    assert all(t == "BOOLEAN" for _k, t in ordered[first_bool:])

    assert cls.VALIDATE_INPUTS(type="flux2", sparse_attn="off") is True
    assert cls.VALIDATE_INPUTS(type="flux2", attention_backend="int8", sparse_attn="off") is True
    assert cls.VALIDATE_INPUTS(type="flux2", attention_backend="auto", sparse_attn="off") is True
    assert isinstance(cls.VALIDATE_INPUTS(sparse_attn="bogus"), str)
    assert isinstance(cls.VALIDATE_INPUTS(attention_backend="invalid_attn"), str)
    assert isinstance(cls.VALIDATE_INPUTS(device="tpu"), str)

    # Registration in plugin __init__.py when ComfyUI imports cleanly
    spec = importlib.util.spec_from_file_location("qfn_clip_reg_chk", os.path.join(_PLUGIN_DIR, "__init__.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qfn_clip_reg_chk"] = mod
    spec.loader.exec_module(mod)
    assert getattr(mod, "_IMPORT_OK", False) is True
    assert "QuantFuncFastCLIP" in mod.NODE_CLASS_MAPPINGS
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncFastCLIP"] == "QuantFunc Fast CLIP"
    node_it = mod.NODE_CLASS_MAPPINGS["QuantFuncFastCLIP"].INPUT_TYPES()
    assert "api_key" not in node_it.get("optional", {}) and "log_level" not in node_it.get("hidden", {})


def test_header_preflight_broken_symlink_auto_disambiguation_and_fallback_policy() -> None:
    """U01-U03/U20/M17: Broken symlinks, auto ambiguity fail-loud, FP8 fallback, and incompat quant fail-loud."""
    loader = qf_fast_clip.QuantFuncFastCLIP()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)

        # 1) Broken symlink and self-loop ELOOP symlink must fail loud immediately
        dangling = root / "dangling.safetensors"
        os.symlink(str(root / "missing.safetensors"), dangling)
        _assert_raises(RuntimeError, loader.load_clip, "dangling.safetensors", _folder_paths=fp)

        loop_a = root / "loop_a.safetensors"
        loop_b = root / "loop_b.safetensors"
        os.symlink(str(loop_b), loop_a)
        os.symlink(str(loop_a), loop_b)
        _assert_raises(RuntimeError, loader.load_clip, "loop_a.safetensors", _folder_paths=fp)

        # 2) Unambiguous auto-resolution signatures
        umt5_p = _write_safetensors(
            root / "umt5.safetensors",
            {
                "shared.weight": ("BF16", [16, 4096], b"\x00" * (16 * 4096 * 2)),
                "encoder.block.23.layer.1.DenseReluDense.wi_1.weight": ("BF16", [10240, 4], b"\x00" * (10240 * 4 * 2)),
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": ("F32", [32, 64], b"\x00" * (32 * 64 * 4)),
            },
        )
        assert qf_fast_clip.inspect_clip_checkpoint(str(umt5_p), type_name="auto")["resolved_type"] == "wan"

        g4_p = _write_safetensors(
            root / "gemma4_12b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [3840], b"\x00" * (3840 * 2)),
                "model.layers.47.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * (256 * 2)),
                "text_embedding_projection.video_aggregate_embed.weight": ("BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
            },
        )
        assert qf_fast_clip.inspect_clip_checkpoint(str(g4_p), type_name="auto")["resolved_type"] == "ltxv"

        h3_p = _write_safetensors(
            root / "h3_32b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [5120], b"\x00" * (5120 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "visual.deepstack_merger_list.0.norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
            },
        )
        assert qf_fast_clip.inspect_clip_checkpoint(str(h3_p), type_name="auto")["resolved_type"] == "minimax"

        q25_p = _write_safetensors(
            root / "qwen25_7b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [3584], b"\x00" * (3584 * 2)),
                "model.layers.0.self_attn.k_proj.bias": ("BF16", [512], b"\x00" * (512 * 2)),
            },
        )
        assert qf_fast_clip.inspect_clip_checkpoint(str(q25_p), type_name="auto")["resolved_type"] == "qwen_image"

        # 3) M17: Shared H==2560, H==4096+visual, H==4096 Qwen3 MUST fail loud on type='auto'
        _write_safetensors(
            root / "qwen3_4b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
            },
        )
        msg_2560 = _assert_raises(RuntimeError, loader.load_clip, "qwen3_4b.safetensors", type="auto", _folder_paths=fp)
        assert "2560" in msg_2560 and "explicitly" in msg_2560

        _write_safetensors(
            root / "qwen3vl_8b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "visual.merger.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
            },
        )
        msg_4096v = _assert_raises(RuntimeError, loader.load_clip, "qwen3vl_8b.safetensors", type="auto", _folder_paths=fp)
        assert "4096" in msg_4096v

        _write_safetensors(
            root / "qwen3_9b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
            },
        )
        _assert_raises(RuntimeError, loader.load_clip, "qwen3_9b.safetensors", type="auto", _folder_paths=fp)

        # Explicit type on standard BF16/FP8 (.comfy_quant) transparently falls back to stock comfy loader
        fb_calls: list[dict[str, Any]] = []

        def _fake_stock_load(**kwargs: Any) -> Any:
            fb_calls.append(kwargs)
            return SimpleNamespace(tag="stock_fallback")

        (res_std,) = loader.load_clip(
            "qwen3_4b.safetensors",
            type="lumina2",
            _folder_paths=fp,
            _lib=types.SimpleNamespace(qf_version=lambda: b"0.0.27"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert res_std.tag == "stock_fallback" and len(fb_calls) == 1

        # Gemma4-E4B style FP8 checkpoint WITH .comfy_quant={"format":"float8_e4m3fn"} must transparently fall back!
        fp8_cq_p = _write_safetensors(
            root / "gemma4_e4b_fp8.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [4, 4], b"\x00" * 16),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
            },
        )

        class _UnsupProbeLib:
            def __init__(
                self,
                code: int = qf_capi.QF_ERR_UNSUPPORTED,
                err: bytes = b"QF:TE_ARCH_UNSUP: Gemma4-E4B",
                supports_current_sm: int = 0,
            ) -> None:
                self._err = err
                self._code = code
                self._supports_current_sm = supports_current_sm

            def qf_last_error(self) -> bytes:
                return self._err

            def qf_clip_probe(self, _p: bytes, _c: Any, _i: Any) -> int:
                _i._obj.supports_current_sm = self._supports_current_sm
                return self._code

            def qf_clip_create(self, *_a: Any) -> int:
                return self._code

            def qf_clip_destroy(self, *_a: Any) -> None:
                return None

            def qf_clip_get_info(self, *_a: Any) -> int:
                return 0

            def qf_clip_encode(self, *_a: Any) -> int:
                return 0

            def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                return 0

            def qf_clip_unload_vram(self, *_a: Any) -> int:
                return 0

            def qf_clip_resident_vram_bytes(self, *_a: Any) -> int:
                return 0

            def qf_clip_get_stats(self, *_a: Any) -> int:
                return 0

        fb_calls.clear()
        (res_fp8,) = loader.load_clip(
            str(fp8_cq_p.name),
            type="ltxv",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(),
            _comfy_load_clip=_fake_stock_load,
        )
        assert res_fp8.tag == "stock_fallback" and len(fb_calls) == 1

        # 4) U03/M17: ComfyUI-standard NVFP4 (+ optional int8_tensorwise embed) on <SM120 seamlessly falls back to
        #    ComfyUI emulated NVFP4, while corrupted NVFP4 (INVALID_ARG), bare-int mixes, and custom formats fail loud!
        fb_calls.clear()
        _write_safetensors(
            root / "nvfp4_te.safetensors",
            {
                "model.embed_tokens.weight": ("I8", [4, 4], b"\x00" * 16),
                "model.embed_tokens.comfy_quant": _cq_entry({"format": "int8_tensorwise"}),
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
            },
        )
        (res_nvfp4_fb,) = loader.load_clip(
            "nvfp4_te.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_UNSUPPORTED, err=b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert res_nvfp4_fb.tag == "stock_fallback" and len(fb_calls) == 1

        # Corrupted/failing NVFP4 (non-allowlisted status codes) MUST still fail loud and NEVER call stock load
        for bad_code, bad_err, err_tok in (
            (qf_capi.QF_ERR_INVALID_ARG, b"QF:TE_LD_BAD: bad nvfp4 shape", "TE_LD_BAD"),
            (qf_capi.QF_ERR_IO, b"QF:TE_LD_IO: truncated nvfp4 file", "TE_LD_IO"),
            (qf_capi.QF_ERR_OOM, b"QF:TE_LD_OOM: out of memory", "TE_LD_OOM"),
            (qf_capi.QF_ERR_INTERNAL, b"QF:TE_LD_INT: internal failure", "TE_LD_INT"),
            (qf_capi.QF_ERR_BACKEND, b"QF:TE_LD_BE: backend failure", "TE_LD_BE"),
            (qf_capi.QF_ERR_BUSY, b"QF:TE_LD_BUSY: engine busy", "TE_LD_BUSY"),
        ):
            fb_calls.clear()
            msg_bad_nvfp4 = _assert_raises(
                RuntimeError,
                loader.load_clip,
                "nvfp4_te.safetensors",
                type="minimax",
                _folder_paths=fp,
                _lib=_UnsupProbeLib(code=bad_code, err=bad_err),
                _comfy_load_clip=_fake_stock_load,
            )
            assert err_tok in msg_bad_nvfp4 and fb_calls == []
        # Standard FP8 checkpoint MUST also fail loud on non-allowlisted probe errors (even with K_NVFP4_SM text)
        for bad_code, bad_err, err_tok in (
            (qf_capi.QF_ERR_OOM, b"QF:K_NVFP4_SM: OOM during probe", "K_NVFP4_SM"),
            (qf_capi.QF_ERR_INTERNAL, b"QF:TE_ARCH_UNSUP: internal crash", "TE_ARCH_UNSUP"),
            (qf_capi.QF_ERR_BACKEND, b"QF:TE_FMT_UNSUP: backend crash", "TE_FMT_UNSUP"),
            (qf_capi.QF_ERR_BUSY, b"QF:TE_BUSY: busy", "TE_BUSY"),
        ):
            fb_calls.clear()
            msg_bad_std = _assert_raises(
                RuntimeError,
                loader.load_clip,
                str(fp8_cq_p.name),
                type="ltxv",
                _folder_paths=fp,
                _lib=_UnsupProbeLib(code=bad_code, err=bad_err),
                _comfy_load_clip=_fake_stock_load,
            )
            assert err_tok in msg_bad_std and fb_calls == []
        # Mutation arm: reverting status allowlist to old blacklist MUST allow QF_ERR_OOM fallback (RED!)
        mut_bl = _load_mutated_fast_clip(
            lambda src: src.replace(
                "st_allows_fallback = st_probe in (_qf_capi.QF_OK, _qf_capi.QF_ERR_UNSUPPORTED)",
                "st_allows_fallback = st_probe not in (_qf_capi.QF_ERR_IO, _qf_capi.QF_ERR_INVALID_ARG)",
                1,
            )
        )
        fb_calls.clear()
        (mut_oom_fb,) = mut_bl.QuantFuncFastCLIP().load_clip(
            "nvfp4_te.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_OOM, err=b"QF:K_NVFP4_SM: OOM during probe"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert mut_oom_fb.tag == "stock_fallback" and len(fb_calls) == 1

        # NVFP4 mixed with bare integer linear weight (has_bare_int_linear=True) MUST fail loud & NEVER fallback
        fb_calls.clear()
        _write_safetensors(
            root / "nvfp4_bare_int.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                "model.layers.0.self_attn.k_proj.weight": ("I8", [4, 4], b"\x00" * 16),
            },
        )
        msg_bare_nv = _assert_raises(
            RuntimeError,
            loader.load_clip,
            "nvfp4_bare_int.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_UNSUPPORTED, err=b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert "K_NVFP4_SM" in msg_bare_nv and fb_calls == []

        # NVFP4 mixed with non-allowlisted custom format MUST fail loud & NEVER fallback (kills dropping q_fmts subset guard)
        fb_calls.clear()
        _write_safetensors(
            root / "nvfp4_plus_custom.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                "model.layers.0.self_attn.k_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.k_proj.comfy_quant": _cq_entry({"format": "custom_private_4bit"}),
            },
        )
        msg_mix_nv = _assert_raises(
            RuntimeError,
            loader.load_clip,
            "nvfp4_plus_custom.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_UNSUPPORTED, err=b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert "K_NVFP4_SM" in msg_mix_nv and fb_calls == []

        # Mutation arm: dropping q_fmts <= _pc._COMFY_EMULATED_NVFP4_FORMATS MUST allow nvfp4_plus_custom to fall back (RED!)
        mut_fc = _load_mutated_fast_clip(
            lambda src: src.replace("and q_fmts <= _pc._COMFY_EMULATED_NVFP4_FORMATS", "and True", 1)
        )
        fb_calls.clear()
        (mut_res,) = mut_fc.QuantFuncFastCLIP().load_clip(
            "nvfp4_plus_custom.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_UNSUPPORTED, err=b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert mut_res.tag == "stock_fallback" and len(fb_calls) == 1

        # Non-ComfyUI custom quantized checkpoint rejected by probe MUST fail loud & NEVER call stock load
        fb_calls.clear()
        _write_safetensors(
            root / "custom_q_te.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "custom_private_4bit"}),
            },
        )
        msg_sm = _assert_raises(
            RuntimeError,
            loader.load_clip,
            "custom_q_te.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_ERR_UNSUPPORTED, err=b"QF:TE_FMT_UNSUP: unsupported custom format"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert "TE_FMT_UNSUP" in msg_sm
        assert fb_calls == []

        # st_probe == QF_OK with supports_current_sm == 0: positive fallback (NVFP4 + std FP8), negative (custom), mutation
        fb_calls.clear()
        (res_nvfp4_ok_sm0,) = loader.load_clip(
            "nvfp4_te.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_OK, err=b"", supports_current_sm=0),
            _comfy_load_clip=_fake_stock_load,
        )
        assert res_nvfp4_ok_sm0.tag == "stock_fallback" and len(fb_calls) == 1

        fb_calls.clear()
        (res_fp8_ok_sm0,) = loader.load_clip(
            str(fp8_cq_p.name),
            type="ltxv",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_OK, err=b"", supports_current_sm=0),
            _comfy_load_clip=_fake_stock_load,
        )
        assert res_fp8_ok_sm0.tag == "stock_fallback" and len(fb_calls) == 1

        fb_calls.clear()
        msg_sm_ok = _assert_raises(
            RuntimeError,
            loader.load_clip,
            "custom_q_te.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupProbeLib(code=qf_capi.QF_OK, err=b"", supports_current_sm=0),
            _comfy_load_clip=_fake_stock_load,
        )
        assert "runtime whitelist" in msg_sm_ok and fb_calls == []

        mut_no_ok = _load_mutated_fast_clip(
            lambda src: src.replace(
                "st_allows_fallback = st_probe in (_qf_capi.QF_OK, _qf_capi.QF_ERR_UNSUPPORTED)",
                "st_allows_fallback = st_probe in (_qf_capi.QF_ERR_UNSUPPORTED,)",
                1,
            )
        )
        for ckpt_name, ckpt_type in (("nvfp4_te.safetensors", "minimax"), (str(fp8_cq_p.name), "ltxv")):
            fb_calls.clear()
            msg_mut_ok = _assert_raises(
                RuntimeError,
                mut_no_ok.QuantFuncFastCLIP().load_clip,
                ckpt_name,
                type=ckpt_type,
                _folder_paths=fp,
                _lib=_UnsupProbeLib(code=qf_capi.QF_OK, err=b"", supports_current_sm=0),
                _comfy_load_clip=_fake_stock_load,
            )
            assert "runtime whitelist" in msg_mut_ok and fb_calls == []

        # Quantized weight with device="cpu" must fail loud
        _write_safetensors(
            root / "int8_te.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": ("I8", [4, 256], b"\x00" * 1024),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
            },
        )
        _assert_raises(
            RuntimeError,
            loader.load_clip,
            "int8_te.safetensors",
            type="flux2",
            device="cpu",
            _folder_paths=fp,
            _comfy_load_clip=_fake_stock_load,
        )
        assert fb_calls == []

        # Legacy engine lacking qf_clip_* must fail loud on quantized weights (never fallback)
        _assert_raises(
            RuntimeError,
            loader.load_clip,
            "int8_te.safetensors",
            type="flux2",
            _folder_paths=fp,
            _lib=types.SimpleNamespace(qf_version=lambda: b"0.0.27"),
            _comfy_load_clip=_fake_stock_load,
        )
        assert fb_calls == []


def test_native_clip_encode_flags_4_wrappers_and_unload_after_encode() -> None:
    """U07/U09/U20/M23-M28: Flag propagation, unload_after_encode=True VRAM zeroing, and ComfyUI wrapper fidelity."""
    import comfy.text_encoders.fibo2 as fb2  # noqa: PLC0415
    import comfy.text_encoders.flux as flx  # noqa: PLC0415
    import comfy.text_encoders.minimax as mmx  # noqa: PLC0415

    class _MockClipLib:
        def __init__(self, *, arch: int, hidden: int, layers: int, qf_dtype: int = qf_capi.QF_DTYPE_BF16) -> None:
            self.arch = arch
            self.hidden = hidden
            self.layers = layers
            self.qf_dtype = qf_dtype
            self._initial_resident = 123_456
            self.resident = self._initial_resident
            self.encode_calls: list[dict[str, Any]] = []
            self.unload_calls = 0
            self.destroyed = 0

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_probe(self, _p: bytes, cfg_ptr: Any, info_ptr: Any) -> int:
            info = info_ptr._obj
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = self.arch
            info.weight_fmt = qf_capi.QF_CLIP_FMT_INT8_CONVROT
            info.hidden_size = self.hidden
            info.num_layers = self.layers
            info.num_q_heads = 16
            info.num_kv_heads = 8
            info.head_dim = 128
            info.vocab_size = 151936
            info.act_dtype = self.qf_dtype
            info.has_vision_tower = 0
            info.supports_current_sm = 1
            info.estimated_weight_bytes = self.resident
            return qf_capi.QF_OK

        def qf_clip_create(self, _p: bytes, cfg_ptr: Any, out_h: Any) -> int:
            out_h._obj.value = 0xCAFE1111
            self.resident = self._initial_resident
            return qf_capi.QF_OK

        def qf_clip_destroy(self, _h: Any) -> None:
            self.destroyed += 1
            self.resident = 0

        def qf_clip_get_info(self, _h: Any, _i: Any) -> int:
            return qf_capi.QF_OK

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            bsz = int(ep.batch_size)
            seq = int(ep.seq_len)
            taps = [int(ep.tap_layers_host[i]) for i in range(int(ep.num_taps))] if ep.num_taps > 0 else []
            pos_3d = None
            if ep.position_ids_host:
                if ep.flags & qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D:
                    pos_3d = [int(ep.position_ids_host[i]) for i in range(3 * bsz * seq)]
                else:
                    pos_3d = [int(ep.position_ids_host[i]) for i in range(bsz * seq)]
            self.encode_calls.append(
                {
                    "flags": int(ep.flags),
                    "bsz": bsz,
                    "seq": seq,
                    "taps": taps,
                    "single_int_pre_norm": int(ep.single_int_pre_norm),
                    "has_ids": bool(ep.input_ids_host),
                    "has_embeds": bool(ep.inputs_embeds_dev),
                    "pos_ids": pos_3d,
                    "out_bytes": int(ep.out_hidden_bytes),
                }
            )
            # Fill deterministic nonzero float/bf16 values matching out_hidden_bytes
            dt = torch.float32 if (ep.flags & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else (
                torch.float16 if self.qf_dtype == qf_capi.QF_DTYPE_FP16 else torch.bfloat16
            )
            elem_b = 4 if dt == torch.float32 else 2
            n_el = int(ep.out_hidden_bytes) // elem_b
            fill = torch.full((n_el,), 0.5, dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            if ep.flags & qf_capi.QF_CLIP_FLAG_RETURN_POOLED:
                assert ep.out_pooled_dev and ep.out_pooled_bytes >= bsz * self.hidden * elem_b
                p_el = int(ep.out_pooled_bytes) // elem_b
                p_fill = torch.full((p_el,), 0.25, dtype=dt)
                ctypes.memmove(int(ep.out_pooled_dev), int(p_fill.data_ptr()), int(ep.out_pooled_bytes))
            return qf_capi.QF_OK

        def qf_clip_set_runtime_options(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_clip_unload_vram(self, _h: Any, out_freed: Any) -> int:
            self.unload_calls += 1
            freed = self.resident
            self.resident = 0
            out_freed._obj.value = freed
            return qf_capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = self.resident
            return qf_capi.QF_OK

        def qf_clip_get_stats(self, *_a: Any) -> int:
            return qf_capi.QF_OK

    # 1) Direct _FastClipHandleHolder all-7-flag + M-RoPE + unload_after_encode test (M23-M28)
    mock_lib = _MockClipLib(arch=qf_capi.QF_CLIP_ARCH_QWEN3, hidden=256, layers=36)
    cfg = qf_fast_clip._build_clip_config(  # noqa: SLF001
        device_id=0, attn_backend="auto", sparse_attn="off", vram_budget_mb=0, enable_cuda_graph="auto"
    )
    assert cfg.sparse_mode == qf_capi.QF_CLIP_SPARSE_OFF
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    mock_lib.qf_clip_probe(b"x", ctypes.byref(cfg), ctypes.byref(info))
    holder = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
        lib=mock_lib, clip_handle=0xCAFE1111, info=info, device_id=0, unload_after_encode=True
    )
    ids = torch.tensor([[10, 20, 0, 0]], dtype=torch.int32)
    mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
    mrope = torch.arange(12, dtype=torch.int32).reshape(3, 1, 4)
    out_h, inter_h, pooled = holder.encode(
        input_ids_host=ids,
        inputs_embeds_dev=None,
        attention_mask_host=mask,
        position_ids_host=mrope,
        visual_pos_mask_host=None,
        deepstack_embeds_dev=None,
        intermediate_output=-2,
        final_layer_norm_intermediate=True,
        return_pooled=True,
        force_dense=True,
        truncate_right_pad=True,
        out_fp32=True,
        torch_mod=torch,
    )
    rec = mock_lib.encode_calls[-1]
    assert rec["taps"] == [34] and rec["single_int_pre_norm"] == 1 and rec["has_ids"] is True
    assert rec["flags"] == (
        qf_capi.QF_CLIP_FLAG_FINAL_NORM_TAPS
        | qf_capi.QF_CLIP_FLAG_OUTPUT_FP32
        | qf_capi.QF_CLIP_FLAG_RETURN_POOLED
        | qf_capi.QF_CLIP_FLAG_FORCE_DENSE
        | qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D
        | qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD
    )
    assert tuple(out_h.shape) == (1, 4, 256) and tuple(inter_h.shape) == (1, 4, 256)
    assert pooled is not None and tuple(pooled.shape) == (1, 256)
    assert mock_lib.unload_calls == 1 and holder.resident_vram_bytes() == 0
    holder.close()
    assert mock_lib.destroyed == 1

    # 2) Real ComfyUI zero-RAM meta construction + 4 post-projection wrapper fidelity checks!
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)
        loader = qf_fast_clip.QuantFuncFastCLIP()

        # Wrapper A: FIBO-2 (Fibo2TEModel -> 15 tap layers + rms_norm + BUNDLE_INDEX permute/flatten, incl. half-width a8w4 shape)
        fibo_p = _write_safetensors(
            root / "fibo2_q3vl4b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "model.layers.0.self_attn.q_proj.weight": ("I8", [4096, 1280], b"\x00" * (4096 * 1280)),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                    {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": 256}
                ),
                "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
            },
        )
        fibo_lib = _MockClipLib(arch=qf_capi.QF_CLIP_ARCH_QWEN3, hidden=2560, layers=36)
        (clip_fibo,) = loader.load_clip(
            str(fibo_p.name), type="fibo2", _folder_paths=fp, _lib=fibo_lib, unload_after_encode=True
        )
        assert isinstance(clip_fibo.cond_stage_model, fb2.Fibo2TEModel)
        # Verify meta-initialized layers consumed 0 real backbone bytes & adapters wired cleanly
        fibo_out, _fibo_pooled, _fibo_extra = clip_fibo.cond_stage_model.encode_token_weights(
            {"qwen3vl_4b": [[(10, 1.0), (20, 1.0)]]}
        )
        assert fibo_lib.encode_calls[-1]["taps"] == list(fb2.TAP_LAYERS)
        assert fibo_out.shape == (1, 2, len(fb2.BUNDLE_INDEX) * 2560)
        assert fibo_out.dtype == torch.bfloat16
        assert clip_fibo.patcher.model_size() >= 123_456
        clip_fibo._qf_fast_clip_holder.close()

        # Wrapper B: FLUX.3 (Flux3TEModel + Flux3Qwen3VL explicit position_ids override)
        flux3_p = _write_safetensors(
            root / "flux3_q3vl4b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "model.layers.0.self_attn.q_proj.weight": ("I8", [2560, 2560], b"\x00" * (2560 * 2560)),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
                "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
            },
        )
        flux3_lib = _MockClipLib(arch=qf_capi.QF_CLIP_ARCH_QWEN3, hidden=2560, layers=36)
        (clip_flux3,) = loader.load_clip(
            str(flux3_p.name), type="flux3", _folder_paths=fp, _lib=flux3_lib, unload_after_encode=False
        )
        assert isinstance(clip_flux3.cond_stage_model, flx.Flux3TEModel)
        fl3_out, _fl3_p = clip_flux3.cond_stage_model.encode_token_weights(
            {"qwen3vl_4b": [[(10, 1.0), (151643, 1.0)]]}
        )
        assert flux3_lib.encode_calls[-1]["taps"] == [4, 8, 12, 16, 20, 24, 28, 32]
        assert flux3_lib.encode_calls[-1]["pos_ids"] == [0, 1]  # Flux3Qwen3VL pads -> rope pos 1
        assert fl3_out.shape == (1, 2, 8 * 2560)
        assert flux3_lib.resident == 123_456
        clip_flux3.patcher.partially_unload(torch.device("cpu"), 1024)
        assert flux3_lib.resident == 0
        clip_flux3._qf_fast_clip_holder.close()

        # Wrapper C: PH3Image (MiniMax-H3-Image -> TextConnector [B, S, 5120] + minimax_token_tags)
        ph3_entries = {
            "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
            "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
            "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
            "model.layers.0.self_attn.q_proj.weight": ("I8", [2560, 2560], b"\x00" * (2560 * 2560)),
            "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            ),
            "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
            "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
            "text_connector.input_mean": _tensor_entry(torch.zeros((5 * 2560,), dtype=torch.float32), "F32"),
            "text_connector.input_std": _tensor_entry(torch.ones((5 * 2560,), dtype=torch.float32), "F32"),
            "text_connector.proj.weight": _tensor_entry(torch.eye(5120, 5 * 2560, dtype=torch.float32)[:5120], "F32"),
            "text_connector.output_mean": _tensor_entry(torch.zeros((5120,), dtype=torch.float32), "F32"),
            "text_connector.output_std": _tensor_entry(torch.ones((5120,), dtype=torch.float32), "F32"),
            "text_connector.sink_embedding": _tensor_entry(torch.full((5120,), 0.75, dtype=torch.float32), "F32"),
        }
        ph3_p = _write_safetensors(root / "h3_image_4b.safetensors", ph3_entries)
        ph3_lib = _MockClipLib(arch=qf_capi.QF_CLIP_ARCH_QWEN3, hidden=2560, layers=36)
        (clip_ph3,) = loader.load_clip(
            str(ph3_p.name), type="minimax", _folder_paths=fp, _lib=ph3_lib, unload_after_encode=True
        )
        assert isinstance(clip_ph3.cond_stage_model, mmx.PH3ImageTEModel)
        ph3_out, _ph3_p, ph3_extra = clip_ph3.cond_stage_model.encode_token_weights(
            {"qwen3vl_4b": [[(10, 1.0), (20, 1.0)]]}
        )
        assert ph3_out.shape == (1, 2, 5120)
        assert torch.allclose(ph3_out[0, 0], torch.full((5120,), 0.75), atol=1e-4)
        assert "minimax_token_tags" in ph3_extra
        clip_ph3._qf_fast_clip_holder.close()

        # Wrapper D: LTX-2.5 AV (LTXAVTEModel -> 49L all-stack + DualLinearProjection)
        # Note minimal LTX-2.5 auxiliary weights for real DualLinearProjection
        import comfy.text_encoders.lt as lt_mod  # noqa: PLC0415
        from tokenizers import Tokenizer  # noqa: PLC0415
        from tokenizers.models import WordLevel  # noqa: PLC0415

        _ltx_tok_bytes = (
            Tokenizer(WordLevel(vocab={"<pad>": 0, "<bos>": 2, "test": 10}, unk_token="<pad>"))
            .to_str()
            .encode("utf-8")
        )
        ltx_entries = {
            "tokenizer_json": ("U8", [len(_ltx_tok_bytes)], _ltx_tok_bytes),
            "model.layers.0.input_layernorm.weight": ("BF16", [3840], b"\x00" * (3840 * 2)),
            "model.layers.0.post_feedforward_layernorm.weight": ("BF16", [3840], b"\x00" * (3840 * 2)),
            "model.layers.47.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * (256 * 2)),
            "model.layers.0.self_attn.q_proj.weight": ("I8", [3840, 3840], b"\x00" * (3840 * 3840)),
            "model.layers.0.self_attn.k_proj.weight": ("I8", [1024, 3840], b"\x00" * (1024 * 3840)),
            "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            ),
            "text_embedding_projection.video_aggregate_embed.weight": _tensor_entry(
                torch.zeros((64, 49 * 3840), dtype=torch.float32), "F32"
            ),
            "text_embedding_projection.video_aggregate_embed.bias": _tensor_entry(
                torch.full((64,), 0.125, dtype=torch.float32), "F32"
            ),
            "text_embedding_projection.audio_aggregate_embed.weight": _tensor_entry(
                torch.zeros((32, 49 * 3840), dtype=torch.float32), "F32"
            ),
            "text_embedding_projection.audio_aggregate_embed.bias": _tensor_entry(
                torch.full((32,), -0.25, dtype=torch.float32), "F32"
            ),
        }
        ltx_p = _write_safetensors(root / "ltx25_gemma4.safetensors", ltx_entries)
        ltx_lib = _MockClipLib(arch=qf_capi.QF_CLIP_ARCH_GEMMA4, hidden=3840, layers=48)
        (clip_ltx,) = loader.load_clip(
            str(ltx_p.name), type="auto", _folder_paths=fp, _lib=ltx_lib, unload_after_encode=True
        )
        assert isinstance(clip_ltx.cond_stage_model, lt_mod.LTXAVTEModel)
        ltx_out, _ltx_p, ltx_extra = clip_ltx.cond_stage_model.encode_token_weights(
            {"gemma4": [[(0, 1.0), (2, 1.0), (10, 1.0), (20, 1.0)]]}
        )
        assert ltx_lib.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK
        assert ltx_out.shape == (1, 3, 96) and ltx_extra == {"unprocessed_ltxav_embeds": True}
        clip_ltx._qf_fast_clip_holder.close()


def test_clip_convert_roundtrip_diamond_a8w4_protections_and_verify() -> None:
    """U18/M07/M10/M12: ConvRot-256 diamond bit-exact parity, a8w4 1D/F8 layout, protections, --verify."""
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_path = Path(tmp_s)
        shard_dir = tmp_path / "sharded_clip"
        shard_dir.mkdir()

        q_w = torch.randn((256, 512), dtype=torch.bfloat16)
        k_raw_f32 = torch.randn((256, 256), dtype=torch.float32) * 0.5
        k_s = torch.tensor(0.02, dtype=torch.float32)
        k_fp8 = (k_raw_f32 / k_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        embed_w = torch.randn((32, 256), dtype=torch.bfloat16)
        lm_w = torch.randn((32, 256), dtype=torch.bfloat16)
        norm_w = torch.ones((256,), dtype=torch.bfloat16)
        layer_scalar = torch.ones((1,), dtype=torch.float32)
        rel_bias = torch.randn((1, 32, 8), dtype=torch.float32)
        odd_lin = torch.randn((256, 128), dtype=torch.bfloat16)
        vis_w = torch.randn((256, 256), dtype=torch.bfloat16)
        proj1_w = torch.randn((256, 256), dtype=torch.bfloat16)
        proj2_w = torch.randn((256, 256), dtype=torch.bfloat16)
        proj3_w = torch.randn((256, 256), dtype=torch.bfloat16)

        _write_safetensors(
            shard_dir / "model-00001-of-00002.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": _tensor_entry(q_w, "BF16"),
                "model.layers.0.self_attn.k_proj.weight": _tensor_entry(k_fp8, "F8_E4M3"),
                "model.layers.0.self_attn.k_proj.scale_weight": _tensor_entry(k_s, "F32"),
                "model.embed_tokens.weight": _tensor_entry(embed_w, "BF16"),
                "model.layers.0.input_layernorm.weight": _tensor_entry(norm_w, "BF16"),
                "model.layers.0.layer_scalar": _tensor_entry(layer_scalar, "F32"),
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": _tensor_entry(rel_bias, "F32"),
            },
            metadata={"format": "pt"},
        )
        _write_safetensors(
            shard_dir / "model-00002-of-00002.safetensors",
            {
                "lm_head.weight": _tensor_entry(lm_w, "BF16"),
                "model.layers.0.odd_proj.weight": _tensor_entry(odd_lin, "BF16"),
                "visual.blocks.0.attn.qkv.weight": _tensor_entry(vis_w, "BF16"),
                "text_embedding_projection.linear_1.weight": _tensor_entry(proj1_w, "BF16"),
                "audio_projector.weight": _tensor_entry(proj2_w, "BF16"),
                "text_connector.proj.weight": _tensor_entry(proj3_w, "BF16"),
            },
            metadata={"format": "pt"},
        )
        (shard_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {
                        "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.self_attn.k_proj.scale_weight": "model-00001-of-00002.safetensors",
                        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.input_layernorm.weight": "model-00001-of-00002.safetensors",
                        "model.layers.0.layer_scalar": "model-00001-of-00002.safetensors",
                        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": "model-00001-of-00002.safetensors",
                        "lm_head.weight": "model-00002-of-00002.safetensors",
                        "model.layers.0.odd_proj.weight": "model-00002-of-00002.safetensors",
                        "visual.blocks.0.attn.qkv.weight": "model-00002-of-00002.safetensors",
                        "text_embedding_projection.linear_1.weight": "model-00002-of-00002.safetensors",
                        "audio_projector.weight": "model-00002-of-00002.safetensors",
                        "text_connector.proj.weight": "model-00002-of-00002.safetensors",
                    },
                }
            ),
            encoding="utf-8",
        )

        assert qf_clip_convert.main(["--input", str(shard_dir), "--inspect"]) == 0

        out_int8 = tmp_path / "out_int8.safetensors"
        assert (
            qf_clip_convert.main(
                ["--input", str(shard_dir), "--output", str(out_int8), "--format", "int8_convrot", "--device", "cpu", "--verify"]
            )
            == 0
        )
        t_i8, m_i8 = _read_all_safetensors(out_int8)
        assert m_i8 == {"format": "pt"}

        q_ref_i8, q_ref_sc = cc.quantize_convrot256_chunk(q_w.float(), "cpu")
        assert torch.equal(t_i8["model.layers.0.self_attn.q_proj.weight"][1], q_ref_i8)
        assert torch.equal(t_i8["model.layers.0.self_attn.q_proj.weight_scale"][1], q_ref_sc.reshape(-1, 1))
        sylv = _make_sylvester_h256()
        q_sylv_rot = torch.cat([q_w.float()[:, :256] @ sylv, q_w.float()[:, 256:] @ sylv], dim=-1)
        assert float((cc._apply_convrot_transform_f32(q_w.float(), 256) - q_sylv_rot).abs().max()) > 1e-2  # noqa: SLF001

        assert "model.layers.0.self_attn.k_proj.scale_weight" not in t_i8
        assert t_i8["model.layers.0.self_attn.k_proj.weight"][0].dtype == "I8"
        for prot_name, orig_t in (
            ("model.embed_tokens.weight", embed_w),
            ("lm_head.weight", lm_w),
            ("model.layers.0.input_layernorm.weight", norm_w),
            ("model.layers.0.layer_scalar", layer_scalar),
            ("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", rel_bias),
            ("model.layers.0.odd_proj.weight", odd_lin),
            ("visual.blocks.0.attn.qkv.weight", vis_w),
            ("text_embedding_projection.linear_1.weight", proj1_w),
            ("audio_projector.weight", proj2_w),
            ("text_connector.proj.weight", proj3_w),
        ):
            assert torch.equal(t_i8[prot_name][1], orig_t)

        # a8w4 chunk-rows invariance + 1D channel scale + zero NaN bytes in rel scale
        out_256 = tmp_path / "a8w4_256.safetensors"
        out_2048 = tmp_path / "a8w4_2048.safetensors"
        for out_p, cr in ((out_256, "256"), (out_2048, "2048")):
            assert (
                qf_clip_convert.main(
                    [
                        "-i",
                        str(shard_dir),
                        "-o",
                        str(out_p),
                        "-f",
                        "a8w4",
                        "--chunk-rows",
                        cr,
                        "--per-tensor-codebook",
                        "--device",
                        "cpu",
                        "--verify",
                    ]
                )
                == 0
            )
        ta, _ = _read_all_safetensors(out_256)
        tb, _ = _read_all_safetensors(out_2048)
        for pfx in ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"):
            assert ta[f"{pfx}.weight"][0].dtype == "I8"
            assert ta[f"{pfx}.weight_s_channel"][0].dtype == "F32"
            assert ta[f"{pfx}.weight_s_channel"][1].ndim == 1
            sr_u8 = ta[f"{pfx}.weight_s_rel"][1].view(torch.uint8)
            assert not bool(((sr_u8 == 0x7F) | (sr_u8 == 0xFF)).any())
            assert ta[f"{pfx}.weight_codebook"][0].shape == (16,)
            cq = json.loads(bytes(ta[f"{pfx}.comfy_quant"][1].tolist()).decode("utf-8"))
            assert cq == {"format": "asym_w4a8_int8", "group_size": 16, "convrot": True, "convrot_groupsize": 256}
            assert torch.equal(ta[f"{pfx}.weight"][1], tb[f"{pfx}.weight"][1])
            assert torch.equal(ta[f"{pfx}.weight_s_channel"][1], tb[f"{pfx}.weight_s_channel"][1])
            assert torch.equal(ta[f"{pfx}.weight_codebook"][1], tb[f"{pfx}.weight_codebook"][1])

        # --quant-embed int8_h256
        out_emb = tmp_path / "out_emb.safetensors"
        assert (
            qf_clip_convert.main(
                ["-i", str(shard_dir), "-o", str(out_emb), "-f", "a8w4", "--quant-embed", "int8_h256", "--device", "cpu", "--verify"]
            )
            == 0
        )
        te, _ = _read_all_safetensors(out_emb)
        assert te["model.embed_tokens.weight"][0].dtype == "I8"
        assert te["model.embed_tokens.weight_scale"][0].shape == (32, 1)


def test_clip_convert_security_9_negatives() -> None:
    """U19/M11: All 9 malformed/security inputs exit code 2 and leave zero .tmp files."""
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_path = Path(tmp_s)
        w_ok = torch.randn((256, 256), dtype=torch.bfloat16)
        valid_st = _write_safetensors(
            tmp_path / "valid.safetensors", {"model.layers.0.self_attn.q_proj.weight": _tensor_entry(w_ok, "BF16")}
        )
        out_p = tmp_path / "out.safetensors"

        def _expect_rc2(argv: list[str]) -> None:
            rc = qf_clip_convert.main(argv)
            assert rc == 2, f"Expected rc=2 for {argv}, got {rc}"
            assert list(tmp_path.glob("**/*.tmp")) == []

        # 1) --format nvfp4 rejected
        _expect_rc2(["-i", str(valid_st), "-o", str(out_p), "-f", "nvfp4", "--device", "cpu"])

        # 2) FIFO rejected without blocking
        fifo_p = tmp_path / "fifo.safetensors"
        os.mkfifo(fifo_p)
        _expect_rc2(["-i", str(fifo_p), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        # 3) Duplicate JSON keys
        dup_st = tmp_path / "dup.safetensors"
        raw_dup = b'{"a":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]},"a":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}'
        dup_st.write_bytes(struct.pack("<Q", len(raw_dup)) + raw_dup + b"\x00\x00\x00\x00")
        _expect_rc2(["-i", str(dup_st), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        # 4) NaN/Inf and NUL bytes in JSON
        nan_dir = tmp_path / "nan_dir"
        nan_dir.mkdir()
        _write_safetensors(nan_dir / "s1.safetensors", {"a": _tensor_entry(w_ok, "BF16")})
        (nan_dir / "model.safetensors.index.json").write_bytes(b'{"weight_map":{"a":"s1.safetensors"},"x":NaN}')
        _expect_rc2(["-i", str(nan_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        nul_dir = tmp_path / "nul_dir"
        nul_dir.mkdir()
        _write_safetensors(nul_dir / "s1.safetensors", {"a": _tensor_entry(w_ok, "BF16")})
        (nul_dir / "model.safetensors.index.json").write_bytes(b'{"weight_map":{"a":"s1.safetensors\x00"}}')
        _expect_rc2(["-i", str(nul_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        # 5) Path traversal (..) and absolute path in index.json
        trav_dir = tmp_path / "trav_dir"
        trav_dir.mkdir()
        (trav_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "../valid.safetensors"}}), encoding="utf-8"
        )
        _expect_rc2(["-i", str(trav_dir), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        # 6) Symlink output refused
        sym_out = tmp_path / "sym_out.safetensors"
        os.symlink(str(tmp_path / "target.safetensors"), sym_out)
        _expect_rc2(["-i", str(valid_st), "-o", str(sym_out), "-f", "int8_convrot", "--device", "cpu", "--overwrite"])

        # 7) samefile input == output collision refused
        _expect_rc2(["-i", str(valid_st), "-o", str(valid_st), "-f", "int8_convrot", "--device", "cpu", "--overwrite"])

        # 8) header_len > 128 MiB rejected
        big_hdr = tmp_path / "big_hdr.safetensors"
        big_hdr.write_bytes(struct.pack("<Q", cc.MAX_SAFETENSORS_HEADER_BYTES + 8) + b"{}" + b"\x00" * 16)
        _expect_rc2(["-i", str(big_hdr), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])

        # 9) data_offsets span mismatch rejected
        bad_span = tmp_path / "bad_span.safetensors"
        raw_bad = b'{"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,4]}}'
        bad_span.write_bytes(struct.pack("<Q", len(raw_bad)) + raw_bad + b"\x00" * 8)
        _expect_rc2(["-i", str(bad_span), "-o", str(out_p), "-f", "int8_convrot", "--device", "cpu"])


def test_clip_security_vlm_arch_hint_and_ffi_mutations() -> None:
    """Cover mixed bare-int+FP8, arch_hint routing, VLM visual+text_connector, FFI bounds, and JSON NUL escape."""
    loader = qf_fast_clip.QuantFuncFastCLIP()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)

        # 1) Mixed bare I8 + FP8 .comfy_quant MUST fail loud (never standard fallback)
        _write_safetensors(
            root / "mixed_bare_fp8.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [3584], b"\x00" * (3584 * 2)),
                "model.layers.0.self_attn.k_proj.bias": ("BF16", [512], b"\x00" * (512 * 2)),
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [3584, 3584], b"\x00" * (3584 * 3584)),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.layers.0.self_attn.k_proj.weight": ("I8", [512, 3584], b"\x00" * (512 * 3584)),
            },
        )
        hdr_mix = qf_fast_clip.inspect_clip_checkpoint(str(root / "mixed_bare_fp8.safetensors"), type_name="qwen_image")
        assert hdr_mix["has_bare_int_linear"] is True and hdr_mix["is_standard_fp_or_fp8"] is False
        _assert_raises(RuntimeError, loader.load_clip, "mixed_bare_fp8.safetensors", type="qwen_image", _folder_paths=fp)

        # 2) Packed companion suffix (.weight_scale_2) flags packed legacy and rejects fallback
        _write_safetensors(
            root / "packed_s2_fp8.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [3584], b"\x00" * (3584 * 2)),
                "model.layers.0.self_attn.k_proj.bias": ("BF16", [512], b"\x00" * (512 * 2)),
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [3584, 3584], b"\x00" * (3584 * 3584)),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.layers.0.self_attn.k_proj.weight_scale_2": ("F32", [1], b"\x00" * 4),
            },
        )
        hdr_s2 = qf_fast_clip.inspect_clip_checkpoint(str(root / "packed_s2_fp8.safetensors"), type_name="qwen_image")
        assert hdr_s2["has_packed_legacy"] is True and hdr_s2["is_standard_fp_or_fp8"] is False

        # 3) JSON \u0000 escape injection blocked in strict parser
        nul_esc = root / "nul_escape.safetensors"
        raw_nul = b'{"__metadata__":{"k":"bad\\u0000str"},"model.layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
        nul_esc.write_bytes(struct.pack("<Q", len(raw_nul)) + raw_nul + b"\x00" * 4)
        _assert_raises(RuntimeError, loader.load_clip, "nul_escape.safetensors", _folder_paths=fp)

        # 4) Explicit type -> QFClipConfig.arch_hint mapping (including Mistral under flux2 vs Klein, auto -> UNKNOWN)
        _mistral_tensors = {"model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [4096]}}
        _klein_tensors = {**_mistral_tensors, "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]}}
        _q25_tensors = {"model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3584]}}
        assert qf_fast_clip._resolve_clip_arch_hint("auto", _mistral_tensors) == qf_capi.QF_CLIP_ARCH_UNKNOWN  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("flux2", _mistral_tensors) == qf_capi.QF_CLIP_ARCH_MISTRAL  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("flux2", _klein_tensors) == qf_capi.QF_CLIP_ARCH_QWEN3  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("qwen_image", _q25_tensors) == qf_capi.QF_CLIP_ARCH_QWEN25_VL  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("ltxv", _mistral_tensors) == qf_capi.QF_CLIP_ARCH_GEMMA4  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("wan", {}) == qf_capi.QF_CLIP_ARCH_UMT5  # noqa: SLF001
        assert qf_fast_clip._resolve_clip_arch_hint("hidream", {}) == qf_capi.QF_CLIP_ARCH_LLAMA  # noqa: SLF001

        seen_arch_hints: list[int] = []

        class _VlmClipLib:
            def qf_clip_probe(self, _p: Any, cfg_p: Any, out_i: Any) -> int:
                seen_arch_hints.append(int(cfg_p._obj.arch_hint))
                inf = out_i._obj
                inf.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                inf.supports_current_sm = 1
                inf.arch = qf_capi.QF_CLIP_ARCH_QWEN3
                inf.hidden_size = 2560
                inf.num_layers = 36
                inf.act_dtype = qf_capi.QF_DTYPE_BF16
                inf.estimated_weight_bytes = 64_000
                return qf_capi.QF_OK

            def qf_clip_create(self, _p: Any, cfg_p: Any, out_h: Any) -> int:
                seen_arch_hints.append(int(cfg_p._obj.arch_hint))
                out_h._obj.value = 0xCAFE2222
                return qf_capi.QF_OK

            def qf_clip_destroy(self, _h: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_get_info(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_unload_vram(self, _h: Any, out_f: Any) -> int:
                out_f._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
                out_b._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_get_stats(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_encode(self, _h: Any, ep_p: Any) -> int:
                ep = ep_p._obj
                if int(ep.flags) & int(qf_capi.QF_CLIP_FLAG_VISION_ENCODE):
                    return qf_capi.QF_ERR_UNSUPPORTED
                self.last_ep_flags = int(ep.flags)
                self.last_ds_cnt = int(ep.num_deepstack)
                self.last_vis_cnt = int(ep.num_visual_tokens)
                bsz, seq = int(ep.batch_size), int(ep.seq_len)
                hid = 2560
                fill = torch.full((bsz, seq, hid), 0.125, dtype=torch.bfloat16)
                ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
                return qf_capi.QF_OK

        # Verify load_clip end-to-end forwards QF_CLIP_ARCH_MISTRAL for type="flux2" without q_norm
        mistral_p = _write_safetensors(
            root / "mistral_flux2.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.layers.0.self_attn.k_proj.weight": ("I8", [1024, 4096], b"\x00" * (1024 * 4096)),
                "model.layers.0.self_attn.k_proj.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
            },
        )
        vlib = _VlmClipLib()
        (clip_mis,) = loader.load_clip(
            str(mistral_p.name),
            type="flux2",
            _folder_paths=fp,
            _lib=vlib,
        )
        assert seen_arch_hints == [qf_capi.QF_CLIP_ARCH_MISTRAL]
        clip_mis._qf_fast_clip_holder._ensure_handle_open()
        assert seen_arch_hints == [qf_capi.QF_CLIP_ARCH_MISTRAL, qf_capi.QF_CLIP_ARCH_MISTRAL]
        clip_mis._qf_fast_clip_holder.close()

        # 5) VLM visual.* real weight load + PH3ImageTEModel text_connector registered as nn.Module child
        vlm_p = _write_safetensors(
            root / "ph3_vlm_4b.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "model.layers.0.self_attn.q_proj.weight": ("I8", [2560, 2560], b"\x00" * (2560 * 2560)),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
                "model.visual.patch_embed.proj.weight": _tensor_entry(
                    torch.full((1024, 3, 2, 16, 16), 0.01, dtype=torch.float32), "F32"
                ),
                "model.visual.patch_embed.proj.bias": _tensor_entry(torch.zeros((1024,), dtype=torch.float32), "F32"),
                "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
                "text_connector.input_mean": _tensor_entry(torch.zeros((5 * 2560,), dtype=torch.float32), "F32"),
                "text_connector.input_std": _tensor_entry(torch.ones((5 * 2560,), dtype=torch.float32), "F32"),
                "text_connector.proj.weight": _tensor_entry(torch.eye(5120, 5 * 2560, dtype=torch.float32)[:5120], "F32"),
                "text_connector.output_mean": _tensor_entry(torch.zeros((5120,), dtype=torch.float32), "F32"),
                "text_connector.output_std": _tensor_entry(torch.ones((5120,), dtype=torch.float32), "F32"),
                "text_connector.sink_embedding": _tensor_entry(torch.full((5120,), 0.5, dtype=torch.float32), "F32"),
            },
        )
        vlib2 = _VlmClipLib()
        (clip_vlm,) = loader.load_clip(str(vlm_p.name), type="minimax", _folder_paths=fp, _lib=vlib2, unload_after_encode=False)
        tr_proxy = clip_vlm.cond_stage_model.qwen3vl_4b.transformer
        assert "visual" in tr_proxy._modules and "text_connector" in tr_proxy._modules  # noqa: SLF001
        # Cold load loads text_connector eagerly while deferring heavy vision tower on meta
        assert all(p.device.type != "meta" for p in tr_proxy.text_connector.parameters())
        assert tr_proxy.visual.patch_embed.proj.weight.device.type == "meta"
        # .to(dtype) / .to(device) propagates cleanly even before lazy vision materialization
        clip_vlm.cond_stage_model.to(torch.device("cpu"))
        vis_toks, vis_extra = tr_proxy.preprocess_embed(
            {"type": "image", "data": torch.zeros((1, 32, 32, 3), dtype=torch.float32)},
            torch.device("cpu"),
        )
        assert tr_proxy.visual.patch_embed.proj.weight.device.type == "cpu"
        assert float(tr_proxy.visual.patch_embed.proj.weight[0, 0, 0, 0, 0].item()) > 0.0
        assert all(p.device.type != "meta" for p in tr_proxy.visual.parameters())
        # Second multimodal preprocess reuses cached vision weights without re-reading disk
        aux_calls = [0]
        orig_read_aux = qf_fast_clip._read_small_aux_tensors  # noqa: SLF001
        def _count_aux(*a: Any, **kw: Any) -> Any:
            aux_calls[0] += 1
            return orig_read_aux(*a, **kw)
        qf_fast_clip._read_small_aux_tensors = _count_aux  # noqa: SLF001
        try:
            vis_toks_2, _vis_extra_2 = tr_proxy.preprocess_embed(
                {"type": "image", "data": torch.zeros((1, 32, 32, 3), dtype=torch.float32)},
                torch.device("cpu"),
            )
            assert vis_toks_2.shape == vis_toks.shape and aux_calls[0] == 0
        finally:
            qf_fast_clip._read_small_aux_tensors = orig_read_aux  # noqa: SLF001
        n_vis = int(vis_toks.shape[0])
        assert vis_toks.ndim == 2 and n_vis >= 1 and vis_toks.shape[1] == 2560 and "deepstack" in vis_extra
        seq_vlm = n_vis + 2
        embeds_vlm = torch.zeros((1, seq_vlm, 2560), dtype=torch.float32)
        embeds_vlm[:, 1 : 1 + n_vis, :] = vis_toks.unsqueeze(0)
        out_vlm, _p_vlm = tr_proxy(
            None,
            attention_mask=torch.ones((1, seq_vlm), dtype=torch.int32),
            embeds=embeds_vlm,
            embeds_info=[{"type": "image", "index": 1, "size": n_vis, "extra": vis_extra}],
            intermediate_output=[13, 19, 25, 31, 36],
        )
        assert out_vlm.shape == (1, seq_vlm, 2560)
        assert vlib2.last_ep_flags & qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D
        assert vlib2.last_vis_cnt == n_vis and vlib2.last_ds_cnt == len(vis_extra["deepstack"])
        clip_vlm._qf_fast_clip_holder.close()

        # M3 mutation: omitting visual.* from _WRAPPER_AUX_PREFIXES fails to load real visual weights on multimodal use
        orig_wap = qf_fast_clip._WRAPPER_AUX_PREFIXES  # noqa: SLF001
        qf_fast_clip._WRAPPER_AUX_PREFIXES = ("text_embedding_projection.", "text_connector.")  # noqa: SLF001
        try:
            (clip_mut,) = loader.load_clip(
                str(vlm_p.name), type="minimax", _folder_paths=fp, _lib=_VlmClipLib(), unload_after_encode=False
            )
            mut_tr = clip_mut.cond_stage_model.qwen3vl_4b.transformer
            mut_tr.preprocess_embed(
                {"type": "image", "data": torch.zeros((1, 32, 32, 3), dtype=torch.float32)},
                torch.device("cpu"),
            )
            assert float(mut_tr.visual.patch_embed.proj.weight[0, 0, 0, 0, 0].item()) == 0.0
            clip_mut._qf_fast_clip_holder.close()
        finally:
            qf_fast_clip._WRAPPER_AUX_PREFIXES = orig_wap  # noqa: SLF001

        # 6) FFI trust boundary checks on execution_device and OOB host/device buffers
        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.hidden_size = 2560
        info.num_layers = 36
        info.act_dtype = qf_capi.QF_DTYPE_BF16
        vlib3 = _VlmClipLib()
        holder3 = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
            lib=vlib3, clip_handle=0xCAFE3333, info=info, device_id=0, unload_after_encode=False
        )
        vlib3._qf_requires_device_ptrs = True
        ids_ok = torch.ones((1, 4), dtype=torch.int32)
        _assert_raises(ValueError, holder3.encode, input_ids_host=ids_ok, execution_device=torch.device("cpu"), torch_mod=torch)
        _assert_raises(
            ValueError, holder3.encode, input_ids_host=ids_ok, execution_device=torch.device("cuda", 1), torch_mod=torch
        )
        vlib3._qf_requires_device_ptrs = False
        _assert_raises(
            ValueError,
            holder3.encode,
            input_ids_host=ids_ok,
            attention_mask_host=torch.ones((1, 3), dtype=torch.int32),
            torch_mod=torch,
        )
        _assert_raises(
            ValueError,
            holder3.encode,
            input_ids_host=ids_ok,
            position_ids_host=torch.zeros((2, 1, 4), dtype=torch.int32),
            torch_mod=torch,
        )
        _assert_raises(
            ValueError,
            holder3.encode,
            input_ids_host=ids_ok,
            position_ids_host=torch.zeros((3, 1, 3), dtype=torch.int32),
            torch_mod=torch,
        )
        _assert_raises(
            ValueError,
            holder3.encode,
            input_ids_host=ids_ok,
            visual_pos_mask_host=torch.zeros((1, 2), dtype=torch.uint8),
            torch_mod=torch,
        )
        _assert_raises(
            ValueError,
            holder3.encode,
            inputs_embeds_dev=torch.zeros((1, 4, 1280), dtype=torch.bfloat16),
            torch_mod=torch,
        )
        _assert_raises(
            ValueError,
            holder3.encode,
            input_ids_host=ids_ok,
            visual_pos_mask_host=torch.tensor([[1, 1, 0, 0]], dtype=torch.uint8),
            deepstack_embeds_dev=[torch.zeros((1, 2560), dtype=torch.bfloat16)],
            torch_mod=torch,
        )
        # Complement valid M4 FFI boundary succeeds cleanly
        out_m4, _im4, _pm4 = holder3.encode(
            input_ids_host=ids_ok,
            attention_mask_host=torch.ones((1, 4), dtype=torch.int32),
            position_ids_host=torch.zeros((3, 1, 4), dtype=torch.int32),
            visual_pos_mask_host=torch.tensor([[1, 1, 0, 0]], dtype=torch.uint8),
            deepstack_embeds_dev=[torch.zeros((2, 2560), dtype=torch.bfloat16)],
            torch_mod=torch,
        )
        assert out_m4.shape == (1, 4, 2560)
        holder3.close()


def test_clip_convert_r1_fp8_scaled_prequant_and_gemma4_protections() -> None:
    """Verify real FP8 .comfy_quant+.scale_input dropping, prequant fail-closed, int8 convrot unrotate, and Gemma-4 protections."""
    torch.manual_seed(7)
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp_path = Path(tmp_s)

        # 1) Real FP8 scaled input (qproj + protected audio_model with .comfy_quant/.scale_weight/.scale_input)
        q_raw = torch.randn((256, 256), dtype=torch.float32) * 0.4
        q_s = torch.tensor(0.02, dtype=torch.float32)
        q_fp8 = (q_raw / q_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        prot_names = (
            "audio_model.layers.0.fc.weight",
            "model.audio_model.proj.weight",
            "audio_tower.blocks.0.attn.weight",
            "model.audio_tower.fc.weight",
            "model.language_model.per_layer_model_projection.weight",
            "model.audio_tower.blocks.0.proj.weight",
            "model.embed_audio.weight",
            "model.embed_vision.weight",
            "model.layers.0.per_layer_input_gate.weight",
            "model.per_layer_projection.weight",
            "model.vision_model.blocks.0.fc.weight",
            "model.vision_tower.fc.weight",
            "model.multi_modal_projector.fc.weight",
            "model.mm_projector.fc.weight",
            "model.audio_projector.fc.weight",
        )
        entries: dict[str, tuple[str, list[int], bytes]] = {
            "model.layers.0.self_attn.q_proj.weight": _tensor_entry(q_fp8, "F8_E4M3"),
            "model.layers.0.self_attn.q_proj.scale_weight": _tensor_entry(q_s, "F32"),
            "model.layers.0.self_attn.q_proj.scale_input": _tensor_entry(torch.tensor(0.5, dtype=torch.float32), "F32"),
            "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
            "model.layers.0.norm.weight": _tensor_entry(torch.ones((256,), dtype=torch.bfloat16), "BF16"),
            "audio_model.layers.0.fc.scale_weight": _tensor_entry(q_s, "F32"),
            "audio_model.layers.0.fc.scale_input": _tensor_entry(torch.tensor(0.5, dtype=torch.float32), "F32"),
            "audio_model.layers.0.fc.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
        }
        for pn in prot_names:
            dt_tag = "F8_E4M3" if pn.startswith("audio_model.") else "BF16"
            t = q_fp8 if dt_tag == "F8_E4M3" else torch.randn((256, 256), dtype=torch.bfloat16)
            entries[pn] = _tensor_entry(t, dt_tag)
        src_fp8 = _write_safetensors(tmp_path / "gemma4_fp8_scaled.safetensors", entries)

        for target_fmt in ("int8_convrot", "a8w4"):
            out_fp = tmp_path / f"out_{target_fmt}.safetensors"
            assert (
                qf_clip_convert.main(
                    ["-i", str(src_fp8), "-o", str(out_fp), "-f", target_fmt, "--device", "cpu", "--verify"]
                )
                == 0
            )
            ts, _m = _read_all_safetensors(out_fp)
            assert "model.layers.0.self_attn.q_proj.scale_input" not in ts
            assert "model.layers.0.self_attn.q_proj.scale_weight" not in ts
            out_cq = json.loads(bytes(ts["model.layers.0.self_attn.q_proj.comfy_quant"][1].tolist()).decode("utf-8"))
            assert out_cq["format"] in ("int8_tensorwise", "asym_" + "w4a8_int8")
            # Protected FP8 weight dequantized cleanly to BF16 with aux stripped; BF16 protected layers preserved bit-for-bit
            assert "audio_model.layers.0.fc.scale_input" not in ts
            assert "audio_model.layers.0.fc.scale_weight" not in ts
            assert "audio_model.layers.0.fc.comfy_quant" not in ts
            assert ts["audio_model.layers.0.fc.weight"][0].dtype == "BF16"
            assert torch.allclose(ts["audio_model.layers.0.fc.weight"][1].float(), q_raw, atol=0.15, rtol=0.15)
            src_ts, _ = _read_all_safetensors(src_fp8)
            for pn in prot_names[1:]:
                assert ts[pn][0].dtype == "BF16", f"{pn} changed dtype"
                assert torch.equal(ts[pn][1], src_ts[pn][1]), f"{pn} modified"

        # 2) Valid pre-quantized int8_tensorwise (convrot=True, gs=256 and gs=64) unrotates and passes --verify
        for gs in (256, 64):
            w_f32 = torch.randn((256, 256), dtype=torch.float32) * 0.5
            w_rot = cc._apply_convrot_transform_f32(w_f32, gs)  # noqa: SLF001
            sc = (w_rot.abs().max(dim=1).values / 127.0).clamp(min=1e-12)
            qi8 = (w_rot / sc.unsqueeze(1)).round().clamp(-127.0, 127.0).to(torch.int8)
            i8_in = _write_safetensors(
                tmp_path / f"i8_gs{gs}.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": _tensor_entry(qi8, "I8"),
                    "model.layers.0.mlp.down_proj.weight_scale": _tensor_entry(sc, "F32"),
                    "model.layers.0.mlp.down_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": gs}
                    ),
                },
            )
            assert (
                qf_clip_convert.main(
                    ["-i", str(i8_in), "-o", str(tmp_path / f"i8_gs{gs}_a8w4.safetensors"), "-f", "a8w4", "--device", "cpu", "--verify"]
                )
                == 0
            )

        # 3) Pre-quantized / malformed inputs fail-closed (exit code 2) instead of silent passthrough
        bad_cases = [
            (
                "nvfp4.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("U8", [256, 128], b"\x00" * (256 * 128)),
                    "model.layers.0.mlp.down_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                },
            ),
            (
                "prequant_k1280.safetensors",
                {
                    "model.layers.0.mlp.gate_proj.weight": ("I8", [256, 640], b"\x00" * (256 * 640)),
                    "model.layers.0.mlp.gate_proj.comfy_quant": _cq_entry(
                        {"format": "asym_" + "w4a8_int8", "group_size": 16}
                    ),
                },
            ),
            (
                "nonbool_convrot.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
                    "model.layers.0.mlp.down_proj.weight_scale": _tensor_entry(torch.ones((256,), dtype=torch.float32), "F32"),
                    "model.layers.0.mlp.down_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": "false"}
                    ),
                },
            ),
            (
                "bad_gs32.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
                    "model.layers.0.mlp.down_proj.weight_scale": _tensor_entry(torch.ones((256,), dtype=torch.float32), "F32"),
                    "model.layers.0.mlp.down_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 32}
                    ),
                },
            ),
            (
                "bare_i8.safetensors",
                {"model.layers.0.mlp.down_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256))},
            ),
            (
                "bnb_absmax.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("U8", [256, 128], b"\x00" * (256 * 128)),
                    "model.layers.0.mlp.down_proj.weight.absmax": ("F32", [16], b"\x00" * 64),
                },
            ),
            (
                "bnb_quant_map.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
                    "model.layers.0.mlp.down_proj.weight.quant_map": ("F32", [16], b"\x00" * 64),
                },
            ),
            (
                "bnb_nested_absmax.safetensors",
                {
                    "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2)),
                    "model.layers.0.mlp.down_proj.weight.nested_absmax": ("F32", [16], b"\x00" * 64),
                },
            ),
        ]
        for fname, b_entries in bad_cases:
            bp = _write_safetensors(tmp_path / fname, b_entries)
            rc = qf_clip_convert.main(
                ["-i", str(bp), "-o", str(tmp_path / f"bad_{fname}"), "-f", "int8_convrot", "--device", "cpu"]
            )
            assert rc == 2, f"Expected rc=2 for {fname}, got {rc}"

        qcfg_st = _write_safetensors(
            tmp_path / "hf_qcfg.safetensors",
            {"model.layers.0.mlp.down_proj.weight": ("BF16", [256, 256], b"\x00" * (256 * 256 * 2))},
            metadata={"quantization_config": json.dumps({"quant_method": "bitsandbytes"})},
        )
        assert (
            qf_clip_convert.main(
                ["-i", str(qcfg_st), "-o", str(tmp_path / "bad_hf_qcfg.safetensors"), "-f", "int8_convrot", "--device", "cpu"]
            )
            == 2
        )

        # 4) JSON \u0000 escape rejected by converter too
        nul_st = tmp_path / "conv_nul.safetensors"
        raw_n = b'{"__metadata__":{"x":"\\u0000"},"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}'
        nul_st.write_bytes(struct.pack("<Q", len(raw_n)) + raw_n + b"\x00" * 8)
        assert (
            qf_clip_convert.main(["-i", str(nul_st), "-o", str(tmp_path / "conv_nul_out.safetensors"), "-f", "int8_convrot", "--device", "cpu"])
            == 2
        )


def test_vlm_fp8_convert_to_fastclip_ltxav_and_cuda_stream() -> None:
    """Cover VLM FP8 visual dequant + FastCLIP load, dtype table, LTXAV aggregate_embed, nested prefixes, and stream_native."""
    import comfy.model_management as cmm
    import comfy.model_patcher as cmp
    import comfy.ops as cops
    import comfy.text_encoders.lt as clt

    assert qf_fast_clip._safetensors_dtype_to_torch("F8_E4M3", torch) == torch.float8_e4m3fn  # noqa: SLF001
    assert qf_fast_clip._safetensors_dtype_to_torch("F8_E5M2", torch) == torch.float8_e5m2  # noqa: SLF001
    assert qf_fast_clip._safetensors_dtype_to_torch("BOOL", torch) == torch.bool  # noqa: SLF001
    _assert_raises(RuntimeError, qf_fast_clip._safetensors_dtype_to_torch, "C64", torch)  # noqa: SLF001

    torch.manual_seed(17)
    with tempfile.TemporaryDirectory() as tmp_s:
        root = Path(tmp_s)
        fp = _stub_fp(root)

        # 1) Isomorphic VLM FP8 checkpoint (root scaled_fp8 + F8_E4M3 visual.* + .scale_weight + .scale_input + .comfy_quant)
        sc_qkv = torch.tensor(0.03, dtype=torch.float32)
        qkv_raw = (torch.randn((3072, 1024), dtype=torch.float32) * 0.4).clamp(-448.0 * 0.03, 448.0 * 0.03)
        qkv_fp8 = (qkv_raw / sc_qkv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sc_patch = torch.tensor(0.02, dtype=torch.float32)
        patch_raw = (torch.randn((1024, 3, 2, 16, 16), dtype=torch.float32) * 0.3).clamp(-448.0 * 0.02, 448.0 * 0.02)
        patch_fp8 = (patch_raw / sc_patch).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        sc_mlp = torch.tensor(0.025, dtype=torch.float32)
        mlp_raw = torch.randn((256, 2560), dtype=torch.float32) * 0.3
        mlp_fp8 = (mlp_raw / sc_mlp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        vlm_fp8 = _write_safetensors(
            root / "vlm_fp8_scaled.safetensors",
            {
                "scaled_fp8": ("F8_E4M3", [2], b"\x00\x00"),
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "model.layers.0.mlp.gate_proj.weight": _tensor_entry(mlp_fp8, "F8_E4M3"),
                "model.layers.0.mlp.gate_proj.scale_weight": _tensor_entry(sc_mlp, "F32"),
                "model.layers.0.mlp.gate_proj.scale_input": _tensor_entry(torch.tensor(0.5, dtype=torch.float32), "F32"),
                "model.layers.0.mlp.gate_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.visual.patch_embed.proj.weight": _tensor_entry(patch_fp8, "F8_E4M3"),
                "model.visual.patch_embed.proj.scale_weight": _tensor_entry(sc_patch, "F32"),
                "model.visual.patch_embed.proj.scale_input": _tensor_entry(torch.tensor(0.5, dtype=torch.float32), "F32"),
                "model.visual.patch_embed.proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.visual.blocks.0.attn.qkv.weight": _tensor_entry(qkv_fp8, "F8_E4M3"),
                "model.visual.blocks.0.attn.qkv.scale_weight": _tensor_entry(sc_qkv, "F32"),
                "model.visual.blocks.0.attn.qkv.scale_input": _tensor_entry(torch.tensor(0.5, dtype=torch.float32), "F32"),
                "model.visual.blocks.0.attn.qkv.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
                "model.text_connector.input_mean": _tensor_entry(torch.zeros((5 * 2560,), dtype=torch.float32), "F32"),
                "model.text_connector.input_std": _tensor_entry(torch.ones((5 * 2560,), dtype=torch.float32), "F32"),
                "model.text_connector.proj.weight": _tensor_entry(torch.eye(5120, 5 * 2560, dtype=torch.float32)[:5120], "F32"),
                "model.text_connector.output_mean": _tensor_entry(torch.zeros((5120,), dtype=torch.float32), "F32"),
                "model.text_connector.output_std": _tensor_entry(torch.ones((5120,), dtype=torch.float32), "F32"),
                "model.text_connector.sink_embedding": _tensor_entry(torch.full((5120,), 0.75, dtype=torch.float32), "F32"),
                "text_connector.proj.weight": _tensor_entry(torch.eye(5120, 5 * 2560, dtype=torch.float32)[:5120], "F32"),
            },
        )

        # (1a) Unconverted FP8 checkpoint read directly via _read_small_aux_tensors dequantizes visual.* with scale_weight
        raw_hdr = qf_fast_clip.inspect_clip_checkpoint(str(vlm_fp8), type_name="minimax")
        assert raw_hdr["is_standard_fp_or_fp8"] is True
        _tok_raw, aux_raw = qf_fast_clip._read_small_aux_tensors(str(vlm_fp8), raw_hdr, torch)  # noqa: SLF001
        assert "scaled_fp8" not in aux_raw
        assert "model.visual.blocks.0.attn.qkv.scale_weight" not in aux_raw
        assert "model.visual.blocks.0.attn.qkv.comfy_quant" not in aux_raw
        assert aux_raw["model.visual.blocks.0.attn.qkv.weight"].dtype == torch.bfloat16
        assert torch.allclose(
            aux_raw["model.visual.blocks.0.attn.qkv.weight"].float(),
            qkv_fp8.float() * sc_qkv,
            atol=1e-2,
            rtol=1e-2,
        )
        assert aux_raw["model.visual.patch_embed.proj.weight"].dtype == torch.bfloat16
        assert torch.allclose(
            aux_raw["model.visual.patch_embed.proj.weight"].float(),
            patch_fp8.float() * sc_patch,
            atol=1e-2,
            rtol=1e-2,
        )

        # (1b) Full end-to-end qf_clip_convert -> QuantFuncFastCLIP.load_clip on VLM FP8 checkpoint
        vlm_conv = root / "vlm_conv_int8.safetensors"
        conv_rep = qf_clip_convert.convert_clip_checkpoint(
            input_path=str(vlm_fp8), output_path=str(vlm_conv), fmt="int8_convrot", device_arg="cpu", verify=True
        )
        assert int(conv_rep["quantizable_tensors"]) == 1
        conv_ts, _ = _read_all_safetensors(vlm_conv)
        assert "scaled_fp8" not in conv_ts
        assert "model.visual.blocks.0.attn.qkv.scale_weight" not in conv_ts
        assert "model.visual.blocks.0.attn.qkv.scale_input" not in conv_ts
        assert "model.visual.blocks.0.attn.qkv.comfy_quant" not in conv_ts
        assert conv_ts["model.visual.blocks.0.attn.qkv.weight"][0].dtype == "BF16"
        assert conv_ts["model.visual.patch_embed.proj.weight"][0].dtype == "BF16"

        class _VlmConvLib:
            def qf_clip_probe(self, _p: Any, _c: Any, out_i: Any) -> int:
                inf = out_i._obj
                inf.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                inf.supports_current_sm = 1
                inf.arch = qf_capi.QF_CLIP_ARCH_QWEN3
                inf.hidden_size = 2560
                inf.num_layers = 36
                inf.act_dtype = qf_capi.QF_DTYPE_BF16
                inf.estimated_weight_bytes = 64_000
                return qf_capi.QF_OK

            def qf_clip_create(self, _p: Any, _c: Any, out_h: Any) -> int:
                out_h._obj.value = 0xCAFE5555
                return qf_capi.QF_OK

            def qf_clip_destroy(self, _h: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_get_info(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_unload_vram(self, _h: Any, out_f: Any) -> int:
                out_f._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
                out_b._obj.value = 0
                return qf_capi.QF_OK

            def qf_clip_get_stats(self, *_a: Any) -> int:
                return qf_capi.QF_OK

            def qf_clip_encode(self, _h: Any, ep_p: Any) -> int:
                ep = ep_p._obj
                fill = torch.zeros((int(ep.batch_size), int(ep.seq_len), 2560), dtype=torch.bfloat16)
                ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
                return qf_capi.QF_OK

        (clip_conv,) = qf_fast_clip.QuantFuncFastCLIP().load_clip(
            str(vlm_conv.name), type="minimax", _folder_paths=fp, _lib=_VlmConvLib(), unload_after_encode=False
        )
        tr_conv = clip_conv.cond_stage_model.qwen3vl_4b.transformer
        # Nested model.text_connector.* stripped and loaded eagerly; visual stays deferred on meta until vision call
        assert float(tr_conv.text_connector.sink_embedding[0].item()) == 0.75
        assert tr_conv.visual.blocks[0].attn.qkv.weight.device.type == "meta"
        tr_conv._ensure_vision_loaded()  # noqa: SLF001
        assert tr_conv.visual.blocks[0].attn.qkv.weight.device.type == "cpu"
        assert tr_conv.visual.blocks[0].attn.qkv.weight.dtype == torch.bfloat16
        assert torch.allclose(tr_conv.visual.blocks[0].attn.qkv.weight.float(), qkv_fp8.float() * sc_qkv, atol=1e-2, rtol=1e-2)
        assert tr_conv.visual.patch_embed.proj.weight.dtype == torch.bfloat16
        assert torch.allclose(tr_conv.visual.patch_embed.proj.weight.float(), patch_fp8.float() * sc_patch, atol=1e-2, rtol=1e-2)
        clip_conv._qf_fast_clip_holder.close()

        # 2) Real LTXAVTEModel(text_projection_type="single_linear") loads text_embedding_projection.aggregate_embed.weight
        tiny_cfg = {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": 64,
        }

        def _tiny_gemma(**kw: Any) -> Any:
            opts = dict(kw.get("model_options", {}) or {})
            opts["gemma3_12b_model_config"] = tiny_cfg
            return clt.Gemma3_12BModel(
                device=kw.get("device", "meta"),
                dtype=kw.get("dtype"),
                model_options=opts,
                layer=kw.get("layer", "all"),
                layer_idx=kw.get("layer_idx"),
            )

        skel_ops = qf_fast_clip._build_skeleton_ops(cops)  # noqa: SLF001
        ltx_te = clt.LTXAVTEModel(
            device="meta",
            dtype=torch.bfloat16,
            text_projection_type="single_linear",
            text_encoder_model=_tiny_gemma,
            video_projection_dim=16,
            model_options={"custom_operations": skel_ops},
        )
        agg_w = torch.full((16, 32), 0.375, dtype=torch.bfloat16)
        fake_ltx_clip = SimpleNamespace(
            cond_stage_model=ltx_te,
            patcher=cmp.ModelPatcher(ltx_te, load_device=cmm.get_torch_device(), offload_device=torch.device("cpu")),
        )
        info_ltx = qf_capi.QFClipInfo()
        info_ltx.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info_ltx.hidden_size = 16
        info_ltx.num_layers = 1
        info_ltx.act_dtype = qf_capi.QF_DTYPE_BF16
        holder_ltx = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
            lib=_VlmConvLib(), clip_handle=0xCAFE6666, info=info_ltx, device_id=0, unload_after_encode=False
        )
        qf_fast_clip._attach_fast_clip_adapters(  # noqa: SLF001
            fake_ltx_clip,
            holder_ltx,
            {"text_embedding_projection.aggregate_embed.weight": agg_w},
            torch,
        )
        assert ltx_te.text_embedding_projection.weight.device.type == "cpu"
        assert torch.allclose(ltx_te.text_embedding_projection.weight.float(), agg_w.float())
        holder_ltx.close()


def test_patcher_loaded_size_detach_and_scratch_reuse_non_aliasing() -> None:
    """Verify _FastClipPatcher.loaded_size / detach(unpatch_all) & CUDA Graph scratch pointer reuse without aliasing."""
    import comfy.model_management as cmm  # noqa: PLC0415
    import comfy.model_patcher as cmp  # noqa: PLC0415

    ptrs: list[tuple[int, int]] = []
    fill_val = [1.0]

    class _PerfLib:
        def __init__(self) -> None:
            self.resident = 8_000_000_000
            self.unload_calls = 0

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = self.resident
            return qf_capi.QF_OK

        def qf_clip_unload_vram(self, _h: Any, out_freed: Any) -> int:
            self.unload_calls += 1
            out_freed._obj.value = self.resident
            self.resident = 0
            return qf_capi.QF_OK

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            ptrs.append((int(ep.out_hidden_dev), int(ep.out_pooled_dev or 0)))
            dt = torch.float32 if (ep.flags & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else torch.bfloat16
            elem_b = 4 if dt == torch.float32 else 2
            n_el = int(ep.out_hidden_bytes) // elem_b
            fill = torch.full((n_el,), fill_val[0], dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            p_el = int(ep.out_pooled_bytes) // elem_b
            p_fill = torch.full((p_el,), fill_val[0] + 0.5, dtype=dt)
            ctypes.memmove(int(ep.out_pooled_dev), int(p_fill.data_ptr()), int(ep.out_pooled_bytes))
            return qf_capi.QF_OK

    lib = _PerfLib()
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    info.hidden_size = 16
    info.num_layers = 2
    info.act_dtype = qf_capi.QF_DTYPE_BF16
    info.estimated_weight_bytes = 8_000_000_000

    holder = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
        lib=lib,
        clip_handle=0xCAFE7777,
        info=info,
        device_id=0,
        unload_after_encode=False,
    )
    stub_te = torch.nn.Linear(4, 4, device="meta")
    fake_clip = SimpleNamespace(
        cond_stage_model=stub_te,
        patcher=cmp.ModelPatcher(stub_te, load_device=cmm.get_torch_device(), offload_device=torch.device("cpu")),
    )
    qf_fast_clip._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001

    # 1) loaded_size reflects resident_vram_bytes so load_models_gpu does not force full reload on every prompt
    assert fake_clip.patcher.loaded_size() >= 8_000_000_000
    assert fake_clip.patcher.loaded_size() == fake_clip.patcher.model_size()

    # 2) detach(unpatch_all=False) MUST keep resident VRAM intact; detach(unpatch_all=True) MUST unload
    fake_clip.patcher.detach(unpatch_all=False)
    assert lib.unload_calls == 0
    assert fake_clip.patcher.loaded_size() == 8_000_000_000

    # 3) Same-dtype full-length encode transfers scratch ownership zero-copy (no extra .clone()) without aliasing
    ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    fill_val[0] = 1.0
    out1, _, pool1 = holder.encode(input_ids_host=ids, return_pooled=True, out_dtype=torch.bfloat16, torch_mod=torch)
    assert int(out1.data_ptr()) == ptrs[0][0] and int(pool1.data_ptr()) == ptrs[0][1]
    assert holder._scratch_out_buf is None and holder._scratch_pooled_buf is None  # noqa: SLF001
    out1.zero_()
    pool1.zero_()
    fill_val[0] = 2.0
    out2, _, pool2 = holder.encode(input_ids_host=ids, return_pooled=True, out_dtype=torch.bfloat16, torch_mod=torch)
    assert ptrs[0][0] != 0 and ptrs[0][1] != 0 and ptrs[1][0] != ptrs[0][0] and ptrs[1][1] != ptrs[0][1]
    assert float(out1.abs().max().item()) == 0.0
    assert float(pool1.abs().max().item()) == 0.0
    assert abs(float(out2.mean().item()) - 2.0) < 1e-2
    assert abs(float(pool2.mean().item()) - 2.5) < 1e-2

    # Shape change cleanly updates scratch buffers, then detach(unpatch_all=True) & close() clear scratch + VRAM
    ids_long = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    holder.encode(input_ids_host=ids_long, return_pooled=True, out_dtype=torch.float32, torch_mod=torch)
    assert ptrs[2][0] != ptrs[0][0]
    assert holder._scratch_out_buf is not None and holder._scratch_pooled_buf is not None  # noqa: SLF001

    fake_clip.patcher.detach(unpatch_all=True)
    assert lib.unload_calls == 1
    assert fake_clip.patcher.loaded_size() == 0
    assert holder._scratch_out_buf is None and holder._scratch_pooled_buf is None  # noqa: SLF001
    holder.close()
    assert holder._scratch_out_buf is None and holder._scratch_pooled_buf is None  # noqa: SLF001


def _load_mutated_fast_clip(mutator: Any) -> Any:
    candidates = list(LEGACY_TO_SUBMODULES.get("qf_fast_clip.py", ())) + ["qf_fast_clip.py"]
    chosen_rel = None
    mutated = None
    last_exc = None
    for cand in candidates:
        p = Path(_PLUGIN_DIR) / cand
        if not p.is_file():
            continue
        orig = p.read_text(encoding="utf-8")
        try:
            out = mutator(orig)
        except (AssertionError, ValueError) as exc:
            last_exc = exc
            continue
        if out != orig:
            chosen_rel = cand
            mutated = out
            break
    if chosen_rel is None or mutated is None:
        if last_exc is not None:
            raise last_exc
        raise AssertionError("mutation did not alter qf_fast_clip.py")
    parts = Path(chosen_rel).with_suffix("").parts
    owner_pkg = ".".join(parts[:-1]) if len(parts) > 1 else ""
    order = ("probe_config", "holder", "comfy_adapter", "node")
    mut_stem = Path(chosen_rel).stem
    if owner_pkg == "qf_internal.clip" and mut_stem in order:
        start_idx = order.index(mut_stem)
        saved_sys = {f"{owner_pkg}.{s}": sys.modules.get(f"{owner_pkg}.{s}") for s in order[start_idx:]}
        composite = types.ModuleType(f"{owner_pkg}._qf_fast_clip_mutated")
        composite.__dict__.update({k: v for k, v in qf_fast_clip.__dict__.items() if not k.startswith("__")})
        composite.__file__ = str(Path(_PLUGIN_DIR) / chosen_rel)
        composite.__package__ = owner_pkg
        try:
            for s in order[start_idx:]:
                sub_path = Path(_PLUGIN_DIR) / "qf_internal" / "clip" / f"{s}.py"
                sub_src = mutated if s == mut_stem else sub_path.read_text(encoding="utf-8")
                sub_mod = types.ModuleType(f"{owner_pkg}.{s}")
                sub_mod.__file__ = str(sub_path)
                sub_mod.__package__ = owner_pkg
                sys.modules[f"{owner_pkg}.{s}"] = sub_mod
                exec(compile(sub_src, str(sub_path), "exec"), sub_mod.__dict__)
                composite.__dict__.update({k: v for k, v in sub_mod.__dict__.items() if not k.startswith("__")})
        finally:
            for key, prev in saved_sys.items():
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev
        return composite
    mut_mod = types.ModuleType(f"{owner_pkg}._qf_fast_clip_mutated" if owner_pkg else "qf_fast_clip_mutated")
    mut_mod.__file__ = str(Path(_PLUGIN_DIR) / chosen_rel)
    mut_mod.__package__ = owner_pkg
    exec(compile(mutated, str(Path(_PLUGIN_DIR) / chosen_rel), "exec"), mut_mod.__dict__)
    return mut_mod


def test_right_pad_truncate_allpad_4d_all_stack_and_stats4arg() -> None:
    """U16/M07: 4-arg qf_clip_get_stats (+ stub compat), all-PAD row-0 zeroing, 4D 'all'/list flattened unpack, & zero_out_masked gating."""

    class _Stats4ArgLib:
        def __init__(self, *, num_layers: int = 2, hidden: int = 16, stub_empty: bool = False) -> None:
            self.num_layers = int(num_layers)
            self.hidden = int(hidden)
            self.stub_empty = bool(stub_empty)
            self.last_s_eff = 0
            self.encode_calls: list[dict[str, Any]] = []
            self.stats_calls: list[int] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            bsz = int(ep.batch_size)
            seq_len = int(ep.seq_len)
            h = self.hidden
            is_all = bool(int(ep.flags) & qf_capi.QF_CLIP_FLAG_OUTPUT_ALL_STACK)
            is_4d = is_all or int(ep.num_taps) > 0
            num_taps = (self.num_layers + 1) if is_all else (int(ep.num_taps) if int(ep.num_taps) > 0 else 1)
            dt = torch.float32 if (int(ep.flags) & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else torch.bfloat16
            elem_b = 4 if dt == torch.float32 else 2

            s_eff = seq_len
            if (int(ep.flags) & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) and ep.attention_mask_host:
                last_valid = -1
                for t in range(seq_len - 1, -1, -1):
                    if any(int(ep.attention_mask_host[b * seq_len + t]) != 0 for b in range(bsz)):
                        last_valid = t
                        break
                s_eff = (last_valid + 1) if last_valid >= 0 else 1
            self.last_s_eff = s_eff
            self.encode_calls.append({"flags": int(ep.flags), "seq_len": seq_len, "s_eff": s_eff})

            # Pre-poison FULL out_hidden_bytes with NaN, then fill ONLY contiguous [B, (T,) S_eff, H] prefix.
            total_el = int(ep.out_hidden_bytes) // elem_b
            poison = torch.full((total_el,), float("nan"), dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(poison.data_ptr()), int(ep.out_hidden_bytes))

            if is_4d:
                vals = torch.empty((bsz, num_taps, s_eff, h), dtype=dt)
                for b in range(bsz):
                    for t in range(num_taps):
                        for s_i in range(s_eff):
                            vals[b, t, s_i, :] = float(b * 100 + t * 10 + s_i + 1)
            else:
                vals = torch.empty((bsz, s_eff, h), dtype=dt)
                for b in range(bsz):
                    for s_i in range(s_eff):
                        vals[b, s_i, :] = float(b * 100 + s_i + 1)
            flat = vals.contiguous().view(-1)
            ctypes.memmove(int(ep.out_hidden_dev), int(flat.data_ptr()), int(flat.numel()) * elem_b)

            if ep.out_pooled_dev:
                p_el = int(ep.out_pooled_bytes) // elem_b
                p_fill = torch.full((p_el,), 0.75, dtype=dt)
                ctypes.memmove(int(ep.out_pooled_dev), int(p_fill.data_ptr()), int(ep.out_pooled_bytes))
            return qf_capi.QF_OK

        def qf_clip_get_stats(self, _h: Any, out_json: Any, cap: Any, out_len: Any) -> int:
            cap_val = int(getattr(cap, "value", cap))
            assert cap_val == qf_fast_clip._STATS_JSON_BUF_BYTES == 2048  # noqa: SLF001
            assert out_json is not None and out_len is not None
            self.stats_calls.append(cap_val)
            if self.stub_empty:
                return qf_capi.QF_OK
            payload = json.dumps({"effective_seq_len": int(self.last_s_eff)}).encode("utf-8") + b"\x00"
            out_json[: len(payload)] = payload
            out_len._obj.value = len(payload)
            return qf_capi.QF_OK

    def _run_u16(mod: Any) -> None:
        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 16
        info.num_layers = 2
        info.act_dtype = qf_capi.QF_DTYPE_BF16

        # (a) Empty stats stub (out_len==0) falls back cleanly to full seq_len without NaN/crash
        stub_lib = _Stats4ArgLib(stub_empty=True)
        h_stub = mod._FastClipHandleHolder(
            lib=stub_lib, clip_handle=0x11, info=info, device_id=0, unload_after_encode=False
        )
        ids1 = torch.ones((1, 4), dtype=torch.int32)
        mask1 = torch.ones((1, 4), dtype=torch.int32)
        out_s, _, _ = h_stub.encode(input_ids_host=ids1, attention_mask_host=mask1, truncate_right_pad=True, torch_mod=torch)
        assert len(stub_lib.stats_calls) == 1 and tuple(out_s.shape) == (1, 4, 16)
        assert not bool(torch.isnan(out_s).any())
        h_stub.close()

        # (b) All-PAD zeros entire output (including row 0 where engine wrote S_eff=1 non-zero data) and pooled
        lib = _Stats4ArgLib(num_layers=2, hidden=16)
        holder = mod._FastClipHandleHolder(lib=lib, clip_handle=0x22, info=info, device_id=0, unload_after_encode=False)
        ids_ap = torch.zeros((2, 8), dtype=torch.int32)
        mask_ap = torch.zeros((2, 8), dtype=torch.int32)
        out_ap, inter_ap, pool_ap = holder.encode(
            input_ids_host=ids_ap,
            attention_mask_host=mask_ap,
            intermediate_output=[0, 1],
            return_pooled=True,
            truncate_right_pad=True,
            out_fp32=True,
            torch_mod=torch,
        )
        assert tuple(out_ap.shape) == (2, 8, 16) and tuple(inter_ap.shape) == (2, 2, 8, 16)
        assert torch.all(out_ap == 0.0) and torch.all(inter_ap == 0.0) and torch.all(pool_ap == 0.0)
        assert not bool(torch.isnan(out_ap).any()) and not bool(torch.isnan(inter_ap).any())

        # (c) 4D "all" (tap_layers==[], num_taps=out_buf.shape[1]=3), 4D list [0,1,2], & 3D (None) with B=2, S=16, S_eff=5
        ids_rp = torch.ones((2, 16), dtype=torch.int32)
        mask_rp = torch.zeros((2, 16), dtype=torch.int32)
        mask_rp[0, :5] = 1
        mask_rp[1, :2] = 1
        for inter_arg in ("all", [0, 1, 2], None):
            out_r, inter_r, _ = holder.encode(
                input_ids_host=ids_rp,
                attention_mask_host=mask_rp,
                intermediate_output=inter_arg,
                truncate_right_pad=True,
                out_fp32=False,
                torch_mod=torch,
            )
            assert not bool(torch.isnan(out_r).any())
            assert tuple(out_r.shape) == (2, 16, 16)
            assert torch.all(out_r[:, 5:, :] == 0.0)
            if inter_arg is not None:
                assert inter_r is not None and tuple(inter_r.shape) == (2, 3, 16, 16)
                assert not bool(torch.isnan(inter_r).any())
                assert torch.all(inter_r[:, :, 5:, :] == 0.0)
                for b in range(2):
                    for t in range(3):
                        for s_i in range(5):
                            expected = float(b * 100 + t * 10 + s_i + 1)
                            assert abs(float(inter_r[b, t, s_i, 0].item()) - expected) < 1e-1
            else:
                for b in range(2):
                    for s_i in range(5):
                        expected = float(b * 100 + s_i + 1)
                        assert abs(float(out_r[b, s_i, 0].item()) - expected) < 1e-1

        # (d) Proxy zero_out_masked gating: True enables right-pad truncate (incl. B==1 VLM embeds_info without visual-in-tail/deepstack; not left-pad/visual-in-tail/deepstack); False keeps S full
        orig_tr = torch.nn.Linear(4, 16)
        for z_flag, mask_test, extra_kw, expect_trunc in (
            (True, torch.tensor([[1, 1, 0, 0]], dtype=torch.int32), {}, True),
            (True, torch.tensor([[0, 0, 1, 1]], dtype=torch.int32), {}, False),
            (True, torch.tensor([[0, 0, 0, 0]], dtype=torch.int32), {}, True),
            (True, torch.tensor([[1, 1, 0, 0]], dtype=torch.int32), {"embeds": torch.ones((1, 4, 16)), "embeds_info": [{"type": "image"}]}, True),
            (True, torch.tensor([[1, 1, 0, 0]], dtype=torch.int32), {"visual_pos_masks": torch.ones((1, 4), dtype=torch.uint8)}, False),
            (False, torch.tensor([[1, 1, 0, 0]], dtype=torch.int32), {}, False),
        ):
            stub_te = torch.nn.Module()
            stub_te.transformer = orig_tr
            stub_te.zero_out_masked = z_flag
            fake_patcher = SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
            fake_clip = SimpleNamespace(cond_stage_model=stub_te, patcher=fake_patcher)
            mod._attach_fast_clip_adapters(fake_clip, holder, {}, torch)
            if "embeds" in extra_kw:
                stub_te.transformer(None, attention_mask=mask_test, **extra_kw)
            else:
                stub_te.transformer(ids1, attention_mask=mask_test, **extra_kw)
            got_trunc = bool(lib.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD)
            assert got_trunc is expect_trunc, (z_flag, mask_test.tolist(), extra_kw, got_trunc)
        holder.close()

    _run_u16(qf_fast_clip)

    # M07 mutation arms: each mutation MUST fail U16 assertions or 4-arg ctypes contract
    def _mut_len_taps(src: str) -> str:
        t = "num_taps_out = int(src_buf.shape[1])"
        assert t in src
        return src.replace(t, "num_taps_out = int(src_buf.shape[1]) + 1", 1)

    def _mut_drop_all_pad_zero(src: str) -> str:
        t1 = "        if all_pad:\n            return torch_mod.zeros(out_shape, dtype=target_dt, device=target_dev)"
        t2 = "            if all_pad:\n                src_buf.zero_()"
        assert t1 in src and t2 in src
        return src.replace(t1, t1.replace("if all_pad:", "if False:", 1), 1).replace(
            t2, t2.replace("if all_pad:", "if False:", 1), 1
        )

    def _mut_3arg_stats(src: str) -> str:
        t = (
            "                        st_s = int(\n"
            "                            stats_fn(\n"
            "                                self.clip_handle,\n"
            "                                stats_buf,\n"
            "                                _cabi.c_size_t(_pc._STATS_JSON_BUF_BYTES),\n"
            "                                _cabi.byref(out_len),\n"
            "                            )\n"
            "                        )"
        )
        assert t in src
        return src.replace(t, "                        st_s = int(stats_fn(self.clip_handle, stats_buf, _cabi.byref(out_len)))", 1)

    for m_fn, exc_t in (
        (_mut_len_taps, RuntimeError),
        (_mut_drop_all_pad_zero, AssertionError),
        (_mut_3arg_stats, TypeError),
    ):
        _assert_raises(exc_t, _run_u16, _load_mutated_fast_clip(m_fn))


def test_shim_zero_sync_derived_guard_text_connector_and_fixed_va() -> None:
    """U17/M08: zero .any() on single/derived/B>1 shim paths, cat([shim_zeros, custom]) guard, text_connector out_fp32=False, fixed VA."""

    class _StrictClipLib:
        def __init__(self) -> None:
            self.encode_calls: list[dict[str, Any]] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            bsz = int(ep.batch_size)
            seq_len = int(ep.seq_len)
            ids_copied = (
                [int(ep.input_ids_host[i]) for i in range(bsz * seq_len)] if ep.input_ids_host else None
            )
            self.encode_calls.append({
                "flags": int(ep.flags),
                "has_ids": bool(ep.input_ids_host),
                "has_emb": bool(ep.inputs_embeds_dev),
                "ids": ids_copied,
                "out_ptr": int(ep.out_hidden_dev),
            })
            dt = torch.float32 if (int(ep.flags) & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else torch.bfloat16
            elem_b = 4 if dt == torch.float32 else 2
            fill = torch.full((int(ep.out_hidden_bytes) // elem_b,), 1.25, dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    class _SpyOrigTransformer(torch.nn.Module):
        def __init__(self, *, with_text_connector: bool = False, meta_skeleton: bool = False) -> None:
            super().__init__()
            self.calls: list[str] = []
            if meta_skeleton:
                self.weight = torch.nn.Parameter(torch.empty((16, 16), device="meta"), requires_grad=False)
            else:
                self.weight = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.float32), requires_grad=False)
            if with_text_connector:
                self.text_connector = torch.nn.Linear(16, 16, bias=False)
                with torch.no_grad():
                    self.text_connector.weight.fill_(0.5)

        def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
            self.calls.append("orig_forward")
            if getattr(self.weight.device, "type", None) == "meta":
                out = torch.nn.functional.linear(embeds, self.weight)
                return out, out
            return embeds, embeds

    def _run_u17(mod: Any) -> None:
        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 16
        info.num_layers = 2
        info.act_dtype = qf_capi.QF_DTYPE_BF16

        lib = _StrictClipLib()
        holder = mod._FastClipHandleHolder(lib=lib, clip_handle=0x55, info=info, device_id=0, unload_after_encode=False)
        orig_tr = _SpyOrigTransformer(with_text_connector=False, meta_skeleton=False)
        stub_te = torch.nn.Module()
        stub_te.transformer = orig_tr
        stub_te.zero_out_masked = False
        fake_clip = SimpleNamespace(
            cond_stage_model=stub_te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        mod._attach_fast_clip_adapters(fake_clip, holder, {}, torch)
        proxy = stub_te.transformer
        shim = proxy.get_input_embeddings()

        ids1 = torch.tensor([[11, 12, 13, 14]], dtype=torch.int32)
        ids2 = torch.tensor([[21, 22, 23, 24]], dtype=torch.int32)
        mask1 = torch.ones((1, 4), dtype=torch.int32)
        mask2 = torch.ones((2, 4), dtype=torch.int32)

        def _forbid_any(self_t: Any, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Tensor.any() must not be called in FastCLIP zero-sync path")

        orig_any = torch.Tensor.any
        torch.Tensor.any = _forbid_any  # type: ignore[method-assign]
        try:
            # (a1) Single exact chunk -> 0 Tensor.any() calls, ids_host direct route, _alloc_records cleared
            e_single = shim(ids1)
            out1, _ = proxy(None, attention_mask=mask1, embeds=e_single)
            assert len(lib.encode_calls) == 1
            assert lib.encode_calls[-1]["has_ids"] is True and lib.encode_calls[-1]["has_emb"] is False
            assert lib.encode_calls[-1]["ids"] == [11, 12, 13, 14]
            assert shim._alloc_records == []  # noqa: SLF001

            # Zero-copy ownership transfer non-aliasing check (first output takes buffer ownership)
            out1.zero_()
            out1_b, _ = proxy(None, attention_mask=mask1, embeds=shim(ids1))
            assert lib.encode_calls[-1]["out_ptr"] != lib.encode_calls[-2]["out_ptr"]
            assert abs(float(out1_b.mean().item()) - 1.25) < 1e-4 and float(out1.abs().max().item()) == 0.0

            # (a2) Derived .to().contiguous() pure chunk -> 0 Tensor.any() calls, ids_host direct route
            e_derived = shim(ids1).to(dtype=torch.bfloat16).contiguous()
            proxy(None, attention_mask=mask1, embeds=e_derived)
            assert lib.encode_calls[-1]["has_ids"] is True and lib.encode_calls[-1]["has_emb"] is False
            assert shim._alloc_records == []  # noqa: SLF001

            # (a3) B > 1 concatenated pure chunks -> 0 Tensor.any() calls, ids_host direct route
            e_b0 = shim(ids1)
            e_b1 = shim(ids2)
            proxy(None, attention_mask=mask2, embeds=torch.cat([e_b0, e_b1], dim=0))
            assert lib.encode_calls[-1]["has_ids"] is True and lib.encode_calls[-1]["has_emb"] is False
            assert lib.encode_calls[-1]["ids"] == [11, 12, 13, 14, 21, 22, 23, 24]
            assert shim._alloc_records == []  # noqa: SLF001

            # (b) Fail-closed guard: torch.cat([shim_zeros, custom]) NEVER passes zeros into emb_dev (falls back to orig_forward)
            n_enc_before = len(lib.encode_calls)
            custom_emb = torch.ones((1, 4, 16), dtype=torch.float32)
            proxy(None, attention_mask=mask2, embeds=torch.cat([shim(ids1), custom_emb], dim=0))
            assert len(lib.encode_calls) == n_enc_before and len(orig_tr.calls) == 1
            assert shim._alloc_records == []  # noqa: SLF001

            # Seq-dim mismatch cat & cloned partial mutation also intercepted safely
            proxy(None, embeds=torch.cat([shim(ids1), custom_emb], dim=1))
            e_clone_mut = shim(ids1).clone()
            e_clone_mut[:, 0, :] = 2.0
            proxy(None, embeds=e_clone_mut)
            assert len(lib.encode_calls) == n_enc_before and len(orig_tr.calls) == 3

            # Multimodal image injection still routes through emb_dev normally
            e_mm = shim(ids1)
            e_mm[:, 1:2, :] = 3.0
            proxy(None, attention_mask=mask1, embeds=e_mm, embeds_info=[{"type": "image", "index": 1, "size": 1}])
            assert len(lib.encode_calls) == n_enc_before + 1 and lib.encode_calls[-1]["has_emb"] is True

            # On meta skeleton orig_tr, intercepted cat([shim_zeros, custom]) raises clear RuntimeError instead of zero emb_dev
            meta_tr = _SpyOrigTransformer(meta_skeleton=True)
            meta_te = torch.nn.Module()
            meta_te.transformer = meta_tr
            meta_clip = SimpleNamespace(
                cond_stage_model=meta_te,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            mod._attach_fast_clip_adapters(meta_clip, holder, {}, torch)
            meta_shim = meta_te.transformer.get_input_embeddings()
            err_meta = _assert_raises(
                RuntimeError,
                meta_te.transformer,
                None,
                embeds=torch.cat([meta_shim(ids1), custom_emb], dim=0),
            )
            assert "meta skeleton" in err_meta
            assert meta_tr.calls == []
            assert meta_shim._alloc_records == []  # noqa: SLF001
        finally:
            torch.Tensor.any = orig_any  # type: ignore[method-assign]

        # (c) text_connector dtype guard: tc is None & dtype=float32 -> out_fp32=True; tc is not None -> out_fp32=False
        proxy(ids1, dtype=torch.float32)
        assert (lib.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) != 0
        proxy(ids1, dtype=torch.bfloat16)
        assert (lib.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) == 0

        tc_tr = _SpyOrigTransformer(with_text_connector=True)
        tc_te = torch.nn.Module()
        tc_te.transformer = tc_tr
        tc_clip = SimpleNamespace(
            cond_stage_model=tc_te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        mod._attach_fast_clip_adapters(tc_clip, holder, {}, torch)
        tc_te.transformer(ids1, dtype=torch.float32)
        assert (lib.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) == 0
        holder.close()

    _run_u17(qf_fast_clip)

    # M08 mutation arms: re-adding .any().item(), dropping shim guard, or enabling out_fp32 with text_connector MUST fail
    def _mut_readd_any_item(src: str) -> str:
        t = (
            "                            if (\n"
            "                                no_mm_inject\n"
            "                                and all_recs_unmodified\n"
            "                                and embeds_unmodified\n"
            "                                and (is_single_exact or is_derived_batch)\n"
            "                            ):"
        )
        assert t in src
        return src.replace(
            t,
            "                            if not has_images and not embeds_info and recs and not bool(embeds.any().item()):",
            1,
        )

    def _mut_drop_cat_guard(src: str) -> str:
        t = (
            "                            elif (\n"
            "                                not has_images\n"
            "                                and not embeds_info\n"
            "                                and recs\n"
            "                                and not all_recs_real\n"
            "                                and any(rec_unmod_flags)\n"
            "                            ):"
        )
        assert t in src
        return src.replace(t, "                            elif False:", 1)

    def _mut_tc_out_fp32(src: str) -> str:
        t = "use_out_fp32 = bool(target_dt == torch_mod.float32 and tc is None)"
        assert t in src
        return src.replace(t, "use_out_fp32 = bool(target_dt == torch_mod.float32)", 1)

    def _mut_drop_meta_guard(src: str) -> str:
        t = 'if any(getattr(p.device, "type", None) == "meta" for p in wrapped.parameters()):'
        assert t in src
        return src.replace(t, "if False:", 1)

    for m_fn in (_mut_readd_any_item, _mut_drop_cat_guard, _mut_tc_out_fp32, _mut_drop_meta_guard):
        _assert_raises(AssertionError, _run_u17, _load_mutated_fast_clip(m_fn))


def test_default_keep_resident_load_models_gpu_noop_and_teardown() -> None:
    """T27/T29: Default unload_after_encode=False, pure-accounting load_models_gpu no-op, free_memory teardown, and mutations."""
    import comfy.model_management as cmm  # noqa: PLC0415
    import comfy.model_patcher as cmp  # noqa: PLC0415
    import comfy.ops as cops  # noqa: PLC0415

    class _AccountingClipLib:
        def __init__(self, *, resident: int, estimated: int, hidden: int = 16, layers: int = 2) -> None:
            self.initial_resident = int(resident)
            self.resident = int(resident)
            self.estimated = int(estimated)
            self.hidden = int(hidden)
            self.layers = int(layers)
            self.unload_calls = 0
            self.destroy_calls = 0
            self.encode_calls: list[dict[str, Any]] = []
            self.reload_on_encode = False

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_probe(self, _p: bytes, _c: Any, info_ptr: Any) -> int:
            info = info_ptr._obj
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.weight_fmt = qf_capi.QF_CLIP_FMT_INT8_CONVROT
            info.hidden_size = self.hidden
            info.num_layers = self.layers
            info.num_q_heads = 4
            info.num_kv_heads = 2
            info.head_dim = 4
            info.vocab_size = 151936
            info.act_dtype = qf_capi.QF_DTYPE_BF16
            info.has_vision_tower = 0
            info.supports_current_sm = 1
            info.estimated_weight_bytes = self.estimated
            return qf_capi.QF_OK

        def qf_clip_create(self, _p: bytes, _c: Any, out_h: Any) -> int:
            out_h._obj.value = 0xCAFE8801
            self.resident = self.initial_resident
            return qf_capi.QF_OK

        def qf_clip_destroy(self, _h: Any) -> None:
            self.destroy_calls += 1
            self.resident = 0

        def qf_clip_get_info(self, _h: Any, _i: Any) -> int:
            return qf_capi.QF_OK

        def qf_clip_set_runtime_options(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_clip_get_stats(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = self.resident
            return qf_capi.QF_OK

        def qf_clip_unload_vram(self, _h: Any, out_freed: Any) -> int:
            self.unload_calls += 1
            freed = self.resident
            self.resident = 0
            out_freed._obj.value = freed
            return qf_capi.QF_OK

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            if self.reload_on_encode and self.resident == 0:
                self.resident = self.initial_resident
            ep = ep_ptr._obj
            self.encode_calls.append({"bsz": int(ep.batch_size), "seq": int(ep.seq_len)})
            dt = torch.float32 if (int(ep.flags) & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else torch.bfloat16
            elem_b = 4 if dt == torch.float32 else 2
            n_el = int(ep.out_hidden_bytes) // elem_b
            fill = torch.full((n_el,), 0.25, dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    class _TrackedCpuSubmod(torch.nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(dim, dim, bias=False)
            self.to_calls: list[Any] = []

        def to(self, *args: Any, **kwargs: Any) -> Any:
            self.to_calls.append((args, kwargs))
            return super().to(*args, **kwargs)

    class _MetaBackboneTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_layers = 2
            self.dtype = torch.bfloat16
            # Real device="meta" backbone layer carrying comfy_cast_weights=True (skeleton contract).
            self.backbone = torch.nn.Linear(64, 64, bias=False, device="meta")
            self.backbone.comfy_cast_weights = True
            self.visual = _TrackedCpuSubmod(16)
            self.text_connector = _TrackedCpuSubmod(16)

        def forward(self, x: Any, **_kw: Any) -> tuple[Any, Any]:
            return x, x

    def _run_t27(mod: Any) -> None:
        # 1) Node schema: slimmed to 5 widgets (no vram_budget_mb / enable_cuda_graph / unload_after_encode in UI)
        it = mod.QuantFuncFastCLIP.INPUT_TYPES()
        req = it["required"]
        opt = it["optional"]
        assert list(req.keys()) == ["clip_name", "type", "attention_backend", "sparse_attn"]
        assert list(opt.keys()) == ["device"]
        assert "hidden" not in it
        for removed in ("vram_budget_mb", "enable_cuda_graph", "unload_after_encode"):
            assert removed not in req and removed not in opt

        # 2) Default load_clip (omitting unload_after_encode) stays resident across consecutive encodes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fp = _stub_fp(root)
            ckpt_p = _write_safetensors(
                root / "flux3_keep_resident.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                    "model.layers.0.post_attention_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                    "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                    "model.layers.0.self_attn.q_proj.weight": ("I8", [2560, 2560], b"\x00" * (2560 * 2560)),
                    "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                    ),
                    "model.visual.deepstack_merger_list.0.norm.weight": ("BF16", [4096], b"\x00" * (4096 * 2)),
                    "model.visual.merger.linear_fc2.weight": ("BF16", [2560, 4096], b"\x00" * (2560 * 4096 * 2)),
                },
            )
            saved_models_outer = list(cmm.current_loaded_models)
            cmm.current_loaded_models.clear()
            keep_lib = _AccountingClipLib(resident=123_456, estimated=123_456, hidden=2560, layers=36)
            unload_lib = _AccountingClipLib(resident=123_456, estimated=123_456, hidden=2560, layers=36)
            clip_keep = None
            clip_unload = None
            try:
                loader = mod.QuantFuncFastCLIP()
                (clip_keep,) = loader.load_clip(str(ckpt_p.name), type="flux3", _folder_paths=fp, _lib=keep_lib)
                clip_keep.cond_stage_model.encode_token_weights({"qwen3vl_4b": [[(10, 1.0), (20, 1.0)]]})
                clip_keep.cond_stage_model.encode_token_weights(
                    {"qwen3vl_4b": [[(10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)]]}
                )
                assert len(keep_lib.encode_calls) == 2
                assert keep_lib.unload_calls == 0
                assert clip_keep.patcher.loaded_size() == 123_456

                # Explicit unload_after_encode=True immediately unloads while keeping model_size() >= initial_res
                (clip_unload,) = loader.load_clip(
                    str(ckpt_p.name), type="flux3", _folder_paths=fp, _lib=unload_lib, unload_after_encode=True
                )
                clip_unload.cond_stage_model.encode_token_weights({"qwen3vl_4b": [[(10, 1.0), (20, 1.0)]]})
                assert (unload_lib.unload_calls + unload_lib.destroy_calls) == 1
                assert clip_unload.patcher.loaded_size() == 0
                assert clip_unload.patcher.model_size() >= 123_456
            finally:
                if clip_keep is not None:
                    clip_keep._qf_fast_clip_holder.close()
                if clip_unload is not None:
                    clip_unload._qf_fast_clip_holder.close()
                cmm.current_loaded_models[:] = saved_models_outer

        # 3) Resident & BlockOffload: pure-accounting load_models_gpu no-op, zero meta materialization,
        #    CPU visual/text_connector intact, zero spurious 21-35 GiB eviction, and real free_memory teardown.
        load_dev = torch.device("cuda", 0)
        offload_dev = torch.device("cpu")
        for _case_name, initial_res, est_bytes in (
            ("resident", 8_000_000_000, 8_000_000_000),
            ("block_offload", 1_200_000_000, 22_700_000_000),
        ):
            lib = _AccountingClipLib(resident=initial_res, estimated=est_bytes, hidden=16, layers=2)
            info = qf_capi.QFClipInfo()
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.hidden_size = 16
            info.num_layers = 2
            info.act_dtype = qf_capi.QF_DTYPE_BF16
            info.estimated_weight_bytes = est_bytes
            holder = mod._FastClipHandleHolder(
                lib=lib, clip_handle=0xCAFE8802, info=info, device_id=0, unload_after_encode=False
            )

            orig_tr = _MetaBackboneTransformer()
            cond_stage = torch.nn.Module()
            cond_stage.transformer = orig_tr
            cond_stage.custom_tag = "orig_val"
            fake_clip = SimpleNamespace(
                cond_stage_model=cond_stage,
                patcher=cmp.ModelPatcher(cond_stage, load_device=load_dev, offload_device=offload_dev),
            )
            mod._attach_fast_clip_adapters(fake_clip, holder, {}, torch)
            patcher = fake_clip.patcher
            proxy = cond_stage.transformer
            assert proxy._wrapped_box[0] is orig_tr  # noqa: SLF001
            assert all(p.is_meta for p in proxy._wrapped_box[0].backbone.parameters())  # noqa: SLF001

            # Also attach a direct meta+comfy_cast_weights submodule to catch any fallthrough into ModelPatcher.load.
            direct_meta = torch.nn.Linear(8, 8, bias=False, device="meta")
            direct_meta.comfy_cast_weights = True
            cond_stage.direct_meta_guard = direct_meta

            saved_models = list(cmm.current_loaded_models)
            orig_free_mem = cmm.free_memory
            orig_get_free = cmm.get_free_memory
            orig_soft_empty = cmm.soft_empty_cache
            orig_pin_budget = cmm.ensure_pin_budget
            orig_pin_reg = cmm.ensure_pin_registerable
            orig_vram_state = cmm.vram_state
            orig_zero_init_desc = cops.disable_weight_init.__dict__["_zero_init_parameter"]
            orig_zero_init = cops.disable_weight_init._zero_init_parameter  # noqa: SLF001

            fake_free = [16 * 1024 * 1024 * 1024]
            free_calls: list[dict[str, Any]] = []
            zero_init_calls: list[tuple[Any, str]] = []

            def _spy_get_free(_dev: Any, torch_free_too: bool = False) -> Any:
                if torch_free_too:
                    return fake_free[0], 0
                return fake_free[0]

            def _spy_free_memory(memory_required: Any, device: Any, *args: Any, **kwargs: Any) -> Any:
                free_calls.append(
                    {
                        "memory_required": float(memory_required),
                        "device": device,
                        "pins_required": int(kwargs.get("pins_required", 0)),
                    }
                )
                return orig_free_mem(memory_required, device, *args, **kwargs)

            def _spy_zero_init(module: Any, name: str) -> Any:
                zero_init_calls.append((module, name))
                return orig_zero_init(module, name)

            cmm.current_loaded_models.clear()
            cmm.vram_state = cmm.VRAMState.NORMAL_VRAM
            cmm.get_free_memory = _spy_get_free
            cmm.free_memory = _spy_free_memory
            cmm.soft_empty_cache = lambda: None
            cmm.ensure_pin_budget = lambda *_a, **_k: True
            cmm.ensure_pin_registerable = lambda *_a, **_k: True
            cops.disable_weight_init._zero_init_parameter = staticmethod(_spy_zero_init)  # noqa: SLF001
            try:
                # Phase A: initial accounting registration via cmm.load_models_gpu with in-flight guard
                patcher._accounting_register_in_flight = True  # noqa: SLF001
                try:
                    cmm.load_models_gpu([patcher])
                finally:
                    patcher._accounting_register_in_flight = False  # noqa: SLF001
                assert free_calls and free_calls[-1]["pins_required"] == 0
                assert free_calls[-1]["memory_required"] <= cmm.minimum_inference_memory()
                assert len(cmm.current_loaded_models) == 1
                lm = cmm.current_loaded_models[0]
                assert lm.is_dead() is False
                assert lm.model_finalizer is not None
                assert lm.real_model() is cond_stage

                # Phase B: steady-state accounting and subsequent direct cmm.load_models_gpu([patcher])
                assert patcher.is_dynamic() is False
                assert patcher.loaded_size() == initial_res
                assert patcher.model_size() == initial_res
                assert patcher.current_loaded_device() == load_dev
                assert lm.model_offloaded_memory() == 0
                assert lm.model_memory_required(load_dev) == 0
                assert cond_stage.model_loaded_weight_memory == initial_res

                free_calls.clear()
                cmm.load_models_gpu([patcher])
                assert free_calls
                # BlockOffload MUST NOT request 21-35 GiB eviction or estimated_weight_bytes pins!
                assert free_calls[-1]["pins_required"] <= initial_res
                assert free_calls[-1]["memory_required"] <= cmm.minimum_inference_memory()
                assert all(p.is_meta is True for p in proxy._wrapped_box[0].backbone.parameters())  # noqa: SLF001
                assert all(p.is_meta is True for p in direct_meta.parameters())
                assert zero_init_calls == []
                assert all(p.device.type == "cpu" for p in proxy.visual.parameters())
                assert all(p.device.type == "cpu" for p in proxy.text_connector.parameters())
                assert proxy.visual.to_calls == [] and proxy.text_connector.to_calls == []
                assert cond_stage.model_loaded_weight_memory == initial_res
                assert lib.unload_calls == 0

                # Phase C: negative extra_memory partially_load, direct load, patch_model / unpatch_model, clone
                assert patcher.partially_load(load_dev, extra_memory=-1024) == 0
                assert lib.unload_calls == 0 and patcher.loaded_size() == initial_res

                patcher.load(offload_dev, full_load=True)
                assert zero_init_calls == []
                assert all(p.is_meta is True for p in direct_meta.parameters())
                assert proxy.visual.to_calls == [] and proxy.text_connector.to_calls == []
                assert cond_stage.model_loaded_weight_memory == initial_res
                patcher.load(load_dev, full_load=True)
                assert zero_init_calls == [] and proxy.visual.to_calls == []

                inj_events: list[str] = []
                patcher.set_injections(
                    "t27_inj",
                    [
                        cmp.PatcherInjection(
                            inject=lambda _p: inj_events.append("inject"),
                            eject=lambda _p: inj_events.append("eject"),
                        )
                    ],
                )
                patcher.add_object_patch("custom_tag", "patched_val")
                patched_ret = patcher.patch_model(load_dev, load_weights=True)
                assert patched_ret is cond_stage
                assert cond_stage.custom_tag == "patched_val"
                assert patcher.is_injected is True and inj_events == ["inject"]
                assert proxy.visual.to_calls == []
                patcher.patch_model(load_dev, load_weights=False)
                assert patcher.is_injected is True and inj_events == ["inject", "eject", "inject"]
                patcher.unpatch_model(offload_dev, unpatch_weights=True)
                assert cond_stage.custom_tag == "orig_val"
                assert patcher.is_injected is False and inj_events == ["inject", "eject", "inject", "eject"]
                assert patcher.object_patches_backup == {}
                assert proxy.visual.to_calls == []
                patcher.remove_injections("t27_inj")

                cloned_p = patcher.clone()
                assert cloned_p._qf_clip_holder is holder  # noqa: SLF001
                assert cloned_p.loaded_size() == initial_res
                assert cloned_p.model_size() == initial_res

                # Phase D: real cmm.free_memory(memory_to_free >= loaded_size()) -> LoadedModel.model_unload()
                fake_free[0] = 0
                assert lm.is_dead() is False and lm.model_finalizer is not None
                unloaded = cmm.free_memory(initial_res + 1024, load_dev)
                assert len(unloaded) == 1 and unloaded[0] is lm
                assert lib.unload_calls == 1
                assert patcher.loaded_size() == 0
                assert patcher.current_loaded_device() == offload_dev
                assert cond_stage.model_loaded_weight_memory == 0

                # Phase E: post-unload_vram() model_size() >= initial_res for Prompt 2 DiT eviction & lazy-reload sync
                assert patcher.model_size() >= initial_res
                assert cmm.LoadedModel(patcher).model_memory_required(load_dev) >= initial_res

                # Simulate lazy reload inside encode() -> proxy forward syncs accounting back to cond_stage_model
                lib.reload_on_encode = True
                proxy(torch.ones((1, 2), dtype=torch.int32))
                assert lib.resident == initial_res
                assert cond_stage.model_loaded_weight_memory == initial_res
                assert patcher.current_loaded_device() == load_dev

                # Direct LoadedModel.model_unload(10**12) check (0 AttributeError)
                cmm.current_loaded_models.clear()
                fake_free[0] = 16 * 1024 * 1024 * 1024
                cmm.load_models_gpu([patcher])
                lm2 = cmm.current_loaded_models[0]
                assert lm2.is_dead() is False and lm2.model_finalizer is not None
                assert lm2.model_unload(10**12) is True
                assert lib.unload_calls == 2 and patcher.loaded_size() == 0
                assert patcher.model_size() >= initial_res
            finally:
                cmm.free_memory = orig_free_mem
                cmm.get_free_memory = orig_get_free
                cmm.soft_empty_cache = orig_soft_empty
                cmm.ensure_pin_budget = orig_pin_budget
                cmm.ensure_pin_registerable = orig_pin_reg
                cmm.vram_state = orig_vram_state
                cops.disable_weight_init._zero_init_parameter = orig_zero_init_desc  # noqa: SLF001
                cmm.current_loaded_models[:] = saved_models
                holder.close()

    _run_t27(qf_fast_clip)

    # T29 mutation arms: each production rule mutation MUST turn T27 RED
    def _mut_reexpose_removed_ui_widget(src: str) -> str:
        t = '"device": (list(_pc._DEVICE_MODES), {"default": "default"}),'
        assert t in src
        return src.replace(
            t,
            t + '\n                "unload_after_encode": ("BOOLEAN", {"default": False}),',
            1,
        )

    def _mut_default_unload_fn(src: str) -> str:
        t = "        unload_after_encode: bool = False,"
        assert t in src
        return src.replace(t, "        unload_after_encode: bool = True,", 1)

    def _mut_drop_partially_load(src: str) -> str:
        t = "        def partially_load(self, device_to: Any, extra_memory: int = 0, force_patch_weights: bool = False) -> int:"
        assert t in src
        return src.replace(
            t,
            "        def _disabled_partially_load(self, device_to: Any, extra_memory: int = 0, force_patch_weights: bool = False) -> int:",
            1,
        )

    def _mut_drop_load(src: str) -> str:
        t = "        def load(\n"
        assert t in src
        return src.replace(t, "        def _disabled_load(\n", 1)

    def _mut_zero_model_size_unloaded(src: str) -> str:
        t = "            return max(int(super().model_size()), int(self._initial_vram_bytes))"
        assert t in src
        return src.replace(t, "            return 0", 1)

    for m_fn in (
        _mut_reexpose_removed_ui_widget,
        _mut_default_unload_fn,
        _mut_drop_partially_load,
        _mut_drop_load,
        _mut_zero_model_size_unloaded,
    ):
        _assert_raises(AssertionError, _run_t27, _load_mutated_fast_clip(m_fn))


def test_gemma3_and_config_json_passthrough() -> None:
    """T28/T29: Gemma3-12B/4B, Gemma4-12B, Qwen3-VL, Mistral3-24B (40L & 30L), Qwen2.5-14B/32B negative control & mutation."""

    def _run_t28(mod: Any) -> None:
        # 1) Gemma3-12B (H=3840, 48L, post_feedforward_layernorm, layers.5.v_proj present, no layer_scalar, vision_model)
        gemma3_12b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
            "model.layers.0.post_feedforward_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
            "model.layers.5.self_attn.v_proj.weight": {"dtype": "I8", "shape": [2048, 3840]},
            "model.layers.47.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
            "vision_model.embeddings.patch_embedding.weight": {"dtype": "BF16", "shape": [1152, 3, 14, 14]},
        }
        assert mod._resolve_auto_clip_type(gemma3_12b_t) == "ltxv"
        assert mod._resolve_clip_arch_hint("ltxv", gemma3_12b_t) == qf_capi.QF_CLIP_ARCH_GEMMA3
        assert mod._resolve_clip_arch_hint("gemma4", gemma3_12b_t) == qf_capi.QF_CLIP_ARCH_GEMMA3
        assert mod._resolve_clip_arch_hint("gemma3", gemma3_12b_t) == qf_capi.QF_CLIP_ARCH_GEMMA3
        g3_raw = mod._build_clip_config_json("ltxv", gemma3_12b_t, qf_capi.QF_CLIP_ARCH_GEMMA3)
        assert isinstance(g3_raw, bytes)
        g3_cfg = json.loads(g3_raw.decode("utf-8"))
        assert g3_cfg["model_type"] == "gemma3"
        assert g3_cfg["rms_norm_add"] is True
        assert g3_cfg["sliding_window"] == 1024
        assert g3_cfg["rope_parameters"]["full_attention"]["rope_theta"] == 1000000.0
        assert g3_cfg["rope_parameters"]["sliding_attention"]["rope_theta"] == 10000.0
        assert g3_cfg["rope_scaling"]["factor"] == 8.0

        # Gemma3-4B under lumina2
        gemma3_4b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [2560]},
            "model.layers.0.post_feedforward_layernorm.weight": {"dtype": "BF16", "shape": [2560]},
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
            "model.layers.5.self_attn.v_proj.weight": {"dtype": "I8", "shape": [1024, 2560]},
        }
        assert mod._resolve_clip_arch_hint("lumina2", gemma3_4b_t) == qf_capi.QF_CLIP_ARCH_GEMMA3
        g3_4b_raw = mod._build_clip_config_json("lumina2", gemma3_4b_t, qf_capi.QF_CLIP_ARCH_GEMMA3)
        assert g3_4b_raw is not None and json.loads(g3_4b_raw.decode("utf-8"))["rope_scaling"]["factor"] == 8.0

        # 2) Gemma4-12B (layer_scalar / missing layers.5.v_proj / q_norm[512], even with vision_tower) -> GEMMA4 & no 5e6
        for g4_t in (
            {
                "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.post_feedforward_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
                "model.layers.47.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
                "vision_tower.patch.weight": {"dtype": "BF16", "shape": [16, 16]},
            },
            {
                "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.post_feedforward_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
                "model.layers.5.self_attn.v_proj.weight": {"dtype": "I8", "shape": [2048, 3840]},
                "model.layers.0.layer_scalar": {"dtype": "F32", "shape": [1]},
            },
            {
                "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.post_feedforward_layernorm.weight": {"dtype": "BF16", "shape": [3840]},
                "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [256]},
                "model.layers.5.self_attn.v_proj.weight": {"dtype": "I8", "shape": [2048, 3840]},
                "model.layers.5.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [512]},
            },
        ):
            assert mod._resolve_clip_arch_hint("ltxv", g4_t) == qf_capi.QF_CLIP_ARCH_GEMMA4
            assert mod._resolve_clip_arch_hint("gemma3", g4_t) == qf_capi.QF_CLIP_ARCH_GEMMA4
            assert mod._build_clip_config_json("ltxv", g4_t, qf_capi.QF_CLIP_ARCH_GEMMA4) is None
            assert mod._build_clip_config_json("ltxv", g4_t, qf_capi.QF_CLIP_ARCH_UNKNOWN) is None

        # 3) Qwen3-VL-32B -> 5e6; non-VL Qwen3-8B / Qwen3-4B -> None (never injects 5e6)
        q3vl_32b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]},
            "visual.deepstack_merger_list.0.norm.weight": {"dtype": "BF16", "shape": [128]},
        }
        q3vl_raw = mod._build_clip_config_json("minimax", q3vl_32b_t, qf_capi.QF_CLIP_ARCH_QWEN3)
        assert q3vl_raw is not None and json.loads(q3vl_raw.decode("utf-8")) == {"rope_theta": 5000000.0}

        q3_8b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [4096]},
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]},
        }
        assert mod._build_clip_config_json("flux2", q3_8b_t, qf_capi.QF_CLIP_ARCH_QWEN3) is None
        q3_4b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [2560]},
            "model.layers.0.self_attn.q_norm.weight": {"dtype": "BF16", "shape": [128]},
        }
        assert mod._resolve_clip_arch_hint("lumina2", q3_4b_t) == qf_capi.QF_CLIP_ARCH_UNKNOWN
        assert mod._build_clip_config_json("lumina2", q3_4b_t, qf_capi.QF_CLIP_ARCH_UNKNOWN) is None

        # 4) Mistral3-24B 40L standard omits final_norm; compact (<40L) sets final_norm=False; Ministral3-3B -> None
        mistral_40l_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "model.layers.39.post_attention_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "model.layers.0.mlp.gate_proj.weight": {"dtype": "I8", "shape": [32768, 5120]},
        }
        mistral_30l_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "model.layers.29.post_attention_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
            "model.layers.0.mlp.gate_proj.weight": {"dtype": "I8", "shape": [32768, 5120]},
            "vision_tower.encoder.layers.45.norm.weight": {"dtype": "BF16", "shape": [1024]},
        }
        for hint in (qf_capi.QF_CLIP_ARCH_UNKNOWN, qf_capi.QF_CLIP_ARCH_MISTRAL):
            m40_raw = mod._build_clip_config_json("flux2", mistral_40l_t, hint)
            assert m40_raw is not None
            assert json.loads(m40_raw.decode("utf-8")) == {"model_type": "mistral", "rope_theta": 1000000000.0}
            m30_raw = mod._build_clip_config_json("flux2", mistral_30l_t, hint)
            assert m30_raw is not None
            assert json.loads(m30_raw.decode("utf-8")) == {
                "model_type": "mistral",
                "rope_theta": 1000000000.0,
                "final_norm": False,
            }

        ministral_3b_t = {
            "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [3072]},
            "model.layers.0.mlp.gate_proj.weight": {"dtype": "I8", "shape": [9216, 3072]},
        }
        assert mod._build_clip_config_json("flux2", ministral_3b_t, qf_capi.QF_CLIP_ARCH_MISTRAL) is None

        # 5) Negative control: Qwen2.5-14B/32B (H=5120, !has_q_norm, has_qkv_bias=True) MUST NEVER receive 1e9!
        for bias_key in (
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
            "model.language_model.layers.0.self_attn.k_proj.bias",
        ):
            q25_large_t = {
                "model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [5120]},
                "model.layers.0.mlp.gate_proj.weight": {"dtype": "I8", "shape": [13824, 5120]},
                bias_key: {"dtype": "BF16", "shape": [1024]},
            }
            for hint in (qf_capi.QF_CLIP_ARCH_UNKNOWN, qf_capi.QF_CLIP_ARCH_MISTRAL, qf_capi.QF_CLIP_ARCH_QWEN25_VL):
                res_q25 = mod._build_clip_config_json("qwen_image", q25_large_t, hint)
                assert res_q25 is None, f"Qwen2.5-14B/32B with {bias_key} must not inject config_json, got {res_q25!r}"

        # 6) End-to-end load_clip config_json_utf8 lifetime keepalive across both qf_clip_probe and qf_clip_create
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fp = _stub_fp(root)
            captured: list[tuple[str, int, bytes | None]] = []

            class _CfgCaptureLib:
                def qf_last_error(self) -> bytes:
                    return b""

                def qf_clip_probe(self, _p: bytes, cfg_ptr: Any, info_ptr: Any) -> int:
                    cfg = cfg_ptr._obj
                    captured.append(("probe", int(cfg.arch_hint), cfg.config_json_utf8))
                    inf = info_ptr._obj
                    inf.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                    inf.arch = int(cfg.arch_hint)
                    inf.hidden_size = 3840
                    inf.num_layers = 48
                    inf.act_dtype = qf_capi.QF_DTYPE_BF16
                    inf.supports_current_sm = 1
                    inf.estimated_weight_bytes = 64_000
                    return qf_capi.QF_OK

                def qf_clip_create(self, _p: bytes, cfg_ptr: Any, out_h: Any) -> int:
                    cfg = cfg_ptr._obj
                    captured.append(("create", int(cfg.arch_hint), cfg.config_json_utf8))
                    out_h._obj.value = 0xCAFE8803
                    return qf_capi.QF_OK

                def qf_clip_destroy(self, _h: Any) -> None:
                    pass

                def qf_clip_get_info(self, *_a: Any) -> int:
                    return qf_capi.QF_OK

                def qf_clip_encode(self, *_a: Any) -> int:
                    return qf_capi.QF_OK

                def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                    return qf_capi.QF_OK

                def qf_clip_unload_vram(self, _h: Any, out_f: Any) -> int:
                    out_f._obj.value = 0
                    return qf_capi.QF_OK

                def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
                    out_b._obj.value = 0
                    return qf_capi.QF_OK

                def qf_clip_get_stats(self, *_a: Any) -> int:
                    return qf_capi.QF_OK

            g3_p = _write_safetensors(
                root / "gemma3_12b_int8.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [3840], b"\x00" * (3840 * 2)),
                    "model.layers.0.post_feedforward_layernorm.weight": ("BF16", [3840], b"\x00" * (3840 * 2)),
                    "model.layers.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * (256 * 2)),
                    "model.layers.5.self_attn.v_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
                    "model.layers.5.self_attn.v_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                    ),
                    "model.layers.47.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * (256 * 2)),
                },
            )
            m30_p = _write_safetensors(
                root / "mistral3_24b_30l.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [5120], b"\x00" * (5120 * 2)),
                    "model.layers.29.post_attention_layernorm.weight": ("BF16", [5120], b"\x00" * (5120 * 2)),
                    "model.layers.0.mlp.gate_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
                    "model.layers.0.mlp.gate_proj.comfy_quant": _cq_entry(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                    ),
                },
            )

            def _stub_builder(**kw: Any) -> Any:
                return SimpleNamespace(_qf_fast_clip_holder=kw["holder"], hdr_info=kw["hdr_info"])

            loader = mod.QuantFuncFastCLIP()
            (clip_g3,) = loader.load_clip(
                str(g3_p.name), type="auto", _folder_paths=fp, _lib=_CfgCaptureLib(), _native_builder=_stub_builder
            )
            clip_g3._qf_fast_clip_holder._ensure_handle_open()
            clip_g3._qf_fast_clip_holder.close()
            assert len(captured) == 2
            assert captured[0][0] == "probe" and captured[1][0] == "create"
            assert captured[0][1] == qf_capi.QF_CLIP_ARCH_GEMMA3 and captured[1][1] == qf_capi.QF_CLIP_ARCH_GEMMA3
            assert captured[0][2] == captured[1][2] and captured[0][2] is not None
            g3_sent = json.loads(captured[0][2].decode("utf-8"))
            assert g3_sent["rms_norm_add"] is True and g3_sent["rope_scaling"]["factor"] == 8.0

            captured.clear()
            (clip_m30,) = loader.load_clip(
                str(m30_p.name), type="flux2", _folder_paths=fp, _lib=_CfgCaptureLib(), _native_builder=_stub_builder
            )
            clip_m30._qf_fast_clip_holder._ensure_handle_open()
            clip_m30._qf_fast_clip_holder.close()
            assert len(captured) == 2
            assert captured[0][1] == qf_capi.QF_CLIP_ARCH_MISTRAL and captured[1][1] == qf_capi.QF_CLIP_ARCH_MISTRAL
            assert captured[0][2] == captured[1][2] and captured[0][2] is not None
            assert json.loads(captured[0][2].decode("utf-8")) == {
                "model_type": "mistral",
                "rope_theta": 1000000000.0,
                "final_norm": False,
            }

    _run_t28(qf_fast_clip)

    # T29 mutation arm: deleting (not has_qkv_bias) guard leaks 1e9 into Qwen2.5-14B/32B -> MUST go RED
    def _mut_drop_qkv_bias_guard(src: str) -> str:
        t = "        and (not has_qkv_bias)\n"
        assert t in src
        return src.replace(t, "", 1)

    _assert_raises(AssertionError, _run_t28, _load_mutated_fast_clip(_mut_drop_qkv_bias_guard))


def test_skip_backbone_aux_prefix_meta_tensor_copy_safe() -> None:
    """Bonus Fix 1: meta tensors in vision_model.* must skip copy without crashing while real aux weights still load."""
    import comfy.ops as cops  # noqa: PLC0415

    sk_ops = qf_fast_clip._build_skeleton_ops(cops)  # noqa: SLF001

    root = torch.nn.Module()
    vm = torch.nn.Module()
    vm.post_layernorm = sk_ops.LayerNorm(16)
    root.vision_model = vm
    assert root.vision_model.post_layernorm.weight.device.type == "cpu"

    meta_sd = {
        "vision_model.post_layernorm.weight": torch.empty(16, device="meta"),
        "vision_model.post_layernorm.bias": torch.empty(16, device="meta"),
    }
    root.load_state_dict(meta_sd, strict=False)
    assert root.vision_model.post_layernorm.weight.device.type == "cpu"

    real_sd = {
        "vision_model.post_layernorm.weight": torch.full((16,), 3.25),
        "vision_model.post_layernorm.bias": torch.full((16,), -1.5),
    }
    root.load_state_dict(real_sd, strict=False)
    assert torch.allclose(root.vision_model.post_layernorm.weight, torch.full((16,), 3.25))
    assert torch.allclose(root.vision_model.post_layernorm.bias, torch.full((16,), -1.5))

    root_meta = torch.nn.Module()
    vm_meta = torch.nn.Module()
    vm_meta.post_layernorm = sk_ops.LayerNorm(16, device=torch.device("meta"))
    root_meta.vision_model = vm_meta
    aux_sd = {
        "vision_model.post_layernorm.weight": torch.full((16,), 2.5),
        "vision_model.post_layernorm.bias": torch.full((16,), 0.75),
    }
    root_meta.load_state_dict(aux_sd, strict=False)
    assert root_meta.vision_model.post_layernorm.weight.device.type == "cpu"
    assert torch.allclose(root_meta.vision_model.post_layernorm.weight, torch.full((16,), 2.5))
    assert torch.allclose(root_meta.vision_model.post_layernorm.bias, torch.full((16,), 0.75))


def test_single_copy_mmap_aux_zero_warnings_and_0d_scalar() -> None:
    """Verify mmap single-copy _read_small_aux_tensors emits zero warnings across BF16/F32/0-D tensors."""
    import warnings  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bf16_w = torch.tensor([[1.5, -2.25], [0.5, 4.0]], dtype=torch.bfloat16)
        f32_s = torch.tensor(0.25, dtype=torch.float32)
        st_p = _write_safetensors(
            root / "mmap_aux.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [2560], b"\x00" * (2560 * 2)),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * (128 * 2)),
                "text_connector.proj.weight": _tensor_entry(bf16_w, "BF16"),
                "logit_scale": _tensor_entry(f32_s, "F32"),
                "visual.merger.norm.weight": _tensor_entry(bf16_w[0], "BF16"),
            },
        )
        hdr = qf_fast_clip.inspect_clip_checkpoint(str(st_p), type_name="flux3")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _tok_t, aux_text = qf_fast_clip._read_small_aux_tensors(  # noqa: SLF001
                str(st_p), hdr, torch, include_text=True, include_vision=False
            )
            _tok_v, aux_vis = qf_fast_clip._read_small_aux_tensors(  # noqa: SLF001
                str(st_p), hdr, torch, include_text=False, include_vision=True
            )
        assert not [w for w in caught if issubclass(w.category, UserWarning)], [str(w.message) for w in caught]
        assert set(aux_text.keys()) == {"text_connector.proj.weight", "logit_scale"}
        assert set(aux_vis.keys()) == {"visual.merger.norm.weight"}
        assert torch.equal(aux_text["text_connector.proj.weight"], bf16_w)
        assert aux_text["logit_scale"].ndim == 0 and float(aux_text["logit_scale"].item()) == 0.25
        assert torch.equal(aux_vis["visual.merger.norm.weight"], bf16_w[0])


def test_fallback_preserves_safetensors_symlink_path_for_extensionless_blobs() -> None:
    """Fallback stock CLIP loader must receive the .safetensors symlink when realpath is an extensionless blob."""
    loader = qf_fast_clip.QuantFuncFastCLIP()

    class _ProbeUnsupLib:
        def __init__(self) -> None:
            self.probed: list[str] = []

        def qf_last_error(self) -> bytes:
            return b"QF:TE_ARCH_UNSUP: fallback to stock"

        def qf_clip_probe(self, path_b: bytes, _c: Any, _i: Any) -> int:
            self.probed.append(path_b.decode("utf-8"))
            return qf_capi.QF_ERR_UNSUPPORTED

        def qf_clip_create(self, *_a: Any) -> int:
            return qf_capi.QF_ERR_UNSUPPORTED

        def qf_clip_destroy(self, *_a: Any) -> None:
            return None

        def qf_clip_get_info(self, *_a: Any) -> int:
            return 0

        def qf_clip_encode(self, *_a: Any) -> int:
            return 0

        def qf_clip_set_runtime_options(self, *_a: Any) -> int:
            return 0

        def qf_clip_unload_vram(self, *_a: Any) -> int:
            return 0

        def qf_clip_resident_vram_bytes(self, *_a: Any) -> int:
            return 0

        def qf_clip_get_stats(self, *_a: Any) -> int:
            return 0

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        fp = _stub_fp(root)

        # Case 1: .safetensors symlink -> extensionless blob (e.g. hub cache blobs/<64hex>)
        blob_target = _write_safetensors(
            blobs / ("a1b2c3d4" * 8),
            {"model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [4, 4], b"\x00" * 16)},
        )
        sym_blob = root / "clip_fp8.safetensors"
        os.symlink(str(blob_target), sym_blob)
        real_blob = os.path.realpath(str(blob_target))
        assert not real_blob.lower().endswith(".safetensors")

        # Case 2: .safetensors symlink -> target that already ends with .safetensors
        real_st_file = _write_safetensors(
            blobs / "clip_target_bf16.safetensors",
            {"model.layers.0.self_attn.q_proj.weight": ("BF16", [4, 4], b"\x00" * 32)},
        )
        sym_st = root / "clip_bf16.safetensors"
        os.symlink(str(real_st_file), sym_st)
        real_st = os.path.realpath(str(real_st_file))
        assert real_st.lower().endswith(".safetensors")

        fb_calls: list[dict[str, Any]] = []

        def _fake_stock_load(**kwargs: Any) -> Any:
            fb_calls.append(kwargs)
            return SimpleNamespace(tag="stock_fallback", ckpt_paths=kwargs["ckpt_paths"])

        legacy_lib = types.SimpleNamespace(qf_version=lambda: b"0.0.27")

        for clip_name, expected_fb_path, expected_probe_path in (
            ("clip_fp8.safetensors", str(sym_blob), real_blob),
            ("clip_bf16.safetensors", real_st, real_st),
        ):
            # 1) device="cpu" fallback
            fb_calls.clear()
            (res_cpu,) = loader.load_clip(
                clip_name,
                type="flux2",
                device="cpu",
                _folder_paths=fp,
                _comfy_load_clip=_fake_stock_load,
            )
            assert res_cpu.tag == "stock_fallback" and len(fb_calls) == 1
            assert fb_calls[0]["ckpt_paths"] == [expected_fb_path]
            assert fb_calls[0]["ckpt_paths"][0].lower().endswith(".safetensors")

            # 2) missing native clip API fallback
            fb_calls.clear()
            (res_nolib,) = loader.load_clip(
                clip_name,
                type="flux2",
                _folder_paths=fp,
                _lib=legacy_lib,
                _comfy_load_clip=_fake_stock_load,
            )
            assert res_nolib.tag == "stock_fallback" and len(fb_calls) == 1
            assert fb_calls[0]["ckpt_paths"] == [expected_fb_path]
            assert fb_calls[0]["ckpt_paths"][0].lower().endswith(".safetensors")

            # 3) qf_clip_probe unsupported fallback
            fb_calls.clear()
            probe_lib = _ProbeUnsupLib()
            (res_probe,) = loader.load_clip(
                clip_name,
                type="flux2",
                _folder_paths=fp,
                _lib=probe_lib,
                _comfy_load_clip=_fake_stock_load,
            )
            assert res_probe.tag == "stock_fallback" and len(fb_calls) == 1
            assert probe_lib.probed == [expected_probe_path]
            assert fb_calls[0]["ckpt_paths"] == [expected_fb_path]
            assert fb_calls[0]["ckpt_paths"][0].lower().endswith(".safetensors")


def test_fast_clip_inference_mode_and_multimodal_real_embeds() -> None:
    """v0.0.22 hotfix: inference_mode safety, real HostEmbedRowReader (BF16/I8+H256/Gemma3/FP8), OOB, vision offload, Qwen2.5-VL M-RoPE, mutations."""
    import math  # noqa: PLC0415

    class _CaptureClipLib:
        def __init__(self, hidden_size: int, act_dtype: int = qf_capi.QF_DTYPE_BF16) -> None:
            self.hidden_size = int(hidden_size)
            self.act_dtype = int(act_dtype)
            self.encode_calls: list[dict[str, Any]] = []
            self.unload_calls = 0

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_unload_vram(self, _h: Any, out_freed: Any) -> int:
            self.unload_calls += 1
            if out_freed:
                out_freed._obj.value = 1024
            return qf_capi.QF_OK

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            bsz = int(ep.batch_size)
            seq_len = int(ep.seq_len)
            ids_copied = (
                [int(ep.input_ids_host[i]) for i in range(bsz * seq_len)] if ep.input_ids_host else None
            )
            emb_copied = None
            if ep.inputs_embeds_dev:
                emb_dt = qf_fast_clip._qf_dtype_to_torch(self.act_dtype, torch)  # noqa: SLF001
                emb_copied = torch.empty((bsz, seq_len, self.hidden_size), dtype=emb_dt)
                ctypes.memmove(int(emb_copied.data_ptr()), int(ep.inputs_embeds_dev), emb_copied.nbytes)
            pos_copied = None
            if ep.position_ids_host:
                has_3d = bool(int(ep.flags) & qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D)
                n_pos = (3 * bsz * seq_len) if has_3d else (bsz * seq_len)
                pos_copied = [int(ep.position_ids_host[i]) for i in range(n_pos)]
            self.encode_calls.append(
                {
                    "flags": int(ep.flags),
                    "has_ids": bool(ep.input_ids_host),
                    "has_emb": bool(ep.inputs_embeds_dev),
                    "ids": ids_copied,
                    "emb": emb_copied,
                    "pos_ids": pos_copied,
                }
            )
            dt = torch.float32 if (int(ep.flags) & qf_capi.QF_CLIP_FLAG_OUTPUT_FP32) else torch.bfloat16
            elem_b = 4 if dt == torch.float32 else 2
            fill = torch.full((int(ep.out_hidden_bytes) // elem_b,), 1.0, dtype=dt)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    class _SpyOrigTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[str] = []
            self.weight = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.float32), requires_grad=False)

        def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
            self.calls.append("orig_forward")
            return embeds, embeds

    def _run_hotfix_suite(mod: Any) -> None:
        # (a) & (b): Pure text single + multi-batch cat + in-place & cloned mutations inside torch.inference_mode()
        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 16
        info.num_layers = 2
        info.act_dtype = qf_capi.QF_DTYPE_FP32

        lib_mock = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
        holder_mock = mod._FastClipHandleHolder(
            lib=lib_mock, clip_handle=0x61, info=info, device_id=0, unload_after_encode=False
        )
        orig_tr = _SpyOrigTransformer()
        stub_te = torch.nn.Module()
        stub_te.transformer = orig_tr
        stub_te.zero_out_masked = False
        clip_mock = SimpleNamespace(
            cond_stage_model=stub_te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        mod._attach_fast_clip_adapters(clip_mock, holder_mock, {}, torch)
        proxy_mock = stub_te.transformer
        shim_mock = proxy_mock.get_input_embeddings()

        ids1 = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
        ids2 = torch.tensor([[5, 6, 7, 8]], dtype=torch.int32)
        mask1 = torch.ones((1, 4), dtype=torch.int32)
        mask2 = torch.ones((2, 4), dtype=torch.int32)

        def _forbid_any(self_t: Any, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("Tensor.any() must not be called in FastCLIP inference_mode path")

        orig_any = torch.Tensor.any
        torch.Tensor.any = _forbid_any  # type: ignore[method-assign]
        try:
            with torch.inference_mode():
                # (a1) single pure text inside inference_mode() -> ids_host direct route, 0 RuntimeError, 0 .any()
                e_s = shim_mock(ids1)
                assert not e_s.is_inference()
                proxy_mock(None, attention_mask=mask1, embeds=e_s)
                assert lib_mock.encode_calls[-1]["has_ids"] is True and lib_mock.encode_calls[-1]["has_emb"] is False
                assert lib_mock.encode_calls[-1]["ids"] == [1, 2, 3, 4]

                # (a2) multi-batch torch.cat inside inference_mode() produces inference tensor -> ids_host direct route!
                e_cat = torch.cat([shim_mock(ids1), shim_mock(ids2)], dim=0)
                assert e_cat.is_inference() is True
                proxy_mock(None, attention_mask=mask2, embeds=e_cat)
                assert lib_mock.encode_calls[-1]["has_ids"] is True and lib_mock.encode_calls[-1]["has_emb"] is False
                assert lib_mock.encode_calls[-1]["ids"] == [1, 2, 3, 4, 5, 6, 7, 8]

                # (b1) in-place mutation of shim(ids1) inside inference_mode() MUST be detected (not sent to ids_host!)
                e_inplace = shim_mock(ids1)
                e_inplace[:, 0, :] = 2.0
                proxy_mock(None, attention_mask=mask1, embeds=e_inplace)
                assert lib_mock.encode_calls[-1]["has_emb"] is True and lib_mock.encode_calls[-1]["has_ids"] is False

                # (b2) cloned mutation inside inference_mode() MUST be detected (mock zero-shim falls back to orig_forward)
                n_enc_b = len(lib_mock.encode_calls)
                e_cl = shim_mock(ids1).clone()
                assert e_cl.is_inference() is True
                e_cl[:, 0, :] = 2.0
                proxy_mock(None, embeds=e_cl)
                assert len(lib_mock.encode_calls) == n_enc_b and len(orig_tr.calls) == 1
        finally:
            torch.Tensor.any = orig_any  # type: ignore[method-assign]
        holder_mock.close()

        # (c) & (d): REAL safetensors checkpoints — BF16, I8+per-row scale+convrot H256, Gemma3 sqrt(H), FP8+scalar, OOB
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # (c1) BF16 model.embed_tokens.weight + multimodal <Picture 1> + in-place/cloned mutation + OOB
            torch.manual_seed(101)
            emb_bf16 = torch.randn((16, 16), dtype=torch.bfloat16)
            emb_bf16[1:5].add_(1.5)  # strictly non-zero
            ckpt_bf16 = _write_safetensors(
                root / "clip_bf16.safetensors",
                {
                    "model.embed_tokens.weight": ("BF16", [16, 16], bytes(emb_bf16.view(torch.uint8).numpy().tobytes())),
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                },
            )
            hdr_bf16 = mod.inspect_clip_checkpoint(str(ckpt_bf16), type_name="qwen_image")
            lib_bf16 = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
            holder_bf16 = mod._FastClipHandleHolder(
                lib=lib_bf16, clip_handle=0x62, info=info, device_id=0, unload_after_encode=False
            )
            te_bf16 = torch.nn.Module()
            te_bf16.transformer = _SpyOrigTransformer()
            te_bf16.zero_out_masked = False
            clip_bf16 = SimpleNamespace(
                cond_stage_model=te_bf16,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            mod._attach_fast_clip_adapters(
                clip_bf16, holder_bf16, {}, torch, real_path=str(ckpt_bf16), hdr_info=hdr_bf16
            )
            proxy_bf16 = te_bf16.transformer
            shim_bf16 = proxy_bf16.get_input_embeddings()

            with torch.inference_mode():
                # Pure text single & cat still route via ids_host direct route!
                proxy_bf16(None, attention_mask=mask1, embeds=shim_bf16(ids1))
                assert lib_bf16.encode_calls[-1]["has_ids"] is True and lib_bf16.encode_calls[-1]["has_emb"] is False
                proxy_bf16(None, attention_mask=mask2, embeds=torch.cat([shim_bf16(ids1), shim_bf16(ids2)], dim=0))
                assert lib_bf16.encode_calls[-1]["has_ids"] is True and lib_bf16.encode_calls[-1]["has_emb"] is False

                # Multimodal <Picture 1> spliced at index 2 (size 2) -> text positions MUST carry REAL embeddings (NOT zeros!)
                tok_e = shim_bf16(ids1, out_dtype=torch.float32)
                vis_e = torch.full((1, 2, 16), 7.25, dtype=torch.float32)
                mm_e = torch.cat([tok_e[:, :2, :], vis_e, tok_e[:, 2:, :]], dim=1)
                assert mm_e.is_inference() is True
                proxy_bf16(None, embeds=mm_e, embeds_info=[{"type": "image", "index": 2, "size": 2}])
                assert lib_bf16.encode_calls[-1]["has_emb"] is True and lib_bf16.encode_calls[-1]["has_ids"] is False
                got_mm = lib_bf16.encode_calls[-1]["emb"]
                assert got_mm is not None and tuple(got_mm.shape) == (1, 6, 16)
                exp_txt = emb_bf16[torch.tensor([1, 2, 3, 4])].float()
                assert float((got_mm[0, 0:2, :] - exp_txt[0:2]).abs().max().item()) < 1e-4
                assert float((got_mm[0, 4:6, :] - exp_txt[2:4]).abs().max().item()) < 1e-4
                assert float((got_mm[0, 2:4, :] - vis_e[0]).abs().max().item()) < 1e-5

                # Real-embed cloned mutation routes directly to emb_dev with real text + edit
                e_real_cl = shim_bf16(ids1, out_dtype=torch.float32).clone()
                e_real_cl[:, 0, :] = 3.5
                proxy_bf16(None, embeds=e_real_cl)
                assert lib_bf16.encode_calls[-1]["has_emb"] is True
                got_cl = lib_bf16.encode_calls[-1]["emb"]
                assert float((got_cl[0, 0, :] - 3.5).abs().max().item()) < 1e-5
                assert float((got_cl[0, 1:4, :] - exp_txt[1:4]).abs().max().item()) < 1e-4

                # (d) OOB token ID fails closed with ValueError
                _assert_raises(ValueError, shim_bf16, torch.tensor([[-1, 0]], dtype=torch.int32))
                _assert_raises(ValueError, shim_bf16, torch.tensor([[0, 16]], dtype=torch.int32))
            holder_bf16.close()

            # (c2) I8 + per-row weight_scale + convrot=true H256 (H=256) bit-for-bit parity with HostEmbedTable
            torch.manual_seed(202)
            h_rot = 256
            ref_f32 = torch.randn((8, h_rot), dtype=torch.float32) * 0.5 + 0.25
            # H_256 is an involution: forward transform == inverse transform
            rot_f32 = mod._apply_regular_diamond_h256_f32(ref_f32, torch)  # noqa: SLF001
            scales_f32 = (rot_f32.abs().max(dim=1, keepdim=True).values / 127.0).clamp(min=1e-6)
            q_i8 = torch.clamp(torch.round(rot_f32 / scales_f32), -127.0, 127.0).to(torch.int8)
            exp_dequant_f32 = mod._apply_regular_diamond_h256_f32(q_i8.float() * scales_f32, torch)  # noqa: SLF001
            cq_json = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
            ckpt_i8 = _write_safetensors(
                root / "clip_i8_h256.safetensors",
                {
                    "model.embed_tokens.weight": ("I8", [8, h_rot], bytes(q_i8.view(torch.uint8).numpy().tobytes())),
                    "model.embed_tokens.weight_scale": (
                        "F32",
                        [8, 1],
                        bytes(scales_f32.view(torch.uint8).numpy().tobytes()),
                    ),
                    "model.embed_tokens.comfy_quant": ("U8", [len(cq_json)], cq_json),
                    "model.layers.0.input_layernorm.weight": ("BF16", [h_rot], b"\x00" * (h_rot * 2)),
                },
            )
            hdr_i8 = mod.inspect_clip_checkpoint(str(ckpt_i8), type_name="minimax")
            info_rot = qf_capi.QFClipInfo()
            info_rot.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info_rot.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info_rot.hidden_size = h_rot
            info_rot.num_layers = 2
            info_rot.act_dtype = qf_capi.QF_DTYPE_FP32
            lib_i8 = _CaptureClipLib(h_rot, qf_capi.QF_DTYPE_FP32)
            holder_i8 = mod._FastClipHandleHolder(
                lib=lib_i8, clip_handle=0x63, info=info_rot, device_id=0, unload_after_encode=False
            )
            te_i8 = torch.nn.Module()
            te_i8.transformer = _SpyOrigTransformer()
            clip_i8 = SimpleNamespace(
                cond_stage_model=te_i8,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            mod._attach_fast_clip_adapters(
                clip_i8, holder_i8, {}, torch, real_path=str(ckpt_i8), hdr_info=hdr_i8
            )
            with torch.inference_mode():
                ids_rot = torch.tensor([[0, 3, 7, 3]], dtype=torch.int32)
                e_rot = te_i8.transformer.get_input_embeddings()(ids_rot, out_dtype=torch.float32)
                vis_rot = torch.full((1, 2, h_rot), -4.5, dtype=torch.float32)
                mm_rot = torch.cat([e_rot[:, :2, :], vis_rot, e_rot[:, 2:, :]], dim=1)
                te_i8.transformer(None, embeds=mm_rot, embeds_info=[{"type": "image", "index": 2, "size": 2}])
                got_rot = lib_i8.encode_calls[-1]["emb"]
                assert got_rot is not None
                assert float((got_rot[0, 0, :] - exp_dequant_f32[0]).abs().max().item()) < 1e-5
                assert float((got_rot[0, 1, :] - exp_dequant_f32[3]).abs().max().item()) < 1e-5
                assert float((got_rot[0, 4, :] - exp_dequant_f32[7]).abs().max().item()) < 1e-5
                assert float((got_rot[0, 5, :] - exp_dequant_f32[3]).abs().max().item()) < 1e-5
                assert float((got_rot[0, 2:4, :] - vis_rot[0]).abs().max().item()) < 1e-5
            holder_i8.close()

            # (c3) Gemma3 sqrt(H) scaling
            info_g3 = qf_capi.QFClipInfo()
            info_g3.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info_g3.arch = qf_capi.QF_CLIP_ARCH_GEMMA3
            info_g3.hidden_size = 16
            info_g3.num_layers = 2
            info_g3.act_dtype = qf_capi.QF_DTYPE_FP32
            lib_g3 = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
            holder_g3 = mod._FastClipHandleHolder(
                lib=lib_g3, clip_handle=0x64, info=info_g3, device_id=0, unload_after_encode=False
            )
            te_g3 = torch.nn.Module()
            te_g3.transformer = _SpyOrigTransformer()
            clip_g3 = SimpleNamespace(
                cond_stage_model=te_g3,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            mod._attach_fast_clip_adapters(
                clip_g3, holder_g3, {}, torch, real_path=str(ckpt_bf16), hdr_info=hdr_bf16
            )
            with torch.inference_mode():
                got_g3 = te_g3.transformer.get_input_embeddings()(
                    torch.tensor([[1, 2]], dtype=torch.int32), out_dtype=torch.float32
                )
                exp_g3 = emb_bf16[torch.tensor([1, 2])].float() * math.sqrt(16.0)
                assert float((got_g3[0] - exp_g3).abs().max().item()) < 1e-4
            holder_g3.close()

            # (e) _load_deferred_vision inside inference_mode() -> non-inference params + offload on partially_unload/detach/unload_after_encode
            vis_w = torch.full((4, 4), 0.75, dtype=torch.bfloat16)
            ckpt_vis = _write_safetensors(
                root / "clip_vis.safetensors",
                {
                    "model.embed_tokens.weight": ("BF16", [16, 16], bytes(emb_bf16.view(torch.uint8).numpy().tobytes())),
                    "visual.proj.weight": ("BF16", [4, 4], bytes(vis_w.view(torch.uint8).numpy().tobytes())),
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                },
            )
            hdr_vis = mod.inspect_clip_checkpoint(str(ckpt_vis), type_name="minimax")

            class _FakeDevMod(torch.nn.Module):
                def __init__(self, *, meta_init: bool = False) -> None:
                    super().__init__()
                    if meta_init:
                        self.proj = torch.nn.Linear(4, 4, bias=False, device="meta")
                    else:
                        self.proj = torch.nn.Linear(4, 4, bias=False)
                    self.to_calls: list[Any] = []
                    self._pretend_gpu = False

                def parameters(self, recurse: bool = True) -> Any:
                    for p in super().parameters(recurse=recurse):
                        if self._pretend_gpu:
                            yield SimpleNamespace(device=torch.device("cuda", 0))
                        else:
                            yield p

                def to(self, *args: Any, **kwargs: Any) -> Any:
                    self.to_calls.append(args[0] if args else kwargs.get("device"))
                    self._pretend_gpu = False
                    return super().to(*args, **kwargs)

            class _VisOrigTr(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.visual = _FakeDevMod(meta_init=True)
                    self.text_connector = _FakeDevMod(meta_init=False)

                def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
                    return embeds, embeds

            lib_vis = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
            holder_vis = mod._FastClipHandleHolder(
                lib=lib_vis, clip_handle=0x65, info=info, device_id=0, unload_after_encode=True
            )
            te_vis = torch.nn.Module()
            te_vis.transformer = _VisOrigTr()
            clip_vis = SimpleNamespace(
                cond_stage_model=te_vis,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            mod._attach_fast_clip_adapters(
                clip_vis, holder_vis, {}, torch, real_path=str(ckpt_vis), hdr_info=hdr_vis
            )
            with torch.inference_mode():
                te_vis.transformer._ensure_vision_loaded()  # noqa: SLF001
            real_vis_params = list(torch.nn.Module.parameters(te_vis.transformer.visual))
            assert real_vis_params and all(not p.is_meta and not p.is_inference() for p in real_vis_params)

            # Simulate GPU residence -> partially_unload, detach, and unload_after_encode MUST offload both visual & text_connector
            te_vis.transformer.visual._pretend_gpu = True  # noqa: SLF001
            te_vis.transformer.text_connector._pretend_gpu = True  # noqa: SLF001
            clip_vis.patcher.partially_unload(torch.device("cpu"))
            assert len(te_vis.transformer.visual.to_calls) == 1
            assert len(te_vis.transformer.text_connector.to_calls) == 1

            te_vis.transformer.visual._pretend_gpu = True  # noqa: SLF001
            te_vis.transformer.text_connector._pretend_gpu = True  # noqa: SLF001
            clip_vis.patcher.detach(unpatch_all=True)
            assert len(te_vis.transformer.visual.to_calls) == 2
            assert len(te_vis.transformer.text_connector.to_calls) == 2

            te_vis.transformer.visual._pretend_gpu = True  # noqa: SLF001
            te_vis.transformer.text_connector._pretend_gpu = True  # noqa: SLF001
            with torch.inference_mode():
                te_vis.transformer(ids1)
            assert len(te_vis.transformer.visual.to_calls) == 3
            assert len(te_vis.transformer.text_connector.to_calls) == 3
            holder_vis.close()

        # (f) Qwen2.5-VL (Qwen25_7BVLI without build_image_inputs) computes 3D M-RoPE position_ids
        class Qwen25_7BVLI(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.float32), requires_grad=False)

            def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
                return embeds, embeds

        lib_q25 = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
        holder_q25 = mod._FastClipHandleHolder(
            lib=lib_q25, clip_handle=0x66, info=info, device_id=0, unload_after_encode=False
        )
        te_q25 = torch.nn.Module()
        te_q25.transformer = Qwen25_7BVLI()
        clip_q25 = SimpleNamespace(
            cond_stage_model=te_q25,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        mod._attach_fast_clip_adapters(clip_q25, holder_q25, {}, torch)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)  # 2x2 merged -> 4 visual tokens
        with torch.inference_mode():
            mm_q25 = torch.ones((1, 7, 16), dtype=torch.float32)
            te_q25.transformer(
                None,
                embeds=mm_q25,
                embeds_info=[{"type": "image", "index": 2, "size": 4, "extra": grid}],
            )
        assert (lib_q25.encode_calls[-1]["flags"] & qf_capi.QF_CLIP_FLAG_HAS_MROPE_3D) != 0
        assert lib_q25.encode_calls[-1]["pos_ids"] is not None
        assert len(lib_q25.encode_calls[-1]["pos_ids"]) == 3 * 1 * 7
        holder_q25.close()

        # (f2) F8_E4M3 + scalar weight_scale, F16 finite clamp, negative convrot_groupsize/missing I8 scale,
        #      preprocess_embed target device, and Gemma4 audio_model/audio_tower proxy mounting
        with tempfile.TemporaryDirectory() as td_extra:
            root_ex = Path(td_extra)
            # F8_E4M3 + scalar scale
            f8_t = torch.tensor([[1.0, -2.0, 0.5, 4.0], [-1.5, 3.0, 0.25, -0.5]], dtype=torch.float32).to(
                torch.float8_e4m3fn
            )
            ckpt_f8 = _write_safetensors(
                root_ex / "clip_f8.safetensors",
                {
                    "model.embed_tokens.weight": ("F8_E4M3", [2, 4], bytes(f8_t.view(torch.uint8).numpy().tobytes())),
                    "model.embed_tokens.weight_scale": (
                        "F32",
                        [],
                        struct.pack("<f", 0.5),
                    ),
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                },
            )
            hdr_f8 = mod.inspect_clip_checkpoint(str(ckpt_f8), type_name="minimax")
            rr_f8 = mod._HostEmbedRowReader(  # noqa: SLF001
                real_path=str(ckpt_f8),
                hdr_info=hdr_f8,
                embed_prefix="model.embed_tokens",
                scale_by_sqrt_h=False,
                torch_mod=torch,
            )
            got_f8 = rr_f8.lookup(
                torch.tensor([[0, 1]], dtype=torch.int32),
                out_dtype=torch.float32,
                device=torch.device("cpu"),
                torch_mod=torch,
            )
            exp_f8 = f8_t.float() * 0.5
            assert float((got_f8[0] - exp_f8).abs().max().item()) < 1e-5

            # F16 finite clamp ([-65504, 65504]) when values exceed FP16 range
            big_f32 = torch.tensor([[100000.0, -100000.0, 1.5, -2.5]], dtype=torch.float32)
            ckpt_clamp = _write_safetensors(
                root_ex / "clip_f16_clamp.safetensors",
                {
                    "model.embed_tokens.weight": (
                        "F32",
                        [1, 4],
                        bytes(big_f32.view(torch.uint8).numpy().tobytes()),
                    ),
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                },
            )
            hdr_cl = mod.inspect_clip_checkpoint(str(ckpt_clamp), type_name="minimax")
            rr_cl = mod._HostEmbedRowReader(  # noqa: SLF001
                real_path=str(ckpt_clamp),
                hdr_info=hdr_cl,
                embed_prefix="model.embed_tokens",
                scale_by_sqrt_h=False,
                torch_mod=torch,
            )
            got_f16 = rr_cl.lookup(
                torch.tensor([[0]], dtype=torch.int32),
                out_dtype=torch.float16,
                device=torch.device("cpu"),
                torch_mod=torch,
            )
            assert bool(torch.isfinite(got_f16).all())
            assert float(got_f16[0, 0, 0].item()) == 65504.0 and float(got_f16[0, 0, 1].item()) == -65504.0

            # Negative: invalid convrot_groupsize -> ValueError
            bad_cq = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}'
            ckpt_bad_gs = _write_safetensors(
                root_ex / "clip_bad_gs.safetensors",
                {
                    "model.embed_tokens.weight": ("I8", [2, 256], b"\x01" * 512),
                    "model.embed_tokens.weight_scale": ("F32", [2, 1], b"\x00\x00\x80?" * 2),
                    "model.embed_tokens.comfy_quant": ("U8", [len(bad_cq)], bad_cq),
                    "model.layers.0.input_layernorm.weight": ("BF16", [256], b"\x00" * 512),
                },
            )
            hdr_bgs = mod.inspect_clip_checkpoint(str(ckpt_bad_gs), type_name="minimax")
            _assert_raises(
                ValueError,
                mod._HostEmbedRowReader,  # noqa: SLF001
                real_path=str(ckpt_bad_gs),
                hdr_info=hdr_bgs,
                embed_prefix="model.embed_tokens",
                scale_by_sqrt_h=False,
                torch_mod=torch,
            )

            # Negative: I8 embed_tokens missing weight_scale -> ValueError
            ckpt_no_sc = _write_safetensors(
                root_ex / "clip_i8_noscale.safetensors",
                {
                    "model.embed_tokens.weight": ("I8", [2, 4], b"\x01" * 8),
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                },
            )
            hdr_nsc = mod.inspect_clip_checkpoint(str(ckpt_no_sc), type_name="minimax")
            _assert_raises(
                ValueError,
                mod._HostEmbedRowReader,  # noqa: SLF001
                real_path=str(ckpt_no_sc),
                hdr_info=hdr_nsc,
                embed_prefix="model.embed_tokens",
                scale_by_sqrt_h=False,
                torch_mod=torch,
            )

        # Gemma4 audio_model / audio_tower proxy mounting + preprocess_embed target-device placement
        class _OrigWithAudioAndPreprocess(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.audio_model = torch.nn.Linear(4, 4, bias=False)
                self.audio_tower = torch.nn.Linear(4, 4, bias=False)
                self.seen_devices: list[str] = []

            def preprocess_embed(self, embed: Any, device: Any) -> Any:
                self.seen_devices.append(str(device))
                return embed

        orig_aud = _OrigWithAudioAndPreprocess()
        lib_aud = _CaptureClipLib(16, qf_capi.QF_DTYPE_FP32)
        holder_aud = mod._FastClipHandleHolder(
            lib=lib_aud, clip_handle=0x67, info=info, device_id=0, unload_after_encode=False
        )
        te_aud = torch.nn.Module()
        te_aud.transformer = orig_aud
        clip_aud = SimpleNamespace(
            cond_stage_model=te_aud,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        mod._attach_fast_clip_adapters(clip_aud, holder_aud, {}, torch)
        assert getattr(te_aud.transformer, "audio_model", None) is orig_aud.audio_model
        assert getattr(te_aud.transformer, "audio_tower", None) is orig_aud.audio_tower
        te_aud.transformer.preprocess_embed({"type": "audio"}, torch.device("cpu"))
        assert orig_aud.seen_devices == ["cpu"]
        holder_aud.close()

    _run_hotfix_suite(qf_fast_clip)

    # (g) Mutation arms: restoring bare _version without is_inference() guard OR reverting shim to zeros MUST fail RED
    def _mut_bare_version_no_inference_guard(src: str) -> str:
        t = (
            "def _safe_tensor_version(t: Any) -> int | None:\n"
            '    is_inf = getattr(t, "is_inference", None)\n'
            "    if callable(is_inf) and bool(is_inf()):\n"
            "        return None\n"
            "    return int(t._version)  # noqa: SLF001"
        )
        assert t in src
        return src.replace(t, "def _safe_tensor_version(t: Any) -> int | None:\n    return int(t._version)", 1)

    def _mut_revert_shim_to_zeros(src: str) -> str:
        t = "                if self._row_reader is not None:"
        assert t in src
        return src.replace(t, "                if False:", 1)

    _assert_raises(RuntimeError, _run_hotfix_suite, _load_mutated_fast_clip(_mut_bare_version_no_inference_guard))
    _assert_raises(AssertionError, _run_hotfix_suite, _load_mutated_fast_clip(_mut_revert_shim_to_zeros))


def _make_regular_diamond_h256() -> torch.Tensor:
    m4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    ) * 0.5
    h = m4
    for _ in range(3):
        h = torch.kron(h, m4)
    return h


class _FakeCudaTensor:
    """CPU-backed tensor shim reporting is_cuda=True to test CUDA fast paths without a GPU."""

    def __init__(self, data: torch.Tensor, *, dev_idx: int = 0, force_noncontig: bool = False) -> None:
        self._data = data
        self._dev_idx = int(dev_idx)
        self._force_noncontig = bool(force_noncontig)
        self.to_calls: list[tuple[Any, Any]] = []
        self.contig_calls = 0

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self._dev_idx)

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def shape(self) -> torch.Size:
        return self._data.shape

    def numel(self) -> int:
        return int(self._data.numel())

    def element_size(self) -> int:
        return int(self._data.element_size())

    def data_ptr(self) -> int:
        return int(self._data.data_ptr())

    def is_contiguous(self) -> bool:
        return (not self._force_noncontig) and bool(self._data.is_contiguous())

    def is_inference(self) -> bool:
        return bool(self._data.is_inference())

    @property
    def _version(self) -> int:
        return int(self._data._version)  # noqa: SLF001

    def detach(self) -> _FakeCudaTensor:
        return _FakeCudaTensor(self._data.detach(), dev_idx=self._dev_idx, force_noncontig=self._force_noncontig)

    def to(self, *args: Any, **kwargs: Any) -> Any:
        device = kwargs.get("device")
        dtype = kwargs.get("dtype")
        if args:
            if isinstance(args[0], torch.dtype):
                dtype = args[0]
            else:
                device = args[0]
        if len(args) >= 2:
            dtype = args[1]
        self.to_calls.append((device, dtype))
        dst_t = self._data.to(dtype=dtype) if dtype is not None else self._data
        if device is not None:
            dev_obj = torch.device(device) if isinstance(device, str) else device
            if getattr(dev_obj, "type", None) == "cpu":
                return dst_t
            return _FakeCudaTensor(
                dst_t,
                dev_idx=0 if dev_obj.index is None else int(dev_obj.index),
                force_noncontig=self._force_noncontig,
            )
        return _FakeCudaTensor(dst_t, dev_idx=self._dev_idx, force_noncontig=self._force_noncontig)

    def contiguous(self) -> _FakeCudaTensor:
        self.contig_calls += 1
        out = _FakeCudaTensor(self._data.contiguous(), dev_idx=self._dev_idx, force_noncontig=False)
        out.contig_calls = self.contig_calls
        out.to_calls = list(self.to_calls)
        return out


def _make_nvfp4_e2m1_ref_bytes(
    n: int,
    k: int,
    *,
    lo_first: bool,
    swizzled: bool,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    nib_idx = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.long)
    even_n = nib_idx[:, 0::2].to(torch.uint8)
    odd_n = nib_idx[:, 1::2].to(torch.uint8)
    packed = (even_n | (odd_n << 4)) if lo_first else ((even_n << 4) | odd_n)

    k_sb_raw = k // 16
    sf_choices = torch.tensor([0.25, 0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
    sf_f32 = sf_choices[torch.randint(0, len(sf_choices), (n, k_sb_raw), generator=gen)]
    sf_fp8 = sf_f32.to(torch.float8_e4m3fn)
    sf_raw_u8 = sf_fp8.view(torch.uint8)
    sf_exact_f32 = sf_fp8.float()

    if swizzled:
        n_pad = ((n + 127) // 128) * 128
        k_sb_pad = ((k_sb_raw + 3) // 4) * 4
        swz_flat = torch.zeros((n_pad * k_sb_pad,), dtype=torch.uint8)
        for r in range(n):
            for kb in range(k_sb_raw):
                off = (
                    ((r // 128) * (k_sb_pad // 4) + (kb // 4)) * 512
                    + (r % 32) * 16
                    + ((r % 128) // 32) * 4
                    + (kb % 4)
                )
                swz_flat[off] = sf_raw_u8[r, kb]
        ws_u8 = swz_flat.reshape(n_pad, k_sb_pad)
    else:
        ws_u8 = sf_raw_u8.contiguous()

    ws2 = torch.tensor([0.75], dtype=torch.float32)
    pqs = torch.linspace(0.5, 1.5, k, dtype=torch.float32)
    ref = lut.index_select(0, nib_idx.reshape(-1)).reshape(n, k) * sf_exact_f32.repeat_interleave(16, dim=1)
    ref = ref * ws2.reshape(()) * pqs.reshape(1, k)
    return packed.contiguous(), ws_u8, ws2, pqs, ref


def test_aux_dtype_sm75_eager_and_deferred_vision(mod: Any = None) -> None:
    """#36: SM75 aux_dtype resolves float16 with saturation on eager and deferred vision, preserving target_dtype=None."""
    m = qf_fast_clip if mod is None else mod

    def _run_suite(target_mod: Any) -> None:
        def _mk_holder(act_dt: int) -> Any:
            info = qf_capi.QFClipInfo()
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.hidden_size = 16
            info.num_layers = 1
            info.act_dtype = act_dt
            return SimpleNamespace(info=info)

        cmm_bf16 = SimpleNamespace(supports_cast=lambda _d, _dt: True)
        cmm_nobf16 = SimpleNamespace(supports_cast=lambda _d, _dt: False)
        cuda0 = torch.device("cuda", 0)
        cpu0 = torch.device("cpu")
        assert target_mod._resolve_aux_target_dtype(cuda0, cmm_bf16, _mk_holder(qf_capi.QF_DTYPE_FP16), torch) == torch.bfloat16  # noqa: SLF001
        assert target_mod._resolve_aux_target_dtype(cuda0, cmm_nobf16, _mk_holder(qf_capi.QF_DTYPE_FP16), torch) == torch.float16  # noqa: SLF001
        assert target_mod._resolve_aux_target_dtype(cpu0, cmm_nobf16, _mk_holder(qf_capi.QF_DTYPE_FP16), torch) == torch.float32  # noqa: SLF001
        assert target_mod._resolve_aux_target_dtype(cuda0, cmm_nobf16, _mk_holder(qf_capi.QF_DTYPE_BF16), torch) == torch.float32  # noqa: SLF001

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            huge_bf16 = torch.tensor([[98304.0, -98304.0, 2.5, -1.25]] * 4, dtype=torch.bfloat16)
            vis_bf16 = torch.tensor([[98304.0, -98304.0, 0.5, 3.0]] * 4, dtype=torch.bfloat16)
            st_p = _write_safetensors(
                root / "sm75_aux.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "text_connector.proj.weight": _tensor_entry(huge_bf16, "BF16"),
                    "visual.proj.weight": _tensor_entry(vis_bf16, "BF16"),
                },
            )
            hdr = target_mod.inspect_clip_checkpoint(str(st_p), type_name="minimax")

            # Eager text_connector with target_dtype=float16 -> finite float16 saturated to +-65504
            _tok, eager_f16 = target_mod._read_small_aux_tensors(  # noqa: SLF001
                str(st_p), hdr, torch, include_text=True, include_vision=False, target_dtype=torch.float16
            )
            tc_w = eager_f16["text_connector.proj.weight"]
            assert tc_w.dtype == torch.float16 and bool(torch.isfinite(tc_w).all())
            assert float(tc_w[0, 0].item()) == 65504.0 and float(tc_w[0, 1].item()) == -65504.0
            assert abs(float(tc_w[0, 2].item()) - 2.5) < 1e-3

            # Omitting target_dtype defaults to bfloat16 (backward compat)
            _tok2, eager_def = target_mod._read_small_aux_tensors(  # noqa: SLF001
                str(st_p), hdr, torch, include_text=True, include_vision=True
            )
            assert eager_def["visual.proj.weight"].dtype == torch.bfloat16
            assert float(eager_def["visual.proj.weight"][0, 0].item()) == 98304.0

            # Compatibility alias _dequant_fp8_aux_to_bf16 remains intact
            fp8_sample = torch.tensor([[1.0, -2.0]], dtype=torch.float32).to(torch.float8_e4m3fn)
            dq_alias = target_mod._dequant_fp8_aux_to_bf16(fp8_sample, torch.tensor(0.5), torch)  # noqa: SLF001
            assert dq_alias.dtype == torch.bfloat16

            # Deferred vision loading propagates aux_dtype=torch.float16
            class _NoopLib:
                def qf_last_error(self) -> bytes:
                    return b""

                def qf_clip_destroy(self, _h: Any) -> None:
                    pass

            class _VisOrigTr(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.visual = torch.nn.Module()
                    self.visual.proj = torch.nn.Linear(4, 4, bias=False, device="meta")

                def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
                    return embeds, embeds

            info = qf_capi.QFClipInfo()
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.hidden_size = 16
            info.num_layers = 1
            info.act_dtype = qf_capi.QF_DTYPE_FP16
            holder = target_mod._FastClipHandleHolder(  # noqa: SLF001
                lib=_NoopLib(), clip_handle=0x9001, info=info, device_id=0, unload_after_encode=False
            )
            te = torch.nn.Module()
            te.transformer = _VisOrigTr()
            fake_clip = SimpleNamespace(
                cond_stage_model=te,
                patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            )
            target_mod._attach_fast_clip_adapters(  # noqa: SLF001
                fake_clip, holder, eager_f16, torch, real_path=str(st_p), hdr_info=hdr, aux_dtype=torch.float16
            )
            assert te.transformer.visual.proj.weight.device.type == "meta"
            te.transformer._ensure_vision_loaded()  # noqa: SLF001
            vw = te.transformer.visual.proj.weight
            assert vw.device.type == "cpu" and vw.dtype == torch.float16
            assert bool(torch.isfinite(vw).all())
            assert float(vw[0, 0].item()) == 65504.0 and float(vw[0, 1].item()) == -65504.0
            holder.close()

    _run_suite(m)


def test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys(mod: Any = None) -> None:
    """#37: FP8, INT8+H256, NVFP4 SWIZZLE_32_4_4, and NVFP4 rowmajor visual.* dequantize cleanly with zero leaked scales."""
    m = qf_fast_clip if mod is None else mod
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        sc_fp8 = torch.tensor(0.05, dtype=torch.float32)
        w_fp8 = (torch.randn((16, 32), dtype=torch.float32) * 0.25).clamp(-448.0 * 0.05, 448.0 * 0.05)
        w_fp8_q = (w_fp8 / sc_fp8).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        ref_fp8 = w_fp8_q.float() * sc_fp8

        h256 = _make_regular_diamond_h256()
        w_i8_orig = torch.randn((16, 256), dtype=torch.float32) * 0.5
        w_i8_rot = w_i8_orig @ h256
        sc_i8 = (w_i8_rot.abs().max(dim=1, keepdim=True).values / 127.0).clamp_min(1e-6)
        w_i8_q = torch.round(w_i8_rot / sc_i8).clamp(-127, 127).to(torch.int8)
        ref_i8 = (w_i8_q.float() * sc_i8) @ h256

        swz_w, swz_ws, swz_ws2, swz_pqs, swz_ref = _make_nvfp4_e2m1_ref_bytes(
            144, 80, lo_first=False, swizzled=True, seed=11
        )
        swz_fp8_w, swz_fp8_ws, swz_fp8_ws2, swz_fp8_pqs, swz_fp8_ref = _make_nvfp4_e2m1_ref_bytes(
            256, 128, lo_first=False, swizzled=True, seed=31
        )
        rm_w, rm_ws, rm_ws2, rm_pqs, rm_ref = _make_nvfp4_e2m1_ref_bytes(
            16, 80, lo_first=True, swizzled=False, seed=23
        )
        w_i8_plain_q = torch.randint(-127, 127, (16, 32), dtype=torch.int8)
        sc_i8_plain = torch.linspace(0.01, 0.16, 16, dtype=torch.float32).reshape(16, 1)
        ref_i8_plain = w_i8_plain_q.float() * sc_i8_plain

        st_p = _write_safetensors(
            root / "quant_vis_aux.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.visual.blocks.0.fp8.weight": _tensor_entry(w_fp8_q, "F8_E4M3"),
                "model.visual.blocks.0.fp8.weight_scale_inv": _tensor_entry(sc_fp8, "F32"),
                "model.visual.blocks.0.fp8.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.visual.blocks.0.i8.weight": _tensor_entry(w_i8_q, "I8"),
                "model.visual.blocks.0.i8.weight_scale": _tensor_entry(sc_i8, "F32"),
                "model.visual.blocks.0.i8.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
                "model.visual.blocks.0.i8_noconv.weight": _tensor_entry(w_i8_plain_q, "I8"),
                "model.visual.blocks.0.i8_noconv.weight_scale": _tensor_entry(sc_i8_plain, "F32"),
                "model.visual.blocks.0.i8_noconv.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": False}
                ),
                "model.visual.blocks.0.nv_swz.weight": _tensor_entry(swz_w, "U8"),
                "model.visual.blocks.0.nv_swz.weight_scale": _tensor_entry(swz_ws, "U8"),
                "model.visual.blocks.0.nv_swz.weight_scale_2": _tensor_entry(swz_ws2, "F32"),
                "model.visual.blocks.0.nv_swz.pre_quant_scale": _tensor_entry(swz_pqs, "F32"),
                "model.visual.blocks.0.nv_swz.comfy_quant": _cq_entry({"format": "nvfp4"}),
                "model.visual.blocks.0.nv_swz_fp8.weight": _tensor_entry(swz_fp8_w, "U8"),
                "model.visual.blocks.0.nv_swz_fp8.weight_scale": _tensor_entry(
                    swz_fp8_ws.view(torch.float8_e4m3fn), "F8_E4M3"
                ),
                "model.visual.blocks.0.nv_swz_fp8.weight_scale_2": _tensor_entry(swz_fp8_ws2, "F32"),
                "model.visual.blocks.0.nv_swz_fp8.pre_quant_scale": _tensor_entry(swz_fp8_pqs, "F32"),
                "model.visual.blocks.0.nv_swz_fp8.comfy_quant": _cq_entry(
                    {
                        "format": "nvfp4",
                        "sf_layout": "swizzle_32_4_4",
                        "convrot": False,
                        "rot_kind": "none",
                        "d1_fused": False,
                    }
                ),
                "model.visual.blocks.0.nv_rm.weight": _tensor_entry(rm_w, "U8"),
                "model.visual.blocks.0.nv_rm.weight_scale": _tensor_entry(rm_ws, "U8"),
                "model.visual.blocks.0.nv_rm.weight_scale_2": _tensor_entry(rm_ws2, "F32"),
                "model.visual.blocks.0.nv_rm.pre_quant_scale": _tensor_entry(rm_pqs, "F32"),
                "model.visual.blocks.0.nv_rm.comfy_quant": _cq_entry(
                    {"format": "nvfp4", "sf_layout": "rowmajor", "lo_first": True}
                ),
                "model.visual.blocks.0.orphan.scale_weight": _tensor_entry(torch.tensor(1.0), "F32"),
            },
        )
        hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
        _tok, aux_sd = m._read_small_aux_tensors(  # noqa: SLF001
            str(st_p), hdr, torch, include_text=False, include_vision=True, target_dtype=torch.bfloat16
        )
        expected_keys = {
            "model.visual.blocks.0.fp8.weight",
            "model.visual.blocks.0.i8.weight",
            "model.visual.blocks.0.i8_noconv.weight",
            "model.visual.blocks.0.nv_swz.weight",
            "model.visual.blocks.0.nv_swz_fp8.weight",
            "model.visual.blocks.0.nv_rm.weight",
        }
        assert set(aux_sd.keys()) == expected_keys, f"Unexpected keys in aux_sd: {sorted(aux_sd.keys())}"
        for k, ref in (
            ("model.visual.blocks.0.fp8.weight", ref_fp8),
            ("model.visual.blocks.0.i8.weight", ref_i8),
            ("model.visual.blocks.0.i8_noconv.weight", ref_i8_plain),
            ("model.visual.blocks.0.nv_swz.weight", swz_ref),
            ("model.visual.blocks.0.nv_swz_fp8.weight", swz_fp8_ref),
            ("model.visual.blocks.0.nv_rm.weight", rm_ref),
        ):
            assert aux_sd[k].dtype == torch.bfloat16
            assert torch.allclose(aux_sd[k].float(), ref, atol=1e-2, rtol=1e-2), f"mismatch on {k}"


def test_unknown_or_ambiguous_visual_quant_fails_closed(mod: Any = None) -> None:
    """#38: Bare U8/I8, unknown format, missing scale, ambiguous NVFP4 scale shape, and NaN FP8 scale all raise RuntimeError."""
    m = qf_fast_clip if mod is None else mod
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cases: list[tuple[str, dict[str, tuple[str, list[int], bytes]]]] = [
            (
                "bare_u8",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("U8", [16, 8], b"\x00" * 128),
                },
            ),
            (
                "bare_i8",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("I8", [16, 16], b"\x00" * 256),
                },
            ),
            (
                "unknown_fmt",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("U8", [16, 8], b"\x00" * 128),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "custom_unknown_fmt"}),
                },
            ),
            (
                "ambiguous_ws_shape",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("U8", [128, 32], b"\x00" * (128 * 32)),
                    "model.visual.proj.weight_scale": ("U8", [128, 5], b"\x38" * (128 * 5)),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                },
            ),
            (
                "missing_ws",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("U8", [16, 8], b"\x00" * 128),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                },
            ),
            (
                "nan_ws",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.visual.proj.weight": ("U8", [16, 16], b"\x00" * (16 * 16)),
                    "model.visual.proj.weight_scale": ("U8", [16, 2], b"\x7f" * (16 * 2)),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4", "sf_layout": "rowmajor"}),
                },
            ),
        ]
        for label, entries in cases:
            st_p = _write_safetensors(root / f"{label}.safetensors", entries)
            hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
            _assert_raises(
                RuntimeError,
                m._read_small_aux_tensors,  # noqa: SLF001
                str(st_p),
                hdr,
                torch,
                include_text=False,
                include_vision=True,
            )


def test_cuda_inference_mode_zero_sync_contiguous_and_truncate(mod: Any = None) -> None:
    """#39: CUDA real-embed inference_mode path uses 1x lookup, 0 torch.equal calls, aligns contiguity/device, truncates causal."""
    m = qf_fast_clip if mod is None else mod

    class _SpyLib:
        def __init__(self) -> None:
            self.encode_calls: list[dict[str, Any]] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.encode_calls.append({
                "flags": int(ep.flags),
                "has_ids": bool(ep.input_ids_host),
                "has_emb": bool(ep.inputs_embeds_dev),
                "emb_ptr": int(ep.inputs_embeds_dev) if ep.inputs_embeds_dev else 0,
            })
            fill = torch.zeros((int(ep.out_hidden_bytes) // 2,), dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    lookup_count = [0]
    table = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16) * 0.125

    class _MockReader:
        def lookup(self, ids_cpu: Any, *, out_dtype: Any, device: Any, torch_mod: Any) -> Any:
            lookup_count[0] += 1
            base = table.index_select(0, ids_cpu.reshape(-1).long()).reshape(
                int(ids_cpu.shape[0]), int(ids_cpu.shape[1]), 16
            ).to(dtype=out_dtype, device=device)
            return base.transpose(1, 2).contiguous().transpose(1, 2)

    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    info.hidden_size = 16
    info.num_layers = 2
    info.act_dtype = qf_capi.QF_DTYPE_BF16

    lib = _SpyLib()
    holder = m._FastClipHandleHolder(lib=lib, clip_handle=0x9002, info=info, device_id=0, unload_after_encode=False)  # noqa: SLF001
    seen_emb: list[Any] = []
    seen_exec_dev: list[Any] = []
    orig_encode = holder.encode

    def _wrap_encode(**kw: Any) -> Any:
        seen_emb.append(kw.get("inputs_embeds_dev"))
        seen_exec_dev.append(kw.get("execution_device"))
        kw["execution_device"] = torch.device("cpu")
        return orig_encode(**kw)

    holder.encode = _wrap_encode

    te = torch.nn.Module()
    te.transformer = torch.nn.Linear(4, 16)
    te.zero_out_masked = True
    te.execution_device = torch.device("cuda", 0)
    fake_clip = SimpleNamespace(
        cond_stage_model=te,
        patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
    )
    m._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001
    proxy = te.transformer
    shim = proxy.get_input_embeddings()
    shim._row_reader = _MockReader()  # noqa: SLF001

    orig_equal = torch.equal
    orig_to = torch.Tensor.to
    orig_contig = torch.Tensor.contiguous
    emb_ptr_box: list[int | None] = [None]
    emb_contig_calls = [0]

    def _forbid_equal(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("torch.equal must not be called on CUDA real-embed direct route")

    def _fake_to(self_t: Any, *args: Any, **kwargs: Any) -> Any:
        dev = kwargs.get("device")
        if args and not isinstance(args[0], torch.dtype):
            dev = args[0]
        if dev is not None:
            dev_obj = torch.device(dev) if isinstance(dev, str) else dev
            if getattr(dev_obj, "type", None) == "cuda":
                dt = kwargs.get("dtype")
                t_out = orig_to(self_t, dtype=dt) if dt is not None else self_t
                return _FakeCudaTensor(t_out, dev_idx=0 if dev_obj.index is None else int(dev_obj.index), force_noncontig=True)
        return orig_to(self_t, *args, **kwargs)

    def _spy_contig(self_t: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            emb_ptr_box[0] is not None
            and int(self_t.data_ptr()) == int(emb_ptr_box[0])
            and not bool(self_t.is_contiguous())
        ):
            emb_contig_calls[0] += 1
        return orig_contig(self_t, *args, **kwargs)

    torch.equal = _forbid_equal  # type: ignore[assignment]
    torch.Tensor.to = _fake_to  # type: ignore[method-assign]
    torch.Tensor.contiguous = _spy_contig  # type: ignore[method-assign]
    try:
        ids_cuda = _FakeCudaTensor(torch.tensor([[1, 2, 3, 4]], dtype=torch.int32), dev_idx=1)
        mask_rp = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
        with torch.inference_mode():
            emb_cuda = shim(ids_cuda, out_dtype=torch.bfloat16)
            assert not emb_cuda.is_contiguous() and not emb_cuda._data.is_contiguous()  # noqa: SLF001
            emb_ptr_box[0] = int(emb_cuda.data_ptr())
            proxy(None, attention_mask=mask_rp, embeds=emb_cuda)
    finally:
        torch.equal = orig_equal  # type: ignore[assignment]
        torch.Tensor.to = orig_to  # type: ignore[method-assign]
        torch.Tensor.contiguous = orig_contig  # type: ignore[method-assign]
        holder.close()

    assert lookup_count[0] == 1, f"expected 1x lookup, got {lookup_count[0]}"
    assert len(lib.encode_calls) == 1
    assert lib.encode_calls[0]["has_emb"] is True and lib.encode_calls[0]["has_ids"] is False
    assert (lib.encode_calls[0]["flags"] & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) != 0
    assert seen_emb[0] is emb_cuda
    assert seen_exec_dev[0] == torch.device("cuda", 0)
    assert emb_cuda.to_calls == [(torch.device("cpu"), torch.bfloat16)]
    assert emb_contig_calls[0] == 1, f"expected L907 .contiguous() on non-contig embeds, got {emb_contig_calls[0]}"
    assert lib.encode_calls[0]["emb_ptr"] != emb_ptr_box[0], "L907 did not materialize a contiguous buffer"


def test_cpu_ref_clone_inplace_edit_tls_and_property_bridge(mod: Any = None) -> None:
    """#40: CPU cpu_ref.clone() detects inference_mode in-place edit, TLS isolates concurrent threads, @property works, I8 no-convrot exact."""
    m = qf_fast_clip if mod is None else mod

    class _SpyLib:
        def __init__(self) -> None:
            self.encode_calls: list[dict[str, Any]] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.encode_calls.append({"has_ids": bool(ep.input_ids_host), "has_emb": bool(ep.inputs_embeds_dev)})
            fill = torch.zeros((int(ep.out_hidden_bytes) // 2,), dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w_i8 = torch.tensor([[1, -2, 3, -4], [5, -6, 7, -8], [9, -10, 11, -12]], dtype=torch.int8)
        sc_f32 = torch.tensor([[0.125], [0.25], [0.5]], dtype=torch.float32)
        st_p = _write_safetensors(
            root / "i8_embed_noconv.safetensors",
            {
                "model.embed_tokens.weight": _tensor_entry(w_i8, "I8"),
                "model.embed_tokens.weight_scale": _tensor_entry(sc_f32, "F32"),
                "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
            },
        )
        hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
        reader = m._HostEmbedRowReader(  # noqa: SLF001
            real_path=str(st_p),
            hdr_info=hdr,
            embed_prefix="model.embed_tokens",
            scale_by_sqrt_h=False,
            torch_mod=torch,
        )
        got_i8 = reader.lookup(torch.tensor([[0, 2]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        exp_i8 = w_i8[[0, 2]].float() * sc_f32[[0, 2]]
        assert float((got_i8[0] - exp_i8).abs().max().item()) < 1e-6

        lookup_calls = [0]
        orig_lookup = reader.lookup

        def _counting_lookup(*a: Any, **kw: Any) -> Any:
            lookup_calls[0] += 1
            return orig_lookup(*a, **kw)

        reader.lookup = _counting_lookup

        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 4
        info.num_layers = 1
        info.act_dtype = qf_capi.QF_DTYPE_BF16
        lib = _SpyLib()
        holder = m._FastClipHandleHolder(lib=lib, clip_handle=0x9003, info=info, device_id=0, unload_after_encode=False)  # noqa: SLF001
        te = torch.nn.Module()
        te.transformer = torch.nn.Linear(4, 4)
        fake_clip = SimpleNamespace(
            cond_stage_model=te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        m._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001
        proxy = te.transformer
        shim = proxy.get_input_embeddings()
        shim._row_reader = reader  # noqa: SLF001

        ids = torch.tensor([[0, 1]], dtype=torch.int32)
        mask = torch.ones((1, 2), dtype=torch.int32)

        # Unmodified under inference_mode uses cpu_ref -> 1 lookup, ids_host path
        lookup_calls[0] = 0
        with torch.inference_mode():
            e_clean = shim(ids, out_dtype=torch.float32)
            proxy(None, attention_mask=mask, embeds=e_clean)
        assert lookup_calls[0] == 1 and lib.encode_calls[-1]["has_ids"] is True

        # In-place edit under inference_mode detected via deep-copied cpu_ref -> 1 lookup, emb_dev path
        lookup_calls[0] = 0
        with torch.inference_mode():
            e_edit = shim(ids, out_dtype=torch.float32)
            e_edit[:, 0, :] = 2.0
            proxy(None, attention_mask=mask, embeds=e_edit)
        assert lookup_calls[0] == 1, f"expected 1 lookup with cpu_ref, got {lookup_calls[0]}"
        assert lib.encode_calls[-1]["has_emb"] is True, "in-place edit under inference_mode was missed!"

        # Version-counter-preserving .data in-place edit under inference_mode MUST be caught by cpu_ref.clone() (kills M11 shallow ref)
        lookup_calls[0] = 0
        with torch.inference_mode():
            e_edit_raw = shim(ids, out_dtype=torch.float32)
            e_edit_raw.data[:, 0, :] = 2.0
            proxy(None, attention_mask=mask, embeds=e_edit_raw)
        assert lookup_calls[0] == 1, f"expected 1 lookup with cpu_ref, got {lookup_calls[0]}"
        assert lib.encode_calls[-1]["has_emb"] is True, "version-preserving .data edit under inference_mode was missed!"

        # @property bridge read/write compatibility
        shim._alloc_records = []  # noqa: SLF001
        assert shim._alloc_records == []  # noqa: SLF001

        # Thread-local isolation across 2 concurrent threads
        barrier = threading.Barrier(2)
        seen: dict[str, int] = {}
        errs: list[BaseException] = []

        def _worker(name: str, tid_val: int) -> None:
            try:
                shim(torch.tensor([[tid_val, 0]], dtype=torch.int32), out_dtype=torch.float32)
                barrier.wait()
                recs = shim._alloc_records  # noqa: SLF001
                seen[name] = len(recs)
                assert len(recs) == 1 and int(recs[0].ids[0, 0].item()) == tid_val
                if name == "t1":
                    shim._alloc_records = []  # noqa: SLF001
                barrier.wait()
                if name == "t2":
                    assert len(shim._alloc_records) == 1  # noqa: SLF001
                    shim._alloc_records = []  # noqa: SLF001
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        t1 = threading.Thread(target=_worker, args=("t1", 1))
        t2 = threading.Thread(target=_worker, args=("t2", 2))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not errs, errs
        assert seen == {"t1": 1, "t2": 1}
        holder.close()


def test_cuda_emb_dev_bidirectional_truncate_failsafe(mod: Any = None) -> None:
    """#41: Bidirectional (UMT5), derived batch, and left-pad disable TRUNCATE_RIGHT_PAD; bad CUDA shapes raise ValueError."""
    m = qf_fast_clip if mod is None else mod

    class _SpyLib:
        def __init__(self) -> None:
            self.encode_calls: list[dict[str, Any]] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.encode_calls.append({"flags": int(ep.flags)})
            fill = torch.zeros((int(ep.out_hidden_bytes) // 2,), dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    class _DummyReader:
        def lookup(self, ids_cpu: Any, *, out_dtype: Any, device: Any, torch_mod: Any) -> Any:
            return torch_mod.ones((int(ids_cpu.shape[0]), int(ids_cpu.shape[1]), 16), dtype=out_dtype, device=device)

    def _run_case(arch: int, make_embeds: Any, mask: Any, embeds_info: Any = ()) -> int:
        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = arch
        info.hidden_size = 16
        info.num_layers = 1
        info.act_dtype = qf_capi.QF_DTYPE_BF16
        lib = _SpyLib()
        holder = m._FastClipHandleHolder(lib=lib, clip_handle=0x9004, info=info, device_id=0, unload_after_encode=False)  # noqa: SLF001
        orig_encode = holder.encode

        def _wrap(**kw: Any) -> Any:
            if kw.get("inputs_embeds_dev") is not None:
                kw["inputs_embeds_dev"] = kw["inputs_embeds_dev"]._data
            kw["execution_device"] = torch.device("cpu")
            return orig_encode(**kw)

        holder.encode = _wrap
        te = torch.nn.Module()
        te.transformer = torch.nn.Linear(4, 16)
        te.zero_out_masked = True
        fake_clip = SimpleNamespace(
            cond_stage_model=te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        m._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001
        proxy = te.transformer
        shim = proxy.get_input_embeddings()
        shim._row_reader = _DummyReader()  # noqa: SLF001

        orig_to = torch.Tensor.to

        def _fake_to(self_t: Any, *args: Any, **kwargs: Any) -> Any:
            dev = kwargs.get("device")
            if args and not isinstance(args[0], torch.dtype):
                dev = args[0]
            if dev is not None:
                dev_obj = torch.device(dev) if isinstance(dev, str) else dev
                if getattr(dev_obj, "type", None) == "cuda":
                    return _FakeCudaTensor(self_t, dev_idx=0)
            return orig_to(self_t, *args, **kwargs)

        torch.Tensor.to = _fake_to  # type: ignore[method-assign]
        try:
            emb = make_embeds(shim)
            proxy(None, attention_mask=mask, embeds=emb, embeds_info=embeds_info)
            return lib.encode_calls[-1]["flags"]
        finally:
            torch.Tensor.to = orig_to  # type: ignore[method-assign]
            holder.close()

    ids_c = _FakeCudaTensor(torch.tensor([[1, 2, 3, 4]], dtype=torch.int32))
    mask_rp = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
    mask_lp = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)

    flags_umt5 = _run_case(qf_capi.QF_CLIP_ARCH_UMT5, lambda s: s(ids_c, out_dtype=torch.bfloat16), mask_rp)
    assert (flags_umt5 & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) == 0

    flags_derived = _run_case(
        qf_capi.QF_CLIP_ARCH_QWEN3,
        lambda s: _FakeCudaTensor(torch.cat([s(ids_c, out_dtype=torch.bfloat16)._data, s(ids_c, out_dtype=torch.bfloat16)._data], dim=0)),
        torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.int32),
    )
    assert (flags_derived & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) == 0

    flags_lp = _run_case(qf_capi.QF_CLIP_ARCH_QWEN3, lambda s: s(ids_c, out_dtype=torch.bfloat16), mask_lp)
    assert (flags_lp & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) == 0

    # has_images with strictly valid right-padded mask enables B==1 VLM truncation; non-image embeds_info disables it
    flags_img = _run_case(
        qf_capi.QF_CLIP_ARCH_QWEN3,
        lambda s: (s(ids_c, out_dtype=torch.bfloat16), _FakeCudaTensor(torch.zeros((1, 9, 16), dtype=torch.bfloat16)))[1],
        torch.ones((1, 9), dtype=torch.int32),
        embeds_info=[{"type": "image"}],
    )
    assert (flags_img & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) != 0

    flags_info = _run_case(
        qf_capi.QF_CLIP_ARCH_QWEN3,
        lambda s: (s(ids_c, out_dtype=torch.bfloat16), _FakeCudaTensor(torch.zeros((1, 9, 16), dtype=torch.bfloat16)))[1],
        torch.ones((1, 9), dtype=torch.int32),
        embeds_info=[{"type": "custom"}],
    )
    assert (flags_info & qf_capi.QF_CLIP_FLAG_TRUNCATE_RIGHT_PAD) == 0

    # Bad ndim, hidden mismatch, B==0, S==0, and unrecognized shape raise ValueError
    for bad_shape in ((1, 16), (1, 4, 8), (0, 4, 16), (1, 0, 16), (1, 9, 16)):
        _assert_raises(
            ValueError,
            _run_case,
            qf_capi.QF_CLIP_ARCH_QWEN3,
            lambda s, sh=bad_shape: (s(ids_c, out_dtype=torch.bfloat16), _FakeCudaTensor(torch.zeros(sh, dtype=torch.bfloat16)))[1],
            mask_rp,
        )


def test_header_split_embed_fmt_and_neutral_fallback_log() -> None:
    """#42: Header probe splits embed_quant_format vs linear_quant_formats; fallback log is neutral (no 'SM120+')."""
    import logging  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)
        st_p = _write_safetensors(
            root / "split_fmt.safetensors",
            {
                "model.embed_tokens.weight": ("I8", [4, 4], b"\x00" * 16),
                "model.embed_tokens.comfy_quant": _cq_entry({"format": "int8_tensorwise"}),
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
            },
        )
        hdr = qf_fast_clip.inspect_clip_checkpoint(str(st_p), type_name="minimax")
        assert hdr["embed_quant_format"] == "int8_tensorwise"
        assert hdr["linear_quant_formats"] == ["nvfp4"]
        assert set(hdr["quant_formats"]) == {"int8_tensorwise", "nvfp4"}

        # Embed-only nvfp4 (linear_quant_formats == []) must NOT trigger emulated NVFP4 fallback
        st_emb_only = _write_safetensors(
            root / "emb_only_nv.safetensors",
            {
                "model.embed_tokens.weight": ("U8", [4, 2], b"\x00" * 8),
                "model.embed_tokens.comfy_quant": _cq_entry({"format": "nvfp4"}),
                "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
            },
        )
        hdr_emb_only = qf_fast_clip.inspect_clip_checkpoint(str(st_emb_only), type_name="minimax")
        assert hdr_emb_only["embed_quant_format"] == "nvfp4"
        assert hdr_emb_only["linear_quant_formats"] == []

        class _UnsupLib:
            def qf_last_error(self) -> bytes:
                return b"QF:TE_FMT_UNSUP: unsupported"

            def qf_clip_probe(self, *_a: Any) -> int:
                return qf_capi.QF_ERR_UNSUPPORTED

            def qf_clip_create(self, *_a: Any) -> int:
                return qf_capi.QF_ERR_UNSUPPORTED

            def qf_clip_destroy(self, *_a: Any) -> None:
                pass

            def qf_clip_get_info(self, *_a: Any) -> int:
                return 0

            def qf_clip_encode(self, *_a: Any) -> int:
                return 0

            def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                return 0

            def qf_clip_unload_vram(self, *_a: Any) -> int:
                return 0

            def qf_clip_resident_vram_bytes(self, *_a: Any) -> int:
                return 0

            def qf_clip_get_stats(self, *_a: Any) -> int:
                return 0

        fb_calls: list[dict[str, Any]] = []

        def _fake_stock(**kw: Any) -> Any:
            fb_calls.append(kw)
            return SimpleNamespace(tag="stock_fallback")

        _assert_raises(
            RuntimeError,
            qf_fast_clip.QuantFuncFastCLIP().load_clip,
            "emb_only_nv.safetensors",
            type="minimax",
            _folder_paths=fp,
            _lib=_UnsupLib(),
            _comfy_load_clip=_fake_stock,
        )
        assert fb_calls == []

        records: list[str] = []

        class _CapHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record.getMessage())

        cap = _CapHandler()
        logger = qf_fast_clip._LOG  # noqa: SLF001
        old_lvl = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(cap)
        try:
            (res,) = qf_fast_clip.QuantFuncFastCLIP().load_clip(
                "split_fmt.safetensors",
                type="minimax",
                _folder_paths=fp,
                _lib=_UnsupLib(),
                _comfy_load_clip=_fake_stock,
            )
            assert res.tag == "stock_fallback" and len(fb_calls) == 1
        finally:
            logger.removeHandler(cap)
            logger.setLevel(old_lvl)

        joined = "\n".join(records)
        assert "falling back to ComfyUI emulated execution" in joined
        assert "SM120+" not in joined

        # _quantization_metadata split: single embed format & mixed embed formats
        st_qmeta_single = _write_safetensors(
            root / "qmeta_single.safetensors",
            {
                "model.embed_tokens.weight": ("I8", [4, 4], b"\x00" * 16),
                "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
            },
            metadata={
                "_quantization_metadata": json.dumps(
                    {
                        "layers": {
                            "model.embed_tokens.weight": {"format": "int8_tensorwise"},
                            "model.layers.0.self_attn.q_proj": {"format": "nvfp4"},
                        }
                    }
                )
            },
        )
        hdr_qm_single = qf_fast_clip.inspect_clip_checkpoint(str(st_qmeta_single), type_name="minimax")
        assert hdr_qm_single["embed_quant_format"] == "int8_tensorwise"
        assert hdr_qm_single["linear_quant_formats"] == ["nvfp4"]

        st_qmeta_mixed = _write_safetensors(
            root / "qmeta_mixed.safetensors",
            {
                "model.embed_tokens.weight": ("I8", [4, 4], b"\x00" * 16),
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [4, 4], b"\x00" * 16),
            },
            metadata={
                "_quantization_metadata": json.dumps(
                    {
                        "layers": {
                            "model.embed_tokens.weight": {"format": "int8_tensorwise"},
                            "language_model.model.embed_tokens": {"format": "nvfp4"},
                            "model.layers.0.self_attn.q_proj": {"format": "float8_e4m3fn"},
                        }
                    }
                )
            },
        )
        hdr_qm_mixed = qf_fast_clip.inspect_clip_checkpoint(str(st_qmeta_mixed), type_name="minimax")
        assert hdr_qm_mixed["embed_quant_format"] == "mixed"
        assert hdr_qm_mixed["linear_quant_formats"] == ["float8_e4m3fn"]
        assert set(hdr_qm_mixed["quant_formats"]) == {"int8_tensorwise", "nvfp4", "float8_e4m3fn"}

        # Direct _find_embed_prefix test with real safetensors key "language_model.model.embed_tokens.weight"
        st_lm_embed = _write_safetensors(
            root / "lm_embed_tokens.safetensors",
            {
                "language_model.model.embed_tokens.weight": ("BF16", [4, 4], b"\x00" * 32),
                "language_model.model.layers.0.self_attn.q_proj.weight": ("BF16", [4, 4], b"\x00" * 32),
            },
        )
        hdr_lm_parsed = qf_fast_clip.inspect_clip_checkpoint(str(st_lm_embed), type_name="minimax")
        assert qf_fast_clip._find_embed_prefix(hdr_lm_parsed["tensors"]) == "language_model.model.embed_tokens"  # noqa: SLF001
        assert qf_fast_clip._find_embed_prefix({"language_model.model.embed_tokens.weight": {}}) == "language_model.model.embed_tokens"  # noqa: SLF001


def test_aux_quant_full_matrix_and_companion_limits(mod: Any = None) -> None:
    """#46: Full positive/negative matrix for INT8/NVFP4/FP8 aux, zero-sized FP8 scale, and _read_opt_companion limits."""
    m = qf_fast_clip if mod is None else mod

    # FP8 zero-sized scale must raise RuntimeError (never ZeroDivisionError)
    w_fp8_4x4 = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    for bad_sc_shape in ((0, 2), (2, 0), (0,)):
        _assert_raises(
            RuntimeError,
            m._dequant_fp8_aux_to_dtype,  # noqa: SLF001
            w_fp8_4x4,
            torch.zeros(bad_sc_shape, dtype=torch.float32),
            torch,
            torch.bfloat16,
        )

    # Direct _dequant_int8_aux_to_dtype negative checks
    w_i8_4 = torch.zeros((4, 4), dtype=torch.int8)
    _assert_raises(RuntimeError, m._dequant_int8_aux_to_dtype, w_i8_4, None, {}, torch, torch.bfloat16, "k")  # noqa: SLF001
    _assert_raises(
        RuntimeError,
        m._dequant_int8_aux_to_dtype,  # noqa: SLF001
        w_i8_4,
        torch.tensor([[float("nan")]] * 4, dtype=torch.float32),
        {},
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_int8_aux_to_dtype,  # noqa: SLF001
        w_i8_4,
        torch.tensor([[float("inf")]] * 4, dtype=torch.float32),
        {},
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_int8_aux_to_dtype,  # noqa: SLF001
        w_i8_4,
        torch.ones((1, 3), dtype=torch.float32),
        {},
        torch,
        torch.bfloat16,
        "k",
    )
    for bad_gs in (True, 256.0, 128, 192, "256"):
        _assert_raises(
            RuntimeError,
            m._dequant_int8_aux_to_dtype,  # noqa: SLF001
            w_i8_4,
            torch.ones((4, 1), dtype=torch.float32),
            {"convrot": True, "convrot_groupsize": bad_gs},
            torch,
            torch.bfloat16,
            "k",
        )

    # Direct _dequant_nvfp4_aux_to_dtype negative checks
    w_nv = torch.zeros((16, 8), dtype=torch.uint8)
    ws_rm = torch.full((16, 1), 0x38, dtype=torch.uint8)
    cq_rm = {"sf_layout": "rowmajor"}
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        torch.zeros((1, 16, 8), dtype=torch.uint8),
        ws_rm,
        None,
        None,
        cq_rm,
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        torch.zeros((16, 3), dtype=torch.uint8),
        torch.full((16, 1), 0x38, dtype=torch.uint8),
        None,
        None,
        cq_rm,
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        w_nv,
        torch.full((16,), 0x38, dtype=torch.uint8),
        None,
        None,
        cq_rm,
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        w_nv,
        torch.ones((16, 1), dtype=torch.float32),
        None,
        None,
        cq_rm,
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        w_nv,
        ws_rm,
        None,
        None,
        {"sf_layout": "swizzle_32_4_4"},
        torch,
        torch.bfloat16,
        "k",
    )
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        w_nv,
        ws_rm,
        None,
        None,
        {"sf_layout": "bad_layout"},
        torch,
        torch.bfloat16,
        "k",
    )
    for bad_cq in (
        {"sf_layout": 123},
        {"sf_layout": "swizzle_32_4_4", "rowmajor_sf": True},
        {"sf_layout": "rowmajor", "rowmajor_sf": False},
        {"sf_layout": "rowmajor", "rowmajor_sf": "yes"},
        {"sf_layout": "rowmajor", "convrot": True},
        {"sf_layout": "rowmajor", "convrot": "false"},
        {"sf_layout": "rowmajor", "rot_kind": "H256_REGULAR_CS_SMOOTH"},
        {"sf_layout": "rowmajor", "d1_fused": True},
        {"sf_layout": "rowmajor", "d1_fused": 1},
    ):
        _assert_raises(
            RuntimeError,
            m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
            w_nv,
            ws_rm,
            None,
            None,
            bad_cq,
            torch,
            torch.bfloat16,
            "k",
        )
    # Negative FP8 NaN (0xFF)
    _assert_raises(
        RuntimeError,
        m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
        w_nv,
        torch.full((16, 1), 0xFF, dtype=torch.uint8),
        None,
        None,
        cq_rm,
        torch,
        torch.bfloat16,
        "k",
    )
    # Bad ws2 & pqs (non-finite / mismatched shape)
    for bad_ws2 in (torch.tensor([float("inf")], dtype=torch.float32), torch.ones((2, 2), dtype=torch.float32)):
        _assert_raises(
            RuntimeError,
            m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
            w_nv,
            ws_rm,
            bad_ws2,
            None,
            cq_rm,
            torch,
            torch.bfloat16,
            "k",
        )
    for bad_pqs in (torch.tensor([float("nan")], dtype=torch.float32), torch.ones((1, 3), dtype=torch.float32)):
        _assert_raises(
            RuntimeError,
            m._dequant_nvfp4_aux_to_dtype,  # noqa: SLF001
            w_nv,
            ws_rm,
            None,
            bad_pqs,
            cq_rm,
            torch,
            torch.bfloat16,
            "k",
        )

    # Header-level dtype spoofing & mismatched declared dtype negatives
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        spoof_cases = [
            (
                "fp8_spoof_u8",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("U8", [4, 4], b"\x00" * 16),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                },
            ),
            (
                "fp8_spoof_i8",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("I8", [4, 4], b"\x00" * 16),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "float8_e5m2"}),
                },
            ),
            (
                "i8_bad_dtype",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("F16", [4, 4], b"\x00" * 32),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "int8_tensorwise"}),
                },
            ),
            (
                "nvfp4_bad_dtype",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("F16", [4, 8], b"\x00" * 64),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                },
            ),
        ]
        for label, entries in spoof_cases:
            st_p = _write_safetensors(root / f"{label}.safetensors", entries)
            hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
            _assert_raises(
                RuntimeError,
                m._read_small_aux_tensors,  # noqa: SLF001
                str(st_p),
                hdr,
                torch,
                include_text=False,
                include_vision=True,
            )

        # _read_opt_companion out-of-bounds fail-closed (FP8 scale, NVFP4 weight_scale_2, NVFP4 pre_quant_scale)
        orig_limits = m._clip_limits  # noqa: SLF001
        limit_cases = [
            (
                "limit_fp8_scale",
                2,
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("F8_E4M3", [1, 2], b"\x00" * 2),
                    "model.visual.proj.weight_scale": ("F32", [1], b"\x00\x00\x80\x3f"),
                },
            ),
            (
                "limit_nvfp4_ws2",
                8,
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("U8", [1, 8], b"\x00" * 8),
                    "model.visual.proj.weight_scale": ("U8", [1, 1], b"\x38"),
                    "model.visual.proj.weight_scale_2": ("F32", [4], b"\x00" * 16),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4", "sf_layout": "rowmajor"}),
                },
            ),
            (
                "limit_nvfp4_pqs",
                8,
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "model.visual.proj.weight": ("U8", [1, 8], b"\x00" * 8),
                    "model.visual.proj.weight_scale": ("U8", [1, 1], b"\x38"),
                    "model.visual.proj.pre_quant_scale": ("F32", [1, 16], b"\x00" * 64),
                    "model.visual.proj.comfy_quant": _cq_entry({"format": "nvfp4", "sf_layout": "rowmajor"}),
                },
            ),
        ]
        for label, max_bytes, entries in limit_cases:
            st_p = _write_safetensors(root / f"{label}.safetensors", entries)
            hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
            base_lim = orig_limits()
            m._clip_limits = lambda b=base_lim, mb=max_bytes: SimpleNamespace(**{**vars(b), "max_aux_tensor_bytes": mb})  # noqa: SLF001
            try:
                _assert_raises(
                    RuntimeError,
                    m._read_small_aux_tensors,  # noqa: SLF001
                    str(st_p),
                    hdr,
                    torch,
                    include_text=False,
                    include_vision=True,
                )
            finally:
                m._clip_limits = orig_limits  # noqa: SLF001


def test_build_native_fast_clip_sm75_meta_sd_alignment(mod: Any = None) -> None:
    """#47: _build_native_fast_clip aligns SM75 float16 meta_sd BF16/FP8 aux dtypes and clamp_to_fp32 coordination."""
    import comfy.model_management as cmm  # noqa: PLC0415
    import comfy.sd as csd  # noqa: PLC0415

    m = qf_fast_clip if mod is None else mod

    class _NoopLib:
        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

    def _run_build(act_dt: int) -> tuple[dict[str, Any], dict[str, Any], Any]:
        with tempfile.TemporaryDirectory() as tmp:
            st_p = _write_safetensors(
                Path(tmp) / "sm75_meta.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                    "text_connector.proj.weight": _tensor_entry(
                        torch.tensor([[98304.0, -98304.0, 2.5, -1.25]] * 4, dtype=torch.bfloat16), "BF16"
                    ),
                    "model.visual.proj.weight": _tensor_entry(
                        torch.ones((4, 4), dtype=torch.float32).to(torch.float8_e4m3fn), "F8_E4M3"
                    ),
                },
            )
            hdr = m.inspect_clip_checkpoint(str(st_p), type_name="minimax")
            info = qf_capi.QFClipInfo()
            info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
            info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
            info.hidden_size = 4
            info.num_layers = 1
            info.act_dtype = act_dt
            holder = m._FastClipHandleHolder(  # noqa: SLF001
                lib=_NoopLib(), clip_handle=0x9005, info=info, device_id=0, unload_after_encode=True
            )
            captured: dict[str, Any] = {}
            orig_supports_cast = cmm.supports_cast
            orig_load_te = csd.load_text_encoder_state_dicts
            orig_load_gpu = cmm.load_models_gpu
            orig_cuda_avail = torch.cuda.is_available

            def _fake_load_te(
                *,
                state_dicts: Any,
                embedding_directory: Any,
                clip_type: Any,
                model_options: Any,
                disable_dynamic: Any,
                tokenizer_data: Any,
            ) -> Any:
                del embedding_directory, clip_type, disable_dynamic, tokenizer_data
                captured["meta_sd"] = state_dicts[0]
                captured["model_options"] = model_options
                te = torch.nn.Module()
                te.transformer = torch.nn.Linear(4, 4, bias=False, device="meta")
                te.text_connector = torch.nn.Module()
                te.text_connector.proj = torch.nn.Linear(4, 4, bias=False, device="meta")
                return SimpleNamespace(
                    cond_stage_model=te,
                    patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
                )

            cmm.supports_cast = lambda _d, _dt: False  # type: ignore[assignment]
            cmm.load_models_gpu = lambda _p: None  # type: ignore[assignment]
            csd.load_text_encoder_state_dicts = _fake_load_te  # type: ignore[assignment]
            torch.cuda.is_available = lambda: True  # type: ignore[assignment]
            try:
                clip = m._build_native_fast_clip(  # noqa: SLF001
                    real_path=str(st_p),
                    hdr_info=hdr,
                    holder=holder,
                    embedding_directory=None,
                    device_id=0,
                )
                return captured["meta_sd"], captured["model_options"], clip.cond_stage_model.text_connector.proj.weight
            finally:
                cmm.supports_cast = orig_supports_cast  # type: ignore[assignment]
                cmm.load_models_gpu = orig_load_gpu  # type: ignore[assignment]
                csd.load_text_encoder_state_dicts = orig_load_te  # type: ignore[assignment]
                torch.cuda.is_available = orig_cuda_avail  # type: ignore[assignment]
                holder.close()

    meta_fp16, opts_fp16, tc_w_fp16 = _run_build(qf_capi.QF_DTYPE_FP16)
    assert opts_fp16["dtype"] == torch.float16
    assert meta_fp16["text_connector.proj.weight"].dtype == torch.float16
    assert meta_fp16["model.visual.proj.weight"].dtype == torch.float16
    assert meta_fp16["model.layers.0.input_layernorm.weight"].dtype == torch.bfloat16
    assert tc_w_fp16.dtype == torch.float16 and bool(torch.isfinite(tc_w_fp16).all())
    assert float(tc_w_fp16[0, 0].item()) == 65504.0 and float(tc_w_fp16[0, 1].item()) == -65504.0

    meta_fp32, opts_fp32, tc_w_fp32 = _run_build(qf_capi.QF_DTYPE_BF16)
    assert opts_fp32["dtype"] == torch.float32
    assert meta_fp32["text_connector.proj.weight"].dtype == torch.float32
    assert meta_fp32["model.visual.proj.weight"].dtype == torch.float32
    assert meta_fp32["model.layers.0.input_layernorm.weight"].dtype == torch.float32
    assert tc_w_fp32.dtype == torch.float32


def test_proxy_pre_encode_exception_clears_tls_records(mod: Any = None) -> None:
    """#48: Exceptions before L2408 (build_image_inputs / Flux3 cumsum) clear TLS _alloc_records without poisoning next call."""
    m = qf_fast_clip if mod is None else mod

    class _SpyLib:
        def __init__(self) -> None:
            self.encode_calls: list[dict[str, Any]] = []

        def qf_last_error(self) -> bytes:
            return b""

        def qf_clip_destroy(self, _h: Any) -> None:
            pass

        def qf_clip_encode(self, _h: Any, ep_ptr: Any) -> int:
            ep = ep_ptr._obj
            self.encode_calls.append({"has_ids": bool(ep.input_ids_host), "has_emb": bool(ep.inputs_embeds_dev)})
            fill = torch.zeros((int(ep.out_hidden_bytes) // 2,), dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
            return qf_capi.QF_OK

    class _BoomImgTr(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def build_image_inputs(self, _embeds: Any, _info: Any) -> Any:
            raise RuntimeError("boom_img_inputs")

        def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
            return embeds, embeds

    class Flux3Qwen3VL(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> tuple[Any, Any]:
            return embeds, embeds

    class _BoomMask:
        def cumsum(self, _dim: int) -> Any:
            raise RuntimeError("boom_cumsum")

    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
    info.hidden_size = 4
    info.num_layers = 1
    info.act_dtype = qf_capi.QF_DTYPE_BF16

    for wrapped_tr, call_fn, expected_msg in (
        (
            _BoomImgTr(),
            lambda proxy, emb: proxy(None, embeds=emb, embeds_info=[{"type": "image"}]),
            "boom_img_inputs",
        ),
        (
            Flux3Qwen3VL(),
            lambda proxy, emb: proxy(None, attention_mask=_BoomMask(), embeds=emb),
            "boom_cumsum",
        ),
    ):
        lib = _SpyLib()
        holder = m._FastClipHandleHolder(lib=lib, clip_handle=0x9006, info=info, device_id=0, unload_after_encode=False)  # noqa: SLF001
        te = torch.nn.Module()
        te.transformer = wrapped_tr
        fake_clip = SimpleNamespace(
            cond_stage_model=te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        m._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001
        proxy = te.transformer
        shim = proxy.get_input_embeddings()
        try:
            emb = shim(torch.tensor([[1, 2]], dtype=torch.int32), out_dtype=torch.float32)
            assert len(shim._alloc_records) == 1  # noqa: SLF001
            err_txt = _assert_raises(RuntimeError, call_fn, proxy, emb)
            assert expected_msg in err_txt
            assert shim._alloc_records == [], f"TLS _alloc_records leaked after {expected_msg}"  # noqa: SLF001
            proxy(torch.tensor([[3, 4]], dtype=torch.int32))
            assert len(lib.encode_calls) == 1 and lib.encode_calls[0]["has_ids"] is True
        finally:
            holder.close()


def test_mutation_m11_and_m12_guards() -> None:
    """#44 (M11) & #45 (M12): Mutating clone, CUDA zero-sync, UMT5 truncate, _alloc_records bridge, aux_dtype, nvfp4, or skip_keys MUST go RED."""
    # M11 mutations
    def _mut_shallow_cpu_ref(src: str) -> str:
        t = "cpu_ref = out.clone()"
        assert t in src
        return src.replace(t, "cpu_ref = out", 1)

    def _mut_disable_cuda_direct(src: str) -> str:
        t = 'if bool(getattr(embeds, "is_cuda", False)) and all_recs_real:'
        assert t in src
        return src.replace(t, "if False:", 1)

    def _mut_drop_umt5_trunc_guard(src: str) -> str:
        t = "is_causal_arch = int(self._holder.info.arch) != _qf_capi.QF_CLIP_ARCH_UMT5"
        assert t in src
        return src.replace(t, "is_causal_arch = True", 1)

    def _mut_drop_alloc_records_prop(src: str) -> str:
        t = (
            "        @property\n"
            "        def _alloc_records(self) -> list[Any]:\n"
            "            return self._tls_records()\n\n"
            "        @_alloc_records.setter\n"
            "        def _alloc_records(self, value: list[Any]) -> None:\n"
            "            self._tls.alloc_records = value"
        )
        assert t in src
        return src.replace(
            t,
            "        def _alloc_records_removed(self) -> list[Any]:\n"
            "            return self._tls_records()",
            1,
        )

    def _mut_drop_encode_contiguous(src: str) -> str:
        t = "emb_dev = inputs_embeds_dev.to(device=run_dev, dtype=act_dt).contiguous()"
        assert t in src
        return src.replace(t, "emb_dev = inputs_embeds_dev.to(device=run_dev, dtype=act_dt)", 1)

    _assert_raises(AssertionError, test_cpu_ref_clone_inplace_edit_tls_and_property_bridge, _load_mutated_fast_clip(_mut_shallow_cpu_ref))
    _assert_raises(AssertionError, test_cuda_inference_mode_zero_sync_contiguous_and_truncate, _load_mutated_fast_clip(_mut_disable_cuda_direct))
    _assert_raises(AssertionError, test_cuda_inference_mode_zero_sync_contiguous_and_truncate, _load_mutated_fast_clip(_mut_drop_encode_contiguous))
    _assert_raises(AssertionError, test_cuda_emb_dev_bidirectional_truncate_failsafe, _load_mutated_fast_clip(_mut_drop_umt5_trunc_guard))
    _assert_raises(AttributeError, test_cpu_ref_clone_inplace_edit_tls_and_property_bridge, _load_mutated_fast_clip(_mut_drop_alloc_records_prop))

    # M12 mutations
    def _mut_hardcode_aux_bf16(src: str) -> str:
        t = "eff_dtype = target_dtype if target_dtype is not None else torch_mod.bfloat16"
        assert t in src
        return src.replace(t, "eff_dtype = torch_mod.bfloat16", 1)

    def _mut_drop_visual_nvfp4(src: str) -> str:
        t = '            elif fmt == "nvfp4":'
        assert t in src
        return src.replace(t, "            elif False:", 1)

    def _mut_leak_companion_scales(src: str) -> str:
        t1 = "    for base in aux_cq_map:"
        t2 = "        if _pc._is_wrapper_aux_key(k) and k.endswith(_pc._AUX_QUANT_COMPANION_SUFFIXES):"
        assert t1 in src and t2 in src
        return src.replace(t1, "    for base in ():", 1).replace(t2, "        if False:", 1)

    def _mut_drop_fp8_nan_sign_mask(src: str) -> str:
        t = "if int(((sf_u8 & 0x7F) == 0x7F).sum().item()) > 0:"
        assert t in src
        return src.replace(t, "if int((sf_u8 == 0x7F).sum().item()) > 0:", 1)

    def _mut_flip_rowmajor_swizzle(src: str) -> str:
        t = (
            "        if ws_shape != (n, k_sb_raw):\n"
            "            raise RuntimeError(\n"
            '                f"QuantFuncFastCLIP: nvfp4 rowmajor .weight_scale shape mismatch for {key!r}: "\n'
            '                f"got {ws_shape}, expected {(n, k_sb_raw)}"\n'
            "            )\n"
            "        use_swizzle = False"
        )
        assert t in src
        return src.replace(t, t.replace("use_swizzle = False", "use_swizzle = True"), 1)

    def _mut_flip_swizzle_rowmajor(src: str) -> str:
        t = (
            "        if ws_shape != (n_pad_128, k_sb_pad_4):\n"
            "            raise RuntimeError(\n"
            '                f"QuantFuncFastCLIP: nvfp4 swizzled .weight_scale shape mismatch for {key!r}: "\n'
            '                f"got {ws_shape}, expected {(n_pad_128, k_sb_pad_4)}"\n'
            "            )\n"
            "        use_swizzle = True"
        )
        assert t in src
        return src.replace(t, t.replace("use_swizzle = True", "use_swizzle = False"), 1)

    def _mut_drop_meta_sd_sm75_align(src: str) -> str:
        t = "if meta_dt == torch.bfloat16 or meta_dt in fp8_dtypes:"
        assert t in src
        return src.replace(t, "if False:", 1)

    def _mut_companion_limit_failopen(src: str) -> str:
        t = (
            "        if is_companion and nbytes > lim.max_aux_tensor_bytes:\n"
            "            raise RuntimeError(\n"
            '                f"QuantFuncFastCLIP: auxiliary companion tensor {key!r} size {nbytes} "\n'
            '                f"exceeds limit {lim.max_aux_tensor_bytes}"\n'
            "            )"
        )
        assert t in src
        return src.replace(t, "        if is_companion and nbytes > lim.max_aux_tensor_bytes:\n            pass", 1)

    def _mut_drop_pre_encode_tls_clear(src: str) -> str:
        t = (
            "                except BaseException:\n"
            "                    self._shim._alloc_records.clear()\n"
            "                    raise"
        )
        assert t in src
        return src.replace(t, "                except BaseException:\n                    raise", 1)

    def _mut_drop_nvfp4_rot_reject(src: str) -> str:
        t = 'if raw_convrot is True:'
        assert t in src
        return src.replace(t, "if False:", 1)

    def _mut_drop_nvfp4_conflict_reject(src: str) -> str:
        t = 'if sf_layout_str == "swizzle_32_4_4" and rowmajor_sf_raw is True:'
        assert t in src
        return src.replace(t, "if False:", 1)

    def _mut_drop_fp8_fmt_dtype_check(src: str) -> str:
        t = 'if in_scope and info["dtype"] not in _pc._FP8_ST_DTYPES:'
        assert t in src
        return src.replace(t, "if False:", 1)

    def _mut_drop_fp8_empty_scale_check(src: str) -> str:
        t = "if int(s_f32.numel()) == 0:"
        assert t in src
        return src.replace(t, "if False:", 1)

    _assert_raises(AssertionError, test_aux_dtype_sm75_eager_and_deferred_vision, _load_mutated_fast_clip(_mut_hardcode_aux_bf16))
    _assert_raises(RuntimeError, test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys, _load_mutated_fast_clip(_mut_drop_visual_nvfp4))
    _assert_raises(
        RuntimeError,
        test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys,
        _load_mutated_fast_clip(_mut_leak_companion_scales),
        match="unsupported unmodeled quantized auxiliary weight",
    )
    _assert_raises(AssertionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_drop_fp8_nan_sign_mask))
    _assert_raises(IndexError, test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys, _load_mutated_fast_clip(_mut_flip_rowmajor_swizzle))
    _assert_raises(AssertionError, test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys, _load_mutated_fast_clip(_mut_flip_swizzle_rowmajor))
    _assert_raises(AssertionError, test_build_native_fast_clip_sm75_meta_sd_alignment, _load_mutated_fast_clip(_mut_drop_meta_sd_sm75_align))
    _assert_raises(AssertionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_companion_limit_failopen))
    _assert_raises(AssertionError, test_proxy_pre_encode_exception_clears_tls_records, _load_mutated_fast_clip(_mut_drop_pre_encode_tls_clear))
    _assert_raises(AssertionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_drop_nvfp4_rot_reject))
    _assert_raises(AssertionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_drop_nvfp4_conflict_reject))
    _assert_raises(AssertionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_drop_fp8_fmt_dtype_check))
    _assert_raises(ZeroDivisionError, test_aux_quant_full_matrix_and_companion_limits, _load_mutated_fast_clip(_mut_drop_fp8_empty_scale_check))


def test_obsolete_qweight_and_bare_2d_int_detection(mod: Any = qf_fast_clip) -> None:
    """Reject obsolete packed integer tensors and bare 2D int weights while preserving clean formats."""
    loader = mod.QuantFuncFastCLIP()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)
        fb_calls: list[str] = []

        def _stock_fb(*_a: Any, **_kw: Any) -> Any:
            fb_calls.append("stock")
            return SimpleNamespace(tag="stock_fallback")

        class _FailProbeLib:
            def __init__(self, err: bytes = b"QF:TE_FMT_UNSUP: obsolete packed layout") -> None:
                self._err = err

            def qf_clip_probe(self, *_a: Any) -> int:
                return qf_capi.QF_ERR_UNSUPPORTED

            def qf_clip_create(self, *_a: Any) -> int:
                return qf_capi.QF_ERR_UNSUPPORTED

            def qf_clip_destroy(self, *_a: Any) -> None:
                pass

            def qf_clip_get_info(self, *_a: Any) -> int:
                return 0

            def qf_clip_encode(self, *_a: Any) -> int:
                return 0

            def qf_clip_set_runtime_options(self, *_a: Any) -> int:
                return 0

            def qf_clip_unload_vram(self, *_a: Any) -> int:
                return 0

            def qf_clip_resident_vram_bytes(self, *_a: Any) -> int:
                return 0

            def qf_clip_get_stats(self, *_a: Any) -> int:
                return 0

            def qf_last_error(self) -> bytes:
                return self._err

        class _NoClipApiLib:
            pass

        def _assert_actionable_legacy_error(msg: str, *, require_diag: str | None = None) -> None:
            assert "obsolete or unsupported raw packed integer" in msg, msg
            assert "scripts/qf_clip_convert.py" in msg, msg
            assert "formats=raw" not in msg, msg
            assert "formats=[]" not in msg, msg
            assert "0.0.28" not in msg, msg
            if require_diag is not None:
                assert require_diag in msg, msg

        # 1) Obsolete legacy packed integer checkpoint (no .comfy_quant, no .weight on I8)
        p_v7 = _write_safetensors(
            root / "obsolete_v7_qweight.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn.q_proj._qweight": ("I8", [16, 16], b"\x00" * 256),
                "model.layers.0.self_attn.q_proj._wscales": ("F32", [16], b"\x00" * 64),
            },
        )
        hdr_v7 = mod.inspect_clip_checkpoint(str(p_v7), type_name="minimax")
        assert hdr_v7["has_packed_legacy"] is True
        assert hdr_v7["has_bare_int_linear"] is True
        assert hdr_v7["is_standard_fp_or_fp8"] is False
        for extra_kw, req_diag in (
            ({"device": "cpu", "_lib": _FailProbeLib()}, None),
            ({"_lib": _NoClipApiLib()}, None),
            ({"_lib": _FailProbeLib()}, "TE_FMT_UNSUP"),
        ):
            fb_calls.clear()
            msg_v7 = _assert_raises(
                RuntimeError,
                loader.load_clip,
                p_v7.name,
                type="minimax",
                _folder_paths=fp,
                _comfy_load_clip=_stock_fb,
                **extra_kw,
            )
            _assert_actionable_legacy_error(msg_v7, require_diag=req_diag)
            assert fb_calls == []

        # 2) Obsolete fused legacy packed tensor names (no .comfy_quant, no .weight)
        p_fused = _write_safetensors(
            root / "obsolete_fused_qweight.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn._fused_qkv_qweight": ("I8", [48, 16], b"\x00" * (48 * 16)),
                "model.layers.0.self_attn._fused_qkv_wscales": ("I8", [48, 2], b"\x00" * 96),
                "model.layers.0.mlp._fused_gu_qweight": ("I8", [32, 16], b"\x00" * (32 * 16)),
                "model.layers.0.mlp._fused_gu_wscales": ("F32", [32], b"\x00" * 128),
            },
        )
        hdr_fused = mod.inspect_clip_checkpoint(str(p_fused), type_name="minimax")
        assert hdr_fused["has_packed_legacy"] is True
        assert hdr_fused["has_bare_int_linear"] is True
        assert hdr_fused["is_standard_fp_or_fp8"] is False
        fb_calls.clear()
        msg_fused = _assert_raises(
            RuntimeError,
            loader.load_clip,
            p_fused.name,
            type="minimax",
            _folder_paths=fp,
            _lib=_FailProbeLib(),
            _comfy_load_clip=_stock_fb,
        )
        _assert_actionable_legacy_error(msg_fused, require_diag="TE_FMT_UNSUP")
        assert fb_calls == []

        # 3) Unsuffix-matched bare 2D I8/U8/I4/U4 tensors (no legacy suffix, no .weight, no .comfy_quant)
        for dt, nbytes in (("I8", 256), ("U8", 256), ("I4", 128), ("U4", 128)):
            p_bare2d = _write_safetensors(
                root / f"bare_2d_{dt.lower()}.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.layers.0.mlp.packed_blob": (dt, [16, 16], b"\x00" * nbytes),
                },
            )
            hdr_bare2d = mod.inspect_clip_checkpoint(str(p_bare2d), type_name="minimax")
            assert hdr_bare2d["has_packed_legacy"] is False, dt
            assert hdr_bare2d["has_bare_int_linear"] is True, dt
            assert hdr_bare2d["is_standard_fp_or_fp8"] is False, dt
            fb_calls.clear()
            msg_bare = _assert_raises(
                RuntimeError,
                loader.load_clip,
                p_bare2d.name,
                type="minimax",
                _folder_paths=fp,
                _lib=_FailProbeLib(),
                _comfy_load_clip=_stock_fb,
            )
            _assert_actionable_legacy_error(msg_bare, require_diag="TE_FMT_UNSUP")
            assert fb_calls == []
        # has_bare_int_linear=True ONLY (has_packed_legacy=False) on device="cpu" and legacy _NoClipApiLib
        for extra_kw in (
            {"device": "cpu", "_lib": _FailProbeLib()},
            {"_lib": _NoClipApiLib()},
        ):
            fb_calls.clear()
            msg_bare_env = _assert_raises(
                RuntimeError,
                loader.load_clip,
                "bare_2d_i8.safetensors",
                type="minimax",
                _folder_paths=fp,
                _comfy_load_clip=_stock_fb,
                **extra_kw,
            )
            _assert_actionable_legacy_error(msg_bare_env)
            assert fb_calls == []

        # 4) Hybrid nvfp4 + legacy suffix (packed integer or orphan companion scale) MUST fail closed
        for label, extra_entry in (
            ("qwt", {"model.layers.0.self_attn.k_proj._qweight": ("BF16", [4], b"\x00" * 8)}),
            ("wsc", {"model.layers.0.self_attn.k_proj._wscales": ("F32", [4], b"\x00" * 16)}),
            ("orphan_ws2", {"model.layers.0.self_attn.k_proj.weight_scale_2": ("F32", [1], b"\x00" * 4)}),
        ):
            p_hyb = _write_safetensors(
                root / f"hybrid_nvfp4_{label}.safetensors",
                {
                    "model.layers.0.self_attn.q_proj.weight": ("U8", [4, 2], b"\x00" * 8),
                    "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "nvfp4"}),
                    **extra_entry,
                },
            )
            hdr_hyb = mod.inspect_clip_checkpoint(str(p_hyb), type_name="minimax")
            assert hdr_hyb["has_packed_legacy"] is True, label
            assert hdr_hyb["has_bare_int_linear"] is False, label
            assert hdr_hyb["is_standard_fp_or_fp8"] is False, label
            fb_calls.clear()
            msg_hyb = _assert_raises(
                RuntimeError,
                loader.load_clip,
                p_hyb.name,
                type="minimax",
                _folder_paths=fp,
                _lib=_FailProbeLib(b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
                _comfy_load_clip=_stock_fb,
            )
            _assert_actionable_legacy_error(msg_hyb, require_diag="K_NVFP4_SM")
            assert fb_calls == []

        # 5) Zero false positives on standard float, FP8, 2D tokenizer metadata, and clean quantized formats
        p_fp = _write_safetensors(
            root / "std_bf16_fp16.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn.q_proj.weight": ("F16", [16, 16], b"\x00" * 512),
                "tokenizer_json": ("U8", [2, 4], b"{}      "),
                "model.embed_tokens": ("I8", [8, 16], b"\x00" * 128),
            },
        )
        hdr_fp = mod.inspect_clip_checkpoint(str(p_fp), type_name="minimax")
        assert hdr_fp["has_packed_legacy"] is False
        assert hdr_fp["has_bare_int_linear"] is False
        assert hdr_fp["is_standard_fp_or_fp8"] is True

        p_fp8 = _write_safetensors(
            root / "std_fp8.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [16, 16], b"\x00" * 256),
                "model.layers.0.self_attn.q_proj.weight_scale": ("F32", [1], b"\x00" * 4),
                "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": "float8_e4m3fn"}),
                "model.layers.0.self_attn.k_proj.weight": ("F8_E5M2", [16, 16], b"\x00" * 256),
                "model.layers.0.self_attn.k_proj.scale_weight": ("F32", [1], b"\x00" * 4),
                "model.layers.0.self_attn.k_proj.comfy_quant": _cq_entry({"format": "float8_e5m2"}),
            },
        )
        hdr_fp8 = mod.inspect_clip_checkpoint(str(p_fp8), type_name="minimax")
        assert hdr_fp8["has_packed_legacy"] is False
        assert hdr_fp8["has_bare_int_linear"] is False
        assert hdr_fp8["is_standard_fp_or_fp8"] is True

        for fmt_name, w_dt, w_shape, w_bytes, extra_scales in (
            (
                "int8_tensorwise",
                "I8",
                [16, 16],
                256,
                {"model.layers.0.self_attn.q_proj.weight_scale": ("F32", [16], b"\x00" * 64)},
            ),
            (
                "asym_w4a8_int8",
                "U8",
                [16, 8],
                128,
                {"model.layers.0.self_attn.q_proj.weight_scale": ("F32", [16], b"\x00" * 64)},
            ),
            (
                "nvfp4",
                "U8",
                [16, 8],
                128,
                {
                    "model.layers.0.self_attn.q_proj.weight_scale": ("U8", [16, 1], b"\x00" * 16),
                    "model.layers.0.self_attn.q_proj.weight_scale_2": ("F32", [1], b"\x00" * 4),
                },
            ),
        ):
            p_clean_q = _write_safetensors(
                root / f"clean_{fmt_name}.safetensors",
                {
                    "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                    "model.layers.0.self_attn.q_proj.weight": (w_dt, w_shape, b"\x00" * w_bytes),
                    "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry({"format": fmt_name}),
                    **extra_scales,
                },
            )
            hdr_clean = mod.inspect_clip_checkpoint(str(p_clean_q), type_name="minimax")
            assert hdr_clean["has_packed_legacy"] is False, fmt_name
            assert hdr_clean["has_bare_int_linear"] is False, fmt_name
            assert hdr_clean["is_standard_fp_or_fp8"] is False, fmt_name
            if fmt_name == "nvfp4":
                fb_calls.clear()
                (res_nv,) = loader.load_clip(
                    p_clean_q.name,
                    type="minimax",
                    _folder_paths=fp,
                    _lib=_FailProbeLib(b"QF:K_NVFP4_SM: SM89 cannot run nvfp4"),
                    _comfy_load_clip=_stock_fb,
                )
                assert res_nv.tag == "stock_fallback" and len(fb_calls) == 1

        p_qmeta = _write_safetensors(
            root / "qmeta_2d_i8.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.mlp.custom_proj": ("I8", [16, 16], b"\x00" * 256),
            },
            metadata={
                "_quantization_metadata": json.dumps(
                    {"layers": {"model.layers.0.mlp.custom_proj": {"format": "int8_tensorwise"}}}
                )
            },
        )
        hdr_qmeta = mod.inspect_clip_checkpoint(str(p_qmeta), type_name="minimax")
        assert hdr_qmeta["has_bare_int_linear"] is False
        assert hdr_qmeta["is_standard_fp_or_fp8"] is False

        p_qmeta_nv = _write_safetensors(
            root / "qmeta_nvfp4_ws2.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn.q_proj.weight": ("U8", [16, 8], b"\x00" * 128),
                "model.layers.0.self_attn.q_proj.weight_scale": ("U8", [16, 1], b"\x00" * 16),
                "model.layers.0.self_attn.q_proj.weight_scale_2": ("F32", [1], b"\x00" * 4),
            },
            metadata={
                "_quantization_metadata": json.dumps(
                    {"layers": {"model.layers.0.self_attn.q_proj": {"format": "nvfp4"}}}
                )
            },
        )
        hdr_qmeta_nv = mod.inspect_clip_checkpoint(str(p_qmeta_nv), type_name="minimax")
        assert hdr_qmeta_nv["has_packed_legacy"] is False
        assert hdr_qmeta_nv["has_bare_int_linear"] is False
        assert hdr_qmeta_nv["is_standard_fp_or_fp8"] is False

        p_qmeta_nv_w = _write_safetensors(
            root / "qmeta_nvfp4_weight_key_ws2.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * 32),
                "model.layers.0.self_attn.q_proj.weight": ("U8", [16, 8], b"\x00" * 128),
                "model.layers.0.self_attn.q_proj.weight_scale": ("U8", [16, 1], b"\x00" * 16),
                "model.layers.0.self_attn.q_proj.weight_scale_2": ("F32", [1], b"\x00" * 4),
            },
            metadata={
                "_quantization_metadata": json.dumps(
                    {"layers": {"model.layers.0.self_attn.q_proj.weight": {"format": "nvfp4"}}}
                )
            },
        )
        hdr_qmeta_nv_w = mod.inspect_clip_checkpoint(str(p_qmeta_nv_w), type_name="minimax")
        assert hdr_qmeta_nv_w["has_packed_legacy"] is False
        assert hdr_qmeta_nv_w["has_bare_int_linear"] is False
        assert hdr_qmeta_nv_w["is_standard_fp_or_fp8"] is False

    if mod is qf_fast_clip:
        def _mut_drop_legacy_qweight(src: str) -> str:
            t = '    "_qweight",\n    "_wscales",\n'
            assert t in src
            return src.replace(t, "", 1)

        def _mut_drop_bare_2d_int(src: str) -> str:
            t = '                len(info.get("shape") or ()) == 2'
            assert t in src
            return src.replace(t, "                False", 1)

        def _mut_drop_nvfp4_packed_guard(src: str) -> str:
            t = '                and not bool(hdr_info.get("has_packed_legacy"))\n'
            assert t in src
            return src.replace(t, "", 1)

        def _mut_drop_nvfp4_ws2_weight_strip(src: str) -> str:
            t = '                        if lname_s.endswith(".weight"):\n                            nvfp4_bases.add(lname_s[: -len(".weight")])\n'
            assert t in src
            return src.replace(t, "", 1)

        def _mut_drop_nvfp4_ws2_exempt(src: str) -> str:
            t = 'not (n.endswith(".weight_scale_2") and n[: -len(".weight_scale_2")] in nvfp4_bases)'
            assert t in src
            return src.replace(t, "True", 1)

        _assert_raises(
            AssertionError,
            test_obsolete_qweight_and_bare_2d_int_detection,
            _load_mutated_fast_clip(_mut_drop_legacy_qweight),
        )
        _assert_raises(
            AssertionError,
            test_obsolete_qweight_and_bare_2d_int_detection,
            _load_mutated_fast_clip(_mut_drop_bare_2d_int),
        )
        _assert_raises(
            AssertionError,
            test_obsolete_qweight_and_bare_2d_int_detection,
            _load_mutated_fast_clip(_mut_drop_nvfp4_packed_guard),
        )
        _assert_raises(
            AssertionError,
            test_obsolete_qweight_and_bare_2d_int_detection,
            _load_mutated_fast_clip(_mut_drop_nvfp4_ws2_weight_strip),
        )
        _assert_raises(
            AssertionError,
            test_obsolete_qweight_and_bare_2d_int_detection,
            _load_mutated_fast_clip(_mut_drop_nvfp4_ws2_exempt),
        )


def test_default_int8_attention_and_safe_downgrade() -> None:
    """Default attention_backend='int8' stays INT8 on Qwen3/MiniMax across 4 SMs and downgrades safely where unsupported."""
    import inspect

    cls = qf_fast_clip.QuantFuncFastCLIP
    assert cls.INPUT_TYPES()["required"]["attention_backend"][1]["default"] == "int8"
    assert inspect.signature(cls.VALIDATE_INPUTS).parameters["attention_backend"].default == "int8"
    assert inspect.signature(cls.load_clip).parameters["attention_backend"].default == "int8"

    class _SmAwareClipLib:
        _qf_engine_version = (0, 0, 28)

        def __init__(
            self,
            *,
            sm_arch: int = 89,
            info_arch: int = qf_capi.QF_CLIP_ARCH_QWEN3,
            info_head_dim: int = 128,
            probe_failures: list[tuple[int, bytes]] | None = None,
            create_failures: list[tuple[int, bytes]] | None = None,
            encode_failures: list[tuple[int, bytes]] | None = None,
            set_opt_fail: tuple[int, bytes] | None = None,
        ) -> None:
            self.sm_arch = sm_arch
            self.info_arch = info_arch
            self.info_head_dim = info_head_dim
            self.probe_failures = list(probe_failures or ())
            self.create_failures = list(create_failures or ())
            self.encode_failures = list(encode_failures or ())
            self.set_opt_fail = set_opt_fail
            self.last_err = b""
            self.probe_attn_modes: list[int] = []
            self.create_attn_modes: list[int] = []
            self.runtime_opts: list[tuple[int, int, int, int]] = []
            self.encode_calls = 0

        def _pop_failure(self, queue: list[tuple[int, bytes]]) -> int | None:
            if not queue:
                return None
            st, msg = queue.pop(0)
            self.last_err = msg
            return int(st)

        def qf_last_error(self) -> bytes:
            return self.last_err

        def qf_auth_configure(self, *_a: Any) -> int:
            return qf_capi.QF_OK

        def qf_device_query_caps(self, _dev: int, out_caps: Any) -> int:
            out_caps._obj.arch_code = self.sm_arch
            return qf_capi.QF_OK

        def _fill_info(self, out_info: Any) -> None:
            info = out_info._obj
            info.arch = self.info_arch
            info.weight_fmt = qf_capi.QF_CLIP_FMT_INT8_CONVROT
            info.hidden_size = 2560
            info.num_layers = 4
            info.num_q_heads = 20
            info.num_kv_heads = 4
            info.head_dim = self.info_head_dim
            info.vocab_size = 151936
            info.act_dtype = qf_capi.QF_DTYPE_BF16
            info.supports_current_sm = 1
            info.estimated_weight_bytes = 1024

        def qf_clip_probe(self, _path: bytes, cfg_ptr: Any, out_info: Any) -> int:
            self.probe_attn_modes.append(int(cfg_ptr._obj.attn_mode))
            st_fail = self._pop_failure(self.probe_failures)
            if st_fail is not None:
                return st_fail
            self._fill_info(out_info)
            return qf_capi.QF_OK

        def qf_clip_create(self, _path: bytes, cfg_ptr: Any, out_h: Any) -> int:
            self.create_attn_modes.append(int(cfg_ptr._obj.attn_mode))
            st_fail = self._pop_failure(self.create_failures)
            if st_fail is not None:
                return st_fail
            out_h._obj.value = 0x55AA1234
            return qf_capi.QF_OK

        def qf_clip_destroy(self, _h: Any) -> None:
            return None

        def qf_clip_get_info(self, _h: Any, out_info: Any) -> int:
            self._fill_info(out_info)
            return qf_capi.QF_OK

        def qf_clip_set_runtime_options(self, _h: Any, attn: int, sparse: int, graph: int, budget: int) -> int:
            self.runtime_opts.append((int(attn), int(sparse), int(graph), int(budget)))
            if self.set_opt_fail is not None:
                st_opt, msg_opt = self.set_opt_fail
                self.last_err = msg_opt
                return int(st_opt)
            return qf_capi.QF_OK

        def qf_clip_encode(self, _h: Any, _ep: Any) -> int:
            self.encode_calls += 1
            st_fail = self._pop_failure(self.encode_failures)
            if st_fail is not None:
                return st_fail
            return qf_capi.QF_OK

        def qf_clip_resident_vram_bytes(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return qf_capi.QF_OK

        def qf_clip_unload_vram(self, _h: Any, out_b: Any) -> int:
            out_b._obj.value = 0
            return qf_capi.QF_OK

        def qf_clip_get_stats(self, *_a: Any) -> int:
            return qf_capi.QF_OK

    def _stub_builder(*, holder: Any, **_kw: Any) -> Any:
        return SimpleNamespace(_qf_clip_holder=holder)

    def _write_i8_ckpt(root: Path, name: str, extra: dict[str, tuple[str, list[int], bytes]]) -> Path:
        entries: dict[str, tuple[str, list[int], bytes]] = {
            "model.layers.0.input_layernorm.weight": ("BF16", [256], b"\x00" * 512),
            "model.layers.0.self_attn.q_proj.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
            "model.layers.0.self_attn.q_proj.comfy_quant": _cq_entry(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            ),
        }
        entries.update(extra)
        return _write_safetensors(root / name, entries)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fp = _stub_fp(root)
        loader = cls()

        q3_p = _write_i8_ckpt(
            root,
            "qwen3_h3.safetensors",
            {"model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * 256)},
        )
        g4_p = _write_i8_ckpt(
            root,
            "gemma4_ltxv.safetensors",
            {
                "model.layers.0.post_feedforward_layernorm.weight": ("BF16", [256], b"\x00" * 512),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * 512),
                "model.layers.0.layer_scalar": ("F32", [1], b"\x00" * 4),
            },
        )
        g3_p = _write_i8_ckpt(
            root,
            "gemma3_d256.safetensors",
            {
                "model.layers.0.post_feedforward_layernorm.weight": ("BF16", [256], b"\x00" * 512),
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * 512),
                "model.layers.5.self_attn.v_proj.weight": ("BF16", [128, 256], b"\x00" * (128 * 256 * 2)),
            },
        )
        umt5_p = _write_safetensors(
            root / "umt5_wan.safetensors",
            {
                "shared.weight": ("BF16", [64, 256], b"\x00" * (64 * 256 * 2)),
                "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": (
                    "BF16",
                    [32, 8],
                    b"\x00" * 512,
                ),
                "encoder.block.0.layer.0.SelfAttention.q.weight": ("I8", [256, 256], b"\x00" * (256 * 256)),
                "encoder.block.0.layer.0.SelfAttention.q.comfy_quant": _cq_entry(
                    {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
                ),
            },
        )
        q25_p = _write_i8_ckpt(
            root,
            "qwen25_vl.safetensors",
            {"model.layers.0.self_attn.k_proj.bias": ("BF16", [512], b"\x00" * 1024)},
        )

        # 1) Qwen3 / MiniMax-H3 default passes ClipAttnMode::Int8 (1) on ALL 4 SMs (75/86/89/120)
        for sm in (75, 86, 89, 120):
            lib_q3 = _SmAwareClipLib(sm_arch=sm, info_arch=qf_capi.QF_CLIP_ARCH_QWEN3, info_head_dim=128)
            (obj,) = loader.load_clip(
                str(q3_p.name), type="minimax", _folder_paths=fp, _lib=lib_q3, _native_builder=_stub_builder
            )
            assert lib_q3.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8], f"SM{sm}: {lib_q3.probe_attn_modes}"
            assert lib_q3.create_attn_modes == [], f"SM{sm}: expected lazy create"
            obj._qf_clip_holder._ensure_handle_open()
            assert lib_q3.create_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8], f"SM{sm}: {lib_q3.create_attn_modes}"
            obj._qf_clip_holder.close()

        # 2) Gemma-4 (ltxv), Gemma-3 (D=256), and UMT5 (wan) safely downgrade int8 -> auto (0) on SM89 & SM86
        for p, tname, arch_id, hdim in (
            (g4_p, "ltxv", qf_capi.QF_CLIP_ARCH_GEMMA4, 256),
            (g3_p, "lumina2", qf_capi.QF_CLIP_ARCH_GEMMA3, 256),
            (umt5_p, "wan", qf_capi.QF_CLIP_ARCH_UMT5, 64),
        ):
            for sm in (86, 89):
                lib_dg = _SmAwareClipLib(sm_arch=sm, info_arch=arch_id, info_head_dim=hdim)
                (obj,) = loader.load_clip(
                    str(p.name), type=tname, _folder_paths=fp, _lib=lib_dg, _native_builder=_stub_builder
                )
                assert lib_dg.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO], (p.name, sm, lib_dg.probe_attn_modes)
                obj._qf_clip_holder._ensure_handle_open()
                assert lib_dg.create_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO], (p.name, sm, lib_dg.create_attn_modes)
                obj._qf_clip_holder.close()

        # 3) Qwen2.5-VL k_proj.bias retains int8 (1) across SM75/86/120/0/89 per locked v0.30 policy
        saved_gpu_sm = qf_engine._gpu_sm  # noqa: SLF001
        for sm, expect_mode in (
            (75, qf_capi.QF_CLIP_ATTN_INT8),
            (86, qf_capi.QF_CLIP_ATTN_INT8),
            (120, qf_capi.QF_CLIP_ATTN_INT8),
            (0, qf_capi.QF_CLIP_ATTN_INT8),
            (89, qf_capi.QF_CLIP_ATTN_INT8),
        ):
            lib_q25 = _SmAwareClipLib(sm_arch=sm, info_arch=qf_capi.QF_CLIP_ARCH_QWEN25_VL, info_head_dim=128)
            try:
                if sm == 0:
                    qf_engine._gpu_sm = lambda _dev=0: None  # noqa: SLF001
                (obj,) = loader.load_clip(
                    str(q25_p.name), type="qwen_image", _folder_paths=fp, _lib=lib_q25, _native_builder=_stub_builder
                )
            finally:
                qf_engine._gpu_sm = saved_gpu_sm  # noqa: SLF001
            assert lib_q25.probe_attn_modes == [expect_mode], (sm, lib_q25.probe_attn_modes)
            obj._qf_clip_holder._ensure_handle_open()
            assert lib_q25.create_attn_modes == [expect_mode], (sm, lib_q25.create_attn_modes)
            obj._qf_clip_holder.close()

        # 4) Explicit fp16/int4/auto pass through unchanged
        for mode_s, mode_i in (
            ("fp16", qf_capi.QF_CLIP_ATTN_FP16),
            ("int4", qf_capi.QF_CLIP_ATTN_INT4),
            ("auto", qf_capi.QF_CLIP_ATTN_AUTO),
        ):
            lib_exp = _SmAwareClipLib(sm_arch=89, info_arch=qf_capi.QF_CLIP_ARCH_QWEN3, info_head_dim=128)
            (obj,) = loader.load_clip(
                str(q3_p.name),
                type="minimax",
                attention_backend=mode_s,
                _folder_paths=fp,
                _lib=lib_exp,
                _native_builder=_stub_builder,
            )
            assert lib_exp.probe_attn_modes == [mode_i]
            obj._qf_clip_holder._ensure_handle_open()
            assert lib_exp.create_attn_modes == [mode_i]
            obj._qf_clip_holder.close()

        # 5) Probe / create / post-probe / encode TE_ATTN_D & TE_ATTN_BIAS graceful retry guards
        lib_pr = _SmAwareClipLib(probe_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: head_dim > 128")])
        (obj_pr,) = loader.load_clip(
            str(q3_p.name), type="minimax", _folder_paths=fp, _lib=lib_pr, _native_builder=_stub_builder
        )
        assert lib_pr.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8, qf_capi.QF_CLIP_ATTN_AUTO]
        obj_pr._qf_clip_holder._ensure_handle_open()
        assert lib_pr.create_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO]
        obj_pr._qf_clip_holder.close()

        # Negative: unrelated QF_ERR_UNSUPPORTED on probe must NOT retry with auto
        lib_pr_unrel = _SmAwareClipLib(
            probe_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_FMT_UNSUP: unsupported probe format")]
        )
        _assert_raises(
            RuntimeError,
            loader.load_clip,
            str(q3_p.name),
            type="minimax",
            _folder_paths=fp,
            _lib=lib_pr_unrel,
            _native_builder=_stub_builder,
            match="TE_FMT_UNSUP",
        )
        assert lib_pr_unrel.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8]
        assert lib_pr_unrel.create_attn_modes == []

        # Boundary: probe double-failure is bounded at 2 calls and raises retry diagnostic
        lib_pr_dup = _SmAwareClipLib(
            probe_failures=[
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: head_dim > 128"),
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: probe retry still unsupported"),
            ]
        )
        _assert_raises(
            RuntimeError,
            loader.load_clip,
            str(q3_p.name),
            type="minimax",
            _folder_paths=fp,
            _lib=lib_pr_dup,
            _native_builder=_stub_builder,
            match="TE_ATTN_BIAS: probe retry still unsupported",
        )
        assert lib_pr_dup.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8, qf_capi.QF_CLIP_ATTN_AUTO]
        assert lib_pr_dup.create_attn_modes == []

        lib_cr = _SmAwareClipLib(create_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: key_bias requires SM89")])
        (obj_cr,) = loader.load_clip(
            str(q3_p.name), type="minimax", _folder_paths=fp, _lib=lib_cr, _native_builder=_stub_builder
        )
        obj_cr._qf_clip_holder._ensure_handle_open()
        assert lib_cr.create_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8, qf_capi.QF_CLIP_ATTN_AUTO]
        obj_cr._qf_clip_holder.close()

        # Boundary: create double-failure is bounded at 2 calls and raises retry diagnostic
        lib_cr_dup = _SmAwareClipLib(
            create_failures=[
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: key_bias requires SM89"),
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_D: create retry still unsupported"),
            ]
        )
        (obj_cr_dup,) = loader.load_clip(
            str(q3_p.name),
            type="minimax",
            _folder_paths=fp,
            _lib=lib_cr_dup,
            _native_builder=_stub_builder,
        )
        _assert_raises(
            RuntimeError,
            obj_cr_dup._qf_clip_holder._ensure_handle_open,
            match="TE_ATTN_D: create retry still unsupported",
        )
        assert lib_cr_dup.create_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8, qf_capi.QF_CLIP_ATTN_AUTO]
        obj_cr_dup._qf_clip_holder.close()

        lib_post = _SmAwareClipLib(sm_arch=89, info_arch=qf_capi.QF_CLIP_ARCH_UNKNOWN, info_head_dim=256)
        (obj_post,) = loader.load_clip(
            str(q3_p.name), type="minimax", _folder_paths=fp, _lib=lib_post, _native_builder=_stub_builder
        )
        assert lib_post.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8]
        obj_post._qf_clip_holder._ensure_handle_open()
        assert lib_post.create_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO]
        obj_post._qf_clip_holder.close()

        # Negative: unrelated QF_ERR_UNSUPPORTED on create must NOT retry with auto
        lib_unrel = _SmAwareClipLib(create_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_FMT_UNSUP: bad format")])
        (obj_unrel,) = loader.load_clip(
            str(q3_p.name),
            type="minimax",
            _folder_paths=fp,
            _lib=lib_unrel,
            _native_builder=_stub_builder,
        )
        _assert_raises(
            RuntimeError,
            obj_unrel._qf_clip_holder._ensure_handle_open,
            match="TE_FMT_UNSUP",
        )
        assert lib_unrel.create_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8]
        obj_unrel._qf_clip_holder.close()

        # 6) Vision-prefix q_norm exclusion & non-Gemma type="auto" text q_norm head_dim > 128 downgrade
        vis_only_tensors = {
            "visual.blocks.0.self_attn.q_norm.weight": {"shape": [256]},
            "model.visual.blocks.0.self_attn.q_norm.weight": {"shape": [256]},
            "vision_tower.layers.0.self_attn.q_norm.weight": {"shape": [256]},
            "backbone.vision_tower.layers.0.self_attn.q_norm.weight": {"shape": [256]},
            "backbone.vision_model.layers.0.self_attn.q_norm.weight": {"shape": [256]},
            "backbone.visual.layers.0.self_attn.q_norm.weight": {"shape": [256]},
        }
        vis_q3_tensors = {
            "model.layers.0.self_attn.q_norm.weight": {"shape": [128]},
            **vis_only_tensors,
        }
        text_d256_tensors = {"model.layers.0.self_attn.q_norm.weight": {"shape": [256]}}
        lib_vis = _SmAwareClipLib(sm_arch=89, info_arch=qf_capi.QF_CLIP_ARCH_QWEN3, info_head_dim=128)

        def _check_qkn_exclusion(mod: Any) -> None:
            assert mod._checkpoint_max_qk_norm_head_dim(vis_only_tensors) == 0  # noqa: SLF001
            assert mod._checkpoint_max_qk_norm_head_dim(vis_q3_tensors) == 128  # noqa: SLF001
            assert mod._checkpoint_max_qk_norm_head_dim(text_d256_tensors) == 256  # noqa: SLF001
            assert mod._checkpoint_max_qk_norm_head_dim(  # noqa: SLF001
                {
                    "model.layers.0.self_attn.q_norm.weight": {"shape": [True]},
                    "model.layers.1.self_attn.q_norm.weight": {"shape": []},
                }
            ) == 0
            assert mod._resolve_effective_clip_attn_backend(  # noqa: SLF001
                "int8", "minimax", qf_capi.QF_CLIP_ARCH_QWEN3, vis_q3_tensors, 0, lib=lib_vis
            ) == "int8"
            assert mod._resolve_effective_clip_attn_backend(  # noqa: SLF001
                "int8", "auto", qf_capi.QF_CLIP_ARCH_UNKNOWN, text_d256_tensors, 0, lib=lib_vis
            ) == "auto"
            assert mod._resolve_effective_clip_attn_backend(  # noqa: SLF001
                "int8",
                "auto",
                qf_capi.QF_CLIP_ARCH_UNKNOWN,
                {"model.layers.0.self_attn.q_norm.weight": {"shape": [128]}},
                0,
                lib=lib_vis,
            ) == "int8"

        _check_qkn_exclusion(qf_fast_clip)
        q3vl_vis_p = _write_i8_ckpt(
            root,
            "qwen3vl_vis_qnorm.safetensors",
            {
                "model.layers.0.self_attn.q_norm.weight": ("BF16", [128], b"\x00" * 256),
                "visual.blocks.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * 512),
                "vision_tower.layers.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * 512),
            },
        )
        lib_q3vl_vis = _SmAwareClipLib(sm_arch=89, info_arch=qf_capi.QF_CLIP_ARCH_QWEN3, info_head_dim=128)
        (obj_vis,) = loader.load_clip(
            str(q3vl_vis_p.name), type="minimax", _folder_paths=fp, _lib=lib_q3vl_vis, _native_builder=_stub_builder
        )
        assert lib_q3vl_vis.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8]
        obj_vis._qf_clip_holder._ensure_handle_open()
        assert lib_q3vl_vis.create_attn_modes == [qf_capi.QF_CLIP_ATTN_INT8]
        obj_vis._qf_clip_holder.close()

        q3_d256_p = _write_i8_ckpt(
            root,
            "qwen3_text_qnorm_d256.safetensors",
            {"model.layers.0.self_attn.q_norm.weight": ("BF16", [256], b"\x00" * 512)},
        )
        lib_q3_d256 = _SmAwareClipLib(sm_arch=89, info_arch=qf_capi.QF_CLIP_ARCH_QWEN3, info_head_dim=128)
        (obj_d256,) = loader.load_clip(
            str(q3_d256_p.name), type="minimax", _folder_paths=fp, _lib=lib_q3_d256, _native_builder=_stub_builder
        )
        assert lib_q3_d256.probe_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO]
        obj_d256._qf_clip_holder._ensure_handle_open()
        assert lib_q3_d256.create_attn_modes == [qf_capi.QF_CLIP_ATTN_AUTO]
        obj_d256._qf_clip_holder.close()

        # Mutation self-checks: deleting vision exclusion (whole block or any single clause) must fail
        _qkn_anchor = "def _checkpoint_max_qk_norm_head_dim("
        _vis_qkn_block = (
            "        if (\n"
            "            key.startswith(_VISION_AUX_PREFIXES)\n"
            '            or ".vision_tower." in key\n'
            '            or ".vision_model." in key\n'
            '            or ".visual." in key\n'
            "        ):\n"
            "            continue\n"
        )

        def _mut_qkn_replace(src: str, old: str, new: str) -> str:
            idx = src.index(_qkn_anchor)
            tail = src[idx:]
            assert old in tail, f"missing mutation target in {_qkn_anchor}: {old!r}"
            return src[:idx] + tail.replace(old, new, 1)

        _assert_raises(
            AssertionError,
            _check_qkn_exclusion,
            _load_mutated_fast_clip(lambda src: _mut_qkn_replace(src, _vis_qkn_block, "")),
        )
        for _clause, _witness_key in (
            ("key.startswith(_VISION_AUX_PREFIXES)", "visual.blocks.0.self_attn.q_norm.weight"),
            ('".vision_tower." in key', "backbone.vision_tower.layers.0.self_attn.q_norm.weight"),
            ('".vision_model." in key', "backbone.vision_model.layers.0.self_attn.q_norm.weight"),
            ('".visual." in key', "backbone.visual.layers.0.self_attn.q_norm.weight"),
        ):
            mut_m = _load_mutated_fast_clip(lambda src, c=_clause: _mut_qkn_replace(src, c, "False"))
            assert mut_m._checkpoint_max_qk_norm_head_dim({_witness_key: {"shape": [256]}}) == 256  # noqa: SLF001

        # 7) Encode-time TE_ATTN_BIAS retry & negative/boundary branches with distinct non-zero runtime opts
        ids = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
        expected_opt = (qf_capi.QF_CLIP_ATTN_AUTO, qf_capi.QF_CLIP_SPARSE_BALANCED, 2, 6144)

        def _capture_exc(fn: Any, *args: Any, **kwargs: Any) -> RuntimeError:
            try:
                fn(*args, **kwargs)
            except RuntimeError as exc:
                return exc
            raise AssertionError(f"Expected RuntimeError from {getattr(fn, '__name__', fn)}")

        def _call_encode(h: Any, token_ids: Any = None) -> Any:
            return h.encode(
                input_ids_host=ids if token_ids is None else token_ids,
                inputs_embeds_dev=None,
                attention_mask_host=mask,
                position_ids_host=None,
                visual_pos_mask_host=None,
                deepstack_embeds_dev=None,
                intermediate_output=None,
                final_layer_norm_intermediate=True,
                return_pooled=False,
                execution_device=torch.device("cpu"),
            )

        def _load_enc_holder(lib_obj: Any) -> Any:
            (obj_tmp,) = loader.load_clip(
                str(q3_p.name),
                type="minimax",
                sparse_attn="balanced",
                enable_cuda_graph="on",
                vram_budget_mb=6144,
                _folder_paths=fp,
                _lib=lib_obj,
                _native_builder=_stub_builder,
            )
            h_tmp = obj_tmp._qf_clip_holder
            assert h_tmp._sparse_mode == qf_capi.QF_CLIP_SPARSE_BALANCED  # noqa: SLF001
            assert h_tmp._graph_mode == 2  # noqa: SLF001
            assert h_tmp._vram_budget_mb == 6144  # noqa: SLF001
            return h_tmp

        # 7a) Happy path: TE_ATTN_BIAS switches to auto once with exact non-zero (sparse, graph, budget) & retries
        lib_enc = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: key_bias requires SM89")],
        )
        holder = _load_enc_holder(lib_enc)
        _call_encode(holder)
        assert lib_enc.encode_calls == 2
        assert lib_enc.runtime_opts == [expected_opt]
        assert holder._attn_mode == qf_capi.QF_CLIP_ATTN_AUTO  # noqa: SLF001
        # Same input hits _cond_cache under post-downgrade AUTO key (0 redundant native calls)
        _call_encode(holder)
        assert lib_enc.encode_calls == 2
        # Distinct input bypasses _cond_cache and executes once under sticky AUTO (no second set_runtime_options)
        _call_encode(holder, token_ids=ids + 1)
        assert lib_enc.encode_calls == 3
        assert len(lib_enc.runtime_opts) == 1
        holder.close()

        # 7b) set_runtime_options fails & overwrites qf_last_error -> keeps INT8, no retry, preserves original diag/status
        lib_opt_fail = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: original encode failure")],
            set_opt_fail=(qf_capi.QF_ERR_INTERNAL, b"SET_OPT_OVERWRITTEN: runtime options rejected"),
        )
        h_opt = _load_enc_holder(lib_opt_fail)
        exc_opt = _capture_exc(_call_encode, h_opt)
        assert "TE_ATTN_BIAS: original encode failure" in str(exc_opt)
        assert "SET_OPT_OVERWRITTEN" not in str(exc_opt)
        assert getattr(exc_opt, "qf_status", None) == qf_capi.QF_ERR_UNSUPPORTED
        assert h_opt._attn_mode == qf_capi.QF_CLIP_ATTN_INT8  # noqa: SLF001
        assert lib_opt_fail.encode_calls == 1
        assert lib_opt_fail.runtime_opts == [expected_opt]
        h_opt.close()

        # 7c) Unrelated QF_ERR_UNSUPPORTED on encode -> no set_runtime_options, no retry
        lib_enc_unrel = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_FMT_UNSUP: unsupported layout")],
        )
        h_unrel = _load_enc_holder(lib_enc_unrel)
        exc_unrel = _capture_exc(_call_encode, h_unrel)
        assert "TE_FMT_UNSUP: unsupported layout" in str(exc_unrel)
        assert getattr(exc_unrel, "qf_status", None) == qf_capi.QF_ERR_UNSUPPORTED
        assert h_unrel._attn_mode == qf_capi.QF_CLIP_ATTN_INT8  # noqa: SLF001
        assert lib_enc_unrel.runtime_opts == []
        assert lib_enc_unrel.encode_calls == 1
        h_unrel.close()

        # 7d) Missing qf_clip_set_runtime_options (None / older engine) -> raises original error cleanly
        lib_no_opt = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[(qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: missing set_opt hook")],
        )
        h_no_opt = _load_enc_holder(lib_no_opt)
        lib_no_opt.qf_clip_set_runtime_options = None  # type: ignore[assignment]
        exc_no_opt = _capture_exc(_call_encode, h_no_opt)
        assert "TE_ATTN_BIAS: missing set_opt hook" in str(exc_no_opt)
        assert getattr(exc_no_opt, "qf_status", None) == qf_capi.QF_ERR_UNSUPPORTED
        assert h_no_opt._attn_mode == qf_capi.QF_CLIP_ATTN_INT8  # noqa: SLF001
        assert lib_no_opt.encode_calls == 1
        h_no_opt.close()

        # 7e) 2nd encode fails with QF_ERR_UNSUPPORTED -> bounded at 2 calls, raises retry error
        lib_enc_dup = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: first attempt failed"),
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: retry still unsupported"),
            ],
        )
        h_dup = _load_enc_holder(lib_enc_dup)
        exc_dup = _capture_exc(_call_encode, h_dup)
        assert "TE_ATTN_BIAS: retry still unsupported" in str(exc_dup)
        assert getattr(exc_dup, "qf_status", None) == qf_capi.QF_ERR_UNSUPPORTED
        assert h_dup._attn_mode == qf_capi.QF_CLIP_ATTN_AUTO  # noqa: SLF001
        assert lib_enc_dup.runtime_opts == [expected_opt]
        assert lib_enc_dup.encode_calls == 2
        h_dup.close()

        # 7f) 2nd encode fails with QF_ERR_AUTH -> bounded at 2 calls, raises auth guidance error
        lib_enc_auth2 = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[
                (qf_capi.QF_ERR_UNSUPPORTED, b"TE_ATTN_BIAS: first attempt failed"),
                (qf_capi.QF_ERR_AUTH, b"license expired on retry"),
            ],
        )
        h_auth2 = _load_enc_holder(lib_enc_auth2)
        exc_auth2 = _capture_exc(_call_encode, h_auth2)
        assert "license expired on retry" in str(exc_auth2)
        assert "API key" in str(exc_auth2)
        assert getattr(exc_auth2, "qf_status", None) is None
        assert h_auth2._attn_mode == qf_capi.QF_CLIP_ATTN_AUTO  # noqa: SLF001
        assert lib_enc_auth2.runtime_opts == [expected_opt]
        assert lib_enc_auth2.encode_calls == 2
        h_auth2.close()

        # 7g) QF_ERR_AUTH on 1st encode -> immediate auth raise, 0 set_runtime_options, 0 retry
        lib_enc_auth1 = _SmAwareClipLib(
            sm_arch=86,
            encode_failures=[(qf_capi.QF_ERR_AUTH, b"license rejected on first call")],
        )
        h_auth1 = _load_enc_holder(lib_enc_auth1)
        exc_auth1 = _capture_exc(_call_encode, h_auth1)
        assert "license rejected on first call" in str(exc_auth1)
        assert "API key" in str(exc_auth1)
        assert getattr(exc_auth1, "qf_status", None) is None
        assert h_auth1._attn_mode == qf_capi.QF_CLIP_ATTN_INT8  # noqa: SLF001
        assert lib_enc_auth1.runtime_opts == []
        assert lib_enc_auth1.encode_calls == 1
        h_auth1.close()


def test_track10e_f_vision_span_dedup_bg_prefetch_and_embed_coalesce() -> None:
    """Track 10E-F U10/U13/M08: 16B span down-align, zero-copy gate, storage-dedup 2x64MiB H2D, finally offload, inference escape, bg prefetch, coalesced embed."""
    import contextlib  # noqa: PLC0415
    import threading  # noqa: PLC0415
    from qf_internal.clip import comfy_adapter as _ca  # noqa: PLC0415

    # (a) _coalesce_st_spans 16B down-align:
    #     - mixed dtype BF16[2,4)+FP32[4,8) uses zero-copy view
    #     - unaligned-offset FP32[2,6) (rel_off % 4 == 2, e.g. a8w4 82B .comfy_quant) copies into an aligned independent buffer
    #     - bad byte length (nbytes % itemsize != 0), negative rel_off, and OOB span strictly fail-closed
    spans_mixed = _ca._coalesce_st_spans([("b", 2, 4), ("f", 4, 8)])  # noqa: SLF001
    assert len(spans_mixed) == 1
    assert spans_mixed[0][0] == 0 and spans_mixed[0][1] == 8
    raw_mix = bytearray(8)
    bf_val = torch.tensor([3.5], dtype=torch.bfloat16)
    fp_val = torch.tensor([-1.25], dtype=torch.float32)
    raw_mix[2:4] = bytes(bf_val.view(torch.uint8).tolist())
    raw_mix[4:8] = bytes(fp_val.view(torch.uint8).tolist())
    t_bf = _ca._tensor_from_owned_span(  # noqa: SLF001
        (raw_mix, 2, 2), {"dtype": "BF16", "shape": [1]}, "b", torch, allow_shared_span_view=True
    )
    t_fp = _ca._tensor_from_owned_span(  # noqa: SLF001
        (raw_mix, 4, 4), {"dtype": "F32", "shape": [1]}, "f", torch, allow_shared_span_view=True
    )
    assert torch.equal(t_bf, bf_val) and torch.equal(t_fp, fp_val)
    t_bf[0] = 7.0
    t_fp[0] = 2.5
    assert float(torch.frombuffer(raw_mix, dtype=torch.bfloat16, count=1, offset=2).item()) == 7.0
    assert float(torch.frombuffer(raw_mix, dtype=torch.float32, count=1, offset=4).item()) == 2.5

    spans_unalign = _ca._coalesce_st_spans([("unalign", 2, 6)])  # noqa: SLF001
    assert spans_unalign[0][0] == 0 and spans_unalign[0][1] == 6
    raw_unalign = bytearray(6)
    raw_unalign[2:6] = bytes(fp_val.view(torch.uint8).tolist())
    t_unalign = _ca._tensor_from_owned_span(  # noqa: SLF001
        (raw_unalign, 2, 4), {"dtype": "F32", "shape": [1]}, "unalign", torch, allow_shared_span_view=True
    )
    assert torch.equal(t_unalign, fp_val)
    t_unalign[0] = 11.0
    # Must NOT alias the unaligned source buffer even when allow_shared_span_view=True!
    assert float(torch.frombuffer(raw_unalign, dtype=torch.float32, count=1, offset=2).item()) == -1.25

    for bad_entry, bad_info in (
        ((bytearray(8), 0, 6), {"dtype": "F32", "shape": [1]}),   # nbytes % itemsize != 0
        ((bytearray(8), -2, 4), {"dtype": "F32", "shape": [1]}),  # rel_off < 0
        ((bytearray(6), 4, 4), {"dtype": "F32", "shape": [1]}),   # rel_off + nbytes > len(span_buf)
    ):
        _assert_raises(
            RuntimeError,
            _ca._tensor_from_owned_span,  # noqa: SLF001
            bad_entry,
            bad_info,
            "bad",
            torch,
        )
    # Zero-copy vs clone contract on _tensor_from_owned_span
    shared_buf = bytearray(64)
    shared_buf[0:4] = bytes(fp_val.view(torch.uint8).tolist())
    v_zc = _ca._tensor_from_owned_span(  # noqa: SLF001
        (shared_buf, 0, 4), {"dtype": "F32", "shape": [1]}, "zc", torch, allow_shared_span_view=True
    )
    v_cl = _ca._tensor_from_owned_span(  # noqa: SLF001
        (shared_buf, 0, 4), {"dtype": "F32", "shape": [1]}, "cl", torch, allow_shared_span_view=False
    )
    v_zc[0] = 9.0
    assert float(torch.frombuffer(shared_buf, dtype=torch.float32, count=1, offset=0).item()) == 9.0
    assert float(v_cl.item()) == -1.25

    # Dense (>=90%) vs sparse (<90%) vision span read path in _read_small_aux_tensors
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dense_t1 = torch.arange(16, dtype=torch.float32)
        dense_t2 = torch.arange(16, 32, dtype=torch.float32)
        dense_p = _write_safetensors(
            root / "vis_dense.safetensors",
            {
                "visual.a.weight": _tensor_entry(dense_t1, "F32"),
                "visual.b.weight": _tensor_entry(dense_t2, "F32"),
            },
        )
        hdr_d = qf_fast_clip.inspect_clip_checkpoint(str(dense_p), type_name="minimax")
        clone_calls_dense = [0]
        orig_clone = torch.Tensor.clone

        def _spy_clone(self_t: Any, *a: Any, **kw: Any) -> Any:
            clone_calls_dense[0] += 1
            return orig_clone(self_t, *a, **kw)

        torch.Tensor.clone = _spy_clone
        try:
            _tok, vis_d = _ca._read_small_aux_tensors(  # noqa: SLF001
                str(dense_p), hdr_d, torch, include_text=False, include_vision=True, target_dtype=torch.float32
            )
        finally:
            torch.Tensor.clone = orig_clone
        assert clone_calls_dense[0] == 0, f"dense vision span must skip clone, got {clone_calls_dense[0]}"
        assert torch.equal(vis_d["visual.a.weight"], dense_t1) and torch.equal(vis_d["visual.b.weight"], dense_t2)

        # Sparse (<90%): large gap tensor in middle (skipped text key) forces cloning
        gap_blob = b"\x00" * 4096
        sparse_p = _write_safetensors(
            root / "vis_sparse.safetensors",
            {
                "visual.a.weight": _tensor_entry(dense_t1, "F32"),
                "model.layers.0.input_layernorm.weight": ("U8", [len(gap_blob)], gap_blob),
                "visual.b.weight": _tensor_entry(dense_t2, "F32"),
            },
        )
        hdr_s = qf_fast_clip.inspect_clip_checkpoint(str(sparse_p), type_name="minimax")
        clone_calls_sparse = [0]

        def _spy_clone_sp(self_t: Any, *a: Any, **kw: Any) -> Any:
            clone_calls_sparse[0] += 1
            return orig_clone(self_t, *a, **kw)

        torch.Tensor.clone = _spy_clone_sp
        try:
            _tok, vis_s = _ca._read_small_aux_tensors(  # noqa: SLF001
                str(sparse_p), hdr_s, torch, include_text=False, include_vision=True, target_dtype=torch.float32
            )
        finally:
            torch.Tensor.clone = orig_clone
        assert clone_calls_sparse[0] == 2, f"sparse vision span must clone both tensors, got {clone_calls_sparse[0]}"
        assert torch.equal(vis_s["visual.a.weight"], dense_t1) and torch.equal(vis_s["visual.b.weight"], dense_t2)

        # Exact 0.90 boundary (144/160 = 0.90 -> 0 clones) vs below (140/160 = 0.875 -> clones)
        b_90 = torch.arange(36, dtype=torch.float32)  # 144 B
        b_90_p = _write_safetensors(
            root / "vis_exact_90.safetensors",
            {
                "visual.a.weight": _tensor_entry(b_90, "F32"),
                "model.layers.0.input_layernorm.weight": ("U8", [16], b"\x00" * 16),
                "visual.b.weight": ("U8", [0], b""),
            },
        )
        hdr_90 = qf_fast_clip.inspect_clip_checkpoint(str(b_90_p), type_name="minimax")
        b_90_p_span = _write_safetensors(
            root / "vis_exact_90_span.safetensors",
            {
                "visual.a.weight": _tensor_entry(b_90[:18], "F32"),  # 72 B
                "model.layers.0.input_layernorm.weight": ("U8", [16], b"\x00" * 16),  # 16 B gap
                "visual.b.weight": _tensor_entry(b_90[18:], "F32"),  # 72 B -> total span 160 B, surviving 144 B (0.90 exact)
            },
        )
        hdr_90s = qf_fast_clip.inspect_clip_checkpoint(str(b_90_p_span), type_name="minimax")
        c_90 = [0]
        torch.Tensor.clone = lambda self_t, *a, **kw: (c_90.__setitem__(0, c_90[0] + 1), orig_clone(self_t, *a, **kw))[1]
        try:
            _ca._read_small_aux_tensors(str(b_90_p_span), hdr_90s, torch, include_text=False, include_vision=True, target_dtype=torch.float32)  # noqa: SLF001
        finally:
            torch.Tensor.clone = orig_clone
        assert c_90[0] == 0, f"exact 0.90 utilization must stay zero-copy, got clones={c_90[0]}"
        del hdr_90

        b_below = _write_safetensors(
            root / "vis_below_90_span.safetensors",
            {
                "visual.a.weight": _tensor_entry(b_90[:17], "F32"),  # 68 B
                "model.layers.0.input_layernorm.weight": ("U8", [20], b"\x00" * 20),  # 20 B gap
                "visual.b.weight": _tensor_entry(b_90[18:], "F32"),  # 72 B -> total span 160 B, surviving 140 B (0.875)
            },
        )
        hdr_b90 = qf_fast_clip.inspect_clip_checkpoint(str(b_below), type_name="minimax")
        c_b90 = [0]
        torch.Tensor.clone = lambda self_t, *a, **kw: (c_b90.__setitem__(0, c_b90[0] + 1), orig_clone(self_t, *a, **kw))[1]
        try:
            _ca._read_small_aux_tensors(str(b_below), hdr_b90, torch, include_text=False, include_vision=True, target_dtype=torch.float32)  # noqa: SLF001
        finally:
            torch.Tensor.clone = orig_clone
        assert c_b90[0] == 2, f"0.875 utilization must clone both tensors, got {c_b90[0]}"

        # include_text=True, include_vision=True MUST clone even when 100% dense
        c_both = [0]
        torch.Tensor.clone = lambda self_t, *a, **kw: (c_both.__setitem__(0, c_both[0] + 1), orig_clone(self_t, *a, **kw))[1]
        try:
            _ca._read_small_aux_tensors(str(dense_p), hdr_d, torch, include_text=True, include_vision=True, target_dtype=torch.float32)  # noqa: SLF001
        finally:
            torch.Tensor.clone = orig_clone
        assert c_both[0] == 2, f"include_text=True must force clone, got {c_both[0]}"

        # Pure text (include_text=True, include_vision=False) excludes visual.* cleanly
        text_vis_p = _write_safetensors(
            root / "pure_text.safetensors",
            {
                "text_connector.w.weight": _tensor_entry(torch.ones((2, 2), dtype=torch.float32), "F32"),
                "visual.v.weight": _tensor_entry(torch.ones((2, 2), dtype=torch.float32), "F32"),
            },
        )
        hdr_tv = qf_fast_clip.inspect_clip_checkpoint(str(text_vis_p), type_name="minimax")
        _tok_pt, aux_pt = _ca._read_small_aux_tensors(str(text_vis_p), hdr_tv, torch, include_text=True, include_vision=False, target_dtype=torch.float32)  # noqa: SLF001
        assert set(aux_pt.keys()) == {"text_connector.w.weight"}

        # CWE-400 pin-amplification regression: 4 MiB quantized I8 weight + 8 B BF16 bias MUST NOT pin 4 MiB bytearray!
        big_i8 = torch.zeros((1024, 4096), dtype=torch.int8)  # 4 MiB
        big_sc = torch.ones((1024, 1), dtype=torch.float32)
        tiny_bias = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)  # 8 B
        mix_q_p = _write_safetensors(
            root / "vis_mix_quant_bias.safetensors",
            {
                "visual.q.weight": _tensor_entry(big_i8, "I8"),
                "visual.q.weight_scale": _tensor_entry(big_sc, "F32"),
                "visual.q.bias": _tensor_entry(tiny_bias, "BF16"),
                "visual.q.comfy_quant": _cq_entry({"format": "int8_tensorwise", "convrot": False}),
            },
        )
        hdr_mq = qf_fast_clip.inspect_clip_checkpoint(str(mix_q_p), type_name="minimax")
        _tok_mq, aux_mq = _ca._read_small_aux_tensors(str(mix_q_p), hdr_mq, torch, include_text=False, include_vision=True, target_dtype=torch.bfloat16)  # noqa: SLF001
        assert aux_mq["visual.q.bias"].untyped_storage().nbytes() == 8, aux_mq["visual.q.bias"].untyped_storage().nbytes()
        assert torch.equal(aux_mq["visual.q.bias"], tiny_bias)

        # SM75 BF16->FP16 cast span regression: 4 MiB BF16 weight (cast!) + 8 B FP32 bias MUST NOT pin 4 MiB bytearray!
        big_bf16 = torch.ones((1024, 2048), dtype=torch.bfloat16)  # 4 MiB
        tiny_f32 = torch.tensor([1.5, -2.5], dtype=torch.float32)  # 8 B
        mix_cast_p = _write_safetensors(
            root / "vis_mix_cast_bias.safetensors",
            {
                "visual.big.weight": _tensor_entry(big_bf16, "BF16"),
                "visual.small.bias": _tensor_entry(tiny_f32, "F32"),
            },
        )
        hdr_mc = qf_fast_clip.inspect_clip_checkpoint(str(mix_cast_p), type_name="minimax")
        _tok_mc, aux_mc = _ca._read_small_aux_tensors(str(mix_cast_p), hdr_mc, torch, include_text=False, include_vision=True, target_dtype=torch.float16)  # noqa: SLF001
        assert aux_mc["visual.small.bias"].untyped_storage().nbytes() == 8, aux_mc["visual.small.bias"].untyped_storage().nbytes()
        assert torch.equal(aux_mc["visual.small.bias"], tiny_f32)

        # _read_coalesced_st_spans negative span_lo & truncated EOF fail-closed
        import io as _io  # noqa: PLC0415
        _assert_raises(RuntimeError, _ca._read_coalesced_st_spans, _io.BytesIO(b"\x00" * 16), 0, [(-16, 4, [("x", -2, 4)])], 16)  # noqa: SLF001
        _assert_raises(RuntimeError, _ca._read_coalesced_st_spans, _io.BytesIO(b"\x00" * 4), 0, [(0, 8, [("x", 0, 8)])], 8)  # noqa: SLF001

        # Mutation arms for aligned_lo = cur_lo & _SPAN_ALIGN_MASK and (rel_off % itemsize) != 0 copy fallback
        import types as _types  # noqa: PLC0415
        _ca_src = Path(_ca.__file__).read_text(encoding="utf-8")
        def _mk_ca_mut(old_s: str, new_s: str, name_m: str) -> Any:
            assert old_s in _ca_src, f"missing mutation anchor: {old_s!r}"
            mm = _types.ModuleType(name_m)
            mm.__dict__.update(_ca.__dict__)
            exec(compile(_ca_src.replace(old_s, new_s, 1), _ca.__file__, "exec"), mm.__dict__)
            return mm

        mut_no_align = _mk_ca_mut("aligned_lo = cur_lo & _SPAN_ALIGN_MASK", "aligned_lo = cur_lo", "_ca_mut_no_align")
        assert mut_no_align._coalesce_st_spans([("b", 2, 4), ("f", 4, 8)])[0][0] == 2  # noqa: SLF001

        mut_no_unalign_copy = _mk_ca_mut(
            "if (rel_off % itemsize) != 0:",
            "if False:",
            "_ca_mut_no_unalign_copy",
        )
        raw_ua_m = bytearray(6)
        raw_ua_m[2:6] = bytes(fp_val.view(torch.uint8).tolist())
        t_ua_m = mut_no_unalign_copy._tensor_from_owned_span(  # noqa: SLF001
            (raw_ua_m, 2, 4), {"dtype": "F32", "shape": [1]}, "unalign", torch, allow_shared_span_view=True
        )
        t_ua_m[0] = 99.0
        # Without copy fallback, mutation illegally aliases the unaligned source buffer!
        assert float(torch.frombuffer(raw_ua_m, dtype=torch.float32, count=1, offset=2).item()) == 99.0

    # (b) _move_vision_root_to_device_fast: storage dedup (params + buffers + transposed (2,3)/(3,2) + offset + 2x64MiB ring + finally sync)
    def _make_fake_cuda_env(
        *,
        fail_h2d_at: int | None = None,
        fail_record_at: int | None = None,
        fail_pin_at: int | None = None,
        fail_ev_sync: bool = False,
        fail_cuda_sync: bool = False,
    ) -> tuple[Any, Any, list[Any]]:
        ops: list[Any] = []
        fake_dev = SimpleNamespace(type="cuda", index=0)
        h2d_count = [0]
        rec_count = [0]
        pin_count = [0]

        class _FakeTensorBox:
            def __init__(self, real: torch.Tensor) -> None:
                self._t = real

            def copy_(self, src: Any, non_blocking: bool = False) -> Any:
                src_real = src._t if isinstance(src, _FakeTensorBox) else src
                if non_blocking:
                    idx = h2d_count[0]
                    h2d_count[0] += 1
                    ops.append(("h2d_nb", idx, int(src_real.numel())))
                    if fail_h2d_at is not None and idx == fail_h2d_at:
                        raise RuntimeError("injected h2d error")
                else:
                    ops.append(("stage_copy", int(src_real.numel())))
                self._t.copy_(src_real)
                return self

            def __getitem__(self, slc: Any) -> Any:
                return _FakeTensorBox(self._t[slc])

            def untyped_storage(self) -> Any:
                return self._t.untyped_storage()

            def set_(self, st: Any, off: int, sz: tuple[int, ...], stride: tuple[int, ...]) -> Any:
                self._t.set_(st, off, sz, stride)
                return self._t

        class _FakeEvent:
            def __init__(self) -> None:
                self.eid = len([o for o in ops if o[0] == "ev_new"])
                ops.append(("ev_new", self.eid))

            def record(self) -> None:
                idx = rec_count[0]
                rec_count[0] += 1
                ops.append(("ev_record", self.eid, idx))
                if fail_record_at is not None and idx == fail_record_at:
                    raise RuntimeError("injected record error")

            def synchronize(self) -> None:
                ops.append(("ev_sync", self.eid))
                if fail_ev_sync:
                    raise RuntimeError("secondary ev sync error")

        def _fake_empty(shape: Any, dtype: Any = None, device: Any = None, pin_memory: bool = False) -> Any:
            if pin_memory:
                pidx = pin_count[0]
                pin_count[0] += 1
                ops.append(("pin_alloc", tuple(shape)))
                if fail_pin_at is not None and pidx == fail_pin_at:
                    raise RuntimeError("pinned alloc failed")
                return _FakeTensorBox(torch.empty(shape, dtype=dtype))
            if device is fake_dev:
                if tuple(shape) == (0,):
                    return torch.empty(shape, dtype=dtype)
                ops.append(("arena_alloc", tuple(shape)))
                return _FakeTensorBox(torch.empty(shape, dtype=dtype))
            return torch.empty(shape, dtype=dtype)

        def _fake_cuda_sync(_d: Any = None) -> None:
            ops.append(("cuda_sync",))
            if fail_cuda_sync:
                raise RuntimeError("secondary cuda sync error")

        fake_cuda = SimpleNamespace(
            Event=_FakeEvent,
            device=lambda _d: contextlib.nullcontext(),
            synchronize=_fake_cuda_sync,
        )
        fake_torch = SimpleNamespace(
            uint8=torch.uint8,
            strided=torch.strided,
            empty=_fake_empty,
            cuda=fake_cuda,
        )
        return fake_torch, fake_dev, ops

    base = torch.arange(12, dtype=torch.float32)
    other_bf16 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    v_mod = torch.nn.Module()
    v_mod.p_a = torch.nn.Parameter(base[:6].view(2, 3))
    v_mod.register_buffer("b_t", base[:6].view(2, 3).t())  # (3,2) transposed alias of p_a!
    v_mod.register_buffer("b_off", base[6:].view(3, 2))    # offset=6 alias of same storage!
    v_mod.p_bf16 = torch.nn.Parameter(other_bf16)          # distinct mixed-dtype storage
    v_mod.register_buffer("b_empty", torch.empty((0,), dtype=torch.float32))
    assert v_mod.p_a.untyped_storage().data_ptr() == v_mod.b_t.untyped_storage().data_ptr() == v_mod.b_off.untyped_storage().data_ptr()
    orig_p_a = v_mod.p_a.clone()
    orig_b_t = v_mod.b_t.clone()
    orig_b_off = v_mod.b_off.clone()
    orig_b_t_stride = v_mod.b_t.stride()
    orig_bf16 = v_mod.p_bf16.clone()

    fake_torch, fake_dev, ops = _make_fake_cuda_env()
    orig_chunk = _ca._VISION_H2D_CHUNK_BYTES  # noqa: SLF001
    _ca._VISION_H2D_CHUNK_BYTES = 16  # noqa: SLF001
    try:
        # Stub .to() only for the empty tensor
        orig_to = torch.Tensor.to
        torch.Tensor.to = lambda self_t, dev=None, *a, **kw: self_t if dev is fake_dev else orig_to(self_t, dev, *a, **kw)
        try:
            _ca._move_vision_root_to_device_fast(v_mod, fake_dev, fake_torch)  # noqa: SLF001
        finally:
            torch.Tensor.to = orig_to
    finally:
        _ca._VISION_H2D_CHUNK_BYTES = orig_chunk  # noqa: SLF001

    pin_allocs = [o for o in ops if o[0] == "pin_alloc"]
    assert len(pin_allocs) == 2 and all(o[1] == (16,) for o in pin_allocs), ops
    h2d_ops = [o for o in ops if o[0] == "h2d_nb"]
    # 48 B shared storage (copied ONCE: 16+16+16) + 8 B BF16 storage (8) => 4 chunks total, 56 bytes total
    assert sum(o[2] for o in h2d_ops) == 48 + 8 and len(h2d_ops) == 4, h2d_ops
    # Slot 0 MUST be synchronized BEFORE chunk 2 reuses slot 0!
    idx_sync_0 = next(i for i, o in enumerate(ops) if o == ("ev_sync", 0))
    idx_h2d_2 = next(i for i, o in enumerate(ops) if o[0] == "h2d_nb" and o[1] == 2)
    assert idx_sync_0 < idx_h2d_2, ops
    # Aliasing, shapes, strides, mixed dtype values all preserved!
    assert (
        v_mod.p_a.untyped_storage().data_ptr()
        == v_mod.b_t.untyped_storage().data_ptr()
        == v_mod.b_off.untyped_storage().data_ptr()
        == v_mod.p_bf16.untyped_storage().data_ptr()
    )
    assert tuple(v_mod.p_a.shape) == (2, 3) and tuple(v_mod.b_t.shape) == (3, 2)
    assert v_mod.b_t.stride() == orig_b_t_stride
    assert torch.equal(v_mod.p_a, orig_p_a) and torch.equal(v_mod.b_t, orig_b_t)
    assert torch.equal(v_mod.b_off, orig_b_off) and torch.equal(v_mod.p_bf16, orig_bf16)

    # Error cleanup in finally: (1) mid-loop H2D failure still syncs pending events
    v_err = torch.nn.Module()
    v_err.p = torch.nn.Parameter(torch.arange(16, dtype=torch.float32))  # 64 B -> 4 chunks of 16 B
    ft_e1, fd_e1, ops_e1 = _make_fake_cuda_env(fail_h2d_at=1)
    _ca._VISION_H2D_CHUNK_BYTES = 16  # noqa: SLF001
    try:
        _assert_raises(RuntimeError, _ca._move_vision_root_to_device_fast, v_err, fd_e1, ft_e1)  # noqa: SLF001
    finally:
        _ca._VISION_H2D_CHUNK_BYTES = orig_chunk  # noqa: SLF001
    assert ("ev_sync", 0) in ops_e1, ops_e1

    # Error cleanup in finally: (2) Event.record failure after copy_ invokes cuda.synchronize
    ft_e2, fd_e2, ops_e2 = _make_fake_cuda_env(fail_record_at=0)
    _ca._VISION_H2D_CHUNK_BYTES = 16  # noqa: SLF001
    try:
        _assert_raises(RuntimeError, _ca._move_vision_root_to_device_fast, v_err, fd_e2, ft_e2)  # noqa: SLF001
    finally:
        _ca._VISION_H2D_CHUNK_BYTES = orig_chunk  # noqa: SLF001
    assert ("cuda_sync",) in ops_e2, ops_e2

    # Error cleanup in finally: (3) original H2D/record exception MUST NOT be masked by secondary sync failure
    ft_e3, fd_e3, ops_e3 = _make_fake_cuda_env(fail_h2d_at=1, fail_ev_sync=True, fail_cuda_sync=True)
    _ca._VISION_H2D_CHUNK_BYTES = 16  # noqa: SLF001
    exc_e3: BaseException | None = None
    try:
        try:
            _ca._move_vision_root_to_device_fast(v_err, fd_e3, ft_e3)  # noqa: SLF001
        except RuntimeError as exc:
            exc_e3 = exc
    finally:
        _ca._VISION_H2D_CHUNK_BYTES = orig_chunk  # noqa: SLF001
    assert exc_e3 is not None and "injected h2d error" in str(exc_e3), exc_e3
    assert ("cuda_sync",) in ops_e3 and ("ev_sync", 0) in ops_e3

    # pin_memory=True alloc failure (slot 0 and slot 1) falls back cleanly to v_root.to(target_dev)
    for bad_slot in (0, 1):
        pin_fb: list[Any] = []
        ft_p, fd_p, _ops_p = _make_fake_cuda_env(fail_pin_at=bad_slot)
        v_pin = SimpleNamespace(
            parameters=lambda: [torch.arange(8, dtype=torch.float32)],
            buffers=lambda: [],
            to=lambda d, _fb=pin_fb: _fb.append(d),
        )
        _ca._move_vision_root_to_device_fast(v_pin, fd_p, ft_p)  # noqa: SLF001
        assert pin_fb == [fd_p], f"pin_memory failure at slot {bad_slot} did not fall back"

    # is_quantized / is_conj / is_neg fallback to v_root.to(target_dev)
    for label_fb, fake_t in (
        ("non_cpu", SimpleNamespace(device=SimpleNamespace(type="mps"), is_sparse=False)),
        ("quantized", SimpleNamespace(device=SimpleNamespace(type="cpu"), is_sparse=False, is_quantized=True)),
        ("conj", SimpleNamespace(device=SimpleNamespace(type="cpu"), is_sparse=False, is_conj=lambda: True, untyped_storage=lambda: None)),
        ("neg", SimpleNamespace(device=SimpleNamespace(type="cpu"), is_sparse=False, is_neg=lambda: True, untyped_storage=lambda: None)),
    ):
        fallback_calls: list[Any] = []
        fake_mod = SimpleNamespace(
            parameters=lambda _t=fake_t: [_t],
            buffers=lambda: [],
            to=lambda d, _fb=fallback_calls: _fb.append(d),
        )
        _ca._move_vision_root_to_device_fast(fake_mod, fake_dev, fake_torch)  # noqa: SLF001
        assert fallback_calls == [fake_dev], label_fb

    # Mutation arm: removing pre-reuse ev.synchronize() leaves slot 0 unsynced before chunk 2
    mut_no_ev_sync = _mk_ca_mut(
        "if ring_pending[slot]:\n                            ring_events[slot].synchronize()",
        "if False:\n                            ring_events[slot].synchronize()",
        "_ca_mut_no_ev_sync",
    )
    ft_ms, fd_ms, ops_ms = _make_fake_cuda_env()
    mut_no_ev_sync._VISION_H2D_CHUNK_BYTES = 16  # noqa: SLF001
    v_ms = torch.nn.Module()
    v_ms.p = torch.nn.Parameter(torch.arange(16, dtype=torch.float32))
    mut_no_ev_sync._move_vision_root_to_device_fast(v_ms, fd_ms, ft_ms)  # noqa: SLF001
    ms_syncs = [i for i, o in enumerate(ops_ms) if o == ("ev_sync", 0)]
    ms_h2d_2 = next(i for i, o in enumerate(ops_ms) if o[0] == "h2d_nb" and o[1] == 2)
    assert all(i > ms_h2d_2 for i in ms_syncs), ops_ms

    # (c) preprocess_embed immediate offload + inference_mode escape + M08 mutations
    def _run_preprocess_contract(ca_mod: Any, *, raise_in_fn: bool = False, raise_in_store: bool = False, cache_hit: bool = False) -> tuple[bool, bool, bool]:
        class _NoopLib:
            def qf_last_error(self) -> bytes:
                return b""

            def qf_clip_destroy(self, _h: Any) -> None:
                pass

        seen_inf: list[bool] = []
        offload_calls: list[int] = []

        class _VisTr(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.visual = torch.nn.Linear(4, 4, bias=False)
                # Ensure text_connector is None to cover tc is None path!
                self.text_connector = None

            def preprocess_embed(self, _emb: Any, _dev: Any) -> Any:
                seen_inf.append(bool(torch.is_inference_mode_enabled()))
                if raise_in_fn:
                    raise RuntimeError("vit boom")
                toks = torch.ones((2, 4), dtype=torch.float32)
                return toks, {"deepstack": [torch.zeros((1, 4), dtype=torch.float32)]}

            def forward(self, _x: Any, embeds: Any = None, **_kw: Any) -> Any:
                return embeds, embeds

        info = qf_capi.QFClipInfo()
        info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
        info.arch = qf_capi.QF_CLIP_ARCH_QWEN3
        info.hidden_size = 4
        info.num_layers = 1
        info.act_dtype = qf_capi.QF_DTYPE_FP32
        holder = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
            lib=_NoopLib(),
            clip_handle=0x9101,
            info=info,
            device_id=0,
            unload_after_encode=False,
            real_path="/fake/vis.safetensors",
            cfg_snapshot={"attn_backend": "auto"},
            ckpt_stat4=(1, 1, 1, 1),
        )
        te = torch.nn.Module()
        te.transformer = _VisTr()
        fake_clip = SimpleNamespace(
            cond_stage_model=te,
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
        )
        orig_offload = ca_mod._offload_single_aux_module  # noqa: SLF001
        ca_mod._offload_single_aux_module = lambda m, d, t: (offload_calls.append(1), orig_offload(m, d, t))[1]  # noqa: SLF001
        try:
            ca_mod._attach_fast_clip_adapters(fake_clip, holder, {}, torch)  # noqa: SLF001
            if raise_in_store:
                holder.store_vision_cache = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cache write boom"))
            emb_arg = {"type": "image", "data": torch.zeros((1, 4, 4, 3), dtype=torch.float32)}
            if cache_hit:
                key_pair = holder.compute_vision_cache_key(
                    te.transformer._wrapped_box[0], 0, (emb_arg, torch.device("cpu")), {}, torch  # noqa: SLF001
                )
                assert key_pair is not None
                holder.store_vision_cache(key_pair[0], (torch.zeros((2, 4)), {"deepstack": []}), torch)
            any_inf = False
            with torch.inference_mode():
                try:
                    res = te.transformer.preprocess_embed(emb_arg, torch.device("cpu"))
                    any_inf = bool(res[0].is_inference()) or any(bool(t.is_inference()) for t in res[1]["deepstack"])
                except RuntimeError:
                    pass
            return (bool(seen_inf and seen_inf[0]), any_inf, len(offload_calls) >= 1)
        finally:
            ca_mod._offload_single_aux_module = orig_offload  # noqa: SLF001
            holder.close()

    in_inf, out_is_inf, did_offload = _run_preprocess_contract(_ca)
    assert in_inf is True and out_is_inf is False and did_offload is True
    assert _run_preprocess_contract(_ca, raise_in_fn=True)[2] is True
    assert _run_preprocess_contract(_ca, raise_in_store=True)[2] is True
    assert _run_preprocess_contract(_ca, cache_hit=True)[2] is True

    # M08 mutations: dropping `finally: _offload_aux_modules()` or dropping `_clone_out_of_inference_mode` MUST fail!
    def _compile_ca_mutant(old: str, new: str) -> Any:
        import types as _types  # noqa: PLC0415

        src = Path(_ca.__file__).read_text(encoding="utf-8")
        assert old in src, f"mutation anchor missing: {old!r}"
        mod_mut = _types.ModuleType("_ca_mut_m08")
        mod_mut.__dict__.update(_ca.__dict__)
        exec(compile(src.replace(old, new, 1), _ca.__file__, "exec"), mod_mut.__dict__)
        return mod_mut

    mut_no_offload = _compile_ca_mutant(
        "                                        finally:\n"
        "                                            if exc_in_pre or _should_offload_vision_after_preprocess(\n"
        "                                                h_live, target_dev, _vr_refs, torch_mod\n"
        "                                            ):\n"
        "                                                _offload_aux_modules()",
        "                                        finally:\n                                            pass",
    )
    assert _run_preprocess_contract(mut_no_offload, raise_in_fn=True)[2] is False

    mut_no_escape = _compile_ca_mutant(
        "out_val = _clone_out_of_inference_mode(raw_out_val, torch_mod)",
        "out_val = raw_out_val",
    )
    assert _run_preprocess_contract(mut_no_escape)[1] is True

    # (d) _BgVisionPrefetcher cancel/join/timeout zero late publish + _post_unload_cb thin-wrap
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        st_p = _write_safetensors(
            root / "bg_vis.safetensors",
            {
                "model.layers.0.input_layernorm.weight": ("BF16", [4], b"\x00" * 8),
                "visual.w.weight": _tensor_entry(torch.ones((2, 2), dtype=torch.float32), "F32"),
            },
        )
        hdr = qf_fast_clip.inspect_clip_checkpoint(str(st_p), type_name="minimax")
        entered = threading.Event()
        release = threading.Event()
        orig_read_aux = _ca._read_small_aux_tensors  # noqa: SLF001

        def _slow_read_aux(*_a: Any, **_kw: Any) -> Any:
            entered.set()
            release.wait(timeout=2.0)
            return {}, {"visual.w.weight": torch.ones((2, 2), dtype=torch.float32)}

        _ca._read_small_aux_tensors = _slow_read_aux  # noqa: SLF001
        try:
            pf = _ca._BgVisionPrefetcher(real_path=str(st_p), hdr_info=hdr, torch_mod=torch, aux_dtype=torch.float32)  # noqa: SLF001
            assert pf.start() is True
            assert entered.wait(timeout=1.0)
            # Cancel before worker finishes -> timed-out cancel returns False, then after release NO late publish!
            assert pf.cancel_and_join(timeout_s=0.02) is False
            release.set()
            if pf._thread is not None:  # noqa: SLF001
                pf._thread.join(timeout=1.0)  # noqa: SLF001
            assert pf._prefetched_sd is None  # noqa: SLF001
            assert pf.consume() == (False, None)

            # Timeout inside consume() also bumps generation and prevents late publish!
            entered.clear()
            release.clear()
            pf2 = _ca._BgVisionPrefetcher(real_path=str(st_p), hdr_info=hdr, torch_mod=torch, aux_dtype=torch.float32)  # noqa: SLF001
            assert pf2.start() is True
            assert entered.wait(timeout=1.0)
            assert pf2.consume(timeout_s=0.02) == (False, None)
            release.set()
            if pf2._thread is not None:  # noqa: SLF001
                pf2._thread.join(timeout=1.0)  # noqa: SLF001
            assert pf2._prefetched_sd is None  # noqa: SLF001

            # _worker exception falls back cleanly to synchronous _read_small_aux_tensors
            def _boom_read_aux(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("bg worker boom")

            _ca._read_small_aux_tensors = _boom_read_aux  # noqa: SLF001
            pf_err = _ca._BgVisionPrefetcher(real_path=str(st_p), hdr_info=hdr, torch_mod=torch, aux_dtype=torch.float32)  # noqa: SLF001
            assert pf_err.start() is True
            assert pf_err.consume(timeout_s=1.0) == (False, None)
            _ca._read_small_aux_tensors = _slow_read_aux  # noqa: SLF001

            # Mutation arm: dropping `_cancel_ev.is_set() or _gen != my_gen` allows late publish!
            mut_late_pub = _mk_ca_mut(
                "if self._cancel_ev.is_set() or self._gen != my_gen:",
                "if False:",
                "_ca_mut_late_pub",
            )
            mut_late_pub._read_small_aux_tensors = _slow_read_aux  # noqa: SLF001
            entered.clear()
            release.clear()
            pf_mut = mut_late_pub._BgVisionPrefetcher(real_path=str(st_p), hdr_info=hdr, torch_mod=torch, aux_dtype=torch.float32)  # noqa: SLF001
            assert pf_mut.start() is True
            assert entered.wait(timeout=1.0)
            assert pf_mut.cancel_and_join(timeout_s=0.02) is False
            release.set()
            if pf_mut._thread is not None:  # noqa: SLF001
                pf_mut._thread.join(timeout=1.0)  # noqa: SLF001
            assert pf_mut._prefetched_sd is not None  # noqa: SLF001 (mutation must kill zero-late-publish oracle!)

            # _attach_fast_clip_adapters mid-attach exception leaks 0 threads (install_aux_vram_guard & _install_prompt_text_recorder)
            for fail_site in ("guard", "recorder"):
                entered.clear()
                release.clear()
                orig_guard = _ca.install_aux_vram_guard
                orig_rec = _ca._install_prompt_text_recorder  # noqa: SLF001
                orig_env_le = os.environ.get("QF_CLIP_BG_VISION_PREFETCH")
                os.environ["QF_CLIP_BG_VISION_PREFETCH"] = "1"
                if fail_site == "guard":
                    _ca.install_aux_vram_guard = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("guard boom"))
                else:
                    def _boom_rec(*_a: Any, **_kw: Any) -> None:
                        entered.wait(timeout=1.0)
                        release.set()
                        raise RuntimeError("rec boom")
                    _ca._install_prompt_text_recorder = _boom_rec  # noqa: SLF001
                class _LeakLib:
                    def qf_last_error(self) -> bytes:
                        return b""
                    def qf_clip_destroy(self, _h: Any) -> None:
                        pass
                info_lk = qf_capi.QFClipInfo()
                info_lk.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                info_lk.arch = qf_capi.QF_CLIP_ARCH_QWEN3
                info_lk.hidden_size = 4
                info_lk.num_layers = 1
                info_lk.act_dtype = qf_capi.QF_DTYPE_FP32
                h_lk = qf_fast_clip._FastClipHandleHolder(lib=_LeakLib(), clip_handle=0x9301, info=info_lk, device_id=0, unload_after_encode=False)  # noqa: SLF001
                te_lk = torch.nn.Module()
                te_lk.transformer = torch.nn.Module()
                te_lk.transformer.visual = torch.nn.Linear(2, 2, bias=False, device="meta")
                te_lk.transformer.forward = lambda *_a, **_kw: None
                fc_lk = SimpleNamespace(cond_stage_model=te_lk, patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")))
                try:
                    _assert_raises(RuntimeError, _ca._attach_fast_clip_adapters, fc_lk, h_lk, {}, torch, real_path=str(st_p), hdr_info=hdr, aux_dtype=torch.float32)  # noqa: SLF001
                finally:
                    _ca.install_aux_vram_guard = orig_guard
                    _ca._install_prompt_text_recorder = orig_rec  # noqa: SLF001
                    if orig_env_le is None:
                        os.environ.pop("QF_CLIP_BG_VISION_PREFETCH", None)
                    else:
                        os.environ["QF_CLIP_BG_VISION_PREFETCH"] = orig_env_le
                    release.set()
                    h_lk.close()
                alive_bg = [t for t in threading.enumerate() if t.name == "qf-bg-vision-prefetch" and t.is_alive()]
                assert not alive_bg, f"leaked bg prefetch thread on {fail_site}: {alive_bg}"

            # _attach_fast_clip_adapters with QF_CLIP_BG_VISION_PREFETCH=1 wraps _post_unload_cb (no parallel holder field)
            import functools as _functools  # noqa: PLC0415
            for lifecycle in ("close", "close_if_idle", "retire_for_full_unload", "retire_none_handle", "destroy_nonblocking", "encode_post_unload", "wraps_retire"):
                entered.clear()
                release.clear()
                class _NoopLib2:
                    def qf_last_error(self) -> bytes:
                        return b""
                    def qf_clip_destroy(self, _h: Any) -> None:
                        pass
                    def qf_clip_unload_vram(self, _h: Any, freed_ptr: Any) -> int:
                        return qf_capi.QF_OK
                    def qf_clip_encode(self, _h: Any, ep_p: Any) -> int:
                        ep = ep_p._obj
                        fill = torch.zeros((int(ep.out_hidden_bytes) // 4,), dtype=torch.float32)
                        ctypes.memmove(int(ep.out_hidden_dev), int(fill.data_ptr()), int(ep.out_hidden_bytes))
                        return qf_capi.QF_OK
                info2 = qf_capi.QFClipInfo()
                info2.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
                info2.arch = qf_capi.QF_CLIP_ARCH_QWEN3
                info2.hidden_size = 4
                info2.num_layers = 1
                info2.act_dtype = qf_capi.QF_DTYPE_FP32
                h2 = qf_fast_clip._FastClipHandleHolder(  # noqa: SLF001
                    lib=_NoopLib2(),
                    clip_handle=0x9201,
                    info=info2,
                    device_id=0,
                    unload_after_encode=(lifecycle == "encode_post_unload"),
                )
                before_fields = set(h2.__dict__.keys())
                te2 = torch.nn.Module()
                te2.transformer = torch.nn.Module()
                te2.transformer.visual = torch.nn.Linear(2, 2, bias=False, device="meta")
                te2.transformer.forward = lambda *_a, **_kw: None
                fc2 = SimpleNamespace(
                    cond_stage_model=te2,
                    patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
                )
                orig_env = os.environ.get("QF_CLIP_BG_VISION_PREFETCH")
                os.environ["QF_CLIP_BG_VISION_PREFETCH"] = "1"
                try:
                    _ca._attach_fast_clip_adapters(  # noqa: SLF001
                        fc2, h2, {}, torch, real_path=str(st_p), hdr_info=hdr, aux_dtype=torch.float32
                    )
                finally:
                    if orig_env is None:
                        os.environ.pop("QF_CLIP_BG_VISION_PREFETCH", None)
                    else:
                        os.environ["QF_CLIP_BG_VISION_PREFETCH"] = orig_env
                # Strictly NO new parallel callback field on holder!
                added_cb_fields = {k for k in set(h2.__dict__.keys()) - before_fields if "cb" in k or "prefetch" in k or "cancel" in k}
                assert not added_cb_fields, f"unexpected parallel callback fields: {added_cb_fields}"
                assert entered.wait(timeout=1.0)
                cancel_hits = [0]
                nb_hits = [0]
                orig_pf_cancel = _ca._BgVisionPrefetcher.cancel_and_join  # noqa: SLF001
                orig_pf_nb = _ca._BgVisionPrefetcher.cancel_nonblocking  # noqa: SLF001

                def _spy_pf_cancel(self_pf: Any, timeout_s: float | None = None) -> bool:
                    cancel_hits[0] += 1
                    release.set()
                    return orig_pf_cancel(self_pf, timeout_s=timeout_s)

                def _spy_pf_nb(self_pf: Any) -> None:
                    nb_hits[0] += 1
                    release.set()
                    orig_pf_nb(self_pf)

                _ca._BgVisionPrefetcher.cancel_and_join = _spy_pf_cancel  # noqa: SLF001
                _ca._BgVisionPrefetcher.cancel_nonblocking = _spy_pf_nb  # noqa: SLF001
                try:
                    if lifecycle == "wraps_retire":
                        raw_cb = h2._post_unload_cb  # noqa: SLF001
                        @_functools.wraps(raw_cb)
                        def _wrapped_cb(_r: Any = raw_cb) -> None:
                            _r()
                        h2._post_unload_cb = _wrapped_cb  # noqa: SLF001
                        assert h2.retire_for_full_unload() is True
                        assert cancel_hits[0] == 1
                    elif lifecycle == "retire_none_handle":
                        h2.clip_handle = None
                        assert h2.retire_for_full_unload() is False
                        assert cancel_hits[0] == 1
                    elif lifecycle == "destroy_nonblocking":
                        h2.destroy_nonblocking()
                        assert nb_hits[0] == 1 and cancel_hits[0] == 0
                    elif lifecycle == "close":
                        h2.close()
                        assert cancel_hits[0] == 1
                    elif lifecycle == "close_if_idle":
                        assert h2.close_if_idle(non_blocking=True) is True
                        assert cancel_hits[0] == 1
                    elif lifecycle == "retire_for_full_unload":
                        assert h2.retire_for_full_unload() is True
                        assert cancel_hits[0] == 1
                    else:
                        # Real holder.encode() post-unload path (NOT manual unload_vram!)
                        h2.encode(input_ids_host=torch.tensor([[1, 2]], dtype=torch.int32), torch_mod=torch)
                        assert cancel_hits[0] == 1
                finally:
                    _ca._BgVisionPrefetcher.cancel_and_join = orig_pf_cancel  # noqa: SLF001
                    _ca._BgVisionPrefetcher.cancel_nonblocking = orig_pf_nb  # noqa: SLF001
                    release.set()
                    h2.close()
        finally:
            _ca._read_small_aux_tensors = orig_read_aux  # noqa: SLF001

    # (e) U13: _HostEmbedRowReader coalesced weight & scale reads + strict < boundaries + deferred PerToken NaN
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        w_i8 = torch.randint(-100, 100, (16, 8), dtype=torch.int8)
        sc_f32 = torch.linspace(0.05, 0.8, 16, dtype=torch.float32).reshape(16, 1)
        sc_f32[1, 0] = float("nan")  # unrequested NaN row between 0 and 2!
        st_emb = _write_safetensors(
            root / "emb_coal.safetensors",
            {
                "model.embed_tokens.weight": _tensor_entry(w_i8, "I8"),
                "model.embed_tokens.weight_scale": _tensor_entry(sc_f32, "F32"),
                "model.layers.0.input_layernorm.weight": ("BF16", [8], b"\x00" * 16),
            },
        )
        hdr_e = qf_fast_clip.inspect_clip_checkpoint(str(st_emb), type_name="minimax")
        rr = _ca._HostEmbedRowReader(  # noqa: SLF001
            real_path=str(st_emb),
            hdr_info=hdr_e,
            embed_prefix="model.embed_tokens",
            scale_by_sqrt_h=False,
            torch_mod=torch,
        )
        # Coalesced [0, 2] spans unrequested NaN row 1 -> succeeds with w_io=1 < 2 and sc_io=1 < 2!
        out_02 = rr.lookup(torch.tensor([[0, 2]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        exp_02 = w_i8[[0, 2]].float() * sc_f32[[0, 2]]
        assert torch.allclose(out_02[0], exp_02, atol=1e-6)
        assert rr.last_lookup_row_reads == 2
        assert rr.last_lookup_weight_io_reads == 1 < rr.last_lookup_row_reads
        assert rr.last_lookup_scale_io_reads == 1 < rr.last_lookup_row_reads
        assert rr.last_lookup_io_reads == 1 < rr.last_lookup_row_reads

        # All-hot hit -> 0==0
        _ = rr.lookup(torch.tensor([[0, 2]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        assert (rr.last_lookup_row_reads, rr.last_lookup_io_reads, rr.last_lookup_weight_io_reads, rr.last_lookup_scale_io_reads) == (0, 0, 0, 0)

        # Single cold row [4] -> 1==1
        _ = rr.lookup(torch.tensor([[4]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        assert (rr.last_lookup_row_reads, rr.last_lookup_io_reads, rr.last_lookup_weight_io_reads, rr.last_lookup_scale_io_reads) == (1, 1, 1, 1)

        # Gap exceeding max_gap -> io == row == 2
        orig_gap = _ca._EMBED_COALESCE_MAX_GAP_BYTES  # noqa: SLF001
        _ca._EMBED_COALESCE_MAX_GAP_BYTES = 2  # noqa: SLF001
        try:
            _ = rr.lookup(torch.tensor([[6, 10]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        finally:
            _ca._EMBED_COALESCE_MAX_GAP_BYTES = orig_gap  # noqa: SLF001
        assert (rr.last_lookup_row_reads, rr.last_lookup_io_reads, rr.last_lookup_weight_io_reads, rr.last_lookup_scale_io_reads) == (2, 2, 2, 2)

        # Span exceeding _EMBED_COALESCE_MAX_SPAN_BYTES splits into 2 IO reads
        orig_span = _ca._EMBED_COALESCE_MAX_SPAN_BYTES  # noqa: SLF001
        _ca._EMBED_COALESCE_MAX_SPAN_BYTES = 16  # noqa: SLF001 (2 rows * 8 B = 16 B, 3-row span = 24 B > 16 B)
        try:
            _ = rr.lookup(torch.tensor([[12, 14]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        finally:
            _ca._EMBED_COALESCE_MAX_SPAN_BYTES = orig_span  # noqa: SLF001
        assert rr.last_lookup_row_reads == 2 and rr.last_lookup_weight_io_reads == 2

        # Empty ids (bsz==0 / seq_len==0) reset all 4 counters to 0 after prior cold read
        for empty_shape in ((0, 3), (1, 0)):
            _ = rr.lookup(torch.empty(empty_shape, dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
            assert (rr.last_lookup_row_reads, rr.last_lookup_io_reads, rr.last_lookup_weight_io_reads, rr.last_lookup_scale_io_reads) == (0, 0, 0, 0)

        # All 5 embedding dtypes (I8, BF16, F16, F32, F8_E4M3) coalesce bit-exact
        for dt_name, torch_dt, needs_sc in (
            ("I8", torch.int8, True),
            ("BF16", torch.bfloat16, False),
            ("F16", torch.float16, False),
            ("F32", torch.float32, False),
            ("F8_E4M3", torch.float8_e4m3fn, True),
        ):
            w_5 = (torch.arange(32, dtype=torch.float32).reshape(4, 8) * 0.25).to(torch_dt)
            entries_5: dict[str, Any] = {
                "model.embed_tokens.weight": _tensor_entry(w_5, dt_name),
                "model.layers.0.input_layernorm.weight": ("BF16", [8], b"\x00" * 16),
            }
            if needs_sc:
                entries_5["model.embed_tokens.weight_scale"] = _tensor_entry(torch.full((4, 1), 0.5, dtype=torch.float32), "F32")
            p_5 = _write_safetensors(root / f"emb_{dt_name}.safetensors", entries_5)
            h_5 = qf_fast_clip.inspect_clip_checkpoint(str(p_5), type_name="minimax")
            rr_5 = _ca._HostEmbedRowReader(real_path=str(p_5), hdr_info=h_5, embed_prefix="model.embed_tokens", scale_by_sqrt_h=False, torch_mod=torch)  # noqa: SLF001
            got_5 = rr_5.lookup(torch.tensor([[0, 2]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
            exp_5 = w_5.float()[[0, 2]] * (0.5 if needs_sc else 1.0)
            assert torch.allclose(got_5[0], exp_5, atol=1e-3), dt_name
            assert rr_5.last_lookup_weight_io_reads == 1 and rr_5.last_lookup_row_reads == 2

        # Truncated single-row and multi-row span reads fail-closed with RuntimeError
        import io as _io_emb  # noqa: PLC0415
        dst_tr = torch.empty((2, 8), dtype=torch.uint8)
        _assert_raises(RuntimeError, _ca._read_coalesced_rows, _io_emb.BytesIO(b"\x00" * 4), 0, 8, [0], dst_tr, torch, kind_label="embedding row")  # noqa: SLF001
        _assert_raises(RuntimeError, _ca._read_coalesced_rows, _io_emb.BytesIO(b"\x00" * 10), 0, 8, [0, 1], dst_tr, torch, kind_label="embedding row")  # noqa: SLF001

        # Requesting NaN row [1] MUST raise ValueError
        _assert_raises(
            ValueError,
            rr.lookup,
            torch.tensor([[1]], dtype=torch.int32),
            out_dtype=torch.float32,
            device=torch.device("cpu"),
            torch_mod=torch,
        )

        # Scalar NaN rejected right in __init__
        st_nan_sc = _write_safetensors(
            root / "emb_scalar_nan.safetensors",
            {
                "model.embed_tokens.weight": _tensor_entry(w_i8, "I8"),
                "model.embed_tokens.weight_scale": _tensor_entry(torch.tensor(float("nan"), dtype=torch.float32), "F32"),
                "model.layers.0.input_layernorm.weight": ("BF16", [8], b"\x00" * 16),
            },
        )
        hdr_ns = qf_fast_clip.inspect_clip_checkpoint(str(st_nan_sc), type_name="minimax")
        _assert_raises(
            ValueError,
            _ca._HostEmbedRowReader,  # noqa: SLF001
            real_path=str(st_nan_sc),
            hdr_info=hdr_ns,
            embed_prefix="model.embed_tokens",
            scale_by_sqrt_h=False,
            torch_mod=torch,
        )

        # M10 mutation arms: skipping PerToken or Scalar NaN validation must fail to reject NaN
        mut_skip_pt_nan = _mk_ca_mut(
            "if not bool(torch_mod.isfinite(row_scales).all().item()):",
            "if False:",
            "_ca_mut_skip_pt_nan",
        )
        rr_pt_m = mut_skip_pt_nan._HostEmbedRowReader(real_path=str(st_emb), hdr_info=hdr_e, embed_prefix="model.embed_tokens", scale_by_sqrt_h=False, torch_mod=torch)  # noqa: SLF001
        got_nan_m = rr_pt_m.lookup(torch.tensor([[1]], dtype=torch.int32), out_dtype=torch.float32, device=torch.device("cpu"), torch_mod=torch)
        assert bool(torch.isnan(got_nan_m).any().item())

        mut_skip_sc_nan = _mk_ca_mut(
            "if not math.isfinite(scalar_scale_f32):",
            "if False:",
            "_ca_mut_skip_sc_nan",
        )
        rr_sc_m = mut_skip_sc_nan._HostEmbedRowReader(real_path=str(st_nan_sc), hdr_info=hdr_ns, embed_prefix="model.embed_tokens", scale_by_sqrt_h=False, torch_mod=torch)  # noqa: SLF001
        import math as _math  # noqa: PLC0415
        assert _math.isnan(rr_sc_m._scalar_scale_f32)  # noqa: SLF001


def run_all() -> None:
    test_capi_structs_enums_and_old_engine_compat()
    test_ui_schema_33_types_boolean_order_and_zero_api_key()
    test_header_preflight_broken_symlink_auto_disambiguation_and_fallback_policy()
    test_native_clip_encode_flags_4_wrappers_and_unload_after_encode()
    test_clip_convert_roundtrip_diamond_a8w4_protections_and_verify()
    test_clip_convert_security_9_negatives()
    test_clip_security_vlm_arch_hint_and_ffi_mutations()
    test_clip_convert_r1_fp8_scaled_prequant_and_gemma4_protections()
    test_vlm_fp8_convert_to_fastclip_ltxav_and_cuda_stream()
    test_patcher_loaded_size_detach_and_scratch_reuse_non_aliasing()
    test_right_pad_truncate_allpad_4d_all_stack_and_stats4arg()
    test_shim_zero_sync_derived_guard_text_connector_and_fixed_va()
    test_default_keep_resident_load_models_gpu_noop_and_teardown()
    test_gemma3_and_config_json_passthrough()
    test_skip_backbone_aux_prefix_meta_tensor_copy_safe()
    test_single_copy_mmap_aux_zero_warnings_and_0d_scalar()
    test_fallback_preserves_safetensors_symlink_path_for_extensionless_blobs()
    test_fast_clip_inference_mode_and_multimodal_real_embeds()
    test_aux_dtype_sm75_eager_and_deferred_vision()
    test_quantized_visual_aux_dequant_swizzle_rowmajor_and_skip_keys()
    test_unknown_or_ambiguous_visual_quant_fails_closed()
    test_cuda_inference_mode_zero_sync_contiguous_and_truncate()
    test_cpu_ref_clone_inplace_edit_tls_and_property_bridge()
    test_cuda_emb_dev_bidirectional_truncate_failsafe()
    test_header_split_embed_fmt_and_neutral_fallback_log()
    test_aux_quant_full_matrix_and_companion_limits()
    test_build_native_fast_clip_sm75_meta_sd_alignment()
    test_proxy_pre_encode_exception_clears_tls_records()
    test_mutation_m11_and_m12_guards()
    test_obsolete_qweight_and_bare_2d_int_detection()
    test_default_int8_attention_and_safe_downgrade()
    test_track10e_f_vision_span_dedup_bg_prefetch_and_embed_coalesce()
    print("OK: fast_clip_node_test passed (32/32)")


if __name__ == "__main__":
    run_all()
