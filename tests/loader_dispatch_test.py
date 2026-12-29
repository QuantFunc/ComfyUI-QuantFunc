#!/usr/bin/env python3
"""Behavioural tests for QuantFunc PC Engine loaders, unified in-place LoRA, VRAM coexistence,
workflow coercion, and liveness substrate.

Run: COMFY_ROOT=... python3 tests/loader_dispatch_test.py
"""
import ast
import ctypes
import fnmatch
import gc
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import struct
import sys
import tempfile
import types
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_PLUGIN = os.path.dirname(_HERE)


def _emit_skip(reason):
    print(f"LOADER_DISPATCH: SKIP — {reason}")
    return 77


def _load_plugin():
    comfy_root = os.environ.get("COMFY_ROOT")
    if not comfy_root:
        guess = os.path.dirname(os.path.dirname(_PLUGIN))
        comfy_root = guess if os.path.isfile(os.path.join(guess, "folder_paths.py")) else None
    if not comfy_root:
        return None, "ComfyUI root not found (set COMFY_ROOT)"
    sys.path.insert(0, comfy_root)
    try:
        sys.argv = [sys.argv[0], "--cpu"]
        import comfy.options
        comfy.options.enable_args_parsing()
        import folder_paths  # noqa: F401
        spec = importlib.util.spec_from_file_location("qfn_test_pkg", os.path.join(_PLUGIN, "__init__.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["qfn_test_pkg"] = mod
        spec.loader.exec_module(mod)
        return mod, None
    except Exception as exc:  # noqa: BLE001
        return None, f"plugin import failed: {type(exc).__name__}: {exc}"


class _DummyEngine:
    lib = "LIB"
    capacity_bytes = 4096
    step_count = 0
    sampler_step_count = 0

    def __init__(self):
        self.xfm = object()
        self.current_session = None

    def end_session_if_open(self):
        return (False, True)

    def destroy(self):
        self.xfm = None
        self.current_session = None


def main():
    qfn, why = _load_plugin()
    if qfn is None:
        return _emit_skip(why)
    if not getattr(qfn, "_IMPORT_OK", False):
        return _emit_skip("plugin imported but its comfy imports failed (_IMPORT_OK False)")
    import folder_paths
    import torch
    import comfy.model_base as _mb
    import comfy.sd as _csd
    import comfy.nested_tensor as _cnt
    import comfy.latent_formats as _clf
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3
    from comfy_extras.nodes_minimax_h3 import CANVAS_MULTIPLE as _CM
    from qfn_test_pkg import qf_modelpatcher as qfmp
    from qfn_test_pkg import qf_ltx_modelpatcher as qlm
    from qfn_test_pkg import qf_h3_modelpatcher as qh3
    from qfn_test_pkg import qf_krea2_modelpatcher as qk2
    from qfn_test_pkg import qf_qwenimage21_modelpatcher as qq21
    from qfn_test_pkg import qf_h3_image_modelpatcher as qh3i
    from qfn_test_pkg import qf_moss_modelpatcher as qmoss
    from qfn_test_pkg import qf_flux2_modelpatcher as qfl2
    from qfn_test_pkg import qf_flux3_modelpatcher as qfl3
    from qfn_test_pkg import qf_qwen_image_modelpatcher as qqim
    from qfn_test_pkg import qf_wan_modelpatcher as qwan
    from qfn_test_pkg import qf_ideogram46_modelpatcher as qid46
    from qfn_test_pkg import qf_zimage_modelpatcher as qzim
    from qfn_test_pkg import qf_fibo2_modelpatcher as qfib2

    sys.path.insert(0, _HERE)
    import _banned_terms as _bt
    from _source_map import read_logical_source

    bad = 0

    def check(label, ok, detail=""):
        nonlocal bad
        print(f"  [{'OK ' if ok else 'FAIL'}] {label}{(' ' + detail) if detail else ''}")
        if not ok:
            bad += 1

    tmp = tempfile.mkdtemp(prefix="qf_loader_test_")
    dm = os.path.join(tmp, "diffusion_models")
    os.makedirs(dm)
    for f in ("other.safetensors", "not-a-model.txt",
              "fx-ltx-2.5-quantfunc-4bit.safetensors",
              "fx-minimax-h3-quantfunc-int4.safetensors",
              "fx-minimax-h3-image-convrot.safetensors",
              "fx-moss-image-convrot.safetensors",
              "fx-krea2-turbo-quantfunc-int4.safetensors",
              "fx-qwen-image-2.1-quantfunc-int4.safetensors"):
        open(os.path.join(dm, f), "wb").write(b"\0" * 16)
    folder_paths.add_model_folder_path("diffusion_models", dm)

    def _mini_st(path, *keys):
        hdr = json.dumps({k: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
                          for i, k in enumerate(keys)}).encode()
        hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)))
            fh.write(hdr)
            fh.write(b"\0" * (4 * len(keys)))

    _mini_st(os.path.join(dm, "fx-ltx25-connectors.safetensors"),
             "model.diffusion_model.video_embeddings_connector.learnable_registers",
             "model.diffusion_model.audio_embeddings_connector.learnable_registers")
    _allin_name = "fx-ltx-2.5-allin-quantfunc-4bit.safetensors"
    _mini_st(os.path.join(dm, _allin_name),
             "text_embedding_projection.video_aggregate_embed.weight",
             "model.diffusion_model.video_embeddings_connector.learnable_registers",
             "model.diffusion_model.audio_embeddings_connector.learnable_registers")
    _half1 = "fx-ltx-2.5-connonly-quantfunc-4bit.safetensors"
    _mini_st(os.path.join(dm, _half1),
             "model.diffusion_model.video_embeddings_connector.learnable_registers")
    _half2 = "fx-ltx-2.5-projonly-quantfunc-4bit.safetensors"
    _mini_st(os.path.join(dm, _half2),
             "text_embedding_projection.video_aggregate_embed.weight")

    dm2 = os.path.join(tmp, "diffusion_models_iso")
    os.makedirs(dm2)
    open(os.path.join(dm2, "fx-iso-ltx-2.5-quantfunc-4bit.safetensors"), "wb").write(b"\0" * 16)
    shutil.copyfile(os.path.join(dm, _half1), os.path.join(dm2, "fx-iso-ltx-2.5-connonly-quantfunc-4bit.safetensors"))
    folder_paths.add_model_folder_path("diffusion_models", dm2)

    def _mini_st_typed(path, specs):
        hdr_dict = {}
        off = 0
        raw_chunks = []
        for k, dtype, shape, payload in specs:
            hdr_dict[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(payload)]}
            off += len(payload)
            raw_chunks.append(payload)
        hdr = json.dumps(hdr_dict).encode()
        hdr += b" " * ((8 - (len(hdr) % 8)) % 8)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)))
            fh.write(hdr)
            for c in raw_chunks:
                fh.write(c)

    _cq_i8 = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()
    _mini_st_typed(os.path.join(dm, "fx-flux2-convrot.safetensors"), [
        ("double_stream_modulation_img.lin.weight", "F32", [1, 1], b"\0" * 4),
        ("double_stream_modulation_txt.lin.weight", "F32", [1, 1], b"\0" * 4),
        ("single_stream_modulation.lin.weight", "F32", [1, 1], b"\0" * 4),
        ("double_blocks.0.img_attn.qkv.weight", "I8", [1, 1], b"\0"),
        ("double_blocks.0.img_attn.qkv.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _mini_st_typed(os.path.join(dm, "fx-flux3-convrot.safetensors"), [
        ("content_mode_blocks.image.0.linear1.weight", "I8", [1, 1], b"\0"),
        ("content_mode_blocks.image.0.linear1.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
        ("txt_mode_blocks.0.linear1.weight", "F32", [1, 1], b"\0" * 4),
        ("single_stream_modulations.txt.lin.weight", "F32", [1, 1], b"\0" * 4),
    ])
    _mini_st_typed(os.path.join(dm, "fx-qwen-image-2512-convrot.safetensors"), [
        ("img_in.weight", "F32", [1, 1], b"\0" * 4),
        ("txt_norm.weight", "F32", [1], b"\0" * 4),
        ("txt_in.weight", "F32", [1, 1], b"\0" * 4),
        ("transformer_blocks.0.img_mod.1.weight", "F32", [1, 1], b"\0" * 4),
        ("transformer_blocks.0.attn.to_q.weight", "I8", [1, 1], b"\0"),
        ("transformer_blocks.0.attn.to_q.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _mini_st_typed(os.path.join(dm, "fx-wan2.2-t2v-convrot.safetensors"), [
        ("head.modulation", "F32", [1, 2, 5120], b"\0" * 4),
        ("head.head.weight", "F32", [64, 5120], b"\0" * 4),
        ("patch_embedding.weight", "F32", [5120, 16, 1, 2, 2], b"\0" * 4),
        ("blocks.0.self_attn.q.weight", "I8", [5120, 5120], b"\0"),
        ("blocks.0.self_attn.q.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _mini_st_typed(os.path.join(dm, "fx-ideogram-4.6-convrot.safetensors"), [
        ("ref_latent_proj.weight", "F32", [128, 128], b"\0" * 4),
        ("reference_latent_indicator.weight", "F32", [1, 1], b"\0" * 4),
        ("embed_image_indicator.weight", "F32", [1, 1], b"\0" * 4),
        ("input_proj.weight", "F32", [128, 128], b"\0" * 4),
        ("joint_blocks.0.x_block.attn.qkv.weight", "I8", [1, 1], b"\0"),
        ("joint_blocks.0.x_block.attn.qkv.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _mini_st_typed(os.path.join(dm, "fx-z-image-convrot.safetensors"), [
        ("cap_pad_token", "F32", [1, 3840], b"\0" * 4),
        ("x_pad_token", "F32", [1, 3840], b"\0" * 4),
        ("t_embedder.mlp.0.weight", "F32", [1024, 256], b"\0" * 4),
        ("cap_embedder.0.weight", "F32", [3840, 2560], b"\0" * 4),
        ("noise_refiner.0.attention.qkv.weight", "F32", [1, 1], b"\0" * 4),
        ("context_refiner.0.attention.qkv.weight", "F32", [1, 1], b"\0" * 4),
        ("layers.0.attention.qkv.weight", "I8", [1, 1], b"\0"),
        ("layers.0.attention.qkv.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _mini_st_typed(os.path.join(dm, "fx-fibo2-convrot.safetensors"), [
        ("perceiver.latent_queries", "F32", [1, 3840], b"\0" * 4),
        ("final_layer.linear.weight", "F32", [128, 3840], b"\0" * 4),
        ("layers.0.attention.qkv.weight", "I8", [1, 1], b"\0"),
        ("layers.0.attention.qkv.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ])
    _scail2_entries = [
        ("patch_embedding.weight", "F32", [5120, 20, 1, 2, 2], b"\0" * 4),
        ("patch_embedding_pose.weight", "F32", [5120, 20, 1, 2, 2], b"\0" * 4),
        ("patch_embedding_mask.weight", "F32", [5120, 28, 1, 2, 2], b"\0" * 4),
        ("head.modulation", "F16", [1, 2, 5120], b"\0" * 2),
        ("head.head.weight", "F16", [64, 5120], b"\0" * 2),
        ("img_emb.proj.1.weight", "F16", [1280, 1280], b"\0" * 2),
        ("blocks.0.cross_attn.k_img.weight", "I8", [5120, 5120], b"\0"),
        ("blocks.0.cross_attn.k_img.comfy_quant", "U8", [len(_cq_i8)], _cq_i8),
    ] + [
        (f"blocks.{b}.self_attn.q.weight", "I8", [5120, 5120], b"\0") for b in range(40)
    ] + [
        (f"blocks.{b}.ffn.0.weight", "I8", [13824, 5120], b"\0") for b in range(40)
    ]
    _mini_st_typed(os.path.join(dm, "fx-scail2-convrot.safetensors"), _scail2_entries)

    cfgroot = os.path.join(tmp, "configs")
    for preset in ("ltx2-2.5-22b", "minimax-h3-fl2va", "minimax-h3-image", "moss-image",
                   "krea2-turbo-int4", "qwen-image-2.1-int4",
                   "flux2", "flux3", "qwen-image", "wan-2.2", "scail2", "ideogram-4.6-dev", "z-image", "fibo2"):
        shutil.copytree(os.path.join(_PLUGIN, "configs", preset), os.path.join(cfgroot, preset))
    for name, mf in (("fx-ltx", {"family": "ltx2"}), ("fx-h3", {"family": "minimax-h3"}),
                     ("fx-alien", {"family": "no-such-family"})):
        os.makedirs(os.path.join(cfgroot, name))
        with open(os.path.join(cfgroot, name, "qf_native.json"), "w", encoding="utf-8") as fh:
            json.dump(mf, fh)
    qfn._CONFIGS_DIR = cfgroot

    creates, create_devices, fake_cache = [], [], {}
    _lora_log, _lora_status = [], [0]

    class _ContractEngine(qfn.qfe.QFEngineHandle):
        def __init__(self):
            super().__init__(self, object(), capacity_bytes=4096)
            self._resident = 4096
            self._begins = []

        @staticmethod
        def qf_xfm_set_loras(_xfm, payload):
            _lora_log.append(json.loads(payload))
            return _lora_status[0]

        def qf_xfm_session_begin(self, _xfm, bpx_ref, sess_ref):
            bpx = ctypes.cast(bpx_ref, ctypes.POINTER(qfn.qfe.QFSessionBeginParams)).contents
            sess = ctypes.cast(sess_ref, ctypes.POINTER(ctypes.c_void_p)).contents
            sess.value = 0x1000 + len(self._begins) + 1
            self._begins.append((int(bpx.num_steps), json.loads(bpx.options_json.decode("utf-8"))))
            return qfn.qfe.QF_OK

        @staticmethod
        def qf_xfm_session_end(_sess):
            return qfn.qfe.QF_OK

        @staticmethod
        def qf_xfm_step(_sess, _p):
            return qfn.qfe.QF_OK

        @staticmethod
        def qf_xfm_step_av(_sess, _mp):
            return qfn.qfe.QF_OK

        @staticmethod
        def qf_last_error():
            return b"transformer busy"

        def end_session_if_open(self):
            was_open = self.current_session is not None
            self.current_session = None
            return (was_open, True)

        def resident_vram_bytes(self):
            return self._resident

        def unload_vram(self, req=qfn.qfe.QF_UINT64_MAX):
            freed = self._resident if req >= self._resident else int(req)
            self._resident -= freed
            return freed

        def vram_need_bytes(self, latent_shape):
            n = 1
            for d in latent_shape:
                n *= int(d)
            return 4 * n

        def destroy(self):
            self.xfm = None
            self.current_session = None

    def fake_get_engine(weights_path, create_cfg=None, device_id=0, api_key=None):
        ck = (weights_path, int(device_id), json.dumps(create_cfg or {}, sort_keys=True))
        eng = fake_cache.get(ck)
        if eng is not None and eng.xfm is not None:
            return eng, ck
        creates.append((weights_path, dict(create_cfg or {})))
        create_devices.append(int(device_id))
        eng = _ContractEngine()
        fake_cache[ck] = eng
        return eng, ck

    def fake_peek_engine(weights_path, create_cfg=None, device_id=0):
        ck = (weights_path, int(device_id), json.dumps(create_cfg or {}, sort_keys=True))
        eng = fake_cache.get(ck)
        return (eng, ck) if (eng is not None and eng.xfm is not None) else None

    qfn._get_engine = fake_get_engine
    qfn._peek_engine = fake_peek_engine
    qfn._estimate_engine = lambda *a, **k: qfn.qfe.ColdNeed(None, None)
    qfn.qfe.load_lib = lambda *a, **k: _DummyEngine.lib
    qfn._FAMILY_BUILDERS.clear()
    qfn._FAMILY_MATCHERS.clear()
    qfn._register_families()

    LtxL = qfn.NODE_CLASS_MAPPINGS["QuantFuncLTXLoader"]()
    H3L = qfn.NODE_CLASS_MAPPINGS["QuantFuncH3Loader"]()
    H3ImgL = qfn.NODE_CLASS_MAPPINGS["QuantFuncH3ImageLoader"]()
    MossL = qfn.NODE_CLASS_MAPPINGS["QuantFuncMOSSImageLoader"]()
    KreaL = qfn.NODE_CLASS_MAPPINGS["QuantFuncKrea2Loader"]()
    QiL = qfn.NODE_CLASS_MAPPINGS["QuantFuncQwenImage21Loader"]()
    Flux2L = qfn.NODE_CLASS_MAPPINGS["QuantFuncFlux2Loader"]()
    Flux3L = qfn.NODE_CLASS_MAPPINGS["QuantFuncFlux3Loader"]()
    QwenImgL = qfn.NODE_CLASS_MAPPINGS["QuantFuncQwenImageLoader"]()
    Wan22L = qfn.NODE_CLASS_MAPPINGS["QuantFuncWan22Loader"]()
    Scail2L = qfn.NODE_CLASS_MAPPINGS["QuantFuncScail2Loader"]()
    Ideo46L = qfn.NODE_CLASS_MAPPINGS["QuantFuncIdeogram46Loader"]()
    ZImgL = qfn.NODE_CLASS_MAPPINGS["QuantFuncZImageLoader"]()
    Fibo2L = qfn.NODE_CLASS_MAPPINGS["QuantFuncFibo2Loader"]()
    _SIX = (
        "QuantFuncLTXLoader", "QuantFuncH3Loader", "QuantFuncH3ImageLoader",
        "QuantFuncMOSSImageLoader", "QuantFuncKrea2Loader", "QuantFuncQwenImage21Loader",
        "QuantFuncFlux2Loader", "QuantFuncFlux3Loader", "QuantFuncQwenImageLoader",
        "QuantFuncWan22Loader", "QuantFuncScail2Loader", "QuantFuncIdeogram46Loader",
        "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
    )

    # ── 1) UI surface: 14 loaders, hidden log_level & api_key, attention_backend, widget order ──
    _nodes = sorted(qfn.NODE_CLASS_MAPPINGS)
    check("full node surface: 13 loaders + FastVAE + H3VAE + Ideogram46Scheduler + LoRA + H3 upscale, no CloudTE",
          not any("CloudTE" in k for k in _nodes)
          and set(_SIX) | {
              "QuantFuncNativeLoRA", "QuantFuncH3LatentUpscale",
              "QuantFuncFastVAE", "QuantFuncH3VAE", "QuantFuncIdeogram46Scheduler",
          } <= set(_nodes), f"-> {_nodes}")
    _ll_bad = [n for n in _SIX if qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES().get("hidden", {}).get("log_level") != ("STRING", {})]
    check("log_level is hidden on all 13 loaders", not _ll_bad, f"-> {_ll_bad}")
    check("ltx/h3 model_config lists only own-family presets",
          "fx-ltx" in LtxL.INPUT_TYPES()["optional"]["model_config"][0]
          and "krea2-turbo-int4" not in LtxL.INPUT_TYPES()["optional"]["model_config"][0]
          and "fx-h3" in H3L.INPUT_TYPES()["optional"]["model_config"][0])

    _saved_cfg = qfn._CONFIGS_DIR
    qfn._CONFIGS_DIR = os.path.join(_PLUGIN, "configs")
    try:
        _real = {n: qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES() for n in _SIX}
    finally:
        qfn._CONFIGS_DIR = _saved_cfg
    check("shipped configs hide single-preset model_config on all 13 loaders",
          all(len(v["optional"]["model_config"][0]) == 1 and v["optional"]["model_config"][1].get("hidden") is True
              for v in _real.values()))

    _sparse_common = ["model_config", "attention_backend", "sparse_attn"]
    _cache_parallel = ["step_cache", "block_cache", "parallel_config"]
    _refine_tail = ["refine_steps", "refine_step_anchor"]
    _gpu_tail = ["gpu_devices"]
    check("Krea2 & Wan22 node surfaces match Layout 12 spec (caches + parallel_config, no refs_speedup, 2-widget integer refine tail + gpu_devices)",
          all(list(cls.INPUT_TYPES()["required"]) == ["transformer"]
              and list(cls.INPUT_TYPES()["optional"]) == _sparse_common + _cache_parallel + ["quality_enhance", "pinned_memory"] + _refine_tail + _gpu_tail
              and "refs_speedup" not in cls.INPUT_TYPES()["optional"]
              and "refine_algo" not in cls.INPUT_TYPES()["optional"]
              and "refine_algo" not in cls.INPUT_TYPES().get("hidden", {})
              and "refine_step_pct" not in cls.INPUT_TYPES()["optional"]
              and cls.INPUT_TYPES()["optional"]["refine_steps"][0] == "INT"
              and cls.INPUT_TYPES()["optional"]["refine_steps"][1]["default"] == 0
              and cls.INPUT_TYPES()["optional"]["refine_steps"][1]["max"] == 64
              and cls.INPUT_TYPES()["optional"]["refine_step_anchor"][1]["default"] == "auto"
              and cls.INPUT_TYPES()["optional"]["gpu_devices"][1]["default"] == "auto"
              for cls in (KreaL, Wan22L)))
    check("H3 node surface matches Layout 12 spec (parallel_config + refs_speedup before pinned_memory + 2-widget integer refine tail + gpu_devices)",
          list(H3L.INPUT_TYPES()["required"]) == ["transformer"]
          and list(H3L.INPUT_TYPES()["optional"]) == _sparse_common + _cache_parallel + ["quality_enhance", "audio_enhance", "refs_speedup", "pinned_memory"] + _refine_tail + _gpu_tail
          and "refine_algo" not in H3L.INPUT_TYPES()["optional"]
          and "refine_algo" not in H3L.INPUT_TYPES().get("hidden", {})
          and "refine_step_pct" not in H3L.INPUT_TYPES()["optional"]
          and H3L.INPUT_TYPES()["optional"]["refs_speedup"][0] == "BOOLEAN"
          and H3L.INPUT_TYPES()["optional"]["refs_speedup"][1]["default"] is False
          and H3L.INPUT_TYPES()["optional"]["refine_steps"][0] == "INT"
          and H3L.INPUT_TYPES()["optional"]["refine_steps"][1]["default"] == 2
          and H3L.INPUT_TYPES()["optional"]["refine_step_anchor"][1]["default"] == "auto"
          and H3L.INPUT_TYPES()["optional"]["gpu_devices"][1]["default"] == "auto")
    check("LTX + 9 image ref-capable loaders match Layout 12 spec (caches + parallel_config + refs_speedup + 2-widget integer refine tail + gpu_devices; MOSS defaults 1/first, H3-Image defaults 0/auto)",
          all(list(cls.INPUT_TYPES()["required"]) == ["transformer"]
              and (
                  list(cls.INPUT_TYPES()["optional"]) == _sparse_common + _cache_parallel + ["quality_enhance", "pinned_memory"] + _refine_tail + ["refs_speedup"] + _gpu_tail
                  if cls is LtxL
                  else list(cls.INPUT_TYPES()["optional"]) == _sparse_common + _cache_parallel + ["quality_enhance", "refs_speedup", "pinned_memory"] + _refine_tail + _gpu_tail
              )
              and "refine_algo" not in cls.INPUT_TYPES()["optional"]
              and "refine_algo" not in cls.INPUT_TYPES().get("hidden", {})
              and "refine_step_pct" not in cls.INPUT_TYPES()["optional"]
              and cls.INPUT_TYPES()["optional"]["step_cache"][1]["default"] == 0.0
              and cls.INPUT_TYPES()["optional"]["block_cache"][1]["default"] == 0.0
              and cls.INPUT_TYPES()["optional"]["refs_speedup"][0] == "BOOLEAN"
              and cls.INPUT_TYPES()["optional"]["refs_speedup"][1]["default"] is False
              and cls.INPUT_TYPES()["optional"]["refine_steps"][0] == "INT"
              and cls.INPUT_TYPES()["optional"]["refine_steps"][1]["default"] == (1 if cls is MossL else 0)
              and cls.INPUT_TYPES()["optional"]["refine_steps"][1]["max"] == 64
              and cls.INPUT_TYPES()["optional"]["refine_step_anchor"][1]["default"] == ("first" if cls is MossL else "auto")
              and cls.INPUT_TYPES()["optional"]["gpu_devices"][1]["default"] == "auto"
              for cls in (LtxL, QiL, H3ImgL, MossL, Flux2L, Flux3L, QwenImgL, Ideo46L, ZImgL, Fibo2L)))
    _legacy_hidden_keys = {
        "quality", "sol_tau", "sol_version", "sol_enabled", "sol_window_enabled",
        "sol_start_percent", "sol_end_percent", "sol_min_tokens", "sol_sink_conditioning",
        "refine_step_pct",
    }
    check("all 13 loaders expose sparse_attn only (no sol_start/end in optional) and place 8 legacy sol_* keys in hidden",
          all(_legacy_hidden_keys <= set(qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES().get("hidden", {}))
              and "sol_start_percent" not in qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES()["optional"]
              and "sol_end_percent" not in qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES()["optional"]
              for n in _SIX)
          and LtxL.INPUT_TYPES()["optional"]["sparse_attn"][0] == ["off", "balanced", "quality", "fast"]
          and LtxL.INPUT_TYPES()["optional"]["sparse_attn"][1]["default"] == "balanced"
          and H3L.INPUT_TYPES()["optional"]["sparse_attn"][1]["default"] == "balanced"
          and Wan22L.INPUT_TYPES()["optional"]["sparse_attn"][1]["default"] == "balanced"
          and all(cls.INPUT_TYPES()["optional"]["sparse_attn"][1]["default"] == "off"
                  for cls in (H3ImgL, MossL, KreaL, QiL, Flux2L, Flux3L, QwenImgL, Ideo46L, ZImgL, Fibo2L)))

    _sw = {n: qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES() for n in _SIX}
    _order = {n: [(k, v[0]) for k, v in list(it["required"].items()) + list(it.get("optional", {}).items())]
              for n, it in _sw.items()}
    _tail_bad = {
        n: [k for k, _ in (o[-4:] if n == "QuantFuncLTXLoader" else o[-3:])]
        for n, o in _order.items()
        if [k for k, _ in (o[-4:] if n == "QuantFuncLTXLoader" else o[-3:])]
        != (_refine_tail + ["refs_speedup"] + _gpu_tail if n == "QuantFuncLTXLoader" else _refine_tail + _gpu_tail)
    }
    _main_order = {n: (o[:-4] if n == "QuantFuncLTXLoader" else o[:-3]) for n, o in _order.items()}
    _late = {n: o for n, o in _main_order.items()
             if any(t != "BOOLEAN" for _, t in o[next((i for i, (_, t) in enumerate(o) if t == "BOOLEAN"), len(o)):])}
    check("every loader: main widget zone places all BOOLEAN switches after value inputs, followed by refine + gpu_devices tail inputs",
          not _late and not _tail_bad, f"-> late={_late} tail={_tail_bad}")

    # attention_backend: ["auto", "int8", "i4xi8", "int4", "fp16"], default "auto", aliases mapped, VALIDATE_INPUTS works
    _want_attn = ["auto", "int8", "i4xi8", "int4", "fp16"]
    check(f"attention_backend dropdown is {_want_attn} with default 'auto' on all loaders",
          all(it["optional"]["attention_backend"][0] == _want_attn
              and it["optional"]["attention_backend"][1]["default"] == "auto" for it in _sw.values()))
    check("attention_backend aliases map cleanly to PC Engine names (incl. cased/padded)",
          qfn._attn_backend_to_engine("qfa") == "int8"
          and qfn._attn_backend_to_engine("sage") == "int8"
          and qfn._attn_backend_to_engine("i4xi8") == "i4xi8"
          and qfn._attn_backend_to_engine("int4_pv8") == "i4xi8"
          and qfn._attn_backend_to_engine("I4XI8") == "i4xi8"
          and qfn._attn_backend_to_engine("INT4_PV8") == "i4xi8"
          and qfn._attn_backend_to_engine("  i4xi8  ") == "i4xi8"
          and qfn._attn_backend_to_engine("  INT4_PV8\t") == "i4xi8"
          and qfn._attn_backend_to_engine("fp16_native") == "fp16"
          and qfn._attn_backend_to_engine("native") == "fp16"
          and qfn._attn_backend_to_engine("flash") == "fp16"
          and qfn._attn_backend_to_engine("auto") == "i4xi8"
          and qfn._attn_backend_to_engine(None) == "i4xi8"
          and qfn._attn_backend_to_engine("") == "i4xi8"
          and qfn._attn_backend_to_engine("int4") == "int4")
    class _FakeStr:
        def __str__(self):
            return "auto"

    _general_loaders = tuple(n for n in _SIX if n != "QuantFuncIdeogram46Loader")
    check("VALIDATE_INPUTS accepts i4xi8/int4_pv8 (cased/padded) + legacy aliases + sparse_attn/legacy sol_* on 12 general loaders and refuses invalid values",
          all(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("i4xi8") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("int4_pv8") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("I4XI8") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("  INT4_PV8\t") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("qfa") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("sage") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="balanced") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="  QUALITY  ") is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="fast", sol_start_percent=0.0, sol_end_percent=0.9) is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_version=2, sol_enabled=True, sol_start_percent=0.2, sol_end_percent=0.9) is True
              and qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_tau=0.25) is True
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("bogus"), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("   "), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS(123), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS(False), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS(_FakeStr()), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="turbo"), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn=True), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_enabled=True), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="balanced", sol_start_percent=0.95), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="balanced", sol_end_percent=0.1), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_start_percent=0.2), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sparse_attn="balanced", sol_start_percent=0.8, sol_end_percent=0.2), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_start_percent=0.8, sol_end_percent=0.2), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_start_percent=1.5), str)
              and isinstance(qfn.NODE_CLASS_MAPPINGS[n].VALIDATE_INPUTS("auto", sol_end_percent=float("nan")), str) for n in _general_loaders))
    _ideo_cls = qfn.NODE_CLASS_MAPPINGS["QuantFuncIdeogram46Loader"]
    check("QuantFuncIdeogram46Loader.VALIDATE_INPUTS accepts auto/fp16/aliases, preserves base checks, and rejects quantized/invalid/FakeStr",
          all(_ideo_cls.VALIDATE_INPUTS(v) is True for v in (
              "auto", None, "", "  AUTO  ", "fp16", "FP16", "fp16_native", "native", "flash"
          ))
          and _ideo_cls.VALIDATE_INPUTS("auto", sparse_attn="balanced") is True
          and _ideo_cls.VALIDATE_INPUTS("auto", sol_version=2, sol_enabled=True, sol_start_percent=0.2, sol_end_percent=0.9) is True
          and _ideo_cls.VALIDATE_INPUTS("auto", sol_tau=0.25) is True
          and isinstance(_ideo_cls.VALIDATE_INPUTS("auto", step_cache=2.5), str)
          and isinstance(_ideo_cls.VALIDATE_INPUTS("auto", block_cache=2.5), str)
          and isinstance(_ideo_cls.VALIDATE_INPUTS("auto", sparse_attn="turbo"), str)
          and isinstance(_ideo_cls.VALIDATE_INPUTS("auto", sol_enabled=True), str)
          and isinstance(_ideo_cls.VALIDATE_INPUTS("auto", refine_steps=-1), str)
          and all(isinstance(_ideo_cls.VALIDATE_INPUTS(bad), str) and "256-dim heads" in _ideo_cls.VALIDATE_INPUTS(bad)
                  for bad in ("int8", "i4xi8", "int4", "int4_pv8", "qfa", "sage"))
          and all(isinstance(_ideo_cls.VALIDATE_INPUTS(bad), str)
                  for bad in ("bogus", "   ", 123, False, _FakeStr())))

    # User-visible text check (no banned terms in DESCRIPTION or tooltips)
    _texts = []
    for _n in _SIX + ("QuantFuncNativeLoRA",):
        _c = qfn.NODE_CLASS_MAPPINGS[_n]
        _texts.append((f"{_n}.DESCRIPTION", getattr(_c, "DESCRIPTION", "")))
        for _sec in ("required", "optional"):
            for _k, _v in _c.INPUT_TYPES().get(_sec, {}).items():
                if len(_v) > 1 and isinstance(_v[1], dict) and _v[1].get("tooltip"):
                    _texts.append((f"{_n}.{_k}", _v[1]["tooltip"]))
    _hits = [(w, x) for w, t in _texts for x in _bt.desc_hits(t) + _bt.term_hits(t) + _bt.mode_id_hits(t)]
    check("all 13 loaders + LoRA node user-visible text carries zero banned words",
          not _hits and len(_texts) > 20, f"-> {len(_texts)} texts, hits={_hits[:4]}")

    # ── 2) qf_layout: 2 anomalous-tail workflow coercion in Python loaders ──
    _warn_msgs = []

    class _CapWarn(logging.Handler):
        def emit(self, record):
            _warn_msgs.append(record.getMessage())

    _wh = _CapWarn()
    qfn._log.addHandler(_wh)
    try:
        # Exact anomalous tails from QuantFunc-LTX25-t2v.json and QuantFunc-MiniMaxH3-ref2va*.json
        ltx_mig = LtxL.load(_allin_name, "ltx2-2.5-22b", quality_enhance=12288, pinned_memory="exact_kv_and_rows")[0]
        _ = ltx_mig.model._qf.lib
        ltx_mig_cfg = json.loads(ltx_mig.model._qf._ckey[-1])
        h3_mig = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                          quality_enhance=12288, audio_enhance="exact_kv_and_rows", pinned_memory=2)[0]
        _ = h3_mig.model._qf.lib
        h3_mig_cfg = json.loads(h3_mig.model._qf._ckey[-1])
    finally:
        qfn._log.removeHandler(_wh)
    check("qf_layout: 2 anomalous non-boolean tails coerce safely to defaults and log migration warning",
          ltx_mig.model._video_enhance is False and "pinned_memory" not in ltx_mig_cfg
          and h3_mig.model._video_enhance is False and h3_mig.model._audio_enhance is False
          and "pinned_memory" not in h3_mig_cfg
          and sum("migrated non-boolean" in m for m in _warn_msgs) >= 5,
          f"-> warns={len(_warn_msgs)} ltx={ltx_mig_cfg} h3={h3_mig_cfg}")

    # ── 3) Zero-staging direct paths across ALL 13 families (no os.symlink/os.link, no stage_*) ──
    check("retired staging & BF16/i8-convrot helpers are absent",
          not hasattr(qfmp, "stage_denoise_only_package") and not hasattr(qfmp, "stage_config_package")
          and not hasattr(qlm, "_ltx_source_create_options"))
    _link_calls = []
    with mock.patch("os.symlink", side_effect=lambda *a, **k: _link_calls.append("symlink")), \
         mock.patch("os.link", side_effect=lambda *a, **k: _link_calls.append("link")):
        _pm_loads = {
            "ltx2": (LtxL, _allin_name, "ltx2-2.5-22b", "ltx25"),
            "minimax-h3": (H3L, "fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", "minimax_h3"),
            "minimax-h3-image": (H3ImgL, "fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image", "minimax_h3_image"),
            "moss-image": (MossL, "fx-moss-image-convrot.safetensors", "moss-image", "moss_image"),
            "krea2": (KreaL, "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4", "krea2"),
            "qwenimage21": (QiL, "fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4", "qwenimage21"),
            "flux2": (Flux2L, "fx-flux2-convrot.safetensors", "flux2", "flux2"),
            "flux3": (Flux3L, "fx-flux3-convrot.safetensors", "flux3", "flux3"),
            "qwen-image": (QwenImgL, "fx-qwen-image-2512-convrot.safetensors", "qwen-image", "qwen_image"),
            "wan": (Wan22L, "fx-wan2.2-t2v-convrot.safetensors", "wan-2.2", "wan"),
            "scail2": (Scail2L, "fx-scail2-convrot.safetensors", "scail2", "scail2"),
            "ideogram46": (Ideo46L, "fx-ideogram-4.6-convrot.safetensors", "ideogram-4.6-dev", "ideogram46"),
            "zimage": (ZImgL, "fx-z-image-convrot.safetensors", "z-image", "zimage"),
            "fibo2": (Fibo2L, "fx-fibo2-convrot.safetensors", "fibo2", "fibo2"),
        }
        _fam_cfgs = {}
        for fam, (node, xfm, preset, arch) in _pm_loads.items():
            p_def = node.load(xfm, preset)[0]
            _ = p_def.model._qf.lib
            c_def = json.loads(p_def.model._qf._ckey[-1])
            p_on = node.load(xfm, preset, pinned_memory=True)[0]
            _ = p_on.model._qf.lib
            c_on = json.loads(p_on.model._qf._ckey[-1])
            p_off = node.load(xfm, preset, pinned_memory=False)[0]
            _ = p_off.model._qf.lib
            c_off = json.loads(p_off.model._qf._ckey[-1])
            _fam_cfgs[fam] = (arch, p_def.model._qf._ckey[0], c_def, c_on, c_off)
    check("all 14 families load link-free with model_arch + config_path + pinned_memory (never denoise_only/use_pinned_memory)",
          not _link_calls and all(
              c_def.get("model_arch") == arch and os.path.isfile(c_def.get("config_path", ""))
              and "denoise_only" not in c_def and "use_pinned_memory" not in c_def
              and c_on.get("pinned_memory") is True and "pinned_memory" not in c_off
              and "pinned_memory" not in c_def
              and os.path.basename(wp) == _pm_loads[fam][1]
              for fam, (arch, wp, c_def, c_on, c_off) in _fam_cfgs.items()),
          f"-> links={_link_calls}")
    # Verify H3 transformer config retains qf_adaln_fold_dropped_resq: 50
    h3_cfg_doc = json.load(open(_fam_cfgs["minimax-h3"][2]["config_path"], encoding="utf-8"))
    check("MiniMax-H3 transformer/config.json retains qf_adaln_fold_dropped_resq == 50",
          h3_cfg_doc.get("qf_adaln_fold_dropped_resq") == 50, f"-> {h3_cfg_doc.get('qf_adaln_fold_dropped_resq')}")

    # ── 4) LTX connectors completion probe + mask / reject list / zero-latent guard ──
    _out_split = LtxL.load("fx-ltx-2.5-quantfunc-4bit.safetensors", "ltx2-2.5-22b")[0]
    _ = _out_split.model._qf.lib
    _split_cfg = json.loads(_out_split.model._qf._ckey[-1])
    check("ltx2 transformer-only resolves sibling connectors_path directly",
          os.path.basename(_split_cfg.get("connectors_path", "")) == "fx-ltx25-connectors.safetensors"
          and os.path.isfile(_split_cfg.get("config_path", "")), f"-> {_split_cfg}")
    for bad_ltx, expect_tok in (("fx-iso-ltx-2.5-quantfunc-4bit.safetensors", "connectors completion"),
                                ("fx-iso-ltx-2.5-connonly-quantfunc-4bit.safetensors", "audio_embeddings_connector")):
        try:
            LtxL.load(bad_ltx, "ltx2-2.5-22b")
            check(f"ltx2 isolated {bad_ltx} refuses loud", False)
        except RuntimeError as e:
            check(f"ltx2 isolated {bad_ltx} refuses loud", expect_tok in str(e), f"-> {str(e)[:80]}")
    check("ltx scale_latent_inpaint inherited & denoise_mask accepted & keyframe_idxs rejected",
          "scale_latent_inpaint" not in qlm.QFLTXModel.__dict__
          and qlm.QFLTXModel.scale_latent_inpaint is _mb.LTXV.scale_latent_inpaint
          and "denoise_mask" not in qlm.QFLTXModel._ENGINE_IGNORED_COND_KEYS)
    _mdl = _out_split.model
    _mdl.extra_conds(denoise_mask=torch.ones(1, 1, 2, 2, 2))
    try:
        _mdl.extra_conds(keyframe_idxs=torch.zeros(1, 1))
        check("extra_conds rejects keyframe_idxs loud", False)
    except RuntimeError as e:
        check("extra_conds rejects keyframe_idxs loud", "keyframe_idxs" in str(e))

    # Zero-latent guard + structural before self._begin
    for _tag in ("LTX", "LTX-AV", "H3"):
        try:
            qfmp.refuse_all_zero_initial_latent(torch.zeros(1, 16, 3, 8, 8), _tag)
            check(f"zero-latent guard fires for {_tag}", False)
        except RuntimeError as e:
            check(f"zero-latent guard fires for {_tag}", f"qf_native {_tag}:" in str(e) and "ALL ZEROS" in str(e))
        qfmp.refuse_all_zero_initial_latent(torch.randn(1, 16, 3, 8, 8), _tag)
    for _mod in ("qf_ltx_modelpatcher.py", "qf_h3_modelpatcher.py"):
        _src = read_logical_source(_PLUGIN, _mod)
        _matches = list(re.finditer(r"refuse_all_zero_initial_latent\(", _src))
        _ok = len(_matches) == 1 and all(
            (lambda seg: 0 < seg.find("self._begin(") < 1200 and "def " not in seg[:seg.find("self._begin(")])(
                _src[m.end():m.end() + 1200]
            )
            for m in _matches
        )
        check(f"{_mod}: zero-latent guard precedes self._begin", _ok)

    # ── 5) memory_required D3/D4 + cold floor (#716) + path containment ──
    open(os.path.join(dm, "cold-krea2-turbo-quantfunc-int4.safetensors"), "wb").write(b"\0" * 16)
    _hot = KreaL.load("fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0]
    _ = _hot.model._qf.lib
    _shape, _conds = [2, 16, 1, 128, 128], {"c_crossattn": [[1, 512, 30720]]}
    _mr_s = _hot.model.memory_required([1, 16, 1, 8, 8], cond_shapes={})
    _mr_m = _hot.model.memory_required(_shape, cond_shapes=_conds)
    _mr_b = _hot.model.memory_required([2, 16, 1, 256, 256], cond_shapes=_conds)
    check("memory_required geometry-proportional, monotonic, below 1 GiB", _mr_s < _mr_m < _mr_b and _mr_m <= (1 << 30))
    _cold = KreaL.load("cold-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0]
    _c_before = len(creates)
    _torch_est = int(super(qfmp.QFSessionModelMixin, _cold.model).memory_required(_shape, cond_shapes=_conds))
    _mr_cold = _cold.model.memory_required(_shape, cond_shapes=_conds)
    check("cold model uses comfy floor without creating transformer",
          _mr_cold == max(_torch_est, _cold.model._qf_comfy_side_bytes(_shape, _conds)) and len(creates) == _c_before)
    for evil in ("../../../../etc/passwd", "/etc/passwd"):
        try:
            qfn._resolve_transformer(evil)
            check(f"containment refuses {evil!r}", False)
        except Exception:  # noqa: BLE001
            check(f"containment refuses {evil!r}", True)

    # ── 6) Unified in-place LoRA (qf_xfm_set_loras), dial carry, LoRA hints, and drain retry ──
    _LORA_URL = "https://www.quantfunc.com/docs/lora-convert"

    class _LoraHint(logging.Handler):
        def __enter__(self):
            self.msgs = []
            qfmp._log.addHandler(self)
            return self.msgs

        def __exit__(self, *_exc):
            qfmp._log.removeHandler(self)

        def emit(self, record):
            if _LORA_URL in record.getMessage():
                self.msgs.append(record.getMessage())

    _fake_lora = {"diffusion_model.blocks.0.attn.to_q.lora_A.weight": torch.zeros(4, 8),
                  "diffusion_model.blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 4)}
    _stock_err = ""
    with _LoraHint() as _stock_got:
        try:
            _csd.load_lora_for_models(_hot, None, dict(_fake_lora), 1.0, 0.0)
        except RuntimeError as _exc:
            _stock_err = str(_exc)
    check("stock ComfyUI LoRA loader fails closed with RuntimeError + warning pointing to QuantFunc Native LoRA docs",
          len(_stock_got) == 1
          and qfn.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncNativeLoRA"] in _stock_got[0]
          and qfn.NODE_DISPLAY_NAME_MAPPINGS["QuantFuncNativeLoRA"] in _stock_err
          and "https://www.quantfunc.com/docs/lora-convert" in _stock_err)

    check("no qf_xfm_set_loras sent before any LoRA swap", _lora_log == [], f"-> {_lora_log}")
    lora_dir = os.path.join(tmp, "loras")
    os.makedirs(lora_dir)
    _lh = json.dumps({"blocks.0.attn.to_q.lora_A.weight": {"dtype": "F16", "shape": [1, 1], "data_offsets": [0, 2]}}).encode()
    for fn in ("a.safetensors", "b.safetensors"):
        open(os.path.join(lora_dir, fn), "wb").write(struct.pack("<Q", len(_lh)) + _lh + b"\0\0")
    _kh = json.dumps({"lora_unet_blocks_0_attn_to_q.lora_down.weight": {"dtype": "F16", "shape": [1, 1], "data_offsets": [0, 2]}}).encode()
    open(os.path.join(lora_dir, "k.safetensors"), "wb").write(struct.pack("<Q", len(_kh)) + _kh + b"\0\0")
    qfn._resolve_lora = lambda n: os.path.join(lora_dir, n)
    LoraNode = qfn.NODE_CLASS_MAPPINGS["QuantFuncNativeLoRA"]()

    open(os.path.join(dm, "rt-krea2-turbo-quantfunc-int4.safetensors"), "wb").write(b"\0" * 16)
    _rt_c0 = len(creates)
    rt_base = KreaL.load("rt-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0]
    shifted = ModelSamplingSD3().patch(rt_base, 3.0)[0]
    rt_a = LoraNode.apply(shifted, "a.safetensors", 0.7)[0]
    rt_b = LoraNode.apply(rt_base, "b.safetensors", 1.0)[0]
    rt_ab = LoraNode.apply(rt_a, "b.safetensors", 0.5)[0]
    check("LoRA rebuild preserves upstream ModelSamplingSD3 patch", "model_sampling" in rt_a.object_patches)
    _pa = {"path": os.path.join(lora_dir, "a.safetensors"), "scale": 0.7}
    _pb1 = {"path": os.path.join(lora_dir, "b.safetensors"), "scale": 1.0}
    _pb5 = {"path": os.path.join(lora_dir, "b.safetensors"), "scale": 0.5}
    _seen = []
    for m in (rt_base, rt_a, rt_base, rt_b, rt_b, rt_ab, rt_base):
        _ = m.model._qf.lib
        _seen.append(m.model._qf._real)
    check("unified in-place LoRA: ONE transformer create across all stacks, exact qf_xfm_set_loras swaps",
          len(creates) - _rt_c0 == 1 and all(r is _seen[0] for r in _seen)
          and _lora_log == [[_pa], [], [_pb1], [_pa, _pb5], []], f"-> {_lora_log}")
    with _LoraHint() as _k_got:
        try:
            LoraNode.apply(rt_base, "k.safetensors", 1.0)
            _k_err = ""
        except RuntimeError as e:
            _k_err = str(e)
    check("foreign kohya LoRA refused loud with LoRA hint", "kohya" in _k_err and len(_k_got) == 1)

    # Refused swap leaves applied_lora_sig unknown and re-sends on next run
    _lora_status[0] = 6
    try:
        _ = rt_a.model._qf.lib
        _ref_msg = ""
    except RuntimeError as e:
        _ref_msg = str(e)
    _rt_real = rt_a.model._qf._real
    _unknown = _rt_real.applied_lora_sig
    _lora_status[0] = 0
    _ = rt_a.model._qf.lib
    check("refused qf_xfm_set_loras leaves applied_lora_sig=None and retries cleanly",
          "qf_xfm_set_loras failed" in _ref_msg and _unknown is None and _lora_log[-1] == [_pa])

    # Session dial carry across LoRA rebuild + legacy API prompt load() compatibility (P02) + AST death rules
    _h3 = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                   attention_backend="int8", sol_tau=0.5, quality_enhance=True, audio_enhance=True,
                   step_cache=0.1, block_cache=0.2)[0]
    _h3l = LoraNode.apply(_h3, "a.safetensors", 0.5)[0]
    _h3_sparse = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                          sparse_attn="quality", sol_start_percent=0.0, sol_end_percent=1.0)[0]
    _h3_sparse_lora = LoraNode.apply(_h3_sparse, "a.safetensors", 0.5)[0]
    check("LoRA rebuild carries all session dials (backend, quality_enhance, caches, sol, audio compat)",
          _h3l.model is not _h3.model and _h3l.model.dial_opts() == _h3.model.dial_opts()
          and _h3l.model.dial_opts().get("attention_backend") == "int8"
          and _h3l.model.dial_opts().get("cat_keep_ratio") == 1.0
          and _h3l.model._audio_enhance is True
          and _h3_sparse_lora.model.dial_opts().get("sparse") == {
              "enabled": True, "profile": "quality",
              "first_steps_dense": 1, "last_steps_dense": 1, "window": None, "min_tokens": 0})

    class _CompatSampling(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def percent_to_sigma(self, p):
            self.calls.append(p)
            return 2.0 / (1.0 + 3.0 * p)

    _h3_v2_off = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                          sol_version=2, sol_enabled=False)[0]
    _h3_v1_off = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", sol_tau=0)[0]
    _h3_bare = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va")[0]
    _h3_v2_on = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                         sol_version=2, sol_enabled=True, sol_window_enabled=True,
                         sol_start_percent=0.1, sol_end_percent=0.8)[0]
    _samp_v2 = _CompatSampling()
    _h3_v2_on.model.model_sampling = _samp_v2
    _v2_on_sparse = _h3_v2_on.model.dial_opts().get("sparse")
    _h3_v1_on = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", sol_tau=0.25)[0]
    _bad_sol_load = []
    for _kw in ({"sparse_attn": "turbo"}, {"sol_enabled": True},
                {"sparse_attn": "balanced", "sol_start_percent": 0.8, "sol_end_percent": 0.2}):
        try:
            H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", **_kw)
            _bad_sol_load.append(False)
        except ValueError:
            _bad_sol_load.append(True)
    _all_profiles_ok = True
    for _ldr, _xfm, _cfg in (
        (QiL, "fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4"),
        (KreaL, "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4"),
        (H3ImgL, "fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image"),
        (MossL, "fx-moss-image-convrot.safetensors", "moss-image"),
        (H3L, "fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va"),
        (LtxL, _allin_name, "ltx2-2.5-22b"),
        (Flux2L, "fx-flux2-convrot.safetensors", "flux2"),
        (Flux3L, "fx-flux3-convrot.safetensors", "flux3"),
        (QwenImgL, "fx-qwen-image-2512-convrot.safetensors", "qwen-image"),
        (Wan22L, "fx-wan2.2-t2v-convrot.safetensors", "wan-2.2"),
        (Scail2L, "fx-scail2-convrot.safetensors", "scail2"),
        (Ideo46L, "fx-ideogram-4.6-convrot.safetensors", "ideogram-4.6-dev"),
        (ZImgL, "fx-z-image-convrot.safetensors", "z-image"),
        (Fibo2L, "fx-fibo2-convrot.safetensors", "fibo2"),
    ):
        for _prof in ("balanced", "quality", "fast"):
            _ps = _ldr.load(_xfm, _cfg, sparse_attn=_prof)[0]
            if _ps.model.dial_opts().get("sparse") != {
                "enabled": True, "profile": _prof,
                "first_steps_dense": 1, "last_steps_dense": 0 if _prof == "fast" else 1,
                "window": None, "min_tokens": 0,
            }:
                _all_profiles_ok = False
        if "sparse" in _ldr.load(_xfm, _cfg, sparse_attn="off")[0].model.dial_opts():
            _all_profiles_ok = False
    import asyncio as _asyncio
    import execution as _cexec
    import nodes as _cnodes
    _api_compat_ok = True
    for _n in _SIX:
        _inp = _cexec.get_input_data(
            {"transformer": "t.safetensors", "sparse_attn": "balanced",
             "sol_start_percent": 0.2, "sol_end_percent": 0.9, "sol_tau": 0.5},
            qfn.NODE_CLASS_MAPPINGS[_n], "1")[0]
        if (_inp.get("sparse_attn") != ["balanced"] or _inp.get("sol_start_percent") != [0.2]
                or _inp.get("sol_end_percent") != [0.9] or _inp.get("sol_tau") != [0.5]):
            _api_compat_ok = False
    with mock.patch.dict(_cnodes.NODE_CLASS_MAPPINGS, {n: qfn.NODE_CLASS_MAPPINGS[n] for n in _SIX}):
        _exec_val_ok = True
        for _n, _xfm_n in (
            ("QuantFuncLTXLoader", _allin_name),
            ("QuantFuncH3Loader", "fx-minimax-h3-quantfunc-int4.safetensors"),
            ("QuantFuncH3ImageLoader", "fx-minimax-h3-image-convrot.safetensors"),
            ("QuantFuncMOSSImageLoader", "fx-moss-image-convrot.safetensors"),
            ("QuantFuncKrea2Loader", "fx-krea2-turbo-quantfunc-int4.safetensors"),
            ("QuantFuncQwenImage21Loader", "fx-qwen-image-2.1-quantfunc-int4.safetensors"),
            ("QuantFuncFlux2Loader", "fx-flux2-convrot.safetensors"),
            ("QuantFuncFlux3Loader", "fx-flux3-convrot.safetensors"),
            ("QuantFuncQwenImageLoader", "fx-qwen-image-2512-convrot.safetensors"),
            ("QuantFuncWan22Loader", "fx-wan2.2-t2v-convrot.safetensors"),
            ("QuantFuncScail2Loader", "fx-scail2-convrot.safetensors"),
            ("QuantFuncIdeogram46Loader", "fx-ideogram-4.6-convrot.safetensors"),
            ("QuantFuncZImageLoader", "fx-z-image-convrot.safetensors"),
            ("QuantFuncFibo2Loader", "fx-fibo2-convrot.safetensors"),
        ):
            _good_p = {"1": {"class_type": _n, "inputs": {"transformer": _xfm_n, "sparse_attn": "balanced"}}}
            _leg_p = {"1": {"class_type": _n, "inputs": {
                "transformer": _xfm_n, "sparse_attn": "balanced", "sol_start_percent": 0.2, "sol_end_percent": 0.9}}}
            if not _asyncio.run(_cexec.validate_inputs("p", _good_p, "1", {}))[0]:
                _exec_val_ok = False
            if not _asyncio.run(_cexec.validate_inputs("p", _leg_p, "1", {}))[0]:
                _exec_val_ok = False
            for _bad_ins in (
                {"transformer": _xfm_n, "sparse_attn": "balanced", "sol_start_percent": 0.95},
                {"transformer": _xfm_n, "sparse_attn": "balanced", "sol_end_percent": 0.1},
                {"transformer": _xfm_n, "sol_start_percent": 0.2},
            ):
                _bad_p = {"1": {"class_type": _n, "inputs": _bad_ins}}
                if _asyncio.run(_cexec.validate_inputs("p", _bad_p, "1", {}))[0]:
                    _exec_val_ok = False
    check("test_legacy_api_prompt_load_compat: all 13 loaders handle profiles (first=1,last=0 if fast else 1,window=None) + v1/v2/v4 API prompts & reject invalid sparse",
          "sparse" not in _h3_v2_off.model.dial_opts()
          and "sparse" not in _h3_v1_off.model.dial_opts()
          and "sparse" not in _h3_bare.model.dial_opts()
          and _samp_v2.calls == []
          and _v2_on_sparse == {
              "enabled": True, "profile": "balanced",
              "first_steps_dense": 1, "last_steps_dense": 1, "window": None,
              "min_tokens": 12288, "sink_conditioning": "exact_kv_and_rows"}
          and _h3_v1_on.model.dial_opts().get("sparse") == {
              "enabled": True, "profile": "balanced",
              "first_steps_dense": 1, "last_steps_dense": 1, "window": None,
              "min_tokens": 0, "sink_conditioning": "off"}
          and _all_profiles_ok
          and _api_compat_ok
          and _exec_val_ok
          and all(_bad_sol_load))
    _qi_sage = QiL.load("fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4",
                        attention_backend="sage")[0]
    _all_i4xi8_ok = True
    for _ldr, _xfm, _cfg in (
        (QiL, "fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4"),
        (KreaL, "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4"),
        (H3ImgL, "fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image"),
        (MossL, "fx-moss-image-convrot.safetensors", "moss-image"),
        (H3L, "fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va"),
        (LtxL, _allin_name, "ltx2-2.5-22b"),
        (Flux2L, "fx-flux2-convrot.safetensors", "flux2"),
        (Flux3L, "fx-flux3-convrot.safetensors", "flux3"),
        (QwenImgL, "fx-qwen-image-2512-convrot.safetensors", "qwen-image"),
        (Wan22L, "fx-wan2.2-t2v-convrot.safetensors", "wan-2.2"),
        (Scail2L, "fx-scail2-convrot.safetensors", "scail2"),
        (ZImgL, "fx-z-image-convrot.safetensors", "z-image"),
        (Fibo2L, "fx-fibo2-convrot.safetensors", "fibo2"),
    ):
        _p_def = _ldr.load(_xfm, _cfg)[0]
        if (_p_def.model.dial_opts().get("attention_backend") != "i4xi8"
                or _p_def.model.residency_opts().get("attention_backend") != "i4xi8"):
            _all_i4xi8_ok = False
        for _raw in ("auto", "  AUTO  ", None, "", "i4xi8", "int4_pv8", "  INT4_PV8\t"):
            _p = _ldr.load(_xfm, _cfg, attention_backend=_raw)[0]
            if (_p.model.dial_opts().get("attention_backend") != "i4xi8"
                    or _p.model.residency_opts().get("attention_backend") != "i4xi8"):
                _all_i4xi8_ok = False
        for _explicit in ("int8", "int4", "fp16"):
            _pe = _ldr.load(_xfm, _cfg, attention_backend=_explicit)[0]
            if (_pe.model.dial_opts().get("attention_backend") != _explicit
                    or _pe.model.residency_opts().get("attention_backend") != _explicit):
                _all_i4xi8_ok = False
    # Ideogram 4.6 dev (D=256): auto/fp16/aliases -> fp16; quantized/invalid/FakeStr refused BEFORE _run_family_load
    _ideo_ok = True
    for _raw in ("auto", "  AUTO  ", None, "", "fp16", "FP16", "fp16_native", "native", "flash"):
        _p_ideo = Ideo46L.load("fx-ideogram-4.6-convrot.safetensors", "ideogram-4.6-dev", attention_backend=_raw)[0]
        if _p_ideo.model.dial_opts().get("attention_backend") != "fp16":
            _ideo_ok = False
    _orig_run_family_load = qfn._run_family_load
    _run_family_calls = []

    def _spy_run_family_load(*args, **kwargs):
        _run_family_calls.append((args, kwargs))
        return _orig_run_family_load(*args, **kwargs)

    qfn._run_family_load = _spy_run_family_load
    _ideo_bad_refused = []
    try:
        for _bad in ("int8", "i4xi8", "int4", "int4_pv8", "qfa", "sage", "bogus", "   ", 123, False, _FakeStr()):
            try:
                Ideo46L.load("fx-ideogram-4.6-convrot.safetensors", "ideogram-4.6-dev", attention_backend=_bad)
                _ideo_bad_refused.append(False)
            except ValueError:
                _ideo_bad_refused.append(True)
    finally:
        qfn._run_family_load = _orig_run_family_load
    check("Ideogram 4.6 dev (D=256): auto/fp16/aliases -> fp16, quantized/invalid/FakeStr refused before _run_family_load",
          _ideo_ok
          and qid46.QFIdeogram46Model._PRESERVE_RAW_AUTO_ATTN_BACKEND is True
          and all(_ideo_bad_refused)
          and len(_run_family_calls) == 0,
          f"ok={_ideo_ok} bad={_ideo_bad_refused} calls={len(_run_family_calls)}")
    _h3_i4xi8 = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                         attention_backend="i4xi8")[0]
    _h3_i4xi8_lora = LoraNode.apply(_h3_i4xi8, "a.safetensors", 0.5)[0]
    _h3_auto = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va",
                        attention_backend="auto")[0]
    _h3_auto_lora = LoraNode.apply(_h3_auto, "a.safetensors", 0.5)[0]
    check("all 13 loaders (12 i4xi8-default + Ideogram 4.6 auto/fp16-only) resolve expected defaults and preserve across LoRA",
          _all_i4xi8_ok
          and _h3_i4xi8_lora.model.dial_opts().get("attention_backend") == "i4xi8"
          and _h3_i4xi8_lora.model.residency_opts().get("attention_backend") == "i4xi8"
          and _h3_auto_lora.model.dial_opts().get("attention_backend") == "i4xi8"
          and _h3_auto_lora.model.residency_opts().get("attention_backend") == "i4xi8"
          and _qi_sage.model.dial_opts().get("attention_backend") == "int8")
    _bad_load_refused = []
    for _bad in ("bogus", "   ", 123, False, _FakeStr()):
        try:
            QiL.load("fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4", attention_backend=_bad)
            _bad_load_refused.append(False)
        except ValueError:
            _bad_load_refused.append(True)
    check("load() refuses bogus/whitespace/non-string/FakeStr attention_backend with ValueError",
          all(_bad_load_refused), f"-> {_bad_load_refused}")
    _raw_mx = qfmp.QFSessionModelMixin()
    _raw_mx.set_video_enhance(True)
    _mx_cases_ok = (_raw_mx.dial_opts()["attention_backend"] == "i4xi8")
    for _raw_v, _want_direct, _want_via_setter in (
        (None, "i4xi8", "i4xi8"), ("", "i4xi8", "i4xi8"), ("auto", "i4xi8", "i4xi8"),
        ("  AUTO  ", "i4xi8", "i4xi8"), ("INT8", "int8", "int8"), ("   ", "   ", "   "),
        (False, "False", "false"), (0, "0", "0"), (123, "123", "123"),
    ):
        _raw_mx._attn_backend = _raw_v
        if _raw_mx.dial_opts()["attention_backend"] != _want_direct:
            _mx_cases_ok = False
        _raw_mx.set_attn_backend(_raw_v)
        if _raw_mx.dial_opts()["attention_backend"] != _want_via_setter:
            _mx_cases_ok = False
    _raw_mx.set_sol_tau("0.25")
    _mx_sol_ok = (_raw_mx.dial_opts().get("sparse", {}).get("profile") == "balanced")
    _raw_mx.set_sol_tau("bogus")
    _mx_sol_ok = _mx_sol_ok and ("sparse" not in _raw_mx.dial_opts())
    _raw_mx.set_sol_tau(None)
    _mx_sol_ok = _mx_sol_ok and ("sparse" not in _raw_mx.dial_opts())
    check("QFSessionModelMixin direct set_attn_backend/dial_opts/set_sol_tau cover all branches on real class",
          _mx_cases_ok and _mx_sol_ok)

    _dmods = {"qf_modelpatcher": qfmp, **{m: sys.modules[f"qfn_test_pkg.{m}"] for m in qfn._FAMILY_MODULES}}
    _dviol, _dseen = [], 0
    for _mn, _mod in _dmods.items():
        for _cn in ast.parse(read_logical_source(_PLUGIN, f"{_mn}.py")).body:
            if not isinstance(_cn, ast.ClassDef):
                continue
            _cls = getattr(_mod, _cn.name, None)
            if not (isinstance(_cls, type) and issubclass(_cls, qfmp.QFSessionModelMixin)):
                continue
            for _fn in _cn.body:
                if not (isinstance(_fn, ast.FunctionDef) and _fn.name.startswith("set_")):
                    continue
                _dseen += 1
                for _n in ast.walk(_fn):
                    if isinstance(_n, ast.Assign):
                        for _t in _n.targets:
                            if (isinstance(_t, ast.Attribute) and isinstance(_t.value, ast.Name)
                                    and _t.value.id == "self" and _t.attr not in _cls._SESSION_DIALS
                                    and not _t.attr.endswith("_warned")):
                                _dviol.append(f"{_mn}.{_cn.name}.{_fn.name} writes {_t.attr}")
    check("every session-dial setter attribute is in _SESSION_DIALS (AST)", _dseen >= 6 and not _dviol, f"-> {_dviol}")

    # ── 7) Direct QFModelPatcher VRAM coexistence + retire chokepoint AST + sweep + create guard ──
    _p_vram = KreaL.load("rt-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0]
    _ = _p_vram.model._qf.lib
    check("direct QFModelPatcher reports resident VRAM, unloads via partially_unload, detach(False) keeps, detach(True) unloads all",
          _p_vram.is_dynamic() is False and _p_vram.loaded_size() == 4096
          and _p_vram.partially_unload(_p_vram.offload_device, 1024) == 1024 and _p_vram.loaded_size() == 3072
          and (_p_vram.detach(unpatch_all=False), _p_vram.loaded_size() == 3072)[1]
          and (_p_vram.detach(unpatch_all=True), _p_vram.loaded_size() == 0)[1])

    _viol = []
    _scan_files = ["__init__.py", "qf_capi.py", "qf_modelpatcher.py", "qf_engine.py"] + [
        m + ".py" for m in qfn._FAMILY_MODULES]
    for _fn in _scan_files:
        _tree = ast.parse(open(os.path.join(_PLUGIN, _fn), encoding="utf-8").read())
        _allowed = set()
        for _n in ast.walk(_tree):
            if isinstance(_n, ast.FunctionDef) and _n.name == "_retire_handle":
                _allowed = {id(c) for c in ast.walk(_n)}
        for _n in ast.walk(_tree):
            if isinstance(_n, ast.Call):
                _is_d = isinstance(_n.func, ast.Attribute) and _n.func.attr == "destroy"
                _is_a = (isinstance(_n.func, ast.Name) and _n.func.id == "getattr"
                         and len(_n.args) >= 2 and isinstance(_n.args[1], ast.Constant) and _n.args[1].value == "destroy")
                if (_is_d or _is_a) and id(_n) not in _allowed:
                    _viol.append(f"{_fn}:{_n.lineno}")
    check("destroy() is callable ONLY inside _retire_handle (AST)", not _viol, f"-> {_viol}")

    _nr = 0
    for _bad in ({"a": {"step_cache": 1}}, {"nested": [{"sparse": 2}]}, {"lora": []}, {"denoise_only": True},
                 json.dumps({"model_arch": "krea2", "cat_keep_ratio": 0.8})):
        try:
            qfn.qfe._refuse_session_knobs_in_create(_bad)
        except RuntimeError:
            _nr += 1
    qfn.qfe._refuse_session_knobs_in_create({"model_arch": "krea2", "pinned_memory": True})
    check("create guard refuses session & retired keys at any depth (dict and JSON string)", _nr == 5, f"-> {_nr}/5")

    # Passive sweep path
    class _M:
        pass
    ck, other = ("sweep_pkg", "{}"), ("sweep_other", "{}")
    h = _DummyEngine()
    qfn._PIPELINE_CACHE[ck] = h
    m1, m2 = _M(), _M()
    qfn._bind_pipeline_model(ck, m1)
    qfn._bind_pipeline_model(ck, m2)
    del m1
    gc.collect()
    qfn._sweep_dead_pipelines(other)
    kept_live = h.xfm is not None and ck in qfn._PIPELINE_CACHE
    del m2
    gc.collect()
    qfn._sweep_dead_pipelines(other)
    reclaimed = h.xfm is None and ck not in qfn._PIPELINE_CACHE
    check("passive sweep spares handle while any consumer lives and destroys when all die", kept_live and reclaimed)

    # ── 8) Shipped presets file_hints completeness + H3 latent upscale ──
    real_cfg = os.path.join(_PLUGIN, "configs")
    presets = [d for d in sorted(os.listdir(real_cfg)) if os.path.isfile(os.path.join(real_cfg, d, "qf_native.json"))]
    check("exactly 20 shipped model presets with valid file_hints",
          len(presets) == 20 and {"pssr", "seedvr2", "relayvsr", "flashvsr", "scail2", "kandinsky_imagesr", "kandinsky_vsr"} < set(presets) and all(
              isinstance(json.load(open(os.path.join(real_cfg, d, "qf_native.json"), encoding="utf-8")).get("file_hints"), dict)
              for d in presets), f"-> {presets}")
    for d in presets:
        pats = [str(x).lower() for x in json.load(open(os.path.join(real_cfg, d, "qf_native.json"), encoding="utf-8"))["file_hints"]["transformer1"]]
        match_name = pats[0].replace("*", "x") + ("" if pats[0].endswith(".safetensors") else ".safetensors")
        check(f"preset {d} file_hints discriminate both ways",
              any(fnmatch.fnmatch(match_name, p) for p in pats)
              and not any(fnmatch.fnmatch("totally-unrelated.safetensors", p) for p in pats))

    _px = _clf.MiniMaxH3Video.spacial_downscale_ratio
    _lu = qfn.NODE_CLASS_MAPPINGS["QuantFuncH3LatentUpscale"]()
    _aud = torch.randn(1, 32, 2, 208)
    _o, _w2, _h2 = _lu.upscale({"samples": _cnt.NestedTensor((torch.randn(1, 24, 3, 34, 60), _aud))}, 2.0, "bilinear")
    _v2, _a2 = _o["samples"].unbind()
    check("QuantFuncH3LatentUpscale snaps to canvas multiple and preserves audio latent",
          (_w2, _h2) == (1920, 1088) and _w2 % _CM == 0 and _h2 % _CM == 0
          and (_v2.shape[-2] * _px, _v2.shape[-1] * _px) == (_h2, _w2) and torch.equal(_a2, _aud))

    # ── 9) T17 + T19 + T13(fresh LTX): mm=None dial guard, polymorphism MRO, loader base inheritance ──
    _dials_none = qfn._apply_common_loader_dials(
        types.SimpleNamespace(model=None), "auto", False, None, None, None, None, None, None, None, None, None, None)
    try:
        qfn._apply_common_loader_dials(
            types.SimpleNamespace(model=None), "bogus", False, None, None, None, None, None, None, None, None, None, None)
        _bogus_none_ok = False
    except ValueError:
        _bogus_none_ok = True
    check("T17 _apply_common_loader_dials handles mm is None safely yet still refuses bogus backend",
          _dials_none is None and _bogus_none_ok)

    _ltx_plain_cfg = qfmp.ensure_model_config_attrs(
        __import__("comfy").supported_models.LTXV({"image_model": "ltxv", "disable_unet_model_creation": True}))
    _ltx_plain = qlm.QFLTXModel(_ltx_plain_cfg, _DummyEngine(), device=torch.device("cpu"))
    _ltx_plain.extra_conds(frame_rate=24)
    _load_sigs_ok = all(
        list(inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters)[:3] == ["self", "transformer", "model_config"]
        and inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters["step_cache"].default == 0.0
        and inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters["block_cache"].default == 0.0
        and qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES()["optional"]["step_cache"][1]["default"] == 0.0
        and qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES()["optional"]["block_cache"][1]["default"] == 0.0
        and inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters["pinned_memory"].default is False
        and qfn.NODE_CLASS_MAPPINGS[n].INPUT_TYPES()["optional"]["pinned_memory"][1]["default"] is False
        for n in _SIX
    )
    _refs_load_sigs_ok = (
        all(inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters["refs_speedup"].default is False
            for n in (
                "QuantFuncLTXLoader", "QuantFuncH3Loader", "QuantFuncH3ImageLoader",
                "QuantFuncQwenImage21Loader", "QuantFuncMOSSImageLoader",
                "QuantFuncFlux2Loader", "QuantFuncFlux3Loader",
                "QuantFuncQwenImageLoader", "QuantFuncIdeogram46Loader",
                "QuantFuncZImageLoader", "QuantFuncFibo2Loader",
            ))
        and all("refs_speedup" not in inspect.signature(qfn.NODE_CLASS_MAPPINGS[n].load).parameters
                for n in ("QuantFuncKrea2Loader", "QuantFuncWan22Loader"))
    )
    check("T13/T19 polymorphism MRO, loader base inheritance & fresh QFLTXModel _pending_frame_t_scale is None",
          issubclass(qh3.QFH3Model, qfmp.QFAVSessionModel)
          and issubclass(qlm.QFLTXAVModel, qfmp.QFAVSessionModel)
          and not issubclass(qlm.QFLTXModel, qfmp.QFAVSessionModel)
          and not hasattr(qlm.QFLTXModel, "_qf_restore_frozen_audio")
          and issubclass(qk2.QFKrea2Model, qfmp.QFImageSessionModel)
          and issubclass(qq21.QFQwenImage21Model, qfmp.QFImageSessionModel)
          and issubclass(qh3i.QFH3ImageModel, qfmp.QFImageSessionModel)
          and issubclass(qmoss.QFMossImageModel, qfmp.QFImageSessionModel)
          and issubclass(qfl2.QFFlux2Model, qfmp.QFImageSessionModel)
          and issubclass(qfl3.QFFlux3Model, qfmp.QFImageSessionModel)
          and issubclass(qqim.QFQwenImageModel, qfmp.QFImageSessionModel)
          and issubclass(qid46.QFIdeogram46Model, qfmp.QFImageSessionModel)
          and issubclass(qzim.QFZImageModel, qfmp.QFImageSessionModel)
          and issubclass(qfib2.QFFibo2Model, qfmp.QFImageSessionModel)
          and issubclass(qwan.QFWan22A14BModel, qfmp.QFSessionModelMixin)
          and issubclass(qwan.QFWan22TI2VModel, qfmp.QFSessionModelMixin)
          and all(issubclass(qfn.NODE_CLASS_MAPPINGS[n], qfn._QuantFuncLoaderBase) for n in _SIX)
          and _load_sigs_ok
          and _refs_load_sigs_ok
          and _ltx_plain._pending_frame_t_scale is None and _ltx_plain._pending_audio_frame_t_scale is None)

    # ── 10) P05/P06: _num_steps lifecycle, LoRA isolation & live session JSON multi-stage ──
    _h3_bal = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", sparse_attn="balanced", refs_speedup=True)[0]
    _m_h3 = _h3_bal.model
    _init_num_steps_ok = (
        _m_h3._num_steps == 0
        and _m_h3._loader_refs_speedup is True
        and "plan_interval" not in _m_h3.dial_opts()["sparse"]
    )
    _m_h3._num_steps = 3
    _h3_bal_lora = LoraNode.apply(_h3_bal, "a.safetensors", 0.5)[0]
    _lora_num_steps_ok = (
        _h3_bal_lora.model._num_steps == 0
        and _h3_bal_lora.model._loader_refs_speedup is True
        and "plan_interval" not in _h3_bal_lora.model.dial_opts()["sparse"]
    )
    _bad_sol_type_ok = False
    try:
        _m_h3.set_sol_options("bad")
    except TypeError:
        _bad_sol_type_ok = True
    check("P05 initial _num_steps=0, LoRA clone isolates _num_steps=0, set_sol_options refuses non-Options",
          _init_num_steps_ok and _lora_num_steps_ok and _bad_sol_type_ok)

    _m_h3._num_steps = 0
    _h3_begins = _m_h3._qf.ensure()._begins
    _h3_begins.clear()
    _h3_x = _cnt.NestedTensor((torch.ones(1, 32, 2, 2, 2), torch.ones(1, 32, 2, 4)))
    for _st in (2, 3, 5, 8, 3):
        _c_h3 = _m_h3.extra_conds(cross_attn=torch.randn(1, 4, 16, dtype=torch.bfloat16))
        _sigs = torch.linspace(1.0, 0.0, _st + 1)
        _m_h3._apply_model(_h3_x, torch.tensor([0.9]), c_crossattn=_c_h3["c_crossattn"].cond,
                           transformer_options={"sample_sigmas": _sigs})
        _m_h3._close_session_on_latent_out("H3", "qf_xfm_step_av")
    _h3_got = [(n, o["sparse"].get("plan_interval"), o["sparse"]["last_steps_dense"])
               for n, o in _h3_begins]
    _h3_want = [(2, 1, 0), (3, 1, 1), (5, 1, 1), (8, None, 1), (3, 1, 1)]

    _ltx_bal = LtxL.load(_allin_name, "ltx2-2.5-22b", sparse_attn="balanced")[0].model
    _ltx_begins = _ltx_bal._qf.ensure()._begins
    _ltx_begins.clear()
    _ltx_x = _cnt.NestedTensor((torch.ones(1, 128, 1, 2, 2), torch.ones(1, 8, 2, 16)))
    for _st in (2, 3, 8):
        _c_ltx = _ltx_bal.extra_conds(
            cross_attn=torch.randn(1, 4, 3840), frame_rate=24.0, unprocessed_ltxav_embeds=True)
        _sigs = torch.linspace(1.0, 0.0, _st + 1)
        _ltx_bal._apply_model(_ltx_x, torch.tensor([0.9]), c_crossattn=_c_ltx["c_crossattn"].cond,
                              frame_rate=_c_ltx["frame_rate"].cond,
                              transformer_options={"sample_sigmas": _sigs})
        _ltx_bal._close_session_on_latent_out("LTX", "qf_xfm_step_av")
    _ltx_got = [(n, o["sparse"].get("plan_interval"), o["sparse"]["last_steps_dense"])
                for n, o in _ltx_begins]

    _krea_bal = KreaL.load("fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4", sparse_attn="balanced")[0].model
    _krea_begins = _krea_bal._qf.ensure()._begins
    _krea_begins.clear()
    _krea_x = torch.ones(1, 16, 4, 4)
    for _st in (2, 3, 8):
        _c_krea = _krea_bal.extra_conds(cross_attn=torch.randn(1, 4, 3072))
        _sigs = torch.linspace(1.0, 0.0, _st + 1)
        _krea_bal._apply_model(_krea_x, torch.tensor([0.9]), c_crossattn=_c_krea["c_crossattn"].cond,
                               transformer_options={"sample_sigmas": _sigs})
        _krea_bal._close_session_on_latent_out("KREA2", "qf_xfm_step")
    _krea_got = [(n, o["sparse"].get("plan_interval"), o["sparse"]["last_steps_dense"])
                 for n, o in _krea_begins]

    check("P06 live session begin JSON captures plan_interval & 2-step cropped / 3..5-step dense tail across H3 2->3->5->8->3, LTXAV, Image",
          _h3_got == _h3_want and _ltx_got == [(2, 1, 0), (3, 1, 1), (8, None, 1)] and _krea_got == [(2, 1, 0), (3, 1, 1), (8, None, 1)],
          f"h3={_h3_got} ltx={_ltx_got} img={_krea_got}")

    # ── 11) C01/C03: Universal step_cache & block_cache wiring + validation + Ideogram46 auto->fp16 parity ──
    _krea_cached = KreaL.load(
        "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4",
        step_cache=0.05, block_cache=0.04,
    )[0].model
    _krea_ro = _krea_cached.residency_opts()
    _qi21_cached = QiL.load(
        "fx-qwen-image-2.1-quantfunc-int4.safetensors", "qwen-image-2.1-int4",
        step_cache=0.06, block_cache=0.03,
    )[0].model
    _qi21_ro = _qi21_cached.residency_opts()
    _ideo_stub = qid46.QFIdeogram46Model.__new__(qid46.QFIdeogram46Model)
    _ideo_stub._qf = types.SimpleNamespace(current_session=None)
    _ideo_stub._run_has_refs = False
    _ideo_stub._run_batch = 1
    _ideo_stub._run_single_cond_group = True
    _ideo_mm = qfn._apply_common_loader_dials(
        types.SimpleNamespace(model=_ideo_stub), "auto", False, None, "off",
        None, None, None, None, None, None, None, None, refs_speedup=False,
    )
    qfn._arm_session_caches(_ideo_mm, 0.05, 0.04)
    _ideo_ro = _ideo_stub.residency_opts()
    _bad_cache_vals = (-0.1, 1.5, float("nan"), float("inf"), True)
    _val_refused = all(
        KreaL.VALIDATE_INPUTS(step_cache=bv) is not True and KreaL.VALIDATE_INPUTS(block_cache=bv) is not True
        for bv in _bad_cache_vals
    )
    _load_refused = True
    for bv in _bad_cache_vals:
        for kw in ({"step_cache": bv}, {"block_cache": bv}):
            try:
                KreaL.load("fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4", **kw)
                _load_refused = False
            except ValueError:
                pass
    check("C01/C03 image loaders wire step_cache & block_cache, preserve Ideogram46 auto->fp16, and reject invalid cache thresholds",
          _krea_ro.get("step_cache_thresh") == 0.05 and _krea_ro.get("block_cache_thresh") == 0.04
          and _qi21_ro.get("step_cache_thresh") == 0.06 and _qi21_ro.get("block_cache_thresh") == 0.03
          and _ideo_ro.get("attention_backend") == "fp16"
          and _ideo_ro.get("step_cache_thresh") == 0.05 and _ideo_ro.get("block_cache_thresh") == 0.04
          and _ideo_ro.get("cat_keep_ratio") == 0.85
          and KreaL.VALIDATE_INPUTS(step_cache=0.05, block_cache=0.04) is True
          and _val_refused and _load_refused,
          f"krea={_krea_ro} qi21={_qi21_ro} ideo={_ideo_ro} val={_val_refused} load={_load_refused}")

    # ── 12) C04: Non-MOSS Loader refine_steps & legacy refine_step_pct defaults, env suppression (0.028 vs 0.027), explicit override & adopt_session_dials_from ──
    _saved_rpct = os.environ.pop("QF_REFINE_STEP_PCT", None)
    _saved_ralgo = os.environ.pop("QF_REFINE_ALGO", None)
    try:
        os.environ["QF_REFINE_ALGO"] = "2xq4"
        _krea_def_ref = KreaL.load("fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0].model
        _krea_def_ro = _krea_def_ref.residency_opts()
        _krea_exp_ref = KreaL.load(
            "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4",
            refine_steps=2, refine_step_anchor="last",
        )[0].model
        _krea_exp_ref._num_steps = 8
        _krea_exp_ro = _krea_exp_ref.residency_opts()
        _krea_clone = KreaL.load("fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4")[0].model
        _krea_clone.adopt_session_dials_from(_krea_exp_ref)
        _krea_clone._num_steps = 8
        _krea_clone_ro = _krea_clone.residency_opts()

        # Backward compatibility: direct Python call passing legacy refine_step_pct without refine_steps
        _krea_legacy_pct = KreaL.load(
            "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4",
            refine_step_pct=25.0, refine_step_anchor="first",
        )[0].model
        _krea_legacy_ro = _krea_legacy_pct.residency_opts()

        os.environ["QF_REFINE_STEP_PCT"] = "25"
        _krea_env0 = KreaL.load(
            "fx-krea2-turbo-quantfunc-int4.safetensors", "krea2-turbo-int4",
            refine_steps=0,
        )[0].model
        _krea_env0_lib = _krea_env0._qf.lib
        _krea_env0_lib.qf_version = lambda: b"0.0.28"
        _krea_env0_ro28 = _krea_env0.residency_opts()
        _krea_env0_lib.qf_version = lambda: b"0.0.27"
        _krea_env0_ro27 = _krea_env0.residency_opts()
        delattr(_krea_env0_lib, "qf_version")
    finally:
        if _saved_rpct is None:
            os.environ.pop("QF_REFINE_STEP_PCT", None)
        else:
            os.environ["QF_REFINE_STEP_PCT"] = _saved_rpct
        if _saved_ralgo is None:
            os.environ.pop("QF_REFINE_ALGO", None)
        else:
            os.environ["QF_REFINE_ALGO"] = _saved_ralgo
    check("C04 non-MOSS refine options: default 0 emits single-key refine_steps=0 on unversioned/v0.0.30, env suppression sends 0.0 on 0.0.28 and omits on 0.0.27, explicit refine_steps=2/last emits native refine_steps without refine_algo and survives adopt_session_dials_from, and legacy refine_step_pct=25.0 stays compatible",
          _krea_def_ro.get("refine_steps") == 0
          and "refine_step_pct" not in _krea_def_ro
          and "refine_algo" not in _krea_def_ro
          and "refine_step_anchor" not in _krea_def_ro
          and _krea_exp_ro.get("refine_steps") == 2
          and "refine_step_pct" not in _krea_exp_ro
          and "refine_algo" not in _krea_exp_ro
          and _krea_exp_ro.get("refine_step_anchor") == "last"
          and _krea_clone_ro.get("refine_steps") == 2
          and "refine_step_pct" not in _krea_clone_ro
          and "refine_algo" not in _krea_clone_ro
          and _krea_clone_ro.get("refine_step_anchor") == "last"
          and _krea_legacy_ro.get("refine_step_pct") == 25.0
          and "refine_algo" not in _krea_legacy_ro
          and _krea_legacy_ro.get("refine_step_anchor") == "first"
          and _krea_env0_ro28.get("refine_step_pct") == 0.0
          and "refine_algo" not in _krea_env0_ro28
          and "refine_step_pct" not in _krea_env0_ro27,
          f"def={_krea_def_ro} exp={_krea_exp_ro} clone={_krea_clone_ro} legacy={_krea_legacy_ro} ro28={_krea_env0_ro28} ro27={_krea_env0_ro27}")

    # ── 13) UT-A2-10 / UT-A2-M4: test_h3_default_refine_and_zero_suppress ──
    _h3_def = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va")[0].model
    _h3_def._num_steps = 6
    _h3_def_ro = _h3_def.residency_opts()
    _h3_zero = H3L.load("fx-minimax-h3-quantfunc-int4.safetensors", "minimax-h3-fl2va", refine_steps=0)[0].model
    _h3_zero_lib = _h3_zero._qf.lib
    _h3_zero_lib.qf_version = lambda: b"0.0.30"
    _h3_zero_ro = _h3_zero.residency_opts()
    _h3_img_def = H3ImgL.load("fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image")[0].model
    _h3_img_def._num_steps = 6
    _h3_img_def._qf.lib.qf_version = lambda: b"0.0.30"
    _h3_img_def_ro = _h3_img_def.residency_opts()
    _h3_img_exp = H3ImgL.load("fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image", refine_steps=2)[0].model
    _h3_img_exp._num_steps = 6
    _h3_img_exp_ro = _h3_img_exp.residency_opts()
    _h3_img_zero = H3ImgL.load("fx-minimax-h3-image-convrot.safetensors", "minimax-h3-image", refine_steps=0)[0].model
    _h3_img_zero._qf.lib.qf_version = lambda: b"0.0.30"
    _h3_img_zero_ro = _h3_img_zero.residency_opts()
    # On legacy 0.0.29, _ENGINE_HAS_DEFAULT_REFINE=True emits 0.0 and M4 mutation drops it.
    _h3_zero_lib.qf_version = lambda: b"0.0.29"
    _h3_img_zero._qf.lib.qf_version = lambda: b"0.0.29"
    _h3_zero_29_ro = _h3_zero.residency_opts()
    _h3_img_zero_29_ro = _h3_img_zero.residency_opts()
    with mock.patch.object(type(_h3_zero), "_ENGINE_HAS_DEFAULT_REFINE", False):
        _h3_mut_zero_ro = _h3_zero.residency_opts()
    with mock.patch.object(type(_h3_img_zero), "_ENGINE_HAS_DEFAULT_REFINE", False):
        _h3_img_mut_zero_ro = _h3_img_zero.residency_opts()
    delattr(_h3_zero_lib, "qf_version")
    delattr(_h3_img_def._qf.lib, "qf_version")
    check("test_h3_default_refine_and_zero_suppress: H3 default 2 steps (legacy 0.0.29 emits 0.0 and M4 drops it), H3-Image default 0 steps (_ENGINE_HAS_DEFAULT_REFINE=False matches engine registry), native single-key on >=0.0.30 with no refine_algo",
          getattr(_h3_def, "_ENGINE_HAS_DEFAULT_REFINE", False) is True
          and getattr(_h3_img_def, "_ENGINE_HAS_DEFAULT_REFINE", False) is False
          and _h3_def_ro.get("refine_steps") == 2
          and "refine_step_pct" not in _h3_def_ro
          and "refine_algo" not in _h3_def_ro
          and _h3_def_ro.get("refine_step_anchor") == "auto"
          and _h3_zero_ro.get("refine_steps") == 0
          and "refine_step_pct" not in _h3_zero_ro
          and "refine_algo" not in _h3_zero_ro
          and _h3_img_def_ro.get("refine_steps") == 0
          and "refine_step_pct" not in _h3_img_def_ro
          and "refine_algo" not in _h3_img_def_ro
          and _h3_img_exp_ro.get("refine_steps") == 2
          and "refine_step_pct" not in _h3_img_exp_ro
          and _h3_img_exp_ro.get("refine_step_anchor") == "auto"
          and "refine_algo" not in _h3_img_exp_ro
          and _h3_img_zero_ro.get("refine_steps") == 0
          and _h3_zero_29_ro.get("refine_step_pct") == 0.0
          and "refine_step_pct" not in _h3_img_zero_29_ro
          and "refine_step_pct" not in _h3_mut_zero_ro
          and "refine_step_pct" not in _h3_img_mut_zero_ro,
          f"h3_def={_h3_def_ro} h3_zero={_h3_zero_ro} img_def={_h3_img_def_ro} img_exp={_h3_img_exp_ro} img_zero={_h3_img_zero_ro} h3_29={_h3_zero_29_ro} img_29={_h3_img_zero_29_ro} mut={_h3_mut_zero_ro}")

    shutil.rmtree(tmp, ignore_errors=True)
    print("LOADER_DISPATCH:", "PASS" if bad == 0 else f"FAIL ({bad} wrong)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
