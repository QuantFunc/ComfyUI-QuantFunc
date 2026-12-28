"""Shared logical-source map and headless ComfyUI stubs for decomposed `qf_internal/` tests.

Implements §3.4 & §5.1 of Track 3 v2.2:
  - `LEGACY_TO_SUBMODULES`: exact mapping from every decomposed legacy root `.py` file to its
    root facade + owned `qf_internal/` submodules.
  - `read_logical_source(root, legacy_rel_path)`: concatenates facade + submodules, strips
    secondary `from __future__ import ...` lines, hoists one deduplicated `from __future__`
    header to line 1 so `compile()` / `exec()` never fail, and asserts `_MIN_EXPECTED_LOC`.
  - `parse_logical_ast(root, legacy_rel_path)` and `logical_module_dict(mod)`.
  - `install_comfy_stubs()`: lightweight pure-CPU ComfyUI module stubbing so headless gates
    (`test_schema_append_only_lock.py`, `test_engine_python_policy_parity.py`,
    `test_workflows_and_examples_semantic_lint.py`) import all 38 nodes with 0 skips.
"""
from __future__ import annotations

import ast
from collections.abc import Iterator
import contextlib
import pathlib
import re
import sys
import types
from typing import Any

LEGACY_TO_SUBMODULES: dict[str, tuple[str, ...]] = {
    "__init__.py": (
        "__init__.py",
        "qf_internal/introspection/lora_preflight.py",
        "qf_internal/nodes/utility_nodes.py",
        "qf_internal/nodes/loaders.py",
        "qf_internal/nodes/lora_nodes.py",
        "qf_internal/nodes/registry.py",
    ),
    "qf_engine.py": (
        "qf_engine.py",
        "qf_internal/capi/constants.py",
        "qf_internal/capi/runtime_state.py",
        "qf_internal/capi/structs.py",
        "qf_internal/capi/version_probe.py",
        "qf_internal/capi/bindings.py",
        "qf_internal/installer/atomic_store.py",
        "qf_internal/installer/pe_elf_verify.py",
        "qf_internal/installer/manifest_updater.py",
        "qf_internal/installer/dll_loader.py",
        "qf_internal/introspection/engine_query.py",
        "qf_internal/introspection/telemetry.py",
        "qf_internal/runtime_policy/allowlists.py",
        "qf_internal/runtime_policy/cache_registry.py",
        "qf_internal/runtime_policy/refine_wire.py",
        "qf_internal/runtime_policy/auth_ui.py",
        "qf_internal/runtime_policy/handle.py",
        "qf_internal/runtime_policy/cuda_warmup.py",
    ),
    "qf_file_hints.py": (
        "qf_file_hints.py",
        "qf_internal/introspection/safetensors_header.py",
    ),
    "qf_cond_select.py": (
        "qf_cond_select.py",
        "qf_internal/cond_select/ycbcra_dct.py",
        "qf_internal/cond_select/spatial_anchor.py",
        "qf_internal/cond_select/config.py",
        "qf_internal/cond_select/motion_mb.py",
        "qf_internal/cond_select/provenance.py",
        "qf_internal/nodes/cond_select_node.py",
    ),
    "qf_cond_select_audio.py": (
        "qf_cond_select_audio.py",
        "qf_internal/cond_select/audio.py",
    ),
    "qf_fast_clip.py": (
        "qf_fast_clip.py",
        "qf_internal/clip/probe_config.py",
        "qf_internal/clip/holder.py",
        "qf_internal/clip/comfy_adapter.py",
        "qf_internal/clip/node.py",
    ),
    "qf_fast_vae.py": (
        "qf_fast_vae.py",
        "qf_internal/vae/tile_algebra.py",
        "qf_internal/vae/fast_vae_core.py",
        "qf_internal/vae/fast_vae_comfy.py",
        "qf_internal/vae/nodes.py",
    ),
    "qf_h3_vae.py": (
        "qf_h3_vae.py",
        "qf_internal/vae/tile_algebra.py",
        "qf_internal/vae/h3_audio_vae.py",
        "qf_internal/vae/h3_video_vae.py",
        "qf_internal/vae/h3_image_vae.py",
        "qf_internal/vae/nodes.py",
    ),
    "qf_modelpatcher.py": (
        "qf_modelpatcher.py",
        "qf_internal/model_patchers/batch_algebra.py",
        "qf_internal/model_patchers/cfg_parallel.py",
        "qf_internal/model_patchers/lazy_engine.py",
        "qf_internal/model_patchers/session_mixin.py",
    ),
    "qf_ltx_modelpatcher.py": ("qf_ltx_modelpatcher.py", "qf_internal/model_patchers/families/ltx25.py"),
    "qf_h3_modelpatcher.py": ("qf_h3_modelpatcher.py", "qf_internal/model_patchers/families/h3.py"),
    "qf_h3_image_modelpatcher.py": ("qf_h3_image_modelpatcher.py", "qf_internal/model_patchers/families/h3_image.py"),
    "qf_qwenimage21_modelpatcher.py": ("qf_qwenimage21_modelpatcher.py", "qf_internal/model_patchers/families/qwenimage21.py"),
    "qf_qwen_image_modelpatcher.py": ("qf_qwen_image_modelpatcher.py", "qf_internal/model_patchers/families/qwen_image.py"),
    "qf_moss_modelpatcher.py": ("qf_moss_modelpatcher.py", "qf_internal/model_patchers/families/moss.py"),
    "qf_flux2_modelpatcher.py": ("qf_flux2_modelpatcher.py", "qf_internal/model_patchers/families/flux2.py"),
    "qf_flux3_modelpatcher.py": ("qf_flux3_modelpatcher.py", "qf_internal/model_patchers/families/flux3.py"),
    "qf_fibo2_modelpatcher.py": ("qf_fibo2_modelpatcher.py", "qf_internal/model_patchers/families/fibo2.py"),
    "qf_ideogram46_modelpatcher.py": ("qf_ideogram46_modelpatcher.py", "qf_internal/model_patchers/families/ideogram46.py"),
    "qf_wan_modelpatcher.py": ("qf_wan_modelpatcher.py", "qf_internal/model_patchers/families/wan.py"),
    "qf_scail2_modelpatcher.py": ("qf_scail2_modelpatcher.py", "qf_internal/model_patchers/families/scail2.py"),
    "qf_krea2_modelpatcher.py": ("qf_krea2_modelpatcher.py", "qf_internal/model_patchers/families/krea2.py"),
    "qf_zimage_modelpatcher.py": ("qf_zimage_modelpatcher.py", "qf_internal/model_patchers/families/zimage.py"),
    "qf_vsr_common.py": (
        "qf_vsr_common.py",
        "qf_internal/vsr/capi_abi.py",
        "qf_internal/vsr/ckpt_convert.py",
        "qf_internal/vsr/tile_stream_planner.py",
        "qf_internal/vsr/color_fix.py",
        "qf_internal/vsr/execute_step.py",
    ),
    "qf_vsr_seedvr2.py": ("qf_vsr_seedvr2.py", "qf_internal/vsr/seedvr2.py"),
    "qf_vsr_relayvsr.py": ("qf_vsr_relayvsr.py", "qf_internal/vsr/relayvsr.py"),
    "qf_vsr_flashvsr.py": ("qf_vsr_flashvsr.py", "qf_internal/vsr/flashvsr.py"),
    "qf_pssr.py": ("qf_pssr.py", "qf_internal/vsr/pssr.py"),
    "qf_openh3_regenerate.py": ("qf_openh3_regenerate.py", "qf_internal/vsr/openh3_regen.py"),
    "qf_h3_latent_upscaler.py": ("qf_h3_latent_upscaler.py", "qf_internal/vsr/h3_upscaler.py"),
    "qf_face_detect.py": (
        "qf_face_detect.py",
        "qf_internal/enhance/detector.py",
        "qf_internal/enhance/tracker_kpts.py",
    ),
    "qf_face_id.py": ("qf_face_id.py", "qf_internal/enhance/face_id.py"),
    "qf_region_refine.py": (
        "qf_region_refine.py",
        "qf_internal/enhance/vlm_conditioning.py",
        "qf_internal/enhance/crop_stitch.py",
        "qf_internal/enhance/region_refine_node.py",
    ),
    "qf_unload.py": ("qf_unload.py", "qf_internal/nodes/unload_node.py"),
}

_MIN_EXPECTED_LOC: dict[str, int] = {
    "__init__.py": 2500,
    "qf_engine.py": 7000,
    "qf_file_hints.py": 800,
    "qf_cond_select.py": 3500,
    "qf_cond_select_audio.py": 800,
    "qf_fast_clip.py": 3000,
    "qf_fast_vae.py": 2800,
    "qf_h3_vae.py": 6000,
    "qf_modelpatcher.py": 3800,
    "qf_ltx_modelpatcher.py": 700,
    "qf_h3_modelpatcher.py": 600,
    "qf_h3_image_modelpatcher.py": 500,
    "qf_qwenimage21_modelpatcher.py": 100,
    "qf_qwen_image_modelpatcher.py": 600,
    "qf_moss_modelpatcher.py": 400,
    "qf_flux2_modelpatcher.py": 400,
    "qf_flux3_modelpatcher.py": 350,
    "qf_fibo2_modelpatcher.py": 600,
    "qf_ideogram46_modelpatcher.py": 600,
    "qf_wan_modelpatcher.py": 550,
    "qf_scail2_modelpatcher.py": 450,
    "qf_krea2_modelpatcher.py": 80,
    "qf_zimage_modelpatcher.py": 250,
    "qf_vsr_common.py": 3500,
    "qf_vsr_seedvr2.py": 500,
    "qf_vsr_relayvsr.py": 450,
    "qf_vsr_flashvsr.py": 500,
    "qf_pssr.py": 1500,
    "qf_openh3_regenerate.py": 1500,
    "qf_h3_latent_upscaler.py": 2000,
    "qf_face_detect.py": 3000,
    "qf_face_id.py": 1200,
    "qf_region_refine.py": 5000,
    "qf_unload.py": 800,
}

_FUTURE_IMPORT_RE = re.compile(r"^\s*from\s+__future__\s+import\s+([^\n#]+)")


def read_logical_source(root: str | pathlib.Path, legacy_rel_path: str) -> str:
    """Concatenate facade + mapped `qf_internal/` submodules with hoisted `__future__` imports."""
    base = pathlib.Path(root)
    rel_key = pathlib.PurePosixPath(str(legacy_rel_path).replace("\\", "/")).as_posix()
    subpaths = LEGACY_TO_SUBMODULES.get(rel_key, (rel_key,))

    future_features: list[str] = []
    seen_features: set[str] = set()
    body_chunks: list[str] = []

    for sp in subpaths:
        full_path = base / sp
        raw = full_path.read_text(encoding="utf-8")
        cleaned_lines: list[str] = []
        for ln in raw.splitlines(keepends=True):
            m = _FUTURE_IMPORT_RE.match(ln)
            if m:
                for feat in m.group(1).split(","):
                    f = feat.strip().strip("()")
                    if f and f not in seen_features:
                        seen_features.add(f)
                        future_features.append(f)
                cleaned_lines.append(f"# [hoisted __future__] {ln.lstrip()}")
            else:
                cleaned_lines.append(ln)
        body_chunks.append(f"# === logical source: {sp} ===\n" + "".join(cleaned_lines))

    header = f"from __future__ import {', '.join(future_features)}\n" if future_features else ""
    combined = header + "\n\n".join(body_chunks) + "\n"
    min_loc = _MIN_EXPECTED_LOC.get(rel_key)
    if min_loc is not None:
        got_loc = len(combined.splitlines())
        assert got_loc >= min_loc, (
            f"read_logical_source({rel_key!r}) returned only {got_loc} lines (< floor {min_loc}); "
            f"subpaths={subpaths}"
        )
    return combined


def parse_logical_ast(root: str | pathlib.Path, legacy_rel_path: str) -> ast.Module:
    """Parse `read_logical_source(root, legacy_rel_path)` into an `ast.Module`."""
    return ast.parse(read_logical_source(root, legacy_rel_path), filename=str(legacy_rel_path))


def logical_module_dict(mod: types.ModuleType) -> dict[str, Any]:
    """Return a materialized shallow dict snapshot of a facade or normal module's namespace."""
    return dict(mod.__dict__)


def _build_comfy_stub_modules() -> dict[str, types.ModuleType]:
    """Construct minimal pure-CPU ComfyUI module stubs for headless node/schema tests."""
    comfy_pkg = types.ModuleType("comfy")
    comfy_pkg.__path__ = []

    mm = types.ModuleType("comfy.model_management")
    mm.__file__ = "/stub/ComfyUI/comfy/model_management.py"
    mm.current_loaded_models = []
    mm.get_torch_device = lambda: "cpu"
    mm.unet_offload_device = lambda: "cpu"
    mm.text_encoder_device = lambda: "cpu"
    mm.text_encoder_offload_device = lambda: "cpu"
    mm.vae_device = lambda: "cpu"
    mm.vae_offload_device = lambda: "cpu"
    mm.soft_empty_cache = lambda force=False: None
    mm.unload_all_models = lambda: None
    mm.free_memory = lambda memory_required, device, keep_loaded=None: None
    mm.load_models_gpu = lambda models, *a, **kw: None
    mm.throw_exception_if_processing_interrupted = lambda: None
    mm.processing_interrupted = lambda: False
    mm.get_free_memory = lambda dev=None: 16 * (1024 ** 3)
    mm.get_total_memory = lambda dev=None: 24 * (1024 ** 3)
    mm.should_use_bf16 = lambda *a, **kw: True
    mm.should_use_fp16 = lambda *a, **kw: True

    class _BaseModel:
        def __init__(self, *a, **kw):
            self.model_config = kw.get("model_config")
            self.latent_format = None

    class _DynamicClassModule(types.ModuleType):
        def __init__(self, name: str, base_cls: type):
            super().__init__(name)
            self._base_cls = base_cls

        def __getattr__(self, item: str) -> Any:
            if item.startswith("__") and item.endswith("__"):
                raise AttributeError(item)
            cls = type(item, (self._base_cls,), {})
            setattr(self, item, cls)
            return cls

    mb = _DynamicClassModule("comfy.model_base", _BaseModel)
    mb.BaseModel = _BaseModel
    mb.ModelType = types.SimpleNamespace(
        EPS=1,
        V_PREDICTION=2,
        FLOW=3,
        FLUX=4,
        EDM=5,
        X0=6,
    )

    class _BaseModelConfig:
        unet_config: dict[str, Any] = {"patch_size": 2, "in_channels": 16}
        def __init__(self, unet_config=None):
            base = {"patch_size": 2, "in_channels": 16}
            if unet_config:
                base.update(unet_config)
            self.unet_config = base

    sm_base = types.ModuleType("comfy.supported_models_base")
    sm_base.BASE = _BaseModelConfig

    sm_mod = _DynamicClassModule("comfy.supported_models", _BaseModelConfig)

    class _LatentFormatBase:
        scale_factor = 1.0
        latent_channels = 16

    lf = _DynamicClassModule("comfy.latent_formats", _LatentFormatBase)
    lf.LatentFormat = _LatentFormatBase

    ms = _DynamicClassModule("comfy.model_sampling", object)
    ldm_pkg = types.ModuleType("comfy.ldm")
    ldm_pkg.__path__ = []
    ldm_ltx = types.ModuleType("comfy.ldm.lightricks")
    ldm_ltx.__path__ = []
    ldm_ltx_av = _DynamicClassModule("comfy.ldm.lightricks.av_io", object)
    ldm_ltx.av_io = ldm_ltx_av
    ldm_pkg.lightricks = ldm_ltx
    ldm_mod = _DynamicClassModule("comfy.ldm.modules", object)
    ldm_mod.__path__ = []
    ldm_attn = _DynamicClassModule("comfy.ldm.modules.attention", object)
    ldm_mod.attention = ldm_attn
    ldm_pkg.modules = ldm_mod
    ldm_mm = _DynamicClassModule("comfy.ldm.minimax", object)
    ldm_mm.__path__ = []
    ldm_mm_h3 = _DynamicClassModule("comfy.ldm.minimax.minimax_h3", object)
    ldm_mm_model = _DynamicClassModule("comfy.ldm.minimax.model", object)
    ldm_mm_model.patchify_video = lambda x, patch_size=(1, 2, 2): x
    ldm_mm_model.unpatchify_video = lambda x, tt, th, tw, c, patch_size=(1, 2, 2): x
    ldm_mm.minimax_h3 = ldm_mm_h3
    ldm_mm.model = ldm_mm_model
    ldm_pkg.minimax = ldm_mm

    mem_mgmt = types.ModuleType("comfy.memory_management")
    mem_mgmt.aimdo_allocator = None
    mem_mgmt.extra_ram_release = lambda *a, **kw: 0

    kdiff_pkg = types.ModuleType("comfy.k_diffusion")
    kdiff_pkg.__path__ = []
    kdiff_samp = types.ModuleType("comfy.k_diffusion.sampling")
    kdiff_samp.sample_euler_ancestral = lambda *a, **kw: None
    kdiff_pkg.sampling = kdiff_samp

    comfy_api_pkg = types.ModuleType("comfy_api")
    comfy_api_pkg.__path__ = []
    comfy_api_latest = types.ModuleType("comfy_api.latest")
    comfy_api_latest.io = types.SimpleNamespace(
        Conditioning=types.SimpleNamespace(Input=lambda name, **kw: types.SimpleNamespace(id=name)),
    )
    comfy_api_pkg.latest = comfy_api_latest

    comfy_extras_pkg = types.ModuleType("comfy_extras")
    comfy_extras_pkg.__path__ = []
    ce_h3 = types.ModuleType("comfy_extras.nodes_minimax_h3")

    class _StubV3Node:
        @classmethod
        def define_schema(cls):
            return types.SimpleNamespace(node_id=cls.__name__, display_name=cls.__name__, description="", inputs=[])

    ce_h3.MiniMaxH3ImageToVideo = type("MiniMaxH3ImageToVideo", (_StubV3Node,), {})
    ce_h3.MiniMaxH3ReferenceToVideo = type("MiniMaxH3ReferenceToVideo", (_StubV3Node,), {})
    comfy_extras_pkg.nodes_minimax_h3 = ce_h3

    conds = types.ModuleType("comfy.conds")

    class _COND:
        def __init__(self, cond):
            self.cond = cond
        def can_concat(self, other):
            return True

    conds.CONDRegular = type("CONDRegular", (_COND,), {})
    conds.CONDList = type("CONDList", (_COND,), {})
    conds.CONDCrossAttn = type("CONDCrossAttn", (_COND,), {})
    conds.CONDConstant = type("CONDConstant", (_COND,), {})

    class _ModelPatcher:
        def __init__(self, model=None, load_device="cpu", offload_device="cpu", size=0, weight_inplace_update=False):
            self.model = model
            self.load_device = load_device
            self.offload_device = offload_device
            self.size = size
            self.model_options = {"transformer_options": {}}
            self.attachments = {}
            self.callbacks = {}
            self.wrappers = {}

        def clone(self):
            return _ModelPatcher(self.model, self.load_device, self.offload_device, self.size)

        def add_wrapper_with_key(self, wrapper_type, key, fn):
            self.wrappers.setdefault(wrapper_type, {})[key] = fn

        def add_callback_with_key(self, callback_type, key, fn):
            self.callbacks.setdefault(callback_type, {})[key] = fn

        def model_size(self):
            return int(self.size or 0)

        def loaded_size(self):
            return 0

        def memory_required(self, *a, **kw):
            return 0

        def partially_unload(self, *a, **kw):
            return 0

        def detach(self, unpatch_all=True):
            return self.model

    mp = types.ModuleType("comfy.model_patcher")
    mp.ModelPatcher = _ModelPatcher

    nt = types.ModuleType("comfy.nested_tensor")
    nt.NestedTensor = type("NestedTensor", (), {"__init__": lambda self, tensors: setattr(self, "tensors", tensors)})

    pe = types.ModuleType("comfy.patcher_extension")
    pe.WrappersMP = types.SimpleNamespace(
        OUTER_SAMPLE="outer_sample",
        APPLY_MODEL="apply_model",
        DIFFUSION_MODEL="diffusion_model",
        CALC_COND_BATCH="calc_cond_batch",
    )
    pe.CallbacksMP = types.SimpleNamespace(
        ON_CLEANUP="on_cleanup",
        ON_DETACH="on_detach",
        ON_PRE_RUN="on_pre_run",
        ON_LOAD="on_load",
    )

    sd = types.ModuleType("comfy.sd")
    sd.VAE = type("VAE", (), {"encode": lambda self, x: x, "encode_tiled": lambda self, x, **kw: x})
    sd.CLIP = type("CLIP", (), {})
    sd.CLIPType = types.SimpleNamespace(
        STABLE_DIFFUSION="stable_diffusion",
        STABLE_CASCADE="stable_cascade",
        SD3="sd3",
        FLUX="flux",
        FLUX2="flux2",
        WAN="wan",
        LTXV="ltxv",
        QWEN_IMAGE="qwen_image",
        LUMINA2="lumina2",
        HUNYUAN_VIDEO="hunyuan_video",
        CHROMA="chroma",
    )

    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = type("ProgressBar", (), {"__init__": lambda self, total=1: None, "update": lambda self, n=1: None})
    utils.load_torch_file = lambda *a, **kw: {}

    samplers = types.ModuleType("comfy.samplers")
    samplers.KSAMPLER_NAMES = ["euler", "dpmpp_2m", "lcm", "res_multistep"]
    samplers.SCHEDULER_NAMES = ["normal", "simple", "sgm_uniform", "beta"]

    fp = types.ModuleType("folder_paths")
    fp.folder_names_and_paths = {}
    fp.get_filename_list = lambda folder: []
    fp.get_full_path = lambda folder, name: name
    fp.get_full_path_or_raise = lambda folder, name: name
    fp.get_folder_paths = lambda folder: []
    fp.models_dir = "/stub/ComfyUI/models"

    nodes_mod = types.ModuleType("nodes")
    nodes_mod.LatentUpscaleBy = type(
        "LatentUpscaleBy",
        (),
        {"upscale_methods": ["nearest-exact", "bilinear", "area", "bicubic", "bislerp"]},
    )

    comfy_pkg.model_management = mm
    comfy_pkg.model_base = mb
    comfy_pkg.supported_models_base = sm_base
    comfy_pkg.supported_models = sm_mod
    comfy_pkg.latent_formats = lf
    comfy_pkg.model_sampling = ms
    comfy_pkg.ldm = ldm_pkg
    comfy_pkg.conds = conds
    comfy_pkg.model_patcher = mp
    comfy_pkg.nested_tensor = nt
    comfy_pkg.patcher_extension = pe
    comfy_pkg.sd = sd
    comfy_pkg.utils = utils
    comfy_pkg.samplers = samplers

    return {
        "comfy": comfy_pkg,
        "comfy.model_management": mm,
        "comfy.model_base": mb,
        "comfy.supported_models_base": sm_base,
        "comfy.supported_models": sm_mod,
        "comfy.latent_formats": lf,
        "comfy.model_sampling": ms,
        "comfy.ldm": ldm_pkg,
        "comfy.ldm.lightricks": ldm_ltx,
        "comfy.ldm.lightricks.av_io": ldm_ltx_av,
        "comfy.ldm.modules": ldm_mod,
        "comfy.ldm.modules.attention": ldm_attn,
        "comfy.ldm.minimax": ldm_mm,
        "comfy.ldm.minimax.minimax_h3": ldm_mm_h3,
        "comfy.ldm.minimax.model": ldm_mm_model,
        "comfy.memory_management": mem_mgmt,
        "comfy.k_diffusion": kdiff_pkg,
        "comfy.k_diffusion.sampling": kdiff_samp,
        "comfy_api": comfy_api_pkg,
        "comfy_api.latest": comfy_api_latest,
        "comfy_extras": comfy_extras_pkg,
        "comfy_extras.nodes_minimax_h3": ce_h3,
        "comfy.conds": conds,
        "comfy.model_patcher": mp,
        "comfy.nested_tensor": nt,
        "comfy.patcher_extension": pe,
        "comfy.sd": sd,
        "comfy.utils": utils,
        "comfy.samplers": samplers,
        "folder_paths": fp,
        "nodes": nodes_mod,
    }


@contextlib.contextmanager
def install_comfy_stubs() -> Iterator[dict[str, types.ModuleType]]:
    """Temporarily install minimal ComfyUI stubs in `sys.modules` when real ComfyUI is absent."""
    stubs = _build_comfy_stub_modules()
    saved: dict[str, Any] = {}
    inserted: list[str] = []
    for name, mod in stubs.items():
        if name in sys.modules:
            saved[name] = sys.modules[name]
        else:
            sys.modules[name] = mod
            inserted.append(name)
    try:
        yield stubs
    finally:
        for name in inserted:
            sys.modules.pop(name, None)
        for name, old in saved.items():
            sys.modules[name] = old
