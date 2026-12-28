"""Track 10A-4 (v0.0.31 RC11) unit & compiled-mutation tests for ComfyUI silicon perf and soft/hard unload separation."""
from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import textwrap
import threading
import time
import tracemalloc
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_module(rel_path: str, mod_name: str):
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_pkg_submod(dotted: str):
    _load_plugin_pkg()
    return importlib.import_module(f"qf_t10a_pkg.{dotted}")


def _load_plugin_pkg():
    pkg_name = "qf_t10a_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    init_path = _REPO_ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(init_path),
        submodule_search_locations=[str(_REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
    *,
    pad_gaps: dict[str, int] | None = None,
) -> int:
    pad_gaps = pad_gaps or {}
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = bytearray()
    for name, (dt_str, shape, raw) in tensors.items():
        gap = int(pad_gaps.get(name, 0))
        if gap > 0:
            blob.extend(b"\xaa" * gap)
        lo = len(blob)
        blob.extend(raw)
        hi = len(blob)
        header[name] = {"dtype": dt_str, "shape": shape, "data_offsets": [lo, hi]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(blob)
    return 8 + len(hdr_bytes)


def _reference_bt709_nv12(frames: torch.Tensor, *, pad_h: int = 0, pad_w: int = 0) -> np.ndarray:
    rgb = frames[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
    if frames.dtype == torch.uint8:
        rgb = rgb / 255.0
    else:
        rgb = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if pad_h:
        rgb = np.concatenate([rgb, rgb[:, -1:, :, :]], axis=1)
    if pad_w:
        rgb = np.concatenate([rgb, rgb[:, :, -1:, :]], axis=2)
    n, h, w, _ = rgb.shape
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y_lin = 0.2126 * r + 0.7152 * g + 0.0722 * b
    y = np.clip(np.rint(16.0 + 219.0 * y_lin), 16, 235).astype(np.uint8)
    y2 = y_lin.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    b2 = b.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    r2 = r.reshape(n, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    cb = (b2 - y2) / (2.0 * (1.0 - 0.0722))
    cr = (r2 - y2) / (2.0 * (1.0 - 0.2126))
    u = np.clip(np.rint(128.0 + 224.0 * cb), 16, 240).astype(np.uint8)
    v = np.clip(np.rint(128.0 + 224.0 * cr), 16, 240).astype(np.uint8)
    uv = np.stack([u, v], axis=-1).reshape(n, h // 2, w)
    return np.concatenate([y, uv], axis=1)


def _make_fake_cuda_mod(events_log: list[str] | None = None):
    class _FakeEvent:
        def __init__(self):
            self.recorded = False

        def record(self, _stream=None):
            self.recorded = True

        def synchronize(self):
            if events_log is not None:
                events_log.append("ev_sync")

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device
            self.sync_calls = 0

        def wait_event(self, _ev):
            return None

        def synchronize(self):
            self.sync_calls += 1
            if events_log is not None:
                events_log.append("stream_sync")

    created_streams: list[_FakeStream] = []

    def _new_stream(device=None):
        s = _FakeStream(device=device)
        created_streams.append(s)
        return s

    cur = _FakeStream(device="cuda:0")
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        Stream=_new_stream,
        Event=_FakeEvent,
        current_stream=lambda device=None: cur,
        stream=lambda _s: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )
    return fake_cuda, created_streams


# ---------------------------------------------------------------------------
# #29: h3_image_vae native dtype log, output_dtype, uint8 tiled/non-direct, soft vs hard unload
# ---------------------------------------------------------------------------
def test_h3_vae_native_dtype_log_output_dtype_and_soft_vs_hard_unload():
    h3i = _import_pkg_submod("qf_internal.vae.h3_image_vae")
    unode = _import_pkg_submod("qf_internal.nodes.unload_node")
    up_pool = _import_pkg_submod("qf_internal.vsr._upscaler_pool")
    cr = _import_pkg_submod("qf_internal.runtime_policy.cache_registry")
    qfe = h3i.qfe
    u64_max = int(qfe.QF_UINT64_MAX)

    # 1) resolve_compute_dtype("auto") remains unchanged (torch.float16 on CUDA)
    assert h3i.resolve_compute_dtype("auto", torch.device("cuda", 0)) == torch.float16

    # 2) _describe_native_vae_compute_dtype reflects actual native backend dtype
    native_m = SimpleNamespace(_qf_is_native_vae=True)
    py_m = SimpleNamespace(_qf_is_native_vae=False)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
    ):
        assert h3i._describe_native_vae_compute_dtype(native_m, torch.device("cuda", 0), torch.float16, "auto") == "bf16"
        assert h3i._describe_native_vae_compute_dtype(py_m, torch.device("cuda", 0), torch.float16, "auto") == "n/a"
        assert h3i._describe_native_vae_compute_dtype(native_m, torch.device("cuda", 0), torch.float16, "fp16") == "fp16"
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
    ):
        assert h3i._describe_native_vae_compute_dtype(native_m, torch.device("cuda", 0), torch.float16, "auto") == "fp16"

    fake_spec = SimpleNamespace(arch="vit3d", num_layers=36, quant="int4")

    def fake_cls(m, device, vae_dtype):
        del device, vae_dtype
        return SimpleNamespace(first_stage_model=m)

    with (
        mock.patch.object(h3i, "load_h3_vae_model", return_value=(native_m, torch.device("cuda", 0), torch.float16, fake_spec)),
        mock.patch.object(h3i, "_get_comfy_vae_classes", return_value=(None, fake_cls)),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
        mock.patch.object(h3i._log, "info") as info_spy,
    ):
        h3i.load_h3_comfy_vae("fake.st", device=torch.device("cuda", 0), dtype="auto")
        logged_msg = info_spy.call_args.args[0] % info_spy.call_args.args[1:]
        assert "native_dtype=bf16" in logged_msg
        assert "py_dtype=torch.float16" in logged_msg

    # 3) _resolve_vae_output_dtype: defaults, vae_options > env, invalid fail-closed
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("QF_VAE_OUTPUT_DTYPE", None)
        assert h3i._resolve_vae_output_dtype(None, torch.float32) == torch.float32
        assert h3i._resolve_vae_output_dtype({"output_dtype": "fp16"}, torch.float32) == torch.float16
        assert h3i._resolve_vae_output_dtype({"output_dtype": "uint8"}, torch.float32) == torch.uint8
        assert h3i._resolve_vae_output_dtype({"output_dtype": "fp32"}, torch.float16) == torch.float32
        assert h3i._resolve_vae_output_dtype({"output_dtype": torch.uint8}, torch.float32) == torch.uint8
    with mock.patch.dict(os.environ, {"QF_VAE_OUTPUT_DTYPE": "uint8"}, clear=False):
        assert h3i._resolve_vae_output_dtype(None, torch.float32) == torch.uint8
        assert h3i._resolve_vae_output_dtype({"output_dtype": "fp16"}, torch.float32) == torch.float16
    for bad in ("int32", "bf16", "bfloat16", "", 123, True):
        with pytest.raises(ValueError, match="output_dtype"):
            h3i._resolve_vae_output_dtype({"output_dtype": bad}, torch.float32)
    with mock.patch.dict(os.environ, {"QF_VAE_OUTPUT_DTYPE": "int32"}, clear=False):
        with pytest.raises(ValueError, match="output_dtype"):
            h3i._resolve_vae_output_dtype(None, torch.float32)

    # 3b) Shared _convert_vae_output_tensor + _decode_tiled_owned + decode_tiled + direct_write=False uint8 parity
    ramp = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float32)
    expected_u8 = torch.tensor([0, 64, 128, 191, 255], dtype=torch.uint8)
    assert torch.equal(h3i._convert_vae_output_tensor(ramp, torch.device("cpu"), torch.uint8), expected_u8)

    # Direct test of _QuantFuncNativeVaeModel.decode_tiled forwarding output_dtype & _decode_native non-direct uint8
    seen_decode_params: list[object] = []

    class _FakeNativeQf:
        def decode(self, params):
            seen_decode_params.append(params)
            arr = torch.ctypeslib.as_tensor if hasattr(torch, "ctypeslib") else None
            del arr
            buf = (ctypes.c_float * (params.pixels_out_capacity // 4)).from_address(params.pixels_out)
            vals = [0.0, 0.25, 0.5, 0.75, 1.0]
            for i in range(len(buf)):
                buf[i] = vals[i % len(vals)]

    nm = h3i._QuantFuncNativeVaeModel.__new__(h3i._QuantFuncNativeVaeModel)
    torch.nn.Module.__init__(nm)
    nm.arch = "vit3d"
    nm.sealed_arch_hint = None
    nm.tile_size = 256
    nm.vae_ratio = 8
    nm.vae_ratio_t = 4
    nm.time_block = 5
    nm.latent_channels = 4
    nm.out_channels = 3
    nm.compute_dtype = torch.float32
    nm._qf = _FakeNativeQf()
    nm._validate_latent_z = lambda _z: None
    nm._validate_output_buffer = lambda *_a: None
    nm._reclaim_vram_for_op = lambda *_a, **_kw: None
    nm._ensure_native_handle_or_fallback = lambda _d: True
    nm._pin_device_id = lambda _p: 0
    nm._stage_keep_objects = lambda: ()
    nm.decode_output_shape = lambda _s, layout_bthwc=False: (1, 1, 1, 5, 3) if layout_bthwc else (1, 3, 1, 1, 5)

    z = torch.zeros((1, 4, 1, 2, 2), dtype=torch.float32)
    # Force direct_write=False via non-contiguous output_buffer view
    backing = torch.zeros((1, 3, 1, 1, 10), dtype=torch.uint8)
    nc_out = backing[..., ::2]
    assert not nc_out.is_contiguous()
    res_nc = nm.decode_tiled(z, output_buffer=nc_out, output_dtype=torch.uint8)
    assert res_nc.dtype == torch.uint8
    assert seen_decode_params[-1].out_dtype == qfe.QF_DTYPE_FP32
    assert torch.equal(res_nc.reshape(-1)[:5], expected_u8)

    # Direct write uint8 checks QF_VAE_COLOR_RGB_U8 CAPI param
    res_dir = nm.decode_tiled(z, output_dtype=torch.uint8)
    assert res_dir.dtype == torch.uint8
    assert seen_decode_params[-1].color_space == qfe._QF_VAE_COLOR_RGB_U8
    assert seen_decode_params[-1].out_dtype == qfe.QF_DTYPE_UINT8

    # Python fallback path of decode_tiled with output_dtype=torch.uint8
    nm._ensure_native_handle_or_fallback = lambda _d: False
    nm._python_fallback = SimpleNamespace(
        parameters=lambda: iter(()),
        buffers=lambda: iter(()),
        decode_tiled=lambda *_a, **_kw: ramp.view(1, 1, 1, 1, 5).expand(1, 3, 1, 1, 5).clone(),
    )
    res_fb = nm.decode_tiled(z, output_dtype=torch.uint8)
    assert res_fb.dtype == torch.uint8 and torch.equal(res_fb[0, 0, 0, 0], expected_u8)

    # _decode_tiled_owned forwards output_dtype=target_dt on native model and converts fallback cleanly
    fake_comfy_pkg = types.ModuleType("comfy")
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mp = types.ModuleType("comfy.model_patcher")
    fake_mp.ModelPatcher = object
    fake_sd = types.ModuleType("comfy.sd")
    fake_sd.VAE = object
    fake_ldm = types.ModuleType("comfy.ldm")
    fake_mmx = types.ModuleType("comfy.ldm.minimax")
    fake_mmx_vae = types.ModuleType("comfy.ldm.minimax.vae")
    fake_mmx_vae.MiniMaxH3VideoVAE = object
    saved_cls_cache = h3i._h3a._COMFY_CLASSES_CACHE
    try:
        h3i._h3a._COMFY_CLASSES_CACHE = None
        with mock.patch.dict(
            sys.modules,
            {
                "comfy": fake_comfy_pkg,
                "comfy.model_management": fake_mm,
                "comfy.model_patcher": fake_mp,
                "comfy.sd": fake_sd,
                "comfy.ldm": fake_ldm,
                "comfy.ldm.minimax": fake_mmx,
                "comfy.ldm.minimax.vae": fake_mmx_vae,
            },
        ):
            _, comfy_vae_cls = h3i._get_comfy_vae_classes()
    finally:
        h3i._h3a._COMFY_CLASSES_CACHE = saved_cls_cache
    seen_tiled_kw: list[dict] = []
    wrap_vae = comfy_vae_cls.__new__(comfy_vae_cls)
    wrap_vae.device = torch.device("cpu")
    wrap_vae.output_device = torch.device("cpu")
    wrap_vae.vae_dtype = torch.float32
    wrap_vae.vae_output_dtype = lambda: torch.float32
    wrap_vae.process_output = lambda x: x
    wrap_vae.first_stage_model = SimpleNamespace(
        _qf_is_native_vae=True,
        decode_tiled=lambda _s, **kw: (seen_tiled_kw.append(dict(kw)), ramp.clone())[1],
    )
    out_owned = wrap_vae._decode_tiled_owned(z, vae_options={"output_dtype": "uint8"})
    assert seen_tiled_kw[-1]["output_dtype"] == torch.uint8
    assert out_owned.dtype == torch.uint8 and torch.equal(out_owned, expected_u8)

    # 4) Single-source is_hard_release_all_active() + soft vs hard unload matrix
    assert not unode.is_hard_release_all_active()
    assert not h3i._is_hard_release_all_active()
    assert not up_pool._is_hard_release_all_active()
    with unode._hard_release_all_scope():
        assert unode.is_hard_release_all_active()
        assert h3i._is_hard_release_all_active()
        assert up_pool._is_hard_release_all_active()
    tok = qfe._enter_unload_all_models()
    try:
        assert unode.is_hard_release_all_active()
        assert h3i._is_hard_release_all_active()
        assert up_pool._is_hard_release_all_active()
    finally:
        qfe._exit_unload_all_models(tok)

    vae_calls: list[int] = []
    fake_vh = SimpleNamespace(
        lib=object(),
        vae=ctypes.c_void_p(0x1001),
        _is_audio=False,
        unload_vram=lambda req: (vae_calls.append(int(req)), 1024)[1],
    )
    saved_cache = dict(h3i._h3a._VAE_CACHE)
    try:
        h3i._h3a._VAE_CACHE.clear()
        h3i._h3a._VAE_CACHE[("k1",)] = fake_vh
        h3i._h3_vae_offload_vram(
            cr.UnloadContext(mode="offload_to_ram", device_id=0, active_ids=frozenset(), active_idents=frozenset())
        )
        with unode._hard_release_all_scope():
            h3i._h3_vae_offload_vram(
                cr.UnloadContext(mode="offload_to_ram", device_id=0, active_ids=frozenset(), active_idents=frozenset())
            )
        h3i._h3_vae_offload_vram(
            cr.UnloadContext(mode="release_all", device_id=0, active_ids=frozenset(), active_idents=frozenset())
        )
        assert vae_calls == [0, u64_max, u64_max]
    finally:
        h3i._h3a._VAE_CACHE.clear()
        h3i._h3a._VAE_CACHE.update(saved_cache)

    # Upscaler pool: soft (0), in_unload_all_models (MAX), busy lock skipped, OOM invalidates entry
    up_reqs: list[int] = []
    fake_up_lib = SimpleNamespace(
        qf_upscaler_unload_vram=lambda _h, req, out_freed: (
            up_reqs.append(int(req.value)),
            setattr(out_freed._obj, "value", 2048),
            0,
        )[2]
    )
    pool = up_pool.NativeUpscalerPool(
        name="test_pool",
        max_entries=lambda: 4,
        device_id_from_key=lambda k: k[0],
        isolate_by_auth=False,
    )
    entry = up_pool.NativeUpscalerEntry((0, "m"), fake_up_lib, ctypes.c_void_p(0x2002))
    pool.entries[(0, "m")] = entry
    assert pool.unload_vram(device_id=0) == 2048
    tok = qfe._enter_unload_all_models()
    try:
        assert pool.unload_vram(device_id=0) == 2048
    finally:
        qfe._exit_unload_all_models(tok)
    assert up_reqs == [0, u64_max]

    # Busy lock skipped cleanly
    entry.lock.acquire()
    try:
        assert pool.unload_vram(device_id=0) == 0
    finally:
        entry.lock.release()

    # QF_ERR_OOM invalidates cached entry
    oom_lib = SimpleNamespace(qf_upscaler_unload_vram=lambda *_a: int(up_pool._qfc.QF_ERR_OOM))
    oom_entry = up_pool.NativeUpscalerEntry((0, "oom"), oom_lib, ctypes.c_void_p(0x2009))
    pool.entries = pool.entries.__class__([((0, "oom"), oom_entry)])
    assert pool.unload_vram(device_id=0) == 0
    assert (0, "oom") not in pool.entries

    # Real compiled mutation on NativeUpscalerPool.unload_vram: forcing u64_max kills soft-offload assertion
    up_src = textwrap.dedent(inspect.getsource(up_pool.NativeUpscalerPool.unload_vram))
    anchor_up = "req_bytes = u64_max if _is_hard_release_all_active() else 0"
    assert anchor_up in up_src
    ns_up = dict(up_pool.NativeUpscalerPool.unload_vram.__globals__)
    exec(compile(up_src.replace(anchor_up, "req_bytes = u64_max", 1), "<mutated:up_unload>", "exec"), ns_up)
    pool.entries[(0, "m")] = entry
    up_reqs.clear()
    ns_up["unload_vram"](pool, device_id=0)
    with pytest.raises(AssertionError):
        assert up_reqs == [0]

    # unload_node._is_reloadable_vae_or_upscaler positive & negative matrix + _torch_model_size()>0 branch
    assert unode._is_reloadable_vae_or_upscaler(SimpleNamespace(_qf_is_vae_patcher=True), None) is True
    assert unode._is_reloadable_vae_or_upscaler(None, SimpleNamespace(vae=1)) is True
    assert unode._is_reloadable_vae_or_upscaler(None, SimpleNamespace(_is_audio=True)) is True
    assert unode._is_reloadable_vae_or_upscaler(None, SimpleNamespace(upscaler=1)) is True
    assert unode._is_reloadable_vae_or_upscaler(None, SimpleNamespace(vae=1, xfm=1)) is False
    assert unode._is_reloadable_vae_or_upscaler(None, SimpleNamespace(xfm=1)) is False
    assert unode._is_reloadable_vae_or_upscaler(None, None) is False

    torch_pu_calls: list[float] = []
    vae_t_eng = SimpleNamespace(vae=ctypes.c_void_p(0x4100), _is_audio=False, resident_vram_bytes=lambda: 1024, unload_vram=lambda r: 1024)
    vae_t_patcher = SimpleNamespace(
        model=SimpleNamespace(_qf=vae_t_eng, _qf_is_native_vae=True),
        _engine=lambda: vae_t_eng,
        _torch_model_size=lambda: 128,
        offload_device=torch.device("cpu"),
        partially_unload=lambda _d, mem: (torch_pu_calls.append(mem), 128)[1],
    )
    unode._offload_patcher_to_ram(vae_t_patcher, mm=None)
    assert torch_pu_calls == [float("inf")]

    dit_calls: list[int] = []
    vae_p_calls: list[int] = []
    dit_eng = SimpleNamespace(xfm=ctypes.c_void_p(0x3003), resident_vram_bytes=lambda: 4096, unload_vram=lambda r: (dit_calls.append(int(r)), 4096)[1])
    vae_eng = SimpleNamespace(vae=ctypes.c_void_p(0x4004), _is_audio=False, resident_vram_bytes=lambda: 4096, unload_vram=lambda r: (vae_p_calls.append(int(r)), 4096)[1])
    unode._offload_patcher_to_ram(SimpleNamespace(model=SimpleNamespace(_qf=dit_eng), _engine=lambda: dit_eng), mm=None)
    unode._offload_patcher_to_ram(
        SimpleNamespace(
            model=SimpleNamespace(_qf=vae_eng, _qf_is_native_vae=True),
            _engine=lambda: vae_eng,
            offload_device=torch.device("cpu"),
            partially_unload=lambda *_a: (_ for _ in ()).throw(AssertionError("reloadable 0-torch VAE should call unload_vram(0)")),
        ),
        mm=None,
    )
    assert dit_calls == [u64_max] and vae_p_calls == [0]


# ---------------------------------------------------------------------------
# #30: qf_image_cas pinned 2-slot + zero double-sharpening + uint8 guard + progressive sampler P4b
# ---------------------------------------------------------------------------
def test_cas_pinned_2slot_double_sharpen_guard_uint8_and_progressive_sampler_p4b():
    cas = _load_module("qf_image_cas.py", "qf_t10a_cas")
    prog = _load_module("qf_h3_progressive_sampler.py", "qf_t10a_prog")
    assert cas._CAS_CPU_STAGE_MAX_BYTES == 128 * 1024 * 1024

    # 1) _allocate_cas_pinned_slots caps TOTAL pinned RAM (4 buffers) <= 128 MiB
    orig_empty = torch.empty

    def _cpu_empty_no_pin(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    with mock.patch.object(torch, "empty", side_effect=_cpu_empty_no_pin):
        slots, eff = cas._allocate_cas_pinned_slots(16, 768, 1280, torch.float32, torch)
        assert slots is not None and eff >= 1
        total_bytes = sum(a.nbytes + b.nbytes for a, b in slots)
        assert total_bytes <= cas._CAS_CPU_STAGE_MAX_BYTES
        # Single 4K FP32 frame x 4 buffers (~398 MiB) exceeds 128 MiB -> returns (None, 0)
        slots_4k, eff_4k = cas._allocate_cas_pinned_slots(4, 2160, 3840, torch.float32, torch)
        assert slots_4k is None and eff_4k == 0

    # 2) Mocked CUDA normal run + mid-stream chunk-2 OOM fallback -> ZERO double-sharpening!
    rng = torch.Generator().manual_seed(7)
    imgs = torch.rand((6, 16, 16, 3), generator=rng, dtype=torch.float32)
    ref_out = cas.apply_image_cas(imgs.clone(), strength=0.35, chunk_frames=2, in_place=False)

    fake_cuda, _streams = _make_fake_cuda_mod()
    orig_to = torch.Tensor.to
    orig_cas_chunk = cas._cas_chunk

    def _fake_to(self_t, *args, **kwargs):
        if "device" in kwargs and getattr(kwargs["device"], "type", None) == "cuda":
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return orig_to(self_t, *args, **kwargs)

    def _cpu_cas_chunk(chunk, s, _comp, _orig_d, orig_dt, torch_m, F_m, dst=None):
        return orig_cas_chunk(chunk, s, torch.device("cpu"), torch.device("cpu"), orig_dt, torch_m, F_m, dst=dst)

    # Normal pinned 2-slot execution
    rec_stream_calls = [0]
    out_norm = imgs.clone()
    with (
        mock.patch.object(torch, "cuda", fake_cuda),
        mock.patch.object(torch, "empty", side_effect=_cpu_empty_no_pin),
        mock.patch.object(torch.Tensor, "to", _fake_to),
        mock.patch.object(torch.Tensor, "record_stream", lambda _self, _s: rec_stream_calls.__setitem__(0, rec_stream_calls[0] + 1)),
        mock.patch.object(cas, "_cas_chunk", side_effect=_cpu_cas_chunk),
    ):
        flushed, done, flushed_fin, pinned_oom = cas._run_cas_pinned_2slot(imgs, out_norm, 0.35, 2, torch.device("cuda", 0), torch.float32, torch, torch.nn.functional)
    assert done is True and flushed == 6 and flushed_fin is None and pinned_oom is False and rec_stream_calls[0] == 6
    assert float((out_norm - ref_out).abs().max().item()) == 0.0

    # Case B: finite prefix [0:2] flushed; unflushed chunk 2 taints gpu_all_finite then raises OOM.
    # Fallback discards unflushed taint and resumes at 2 with zero double-sharpening (max_diff == 0.0).
    chunk_calls = [0]

    def _oom_chunk2(chunk, s, _comp, _orig_d, orig_dt, torch_m, F_m, dst=None):
        idx = chunk_calls[0]
        chunk_calls[0] += 1
        if idx == 2 and dst is None:
            cas._CAS_DEFERRED_FINITE.gpu_all_finite = torch.tensor(False)
            raise RuntimeError("CUDA out of memory")
        fin_val = torch.isfinite(chunk).all()
        prev_f = getattr(cas._CAS_DEFERRED_FINITE, "gpu_all_finite", None)
        cas._CAS_DEFERRED_FINITE.gpu_all_finite = fin_val if prev_f is None else (prev_f & fin_val)
        safe_c = torch.nan_to_num(chunk, nan=0.0, posinf=1.0, neginf=0.0)
        return orig_cas_chunk(safe_c, s, torch.device("cpu"), torch.device("cpu"), orig_dt, torch_m, F_m, dst=dst)

    in_oom = imgs.clone()
    with (
        mock.patch.object(torch, "cuda", fake_cuda),
        mock.patch.object(torch, "empty", side_effect=_cpu_empty_no_pin),
        mock.patch.object(torch.Tensor, "to", _fake_to),
        mock.patch.object(torch.Tensor, "record_stream", lambda _self, _s: None),
        mock.patch.object(cas, "_resolve_cas_compute_device", return_value=torch.device("cuda", 0)),
        mock.patch.object(cas, "_cas_chunk", side_effect=_oom_chunk2),
    ):
        out_oom = cas.apply_image_cas(in_oom, strength=0.35, chunk_frames=2, in_place=True)
    # Exact single-pass parity proves [0:2] was NOT sharpened twice AND unflushed taint was discarded!
    assert float((out_oom - ref_out).abs().max().item()) == 0.0
    assert getattr(cas._CAS_DEFERRED_FINITE, "gpu_all_finite", None) is None

    # Case A: flushed chunk 0 contains NaN or +Inf, chunk 2 later throws OOM -> MUST still raise ValueError!
    for bad_val in (float("nan"), float("inf")):
        bad_prefix = imgs.clone()
        bad_prefix[0, 1, 2, 1] = bad_val
        chunk_calls[0] = 0
        with (
            mock.patch.object(torch, "cuda", fake_cuda),
            mock.patch.object(torch, "empty", side_effect=_cpu_empty_no_pin),
            mock.patch.object(torch.Tensor, "to", _fake_to),
            mock.patch.object(torch.Tensor, "record_stream", lambda _self, _s: None),
            mock.patch.object(cas, "_resolve_cas_compute_device", return_value=torch.device("cuda", 0)),
            mock.patch.object(cas, "_cas_chunk", side_effect=_oom_chunk2),
        ):
            with pytest.raises(ValueError, match="NaN or Inf"):
                cas.apply_image_cas(bad_prefix, strength=0.35, chunk_frames=2, in_place=True)

    # Real compiled mutation: reverting `start = flushed_up_to` -> `start = 0` double-sharpens [0:2] -> RED!
    app_src = textwrap.dedent(inspect.getsource(cas.apply_image_cas))
    anchor_s = "                start = flushed_up_to"
    assert anchor_s in app_src
    ns_mut = dict(cas.apply_image_cas.__globals__)
    ns_mut["_resolve_cas_compute_device"] = lambda _i: torch.device("cuda", 0)
    ns_mut["_cas_chunk"] = _oom_chunk2
    exec(compile(app_src.replace(anchor_s, "                start = 0", 1), "<mutated:cas_double>", "exec"), ns_mut)
    chunk_calls[0] = 0
    in_mut = imgs.clone()
    with (
        mock.patch.object(torch, "cuda", fake_cuda),
        mock.patch.object(torch, "empty", side_effect=_cpu_empty_no_pin),
        mock.patch.object(torch.Tensor, "to", _fake_to),
        mock.patch.object(torch.Tensor, "record_stream", lambda _self, _s: None),
        mock.patch.object(cas, "_cas_chunk", side_effect=_oom_chunk2),
    ):
        out_mut = ns_mut["apply_image_cas"](in_mut, strength=0.35, chunk_frames=2, in_place=True)
    with pytest.raises(AssertionError):
        assert float((out_mut[:2] - ref_out[:2]).abs().max().item()) == 0.0

    # 3) untyped_storage weakref ring: view-safe, NestedTensor, GC cleanup, bounded 32
    with cas._NEURAL_UPSCALED_STORAGE_LOCK:
        cas._NEURAL_UPSCALED_STORAGE_RING.clear()
    base = torch.zeros((4, 8), dtype=torch.float32)
    view = base[1:3, 2:6]
    assert cas.mark_neural_upscaled_tensor(view) == 1
    del view
    gc.collect()
    assert cas.is_neural_upscaled_samples({"samples": base}) is True
    assert cas.is_neural_upscaled_samples({"samples": base, "qf_neural_upscaled": False}) is False
    nested = SimpleNamespace(is_nested=True, unbind=lambda b=base: (b, torch.zeros((2,))))
    assert cas.is_neural_upscaled_samples({"samples": nested}) is True
    del nested, base
    gc.collect()
    with cas._NEURAL_UPSCALED_STORAGE_LOCK:
        assert len(cas._NEURAL_UPSCALED_STORAGE_RING) == 0

    holders = [torch.zeros((2,), dtype=torch.float32) for _ in range(40)]
    for t in holders:
        cas.mark_neural_upscaled_tensor(t)
    with cas._NEURAL_UPSCALED_STORAGE_LOCK:
        assert len(cas._NEURAL_UPSCALED_STORAGE_RING) == 32
    assert cas.is_neural_upscaled_samples({"samples": holders[0]}) is False
    assert cas.is_neural_upscaled_samples({"samples": holders[-1]}) is True

    # 4) M14 + uint8 fail-closed on explicit non-zero QUANTFUNC_H3_CAS_STRENGTH + [qf_vae_tail] log
    nan_img = torch.zeros((2, 4, 4, 3), dtype=torch.float32)
    nan_img[1, 2, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        cas.apply_image_cas(nan_img, strength=0.0)

    u8_img = torch.zeros((2, 8, 8, 3), dtype=torch.uint8)
    with mock.patch.object(cas, "_is_minimax_h3_video_vae", return_value=True):
        wrapped_u8 = cas._wrap_vae_decode(lambda _self, _vae, _s: (u8_img,))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QUANTFUNC_H3_CAS_STRENGTH", None)
            assert wrapped_u8(object(), object(), {"samples": None})[0] is u8_img
        with mock.patch.dict(os.environ, {"QUANTFUNC_H3_CAS_STRENGTH": "0.0"}, clear=False):
            assert wrapped_u8(object(), object(), {"samples": None})[0] is u8_img
        with mock.patch.dict(os.environ, {"QUANTFUNC_H3_CAS_STRENGTH": "0.5"}, clear=False):
            with pytest.raises(ValueError, match="floating-point"):
                wrapped_u8(object(), object(), {"samples": None})

    edge_img = torch.rand((2, 8, 8, 3), dtype=torch.float32)
    with (
        mock.patch.object(cas, "_is_minimax_h3_video_vae", return_value=True),
        mock.patch.object(cas._log, "info") as tail_log_spy,
    ):
        wrapped_f = cas._wrap_vae_decode(lambda _self, _vae, _s: (edge_img,))
        (out_img,) = wrapped_f(object(), object(), {"samples": torch.zeros((1, 4, 2, 4, 4)), "qf_neural_upscaled": True})
        assert out_img is edge_img
        tail_msg = tail_log_spy.call_args.args[0] % tail_log_spy.call_args.args[1:]
        assert "[qf_vae_tail]" in tail_msg and "decode=" in tail_msg and "cas=" in tail_msg

    # 5) _scoped_stage_sparse_offset positive/negative/bool/restore
    dummy_m = SimpleNamespace(_qf_sparse_step_offset=99)
    with prog._scoped_stage_sparse_offset(dummy_m, 2):
        assert dummy_m._qf_sparse_step_offset == 2
    assert dummy_m._qf_sparse_step_offset == 99
    dummy_new = SimpleNamespace()
    with prog._scoped_stage_sparse_offset(dummy_new, 3):
        assert dummy_new._qf_sparse_step_offset == 3
    assert not hasattr(dummy_new, "_qf_sparse_step_offset")
    with prog._scoped_stage_sparse_offset(dummy_new, 0):
        assert not hasattr(dummy_new, "_qf_sparse_step_offset")
    for bad_off in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError):
            with prog._scoped_stage_sparse_offset(dummy_new, bad_off):
                pass

    # 6) _upscale_video_x0 single-tensor compat + real guider_high.model_patcher + stale flag clearing
    x = torch.zeros((1, 4, 2, 4, 4), dtype=torch.float32)
    assert isinstance(prog._upscale_video_x0(x, 4, 4, upscale_method="bicubic", upscale_model="none", sharpness=1), torch.Tensor)
    fake_up = SimpleNamespace(
        resolve_latent_upscale_model_path=lambda _n, _fp: "/fake/up.st",
        upscale_video_latent=lambda _t, th, tw, *_a, **_k: torch.zeros((1, 4, 2, th, tw)),
        unload_native_upscaler_cache_vram=lambda: None,
    )
    with mock.patch.object(prog, "_import_qf_modules", return_value=(None, None, fake_up)):
        up_t, did_n = prog._upscale_video_x0_ex(x, 8, 8, upscale_method="bicubic", upscale_model="up.st", sharpness=1)
        assert up_t.shape == (1, 4, 2, 8, 8) and did_n is True

    seen_kp = []
    real_hp = SimpleNamespace(tag="high_patcher", model=SimpleNamespace(tag="mm_high_inner"))
    arg_m = SimpleNamespace(tag="arg_model")

    class _FakeGuider:
        def __init__(self, mp):
            self.model_patcher = mp

        def sample(self, _noise, lat, _samp, _sig, **kw):
            if kw.get("callback"):
                kw["callback"](0, lat, lat, 1)
            return lat

    fake_comfy = types.ModuleType("comfy")
    fake_sample = types.ModuleType("comfy.sample")
    fake_sample.prepare_noise = lambda t, _seed: torch.zeros_like(t)
    fake_sample.prepare_empty_noise = lambda t: torch.zeros_like(t)
    fake_samplers = types.ModuleType("comfy.samplers")
    fake_samplers.ksampler = lambda _name: SimpleNamespace(sample=lambda *a, **kw: None)
    fake_utils = types.ModuleType("comfy.utils")
    fake_utils.PROGRESS_BAR_ENABLED = False
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.intermediate_device = lambda: "cpu"

    node = prog.QuantFuncH3ProgressiveSampler()
    sigmas = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
    with (
        mock.patch.dict(
            sys.modules,
            {"comfy": fake_comfy, "comfy.sample": fake_sample, "comfy.samplers": fake_samplers, "comfy.utils": fake_utils, "comfy.model_management": fake_mm, "qf_image_cas": cas},
        ),
        mock.patch.object(prog, "_require_enhance_lib", return_value=object()),
        mock.patch.object(prog, "_resolve_audio_and_noise_scales", return_value=(1.0, 1.0)),
        mock.patch.object(prog, "_resolve_latent_format", return_value=None),
        mock.patch.object(prog, "_upscale_video_x0_ex", side_effect=lambda vid, th, tw, **kw: (seen_kp.append(kw.get("keep_patchers")), (torch.zeros((1, 4, 2, th, tw)), th != int(vid.shape[-2])))[1]),
        mock.patch.object(prog, "compute_progressive_handoff_native", side_effect=lambda video_x0_high, **_k: (video_x0_high, None)),
    ):
        out_s, out_ds = node.sample(
            model=arg_m, guider_low=_FakeGuider(arg_m), guider_high=_FakeGuider(real_hp),
            sigmas=sigmas, latent_low={"samples": x, "qf_neural_upscaled": True}, latent_high_template={"samples": x, "qf_neural_upscaled": True},
            noise_seed=1, split_step=1,
        )
        assert "qf_neural_upscaled" not in out_s and "qf_neural_upscaled" not in out_ds
        assert seen_kp[-1] == (real_hp,)
        out_b, out_db = node.sample(
            model=arg_m, guider_low=_FakeGuider(arg_m), guider_high=_FakeGuider(real_hp),
            sigmas=sigmas, latent_low={"samples": x, "qf_neural_upscaled": True}, latent_high_template={"samples": torch.zeros((1, 4, 2, 8, 8))},
            noise_seed=1, split_step=1,
        )
        assert out_b["qf_neural_upscaled"] is True and out_db["qf_neural_upscaled"] is True
        assert seen_kp[-1] == (real_hp,)


# ---------------------------------------------------------------------------
# #31 + M9: comfy_adapter owned spans, no 8 MiB retention, _read_small_aux_tensors, fast_disk guard
# ---------------------------------------------------------------------------
def test_deferred_vision_owned_spans_limits_no_pinning_and_fast_disk_guard():
    ca = _import_pkg_submod("qf_internal.clip.comfy_adapter")

    # Dead _read_single_st_tensor removed
    assert not hasattr(ca, "_read_single_st_tensor")

    # Coalesce rules
    spans = ca._coalesce_st_spans(
        [
            ("b", 10 * 1024 * 1024, 11 * 1024 * 1024),
            ("a", 0, 1024),
            ("c", 13 * 1024 * 1024, 14 * 1024 * 1024),
            ("huge", 20 * 1024 * 1024, 90 * 1024 * 1024),
        ]
    )
    assert [tuple(r[0] for r in sp[2]) for sp in spans] == [("a",), ("b", "c"), ("huge",)]

    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "clip_aux.safetensors"
        tiny_bytes = torch.arange(4, dtype=torch.float32).numpy().tobytes()  # 16 B
        big_bytes = bytes(8 * 1024 * 1024)
        data_start = _write_safetensors(
            st_path,
            {
                "vision_model.tiny.weight": ("F32", [4], tiny_bytes),
                "vision_model.big.weight": ("U8", [len(big_bytes)], big_bytes),
            },
        )
        file_sz = st_path.stat().st_size
        # Extract 16 B tensor from multi-tensor 8 MiB span -> MUST clone and release 8 MiB buffer!
        tracemalloc.start()
        try:
            with open(st_path, "rb") as fh:
                slist = ca._coalesce_st_spans(
                    [
                        ("vision_model.tiny.weight", 0, len(tiny_bytes)),
                        ("vision_model.big.weight", len(tiny_bytes), len(tiny_bytes) + len(big_bytes)),
                    ]
                )
                assert len(slist) == 1
                smap = ca._read_coalesced_st_spans(fh, data_start, slist, file_sz)
            t_tiny = ca._tensor_from_owned_span(smap["vision_model.tiny.weight"], {"dtype": "F32", "shape": [4]}, "tiny", torch)
            span_buf_ref = smap["vision_model.tiny.weight"][0]
            assert sys.getrefcount(span_buf_ref) >= 2
            del smap, span_buf_ref
            gc.collect()
            cur_mem, _peak = tracemalloc.get_traced_memory()
            assert cur_mem < 1 * 1024 * 1024, f"16 B surviving tensor retained {cur_mem} B!"
            assert torch.equal(t_tiny, torch.arange(4, dtype=torch.float32))
        finally:
            tracemalloc.stop()

        # Misaligned / bounds / short-read rejections
        with pytest.raises(RuntimeError, match="misaligned"):
            ca._tensor_from_owned_span((bytearray(3), 0, 3), {"dtype": "F32", "shape": [1]}, "bad", torch)
        with pytest.raises(RuntimeError, match="truncated"):
            ca._read_coalesced_st_spans(io.BytesIO(b"abc"), 0, [(0, 10, [("x", 0, 10)])], 10)
        with pytest.raises(RuntimeError, match="truncated"):
            ca._read_coalesced_st_spans(io.BytesIO(b"abc"), 0, [(5, 2, [("x", 5, 2)])], 10)
        with pytest.raises(RuntimeError, match="truncated"):
            ca._read_coalesced_st_spans(io.BytesIO(b"abc"), 0, [(0, 20, [("x", 0, 20)])], 10)

        # End-to-end _read_small_aux_tensors: main > limit skipped; companion > limit raises!
        def _build_hdr(p: Path):
            raw = p.read_bytes()
            hlen = struct.unpack("<Q", raw[:8])[0]
            hobj = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
            meta = hobj.pop("__metadata__", {})
            cq_entries = []
            for k_name, info in hobj.items():
                if k_name.endswith(".comfy_quant"):
                    lo_i, hi_i = info["data_offsets"]
                    cq_entries.append((k_name, json.loads(raw[8 + hlen + lo_i : 8 + hlen + hi_i].decode("utf-8"))))
            return {"tensors": hobj, "data_start": 8 + hlen, "metadata": meta, "comfy_quant_entries": cq_entries}

        w_i8 = bytes(8)
        sc_big = bytes(32)
        sc_ok = struct.pack("<f", 1.0)
        p_main = Path(td) / "main_limit.safetensors"
        _write_safetensors(
            p_main,
            {
                "vision_model.huge.weight": ("F32", [16], bytes(64)),
                "vision_model.ok.weight": ("F32", [4], tiny_bytes),
            },
        )
        fake_lim = SimpleNamespace(max_aux_tensor_bytes=20, fp16_finite_max=65504.0)
        with mock.patch.object(ca._pc, "_clip_limits", return_value=fake_lim):
            _tok, aux = ca._read_small_aux_tensors(
                str(p_main), _build_hdr(p_main), torch, include_text=False, include_vision=True, target_dtype=torch.float32
            )
        assert "vision_model.huge.weight" not in aux and "vision_model.ok.weight" in aux

        p_comp = Path(td) / "comp_limit.safetensors"
        _write_safetensors(
            p_comp,
            {
                "vision_model.q.weight": ("I8", [2, 4], w_i8),
                "vision_model.q.weight_scale": ("F32", [8], sc_big),
                "vision_model.q.comfy_quant": ("U8", [len(b'{"format":"int8_tensorwise"}')], b'{"format":"int8_tensorwise"}'),
            },
        )
        with mock.patch.object(ca._pc, "_clip_limits", return_value=fake_lim):
            with pytest.raises(RuntimeError, match="companion tensor"):
                ca._read_small_aux_tensors(
                    str(p_comp), _build_hdr(p_comp), torch, include_text=False, include_vision=True, target_dtype=torch.float32
                )

        # Valid INT8 companion round-trips cleanly
        p_comp_ok = Path(td) / "comp_ok.safetensors"
        _write_safetensors(
            p_comp_ok,
            {
                "vision_model.q.weight": ("I8", [2, 4], bytes([1] * 8)),
                "vision_model.q.weight_scale": ("F32", [1], sc_ok),
                "vision_model.q.comfy_quant": ("U8", [len(b'{"format":"int8_tensorwise"}')], b'{"format":"int8_tensorwise"}'),
            },
        )
        with mock.patch.object(ca._pc, "_clip_limits", return_value=fake_lim):
            _tok2, aux2 = ca._read_small_aux_tensors(
                str(p_comp_ok), _build_hdr(p_comp_ok), torch, include_text=False, include_vision=True, target_dtype=torch.float32
            )
        assert "vision_model.q.weight" in aux2

        # Mutation arm M9: reusing a shared bytearray across spans corrupts first span's tensor -> RED
        p_m9 = Path(td) / "m9.safetensors"
        t2 = (torch.arange(4, dtype=torch.float32) + 100.0).numpy().tobytes()
        ds_m9 = _write_safetensors(
            p_m9,
            {"vision_model.a.weight": ("F32", [4], tiny_bytes), "vision_model.b.weight": ("F32", [4], t2)},
            pad_gaps={"vision_model.b.weight": 5 * 1024 * 1024},
        )
        sl_m9 = ca._coalesce_st_spans(
            [("vision_model.a.weight", 0, 16), ("vision_model.b.weight", 16 + 5 * 1024 * 1024, 32 + 5 * 1024 * 1024)]
        )
        mut_src = (
            "def _read_coalesced_st_spans(fh, data_start, spans, file_size):\n"
            "    shared = bytearray()\n"
            "    out = {}\n"
            "    for span_lo, span_hi, group in spans:\n"
            "        span_len = span_hi - span_lo\n"
            "        if len(shared) < span_len: shared.extend(bytes(span_len - len(shared)))\n"
            "        fh.seek(int(data_start) + span_lo)\n"
            "        shared[:span_len] = fh.read(span_len)\n"
            "        for key, lo, hi in group:\n"
            "            out[key] = (shared, lo - span_lo, hi - lo)\n"
            "    return out\n"
        )
        ns_m9 = dict(ca._read_coalesced_st_spans.__globals__)
        exec(compile(mut_src, "<mutated:m9>", "exec"), ns_m9)
        with open(p_m9, "rb") as fh:
            smap_m9 = ns_m9["_read_coalesced_st_spans"](fh, ds_m9, sl_m9, p_m9.stat().st_size)
        va_m9 = ca._tensor_from_owned_span(smap_m9["vision_model.a.weight"], {"dtype": "F32", "shape": [4]}, "a", torch)
        with pytest.raises(AssertionError):
            assert torch.equal(va_m9, torch.arange(4, dtype=torch.float32))

    # _FastClipPatcher fast_disk compatibility guard (BOTH accepting and rejecting ModelPatcher)
    for accepts_fd in (True, False):
        seen_kw: list[dict] = []

        if accepts_fd:
            class _FakeMP:
                def __init__(self, model, load_device, offload_device, size=0, weight_inplace_update=False, fast_disk=False):
                    seen_kw.append({"fast_disk": fast_disk})
                    self.model = model
                    self.load_device = load_device
                    self.offload_device = offload_device
                    self.hook_mode = None
        else:
            class _FakeMP:
                def __init__(self, model, load_device, offload_device, size=0, weight_inplace_update=False):
                    seen_kw.append({"accepted": False})
                    self.model = model
                    self.load_device = load_device
                    self.offload_device = offload_device
                    self.hook_mode = None

        fake_comfy_c = types.ModuleType("comfy")
        fake_mp_mod = types.ModuleType("comfy.model_patcher")
        fake_mp_mod.ModelPatcher = _FakeMP
        fake_cmm = types.ModuleType("comfy.model_management")
        fake_cmm.get_torch_device = lambda: torch.device("cpu")
        fake_cmm.text_encoder_offload_device = lambda: torch.device("cpu")
        fake_cmm.current_loaded_models = []
        fake_utils_c = types.ModuleType("comfy.utils")
        fake_comfy_c.model_patcher = fake_mp_mod
        fake_comfy_c.model_management = fake_cmm
        fake_comfy_c.utils = fake_utils_c
        class _FakeHolder:
            def __init__(self):
                self.info = SimpleNamespace(estimated_weight_bytes=0, family="qwen")
                self._post_unload_cb = None

            def resident_vram_bytes(self):
                return 0

            def set_post_unload_cb(self, _cb):
                return None

        fake_holder = _FakeHolder()
        fake_clip = SimpleNamespace(
            cond_stage_model=torch.nn.Identity(),
            patcher=SimpleNamespace(load_device=torch.device("cpu"), offload_device=torch.device("cpu")),
            tokenizer=None,
        )
        with (
            mock.patch.dict(sys.modules, {"comfy": fake_comfy_c, "comfy.model_patcher": fake_mp_mod, "comfy.model_management": fake_cmm, "comfy.utils": fake_utils_c}),
            mock.patch.object(ca, "_assign_aux_state_dicts"),
            mock.patch.object(ca, "_materialize_remaining_meta_params"),
            mock.patch.object(ca, "_find_clip_submodules", return_value=[]),
        ):
            ca._attach_fast_clip_adapters(fake_clip, fake_holder, {}, torch)
        assert len(seen_kw) == 1
        assert ("fast_disk" in seen_kw[0]) is accepts_fd


# ---------------------------------------------------------------------------
# #32 + #33 + M8a + M11 + copy_stream.synchronize() ordering + late BrokenPipe
# ---------------------------------------------------------------------------
def test_save_video_nv12_all_dtypes_oom_fallback_late_bp_and_sync_mutation():
    sv = _import_pkg_submod("qf_internal.nodes.save_video_node")

    black = torch.zeros((1, 4, 4, 3), dtype=torch.float32)
    nv_b = sv._tensor_chunk_to_bt709_nv12(black, pad_h=0, pad_w=0, target_device="cpu")
    assert int(nv_b[0, :4, :].min()) == 16 and int(nv_b[0, 4:, :].min()) == 128
    white = torch.ones((1, 4, 4, 3), dtype=torch.float32)
    nv_w = sv._tensor_chunk_to_bt709_nv12(white, pad_h=0, pad_w=0, target_device="cpu")
    assert int(nv_w[0, :4, :].min()) == 235

    rng = torch.Generator().manual_seed(42)
    base_f = torch.rand((4, 8, 12, 3), generator=rng, dtype=torch.float32)
    ref_nv = _reference_bt709_nv12(base_f)
    for dt_name, inp in (
        ("fp32", base_f),
        ("fp16", base_f.to(torch.float16)),
        ("bf16", base_f.to(torch.bfloat16)),
        ("uint8", (base_f * 255.0).round().to(torch.uint8)),
    ):
        got = sv._tensor_chunk_to_bt709_nv12(inp, pad_h=0, pad_w=0, target_device="cpu").numpy()
        assert int(np.abs(got.astype(np.int32) - ref_nv.astype(np.int32)).max()) <= 1, dt_name

    nan_odd = torch.tensor([[[[float("nan"), float("inf"), float("-inf")]] * 7] * 5], dtype=torch.float32)
    assert tuple(sv._tensor_chunk_to_bt709_nv12(nan_odd, pad_h=1, pad_w=1, target_device="cpu").shape) == (1, 9, 8)

    # Mid-stream CUDA OOM fallback keeps exact BT.709 NV12 bytes across 40 frames (16+16+8)
    frames = torch.rand((40, 8, 8, 3), generator=rng, dtype=torch.float32)
    written = bytearray()
    orig_yuv = sv._tensor_chunk_to_bt709_yuv
    call_idx = [0]

    def _oom_on_chunk1(chunk, *, pad_h, pad_w, pix_fmt="nv12", target_device=None):
        idx = call_idx[0]
        call_idx[0] += 1
        if idx == 1:
            raise RuntimeError("CUDA out of memory")
        return orig_yuv(chunk, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu")

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        mock.patch.object(sv, "_tensor_chunk_to_bt709_yuv", side_effect=_oom_on_chunk1),
    ):
        assert (
            sv._run_async_yuv_pipeline(
                frames,
                lambda slot_cpu, _cnt: written.extend(slot_cpu.numpy().tobytes()),
                width=8,
                height=8,
                pad_h=0,
                pad_w=0,
                pix_fmt="nv12",
                use_gpu=True,
                chunk_frames=sv._FRAME_CHUNK_SIZE,
                gpu_index=0,
                thread_name="qf-ffmpeg-nv12-writer",
            )
            is False
        )
    expected_bytes = _reference_bt709_nv12(frames).tobytes()
    assert len(written) == len(expected_bytes) == 40 * 12 * 8 and bytes(written) == expected_bytes

    # Late BrokenPipeError AFTER None sentinel is queued MUST return in < 1.0s with zero hang
    late_bp_calls = [0]

    def _late_bp_consume(_slot_cpu, _cnt):
        late_bp_calls[0] += 1
        if late_bp_calls[0] == 1:
            time.sleep(0.05)  # let producer enqueue chunk 1 + None sentinel first!
            raise BrokenPipeError("late broken pipe")

    t0 = time.monotonic()
    assert (
        sv._run_async_yuv_pipeline(
            frames[:24],
            _late_bp_consume,
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=False,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=None,
            thread_name="qf-ffmpeg-nv12-writer",
        )
        is True
    )
    assert late_bp_calls[0] == 1
    assert (time.monotonic() - t0) < 1.0
    assert not any(t.name == "qf-ffmpeg-nv12-writer" and t.is_alive() for t in threading.enumerate())

    # consumer_err propagation
    def _boom_consume(_slot_cpu, _cnt):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        sv._run_async_yuv_pipeline(
            frames[:24],
            _boom_consume,
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=False,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=None,
            thread_name="qf-ffmpeg-nv12-writer",
        )

    # Mocked CUDA copy_stream: synchronize() MUST be called in finally on BOTH normal and error exit
    for err_mode in (False, True):
        fake_cuda, streams = _make_fake_cuda_mod()
        fake_cuda.mem_get_info = lambda _dev=0: (8 * (1 << 30), 12 * (1 << 30))
        orig_empty = torch.empty

        def _empty_no_pin(*a, **kw):
            kw = dict(kw)
            kw.pop("pin_memory", None)
            return orig_empty(*a, **kw)

        consumer = _boom_consume if err_mode else (lambda _s, _c: None)
        with (
            mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
            mock.patch.object(torch, "cuda", fake_cuda),
            mock.patch.object(torch, "empty", side_effect=_empty_no_pin),
            mock.patch.object(
                sv,
                "_tensor_chunk_to_bt709_yuv",
                side_effect=lambda c, *, pad_h, pad_w, pix_fmt="nv12", target_device=None: orig_yuv(
                    c, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu"
                ),
            ),
        ):
            if err_mode:
                with pytest.raises(OSError, match="disk full"):
                    sv._run_async_yuv_pipeline(
                        frames[:24],
                        consumer,
                        width=8,
                        height=8,
                        pad_h=0,
                        pad_w=0,
                        pix_fmt="nv12",
                        use_gpu=True,
                        chunk_frames=sv._FRAME_CHUNK_SIZE,
                        gpu_index=0,
                        thread_name="qf-ffmpeg-nv12-writer",
                    )
            else:
                sv._run_async_yuv_pipeline(
                    frames[:24],
                    consumer,
                    width=8,
                    height=8,
                    pad_h=0,
                    pad_w=0,
                    pix_fmt="nv12",
                    use_gpu=True,
                    chunk_frames=sv._FRAME_CHUNK_SIZE,
                    gpu_index=0,
                    thread_name="qf-ffmpeg-nv12-writer",
                )
        assert len(streams) == 1 and streams[0].sync_calls >= 1

    # Compiled mutation: dropping copy_stream.synchronize() from finally turns sync_calls assertion RED!
    sv_src = textwrap.dedent(inspect.getsource(sv._run_async_yuv_pipeline))
    sync_block = "        if copy_stream is not None:\n            try:\n                copy_stream.synchronize()\n            except Exception:  # noqa: BLE001\n                pass"
    assert sync_block in sv_src
    ns_nosync = dict(sv._run_async_yuv_pipeline.__globals__)
    ns_nosync["_tensor_chunk_to_bt709_yuv"] = (
        lambda c, *, pad_h, pad_w, pix_fmt="nv12", target_device=None: orig_yuv(
            c, pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt, target_device="cpu"
        )
    )
    exec(compile(sv_src.replace(sync_block, "        pass", 1), "<mutated:sv_nosync>", "exec"), ns_nosync)
    fake_cuda_m, streams_m = _make_fake_cuda_mod()
    fake_cuda_m.mem_get_info = lambda _dev=0: (8 * (1 << 30), 12 * (1 << 30))
    with (
        mock.patch.object(sv, "_cuda_masked_by_env", return_value=False),
        mock.patch.object(torch, "cuda", fake_cuda_m),
        mock.patch.object(torch, "empty", side_effect=_empty_no_pin),
    ):
        ns_nosync["_run_async_yuv_pipeline"](
            frames[:24],
            lambda _s, _c: None,
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=True,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=0,
            thread_name="qf-ffmpeg-nv12-writer",
        )
    with pytest.raises(AssertionError):
        assert streams_m[0].sync_calls >= 1

    # Mutation arm M8a: full-range [0,255] instead of TV-range [16,235] turns RED
    m8a_src = textwrap.dedent(inspect.getsource(sv._rgb_float_to_bt709_yuv_planes))
    ns_m8a = dict(sv._rgb_float_to_bt709_yuv_planes.__globals__)
    ns_m8a["_BT709_Y_OFF"] = 0.0
    ns_m8a["_BT709_Y_SCALE"] = 255.0
    ns_m8a["_BT709_Y_MIN"] = 0
    ns_m8a["_BT709_Y_MAX"] = 255
    exec(compile(m8a_src, "<mutated:m8a>", "exec"), ns_m8a)
    y_mut, _u_mut, _v_mut = ns_m8a["_rgb_float_to_bt709_yuv_planes"](black)
    with pytest.raises(AssertionError):
        assert int(y_mut.min()) == 16

    # Mutation arm M11: feeding mismatched RGB24 byte width on mid-stream OOM into NV12 stream turns byte count RED
    target_m11 = (
        "            if cpu_fallback:\n"
        "                _convert_chunk_to_yuv_cpu_into(\n"
        "                    chunk, slot_tensors[slot_idx][:cnt], pad_h=pad_h, pad_w=pad_w, pix_fmt=pix_fmt\n"
        "                )\n"
        "                d2h_ev = None"
    )
    assert target_m11 in sv_src
    mut_m11 = sv_src.replace(
        target_m11,
        "            if cpu_fallback:\n"
        "                consumer_fn(torch.zeros((cnt, width * height * 3), dtype=torch.uint8), cnt)\n"
        "                free_q.put_nowait(slot_idx)\n"
        "                continue",
        1,
    )
    ns_m11 = dict(sv._run_async_yuv_pipeline.__globals__)
    ns_m11["_tensor_chunk_to_bt709_yuv"] = _oom_on_chunk1
    exec(compile(mut_m11, "<mutated:m11>", "exec"), ns_m11)
    written_m11 = bytearray()
    call_idx[0] = 0
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        ns_m11["_run_async_yuv_pipeline"](
            frames[:24],
            lambda slot_cpu, _cnt: written_m11.extend(slot_cpu.numpy().tobytes()),
            width=8,
            height=8,
            pad_h=0,
            pad_w=0,
            pix_fmt="nv12",
            use_gpu=True,
            chunk_frames=sv._FRAME_CHUNK_SIZE,
            gpu_index=0,
            thread_name="qf-ffmpeg-nv12-writer",
        )
    with pytest.raises(AssertionError):
        assert len(written_m11) == 24 * 12 * 8


# ---------------------------------------------------------------------------
# #35 (deferred per R2 triage): confirm fast_vae_core.py untouched (still VF_REJ_AUD)
# ---------------------------------------------------------------------------
def test_fast_vae_minimax_h3_audio_deferred_contract():
    fvc = _import_pkg_submod("qf_internal.vae.fast_vae_core")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "aud.safetensors"
        _write_safetensors(p, {"pre_block.attn.zero_k_bias": ("F32", [8], bytes(32))})
        res = fvc.detect_fast_vae_checkpoint(str(p), raise_on_unsupported=False)
        assert res.family == "unsupported"
        assert res.unsupported_reason == "VF_REJ_AUD"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
