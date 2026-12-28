"""Track 8C unit tests: lazy FastCLIP, <=256 MiB global pool, Stage-2 FP32-rounded sparse split, upscaler BF16."""
from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_comfy_stubs_and_modules():
    """Import FastCLIP, cache_registry, utility_nodes, qf_sol, and progressive sampler cleanly."""
    import qf_sol
    from qf_internal.runtime_policy import cache_registry as creg
    from qf_internal.clip import comfy_adapter as ca
    from qf_internal.clip import holder as hl
    from qf_internal.clip import node as cn
    from qf_internal.clip import probe_config as pc
    from qf_internal.nodes import utility_nodes as util

    return SimpleNamespace(
        qf_sol=qf_sol,
        creg=creg,
        ca=ca,
        hl=hl,
        cn=cn,
        pc=pc,
        util=util,
    )


def _import_progressive_sampler():
    spec = importlib.util.spec_from_file_location(
        "qf_h3_progressive_sampler_t8c",
        _REPO_ROOT / "qf_h3_progressive_sampler.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeClipLib:
    def __init__(self, *, fail_create: bool = False):
        self.fail_create = fail_create
        self.probe_calls = 0
        self.create_calls = 0
        self.destroy_calls = 0
        self.unload_vram_calls = 0
        self.encode_calls = 0
        self.next_h = 0x5100
        self.encode_hook = None
        self._lock = threading.Lock()

    def qf_last_error(self):
        return b"synthetic_error"

    def qf_clip_probe(self, _p, _cfg, info_ptr):
        self.probe_calls += 1
        info = ctypes.cast(info_ptr, ctypes.POINTER(ctypes.c_byte * 256)).contents
        # Use ctypes structure from module when invoked via node
        return 0

    def qf_clip_create(self, _p, _cfg, out_h):
        with self._lock:
            self.create_calls += 1
            if self.fail_create:
                return 1
            self.next_h += 1
            ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = self.next_h
            return 0

    def qf_clip_destroy(self, _h):
        with self._lock:
            self.destroy_calls += 1

    def qf_clip_unload_vram(self, _h, out_bytes):
        with self._lock:
            self.unload_vram_calls += 1
            if out_bytes:
                ctypes.cast(out_bytes, ctypes.POINTER(ctypes.c_uint64)).contents.value = 0
            return 0

    def qf_clip_resident_vram_bytes(self, _h, out_bytes):
        ctypes.cast(out_bytes, ctypes.POINTER(ctypes.c_uint64)).contents.value = 4096
        return 0

    def qf_clip_encode(self, _h, _ep_ptr):
        if callable(self.encode_hook):
            self.encode_hook()
        with self._lock:
            self.encode_calls += 1
        return 0


def _make_holder(mods, lib, *, real_path: str, stat4, lazy_open: bool = False, est_bytes: int = 14 << 30):
    qf_capi = mods.cn._qf_capi
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.hidden_size = 4
    info.num_layers = 1
    info.act_dtype = 0
    info.supports_current_sm = 1
    info.estimated_weight_bytes = est_bytes
    cfg_snap = {
        "attn_backend": "auto",
        "sparse_attn": "off",
        "enable_cuda_graph": "auto",
        "arch_hint": 0,
    }
    return mods.hl._FastClipHandleHolder(
        lib=lib,
        clip_handle=None if lazy_open else 0x1001,
        info=info,
        device_id=0,
        unload_after_encode=False,
        real_path=real_path,
        cfg_snapshot=cfg_snap,
        ckpt_stat4=stat4,
        lazy_open=lazy_open,
    )


def _patch_comfy_sys_modules(fake_mm, fake_cmm=None):
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    mods = {"comfy": fake_comfy, "comfy.model_management": fake_mm}
    if fake_cmm is not None:
        fake_comfy.memory_management = fake_cmm
        mods["comfy.memory_management"] = fake_cmm
    return mock.patch.dict(sys.modules, mods)


def _make_probe_lib(qf_capi, *, fail_create: bool = False):
    lib = _FakeClipLib(fail_create=fail_create)

    def _probe(_p, _cfg, info_ptr):
        lib.probe_calls += 1
        info = ctypes.cast(info_ptr, ctypes.POINTER(qf_capi.QFClipInfo)).contents
        info.supports_current_sm = 1
        info.hidden_size = 4
        info.num_layers = 1
        info.estimated_weight_bytes = 14 << 30
        return qf_capi.QF_OK

    lib.qf_clip_probe = _probe
    return lib


def test_fastclip_lazy_open_lockfree_register_rollback_and_free_wm_notice(tmp_path):
    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "h3_clip.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    fp = SimpleNamespace(get_full_path_or_raise=lambda _c, _n: str(ckpt), get_folder_paths=lambda _c: [])
    hdr_stub = {
        "path": str(ckpt),
        "real_path": str(ckpt),
        "resolved_type": "minimax",
        "is_standard_fp_or_fp8": True,
        "quant_formats": [],
        "tensors": {"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4, 4]}},
    }

    lock_states = []
    in_flight_states = []
    notices = []
    sync_calls = [0]
    reg_fail = [False]
    holder_box = []

    def _load_models_gpu(patchers):
        p = patchers[0]
        # Must NOT hold holder._lock when calling ComfyUI model_management!
        acquired = holder_box[0]._lock.acquire(blocking=False)
        lock_states.append(acquired)
        if acquired:
            holder_box[0]._lock.release()
        in_flight_states.append(bool(getattr(p, "_accounting_register_in_flight", False)))
        if reg_fail[0]:
            raise RuntimeError("synthetic_load_models_gpu_failure")

    fake_mm = SimpleNamespace(
        text_encoder_device=lambda: torch.device("cpu"),
        free_memory=lambda *_a, **_kw: None,
        load_models_gpu=_load_models_gpu,
    )

    class _PatcherStub:
        def __init__(self):
            self._accounting_register_in_flight = False

        def _sync_native_accounting(self):
            sync_calls[0] += 1

    def _build_with_patcher(**kw):
        h = kw["holder"]
        holder_box.clear()
        holder_box.append(h)
        import weakref
        patcher = _PatcherStub()
        h._patcher_ref = weakref.ref(patcher)
        return SimpleNamespace(_qf_fast_clip_holder=h, patcher=patcher)

    # 1) Create failure -> 0 free-wm notice even though probe succeeded
    lib_fail = _make_probe_lib(mods.cn._qf_capi, fail_create=True)
    with (
        _patch_comfy_sys_modules(fake_mm),
        mock.patch.object(mods.cn._qfe, "has_native_clip_api", return_value=True),
        mock.patch.object(mods.cn._qfe, "_sync_native_auth_config"),
        mock.patch.object(mods.cn._qfe, "maybe_log_free_wm_notice", side_effect=lambda *_a, **_k: notices.append("wm")),
        mock.patch.object(mods.cn._pc, "inspect_clip_checkpoint", return_value=hdr_stub),
    ):
        (clip_fail,) = mods.cn.QuantFuncFastCLIP().load_clip(
            ckpt.name, type="minimax", _folder_paths=fp, _lib=lib_fail, _native_builder=_build_with_patcher
        )
        assert lib_fail.probe_calls == 1
        assert lib_fail.create_calls == 0
        assert notices == []
        with pytest.raises(RuntimeError):
            clip_fail._qf_fast_clip_holder._ensure_handle_open()
        assert notices == []
        assert clip_fail._qf_fast_clip_holder._retired_for_reopen is True
        clip_fail._qf_fast_clip_holder.close()

    # 2) Registration failure -> rollback handle, reset _accounting_register_in_flight, sync ledger, 0 notice
    lib_reg = _make_probe_lib(mods.cn._qf_capi)
    reg_fail[0] = True
    with (
        _patch_comfy_sys_modules(fake_mm),
        mock.patch.object(mods.cn._qfe, "has_native_clip_api", return_value=True),
        mock.patch.object(mods.cn._qfe, "_sync_native_auth_config"),
        mock.patch.object(mods.cn._qfe, "maybe_log_free_wm_notice", side_effect=lambda *_a, **_k: notices.append("wm")),
        mock.patch.object(mods.cn._pc, "inspect_clip_checkpoint", return_value=hdr_stub),
    ):
        (clip_reg,) = mods.cn.QuantFuncFastCLIP().load_clip(
            ckpt.name, type="minimax", _folder_paths=fp, _lib=lib_reg, _native_builder=_build_with_patcher
        )
        with pytest.raises(RuntimeError, match="synthetic_load_models_gpu_failure"):
            clip_reg._qf_fast_clip_holder._ensure_handle_open()
        assert clip_reg._qf_fast_clip_holder.clip_handle is None
        assert lib_reg.destroy_calls == 1
        assert sync_calls[0] == 1
        assert lock_states[-1] is True
        assert in_flight_states[-1] is True
        assert clip_reg.patcher._accounting_register_in_flight is False
        assert notices == []
        clip_reg._qf_fast_clip_holder.close()

    # 3) Happy path: lazy load -> 0 create, 0 notice; first _ensure_handle_open -> 1 create, 1 notice; second -> still 1
    lib_ok = _make_probe_lib(mods.cn._qf_capi)
    reg_fail[0] = False
    with (
        _patch_comfy_sys_modules(fake_mm),
        mock.patch.object(mods.cn._qfe, "has_native_clip_api", return_value=True),
        mock.patch.object(mods.cn._qfe, "_sync_native_auth_config"),
        mock.patch.object(mods.cn._qfe, "maybe_log_free_wm_notice", side_effect=lambda *_a, **_k: notices.append("wm")),
        mock.patch.object(mods.cn._pc, "inspect_clip_checkpoint", return_value=hdr_stub),
    ):
        (clip_ok,) = mods.cn.QuantFuncFastCLIP().load_clip(
            ckpt.name, type="minimax", _folder_paths=fp, _lib=lib_ok, _native_builder=_build_with_patcher
        )
        assert lib_ok.create_calls == 0
        assert notices == []
        clip_ok._qf_fast_clip_holder._ensure_handle_open()
        assert lib_ok.create_calls == 1
        assert notices == ["wm"]
        clip_ok._qf_fast_clip_holder._ensure_handle_open()
        assert lib_ok.create_calls == 1
        assert notices == ["wm"]
        clip_ok._qf_fast_clip_holder.close()


def test_fastclip_256m_global_soft_keep_eviction_busy_deferred_and_extra_ram_release(tmp_path):
    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "clip.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    st = os.stat(ckpt)
    stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
    mib_90_42 = 94_814_832  # measured H3 3-ref cache size
    mib_100 = 100 << 20

    assert mods.cn._CLIP_CPU_CACHE_SOFT_KEEP_MAX_BYTES == 256 << 20

    mods.cn._CLIP_CACHE.clear()
    lib1, lib2, lib_zero = _FakeClipLib(), _FakeClipLib(), _FakeClipLib()
    h1 = _make_holder(mods, lib1, real_path=str(ckpt), stat4=stat4)
    h2 = _make_holder(mods, lib2, real_path=str(ckpt), stat4=stat4)
    h_zero = _make_holder(mods, lib_zero, real_path=str(ckpt), stat4=stat4)
    h1._cond_cache_bytes = mib_90_42
    h2._cond_cache_bytes = mib_90_42
    h1._last_cache_touch_ns = 100
    h2._last_cache_touch_ns = 200
    h_zero._last_cache_touch_ns = 300
    c1 = SimpleNamespace(_qf_fast_clip_holder=h1)
    c2 = SimpleNamespace(_qf_fast_clip_holder=h2)
    c_zero = SimpleNamespace(_qf_fast_clip_holder=h_zero)
    mods.cn._CLIP_CACHE[("k1",)] = c1
    mods.cn._CLIP_CACHE[("k2",)] = c2
    mods.cn._CLIP_CACHE[("kz",)] = c_zero

    try:
        # Global soft-keep (180.84 MiB <= 256 MiB) retires ALL handles (including 0 B cache holder!) and keeps caches
        soft_ctx = mods.creg.UnloadContext(
            mode="release_all",
            device_id=None,
            active_ids=frozenset(),
            active_idents=frozenset(),
            preserve_small_cpu_caches=True,
        )
        mods.cn._release_clip_caches(soft_ctx)
        assert h1.clip_handle is None and h2.clip_handle is None and h_zero.clip_handle is None
        assert h1.cache_ram_bytes() == mib_90_42
        assert h2.cache_ram_bytes() == mib_90_42
        assert lib_zero.destroy_calls == 1

        # 4th-path soft_unload_all_preserve_scope keeps <= 256 MiB CPU cache on unparameterized retire
        with mods.cn.soft_unload_all_preserve_scope():
            h1.retire_for_full_unload(non_blocking=True)
        assert h1.cache_ram_bytes() == mib_90_42

        # 3 x 100 MiB = 300 MiB > 256 MiB -> evicts oldest (h_old), keeps 200 MiB <= 256 MiB
        lib3 = _FakeClipLib()
        h3 = _make_holder(mods, lib3, real_path=str(ckpt), stat4=stat4)
        h1._cond_cache_bytes = mib_100
        h2._cond_cache_bytes = mib_100
        h3._cond_cache_bytes = mib_100
        h1._last_cache_touch_ns = 1
        h2._last_cache_touch_ns = 2
        h3._last_cache_touch_ns = 3
        mods.cn._CLIP_CACHE[("k3",)] = SimpleNamespace(_qf_fast_clip_holder=h3)
        mods.cn._release_clip_caches(soft_ctx)
        assert h1.cache_ram_bytes() == 0
        assert h2.cache_ram_bytes() == mib_100
        assert h3.cache_ram_bytes() == mib_100
        assert h3.clip_handle is None
        h3.close()

        # Busy holder sets deferred soft retire and auto-retires once encode() finishes
        lib_busy = _FakeClipLib()
        h_busy = _make_holder(mods, lib_busy, real_path=str(ckpt), stat4=stat4)
        entered = threading.Event()
        release = threading.Event()
        lib_busy.encode_hook = lambda: (entered.set(), release.wait(timeout=3.0))
        th = threading.Thread(
            target=lambda: h_busy.encode(input_ids_host=torch.tensor([[1, 2]], dtype=torch.int32), torch_mod=torch)
        )
        th.start()
        assert entered.wait(timeout=3.0)
        mods.cn._CLIP_CACHE[("kb",)] = SimpleNamespace(_qf_fast_clip_holder=h_busy)
        mods.cn._release_clip_caches(soft_ctx)
        assert h_busy.clip_handle is not None
        assert h_busy._deferred_soft_retire is True
        release.set()
        th.join(timeout=3.0)
        assert h_busy.clip_handle is None
        assert lib_busy.destroy_calls == 1
        assert h_busy._deferred_soft_retire is False
        assert h_busy._retired_for_reopen is True
        h_busy.close()

        # Explicit release_all (preserve_small_cpu_caches=False) wipes to 0 B
        rel_ctx = mods.creg.UnloadContext(
            mode="release_all",
            device_id=None,
            active_ids=frozenset(),
            active_idents=frozenset(),
            preserve_small_cpu_caches=False,
        )
        mods.cn._release_clip_caches(rel_ctx)
        assert h2.cache_ram_bytes() == 0
        assert len(mods.cn._CLIP_CACHE) == 0

        # extra_ram_release: available=12G >= target=4G (with held=12G) MUST NOT evict;
        # available=2G < target=4G retires handle while preserving <=256 MiB cache
        lib_er = _FakeClipLib()
        h_er = _make_holder(mods, lib_er, real_path=str(ckpt), stat4=stat4)
        h_er._cond_cache_bytes = mib_90_42
        mods.cn._CLIP_CACHE[("ker",)] = SimpleNamespace(_qf_fast_clip_holder=h_er)
        GiB = 1 << 30
        avail_box = [12 * GiB]
        mm_stub = SimpleNamespace(
            get_free_memory=lambda _d: avail_box[0],
            current_loaded_models=[],
        )
        cmm_stub = SimpleNamespace(extra_ram_release=lambda _t, *_a, **_kw: 0)
        fake_comfy = types.SimpleNamespace(model_management=mm_stub, memory_management=cmm_stub)
        with (
            _patch_comfy_sys_modules(mm_stub, cmm_stub),
            mock.patch.object(mods.util, "comfy", fake_comfy, create=True),
            mock.patch.object(mods.util, "_dead_pipelines", return_value=(0, 12 * GiB)),
            mock.patch.object(mods.util, "_dead_vae_stats_safe", return_value=(0, 0)),
            mock.patch.object(mods.util, "_clip_node_mod", return_value=mods.cn),
        ):
            mods.util._install_host_ram_release()
            cmm_stub.extra_ram_release(4 * GiB)
            assert h_er.clip_handle is not None
            avail_box[0] = 2 * GiB
            cmm_stub.extra_ram_release(4 * GiB)
            assert h_er.clip_handle is None
            assert h_er.cache_ram_bytes() == mib_90_42
            # Exceeding 256 MiB via 2 x 150 MiB keeps newest 150 MiB (never wipes whole pool to 0)
            lib_er2 = _FakeClipLib()
            h_er2 = _make_holder(mods, lib_er2, real_path=str(ckpt), stat4=stat4)
            h_er._cond_cache_bytes = 150 << 20
            h_er._last_cache_touch_ns = 10
            h_er2._cond_cache_bytes = 150 << 20
            h_er2._last_cache_touch_ns = 20
            mods.cn._CLIP_CACHE[("ker2",)] = SimpleNamespace(_qf_fast_clip_holder=h_er2)
            cmm_stub.extra_ram_release(4 * GiB)
            assert h_er.cache_ram_bytes() == 0
            assert h_er2.cache_ram_bytes() == 150 << 20
            assert h_er2.clip_handle is None
            # Single holder > 256 MiB still clears to 0 B
            h_er2._cond_cache_bytes = 300 << 20
            cmm_stub.extra_ram_release(4 * GiB)
            assert h_er2.cache_ram_bytes() == 0
            h_er2.close()
        h_er.close()
    finally:
        mods.cn._CLIP_CACHE.clear()
        for h in (h1, h2, h_zero):
            h.close()


def test_deferred_retire_precedence_all_4_paths_and_concurrent_close(tmp_path):
    from qf_internal.nodes import unload_node as unode
    import weakref

    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "def.safetensors"
    ckpt.write_bytes(b"\x00" * 32)
    st = os.stat(ckpt)
    stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)

    # 1. request_deferred_retire: False MUST never be overwritten by True
    lib_p = _FakeClipLib()
    h_p = _make_holder(mods, lib_p, real_path=str(ckpt), stat4=stat4)
    h_p.request_deferred_retire(preserve_caches=True)
    assert h_p._deferred_soft_retire is True and h_p._deferred_soft_retire_preserve is True
    h_p.request_deferred_retire(preserve_caches=False)
    assert h_p._deferred_soft_retire_preserve is False
    h_p.request_deferred_retire(preserve_caches=True)
    assert h_p._deferred_soft_retire_preserve is False
    h_p.close()

    # 2. Busy deferred retire across _offload_clip_caches, _LIVE_CLIP_HOLDERS loop, unload_node.sweep, and comfy_adapter.detach
    for path_name in ("offload_unload_all", "live_holders_loop", "sweep_untracked", "comfy_adapter_detach"):
        lib_b = _FakeClipLib()
        h_b = _make_holder(mods, lib_b, real_path=str(ckpt), stat4=stat4)
        h_b._encoding_depth = 1
        mods.cn._CLIP_CACHE.clear()
        try:
            if path_name == "offload_unload_all":
                mods.cn._CLIP_CACHE[("off",)] = SimpleNamespace(_qf_fast_clip_holder=h_b)
                ctx = mods.creg.UnloadContext(mode="offload_to_ram", device_id=None, active_ids=frozenset(), active_idents=frozenset())
                with mock.patch.object(mods.cn._qfe, "in_unload_all_models", return_value=True):
                    mods.cn._offload_clip_caches(ctx)
                assert h_b._deferred_soft_retire is True and h_b._deferred_soft_retire_preserve is True
            elif path_name == "live_holders_loop":
                ctx = mods.creg.UnloadContext(
                    mode="release_all",
                    device_id=None,
                    active_ids=frozenset(),
                    active_idents=frozenset(),
                    preserve_small_cpu_caches=False,
                )
                with mock.patch.object(mods.pc, "live_clip_holders", return_value=[h_b]):
                    mods.cn._release_clip_caches(ctx)
                assert h_b._deferred_soft_retire is True and h_b._deferred_soft_retire_preserve is False
            elif path_name == "comfy_adapter_detach":
                import ast

                ca_path = _REPO_ROOT / "qf_internal" / "clip" / "comfy_adapter.py"
                ca_tree = ast.parse(ca_path.read_text(encoding="utf-8"), filename=str(ca_path))
                detach_node = next(
                    n
                    for n in ast.walk(ca_tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "detach"
                )
                mp_ns = SimpleNamespace(CallbacksMP=SimpleNamespace(ON_DETACH=1))
                ns = {
                    "sys": sys,
                    "_qfe": mods.ca._qfe,
                    "_pc": mods.pc,
                    "_hl": mods.hl,
                    "mp": mp_ns,
                    "bg_prefetcher": None,
                    "_offload_aux_modules": lambda _d: None,
                }
                exec(compile(ast.Module(body=[detach_node], type_ignores=[]), str(ca_path), "exec"), ns)
                fake_patcher = SimpleNamespace(
                    _qf_clip_holder=h_b,
                    offload_device=torch.device("cpu"),
                    model=SimpleNamespace(),
                    eject_model=lambda: None,
                    model_patches_to=lambda _d: None,
                    unpatch_model=lambda *_a, **_k: None,
                    get_all_callbacks=lambda _k: (),
                    _sync_native_accounting=lambda: None,
                )
                with (
                    mock.patch.object(mods.ca._qfe, "in_unload_all_models", return_value=True),
                    mock.patch.object(mods.ca._qfe, "note_free_memory_native_freed"),
                ):
                    ns["detach"](fake_patcher, unpatch_all=True)
                assert h_b._deferred_soft_retire is True and h_b._deferred_soft_retire_preserve is True
            else:
                fake_fc = SimpleNamespace(
                    live_clip_holders=lambda: [h_b],
                    soft_unload_all_preserve_scope=mods.cn.soft_unload_all_preserve_scope,
                )
                with (
                    mock.patch.object(unode, "_loaded_submodule", side_effect=lambda name: fake_fc if name == "qf_fast_clip" else None),
                    mock.patch.object(unode.qfe, "live_vae_handles", return_value=[]),
                    mock.patch.object(unode.qfe, "live_xfm_handles", return_value=[]),
                ):
                    unode.sweep_untracked_native_for_unload_all(preserve_small_cpu_caches=False)
                assert h_b._deferred_soft_retire is True and h_b._deferred_soft_retire_preserve is False
        finally:
            h_b._encoding_depth = 0
            mods.cn._CLIP_CACHE.clear()
            h_b.close()

    # 3. Concurrent close() during lock-free load_models_gpu registration skips notice and cleans up patcher
    lib_c = _make_probe_lib(mods.cn._qf_capi)
    h_c = _make_holder(mods, lib_c, real_path=str(ckpt), stat4=stat4, lazy_open=True)
    events: list[str] = []

    class _PStub:
        _accounting_register_in_flight = False

        def eject_model(self):
            events.append("eject")

        def _sync_native_accounting(self):
            events.append("sync")

    p_stub = _PStub()
    h_c._patcher_ref = weakref.ref(p_stub)
    fake_mm = SimpleNamespace(
        free_memory=lambda *_a, **_k: None,
        load_models_gpu=lambda _ps: (setattr(h_c, "_closed", True), events.append("load")),
    )
    with (
        _patch_comfy_sys_modules(fake_mm),
        mock.patch.object(mods.cn._qfe, "_sync_native_auth_config"),
        mock.patch.object(mods.cn._qfe, "maybe_log_free_wm_notice", side_effect=lambda *_a, **_k: events.append("notice")),
    ):
        with pytest.raises(RuntimeError, match="already been destroyed"):
            h_c._ensure_handle_open()
    assert h_c.clip_handle is None
    assert lib_c.destroy_calls == 1
    assert "notice" not in events
    assert "eject" in events and "sync" in events
    assert p_stub._accounting_register_in_flight is False


def test_stage2_sparse_global_partition_and_cpp_fp32_rounding():
    mods = _load_comfy_stubs_and_modules()
    qf_sol = mods.qf_sol
    prog = _import_progressive_sampler()

    # Exact C++ FP32->double ceil rounding parity:
    # float(0.1f)*10 = 1.0000000149 -> ceil = 2; float(0.2f)*10 = 2.0000000298 -> ceil = 3
    assert qf_sol.compute_effective_dense_steps(0, 0.1, 10) == 2
    assert qf_sol.split_stage_dense_steps(0, 0.1, 10, 1) == (1, 1)
    assert qf_sol.compute_effective_dense_steps(0, 0.2, 10) == 3
    assert qf_sol.split_stage_dense_steps(0, 0.2, 10, 2) == (2, 1)
    # first_steps_dense > 0 takes priority over frac
    assert qf_sol.compute_effective_dense_steps(1, 0.5, 10) == 1

    # Stage-2 offset zeroes both first_steps_dense and first_steps_dense_frac
    opt_fast = qf_sol.from_loader(sparse_attn="fast")
    s1 = opt_fast.native(total_steps=2, step_offset=0)
    s2 = opt_fast.native(total_steps=2, step_offset=2)
    assert s1["first_steps_dense"] == 1
    assert s2["first_steps_dense"] == 0
    assert s2["first_steps_dense_frac"] == 0.0
    assert qf_sol.from_loader(sparse_attn="off").native(total_steps=2, step_offset=2) is None

    # Strict type rejection (no bool/str/negative coercion)
    for bad in (True, False, "1", -1, 1.5):
        with pytest.raises(ValueError):
            opt_fast.native(total_steps=2, step_offset=bad)
        with pytest.raises(ValueError):
            qf_sol.compute_effective_dense_steps(first_steps_dense=bad, total_steps=10)
        with pytest.raises(ValueError):
            prog._scoped_stage_sparse_offset(SimpleNamespace(), bad).__enter__()
    for bad_frac in (True, "0.1", -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            qf_sol.compute_effective_dense_steps(0, bad_frac, 10)

    # _scoped_stage_sparse_offset restores cleanly on both normal return and exception
    m = SimpleNamespace()
    with prog._scoped_stage_sparse_offset(m, 2):
        assert m._qf_sparse_step_offset == 2
    assert not hasattr(m, "_qf_sparse_step_offset")

    m._qf_sparse_step_offset = 5
    with pytest.raises(RuntimeError, match="boom"):
        with prog._scoped_stage_sparse_offset(m, 2):
            assert m._qf_sparse_step_offset == 2
            raise RuntimeError("boom")
    assert m._qf_sparse_step_offset == 5

    # session_mixin QFSessionModelMixin.dial_opts _qf_sparse_step_offset positive/negative checks (no comfy dep)
    import ast
    from qf_internal.runtime_policy import sampler_policy as sp_mod

    sm_path = _REPO_ROOT / "qf_internal" / "model_patchers" / "session_mixin.py"
    sm_tree = ast.parse(sm_path.read_text(encoding="utf-8"), filename=str(sm_path))
    dial_fn_node = next(
        n
        for cls in sm_tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "QFSessionModelMixin"
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "dial_opts"
    )
    ns = {"qf_sol": qf_sol, "_qf_sampler_policy": sp_mod}
    exec(compile(ast.Module(body=[dial_fn_node], type_ignores=[]), str(sm_path), "exec"), ns)
    dial_opts_fn = ns["dial_opts"]
    fake_self = SimpleNamespace(
        _video_enhance=True,
        _attn_backend="int8",
        _sol_options=opt_fast,
        _num_steps=2,
        _qf_sparse_step_offset=2,
        model_sampling=None,
        _effective_cat_ratio=lambda _on: 1.0,
    )
    dial = dial_opts_fn(fake_self)
    assert dial["sparse"]["first_steps_dense"] == 0
    assert dial["sparse"]["first_steps_dense_frac"] == 0.0
    for bad_off in (True, "2", -1):
        fake_self._qf_sparse_step_offset = bad_off
        with pytest.raises(ValueError):
            dial_opts_fn(fake_self)

    # Real source-mutation arms #21, #24, #26 (compile/exec mutated production code and assert RED)
    import inspect
    import textwrap

    def _compile_mutated_fn(fn, old: str, new: str, extra_globals: dict | None = None):
        src = textwrap.dedent(inspect.getsource(fn))
        assert old in src, f"mutation target not found in {fn.__name__}: {old!r}"
        mut_src = src.replace(old, new, 1)
        ns = dict(fn.__globals__)
        if extra_globals:
            ns.update(extra_globals)
        exec(compile(mut_src, f"<mutated:{fn.__name__}>", "exec"), ns)
        return ns[fn.__name__]

    # #21a: mutating utility_nodes._install_host_ram_release `available < target` -> `available < target + held`
    with tempfile.TemporaryDirectory() as td21:
        ckpt21 = Path(td21) / "m21.safetensors"
        ckpt21.write_bytes(b"\x00" * 32)
        st21 = os.stat(ckpt21)
        stat4_21 = (st21.st_size, st21.st_mtime_ns, st21.st_ino, st21.st_dev)
        GiB = 1 << 30
        mib_90_42 = 94_814_832
        lib21 = _FakeClipLib()
        h21 = _make_holder(mods, lib21, real_path=str(ckpt21), stat4=stat4_21)
        h21._cond_cache_bytes = mib_90_42
        mods.cn._CLIP_CACHE.clear()
        mods.cn._CLIP_CACHE[("m21",)] = SimpleNamespace(_qf_fast_clip_holder=h21)
        mm21 = SimpleNamespace(get_free_memory=lambda _d: 12 * GiB, current_loaded_models=[])
        cmm21 = SimpleNamespace(extra_ram_release=lambda _t, *_a, **_kw: 0)
        comfy21 = SimpleNamespace(model_management=mm21, memory_management=cmm21)
        swept_21 = [0]
        mut_install_hr = _compile_mutated_fn(
            mods.util._install_host_ram_release,
            "if available < target:",
            "if available < target + held:",
            extra_globals={
                "comfy": comfy21,
                "_dead_pipelines": lambda: (1, 12 * GiB),
                "_dead_vae_stats_safe": lambda: (0, 0),
                "_sweep_dead_pipelines": lambda *_a, **_k: swept_21.__setitem__(0, swept_21[0] + 1),
                "_clip_node_mod": lambda: mods.cn,
            },
        )
        try:
            with _patch_comfy_sys_modules(mm21, cmm21):
                mut_install_hr()
                cmm21.extra_ram_release(4 * GiB)
            with pytest.raises(AssertionError):
                assert swept_21[0] == 0
        finally:
            mods.cn._CLIP_CACHE.clear()
            h21.close()

        # #21b: mutating utility_nodes._install_vram_lifecycle_hooks to drop soft_unload_all_preserve_scope
        from qf_internal.nodes import unload_node as _unode21

        lib21b = _FakeClipLib()
        h21b = _make_holder(mods, lib21b, real_path=str(ckpt21), stat4=stat4_21)
        h21b._cond_cache_bytes = mib_90_42
        mm21b = SimpleNamespace(
            current_loaded_models=[],
            unload_all_models=lambda: None,
            free_memory=lambda *_a, **_kw: None,
            soft_empty_cache=lambda *_a, **_kw: None,
        )
        fake_fc21b = SimpleNamespace(
            live_clip_holders=lambda: [h21b],
            soft_unload_all_preserve_scope=mods.cn.soft_unload_all_preserve_scope,
        )
        mut_install_hooks = _compile_mutated_fn(
            mods.util._install_vram_lifecycle_hooks,
            'preserve_ctx = scope_fn() if callable(scope_fn) else contextlib.nullcontext()',
            "preserve_ctx = contextlib.nullcontext()",
            extra_globals={
                "_loaded_submodule": lambda name: _unode21 if name == "qf_unload" else None,
                "_clip_node_mod": lambda: mods.cn,
                "_active_cuda_device_indices": lambda: [],
                "_sweep_dead_pipelines": lambda *_a, **_k: None,
                "_sweep_dead_vae_safe": lambda *_a, **_k: None,
                "_clear_upscaler_cache_safe": lambda *_a, **_k: None,
                "_clear_detector_cache_safe": lambda *_a, **_k: None,
            },
        )
        try:
            with (
                _patch_comfy_sys_modules(mm21b),
                mock.patch.object(_unode21, "_loaded_submodule", side_effect=lambda name: fake_fc21b if name == "qf_fast_clip" else None),
                mock.patch.object(mods.creg.CACHE_REGISTRY, "release_pool", return_value=0),
                mock.patch.object(mods.creg.CACHE_REGISTRY, "offload_all_vram", return_value=0),
                mock.patch.object(_unode21.qfe, "live_vae_handles", return_value=[]),
                mock.patch.object(_unode21.qfe, "live_xfm_handles", return_value=[]),
            ):
                mut_install_hooks()
                mm21b.unload_all_models()
            with pytest.raises(AssertionError):
                assert h21b.cache_ram_bytes() == mib_90_42
        finally:
            h21b.close()

    # #24a: mutating qf_sol.Options.native to omit first_steps_dense_frac = 0.0
    qf_sol_src = (_REPO_ROOT / "qf_sol.py").read_text(encoding="utf-8")
    target_24a = '        if first_steps_dense == 0:\n            out["first_steps_dense_frac"] = 0.0\n'
    assert target_24a in qf_sol_src
    mut_sol_ns: dict = {}
    exec(compile(qf_sol_src.replace(target_24a, "", 1), "<mutated:qf_sol.py>", "exec"), mut_sol_ns)
    mut_s2 = mut_sol_ns["from_loader"](sparse_attn="fast").native(total_steps=2, step_offset=2)
    with pytest.raises(AssertionError):
        assert mut_s2.get("first_steps_dense_frac") == 0.0


def _run_progressive_sampler_stub(prog_mod, *, split_step: int, initial_offset=None, high_exc=None):
    seen_low: list[object] = []
    seen_high: list[object] = []
    sentinel = object()
    mm_low = SimpleNamespace()
    mm_high = SimpleNamespace()
    if initial_offset is not None:
        mm_high._qf_sparse_step_offset = initial_offset

    class _GuiderLow:
        def __init__(self, m):
            self.model_patcher = SimpleNamespace(model=m)

        def sample(self, _noise, latent, _sampler, _sigmas, callback=None, **_kw):
            seen_low.append(getattr(mm_low, "_qf_sparse_step_offset", sentinel))
            callback(split_step - 1, latent.clone(), latent.clone(), split_step)
            return latent

    class _GuiderHigh:
        def __init__(self, m):
            self.model_patcher = SimpleNamespace(model=m)

        def sample(self, _noise, latent, _sampler, _sigmas, callback=None, **_kw):
            seen_high.append(getattr(mm_high, "_qf_sparse_step_offset", sentinel))
            if high_exc is not None:
                raise high_exc
            callback(0, latent.clone(), latent.clone(), 1)
            return latent

    fake_mm = SimpleNamespace(soft_empty_cache=lambda: None)
    fake_csample = SimpleNamespace(
        prepare_noise=lambda x, _seed: torch.zeros_like(x),
        prepare_empty_noise=lambda x: torch.zeros_like(x),
    )
    fake_csamplers = SimpleNamespace(ksampler=lambda _name: SimpleNamespace(sample=lambda *_a, **_k: None))
    fake_cutils = SimpleNamespace(PROGRESS_BAR_ENABLED=False)
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    fake_comfy.sample = fake_csample
    fake_comfy.samplers = fake_csamplers
    fake_comfy.utils = fake_cutils

    x_low = torch.zeros((1, 4, 2, 4, 4), dtype=torch.float32)
    x_high = torch.zeros((1, 4, 2, 8, 8), dtype=torch.float32)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32)
    node = prog_mod.QuantFuncH3ProgressiveSampler()
    with (
        mock.patch.dict(
            sys.modules,
            {
                "comfy": fake_comfy,
                "comfy.model_management": fake_mm,
                "comfy.sample": fake_csample,
                "comfy.samplers": fake_csamplers,
                "comfy.utils": fake_cutils,
            },
        ),
        mock.patch.object(prog_mod, "_require_enhance_lib", return_value=object()),
        mock.patch.object(prog_mod, "_resolve_audio_and_noise_scales", return_value=(1.0, 1.0)),
        mock.patch.object(prog_mod, "_resolve_latent_format", return_value=None),
        mock.patch.object(prog_mod, "_plan_shared_model_refine_split", return_value=None),
        mock.patch.object(prog_mod, "_import_sampler_policy", return_value=None),
        mock.patch.object(prog_mod, "_import_qf_modules", return_value=(None, None, None)),
        mock.patch.object(
            prog_mod,
            "compute_progressive_handoff_native",
            return_value=(torch.zeros_like(x_high), None),
        ),
    ):
        try:
            node.sample(
                model=SimpleNamespace(model=mm_high),
                guider_low=_GuiderLow(mm_low),
                guider_high=_GuiderHigh(mm_high),
                sigmas=sigmas,
                latent_low={"samples": x_low},
                latent_high_template={"samples": x_high},
                noise_seed=42,
                split_step=split_step,
                upscale_method="nearest-exact",
                upscale_model="none",
                sharpness=1,
            )
        except RuntimeError:
            if high_exc is None:
                raise
    after = getattr(mm_high, "_qf_sparse_step_offset", sentinel)
    return seen_low, seen_high, after, sentinel


def test_progressive_sampler_wires_stage2_sparse_step_offset_and_restores():
    prog = _import_progressive_sampler()

    # Positive: Stage-1 untouched, Stage-2 sees _qf_sparse_step_offset == split_step, removed after return
    seen_low, seen_high, after, sentinel = _run_progressive_sampler_stub(prog, split_step=2)
    assert seen_low == [sentinel]
    assert seen_high == [2]
    assert after is sentinel

    # Exception safety: restores pre-existing offset value even when guider_high.sample raises
    seen_low_e, seen_high_e, after_e, sentinel_e = _run_progressive_sampler_stub(
        prog, split_step=2, initial_offset=7, high_exc=RuntimeError("stage2_boom")
    )
    assert seen_low_e == [sentinel_e]
    assert seen_high_e == [2]
    assert after_e == 7

    # Mutation arm #24b: removing _scoped_stage_sparse_offset(mm_high, split_step) in real source turns test RED
    prog_path = _REPO_ROOT / "qf_h3_progressive_sampler.py"
    prog_src = prog_path.read_text(encoding="utf-8")
    target_24b = "with _scoped_stage_refine(mm_high, s2_refine), _scoped_stage_sparse_offset(mm_high, split_step):"
    assert target_24b in prog_src
    mut_prog = types.ModuleType("qf_h3_progressive_sampler_mut24b")
    mut_prog.__file__ = str(prog_path)
    exec(
        compile(
            prog_src.replace(target_24b, "with _scoped_stage_refine(mm_high, s2_refine):", 1),
            "<mutated:qf_h3_progressive_sampler.py#24b>",
            "exec",
        ),
        mut_prog.__dict__,
    )
    _sl, sh_mut, _af, _sn = _run_progressive_sampler_stub(mut_prog, split_step=2)
    with pytest.raises(AssertionError):
        assert sh_mut == [2]


def test_upscaler_post_parallel_dtype_fallback_and_zero_vram():
    from qf_internal.vsr import h3_upscaler as up_mod

    prog = _import_progressive_sampler()
    # Pre-branch run_dev resolution honors parallel_config primary_device
    fake_mg = SimpleNamespace(primary_device_id=lambda _cfg, default=0: 2)
    with mock.patch.object(up_mod, "_qfmg", fake_mg):
        resolved = up_mod._resolve_upscaler_run_device(
            torch.device("cuda", 0), {"devices": [2, 3]}, torch
        )
    assert resolved == torch.device("cuda", 2)

    # auto -> BF16 on SM80+, FP32 on SM75/CPU; explicit bf16 on SM75 -> FP16
    with mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "auto"}):
        with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", side_effect=lambda d, _t: d.index == 2):
            assert up_mod._resolve_upscaler_env_dtype(torch.device("cuda", 2), torch)[0] == torch.bfloat16
            assert up_mod._resolve_upscaler_env_dtype(torch.device("cuda", 0), torch)[0] == torch.float32
            assert up_mod._resolve_compute_dtype(torch.device("cuda", 2)) == torch.bfloat16
            assert up_mod._resolve_compute_dtype(torch.device("cuda", 0)) == torch.float32
            assert up_mod._resolve_compute_dtype(torch.device("cpu")) == torch.float32
    with mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "bf16"}):
        with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=False):
            assert up_mod._resolve_upscaler_env_dtype(torch.device("cuda", 0), torch)[0] == torch.float16

    # Mutation arm #26a: mutating h3_upscaler._resolve_upscaler_env_dtype auto SM80+ branch back to fp32
    import inspect
    import textwrap

    up_fn_src = textwrap.dedent(inspect.getsource(up_mod._resolve_upscaler_env_dtype))
    target_26a = "return torch_mod.bfloat16, spec.dtype_bf16"
    assert target_26a in up_fn_src
    up_ns = dict(up_mod._resolve_upscaler_env_dtype.__globals__)
    exec(
        compile(up_fn_src.replace(target_26a, "return torch_mod.float32, spec.dtype_fp32", 1), "<mutated:h3_upscaler>", "exec"),
        up_ns,
    )
    with mock.patch.dict(os.environ, {"QF_UPSCALER_DTYPE": "auto"}):
        with mock.patch.object(up_mod, "_cuda_device_supports_native_bf16", return_value=True):
            with pytest.raises(AssertionError):
                assert up_ns["_resolve_upscaler_env_dtype"](torch.device("cuda", 0), torch)[0] == torch.bfloat16

    # _upscale_video_x0 unloads upscaler VRAM in finally on BOTH success and exception
    unload_calls = [0]
    fake_up = SimpleNamespace(
        resolve_latent_upscale_model_path=lambda _name, _fp: "/tmp/up.safetensors",
        upscale_video_latent=lambda x, *_a, **_k: x.clone(),
        unload_native_upscaler_cache_vram=lambda: unload_calls.__setitem__(0, unload_calls[0] + 1),
    )
    x = torch.zeros((1, 4, 2, 4, 4), dtype=torch.float32)
    with mock.patch.object(prog, "_import_qf_modules", return_value=(None, None, fake_up)):
        out = prog._upscale_video_x0(
            x, 8, 8, upscale_method="bicubic", upscale_model="m.st", sharpness=1
        )
        assert out.shape == (1, 4, 2, 4, 4)
        assert unload_calls[0] == 1

        fake_up.upscale_video_latent = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("up_fail"))
        with pytest.raises(RuntimeError, match="up_fail"):
            prog._upscale_video_x0(
                x, 8, 8, upscale_method="bicubic", upscale_model="m.st", sharpness=1
            )
        assert unload_calls[0] == 2

    # Mutation arm #26b: removing finally unload_native_upscaler_cache_vram() from real _upscale_video_x0 turns RED
    upx_src = textwrap.dedent(inspect.getsource(prog._upscale_video_x0))
    target_26b = "            if callable(unload_fn) and ("
    assert target_26b in upx_src
    prog_ns = dict(prog._upscale_video_x0.__globals__)
    prog_ns["_import_qf_modules"] = lambda: (None, None, fake_up)
    exec(
        compile(upx_src.replace("                unload_fn()", "                pass", 1), "<mutated:_upscale_video_x0>", "exec"),
        prog_ns,
    )
    unload_calls[0] = 0
    fake_up.upscale_video_latent = lambda x_in, *_a, **_k: x_in.clone()
    prog_ns["_upscale_video_x0"](x, 8, 8, upscale_method="bicubic", upscale_model="m.st", sharpness=1)
    with pytest.raises(AssertionError):
        assert unload_calls[0] == 1


def test_deferred_soft_retire_runs_when_last_concurrent_resident_vram_call_exits(tmp_path: Path):
    """Regression: deferred soft retire requested during resident_vram_bytes() MUST run when last call exits."""
    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "clip_def_res.safetensors"
    ckpt.write_bytes(b"0" * 64)
    st = ckpt.stat()
    stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)

    entered_1 = threading.Event()
    entered_2 = threading.Event()
    release_1 = threading.Event()
    release_2 = threading.Event()
    call_num = [0]
    call_lock = threading.Lock()

    class _BlockingResLib(_FakeClipLib):
        def qf_clip_resident_vram_bytes(self, _h, out_b):
            with call_lock:
                call_num[0] += 1
                idx = call_num[0]
            if idx == 1:
                entered_1.set()
                assert release_1.wait(timeout=3.0)
            else:
                entered_2.set()
                assert release_2.wait(timeout=3.0)
            ctypes.cast(out_b, ctypes.POINTER(ctypes.c_uint64)).contents.value = 128 << 20
            return mods.cn._qf_capi.QF_OK

    lib = _BlockingResLib()
    holder = _make_holder(mods, lib, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    res_vals: list[int] = []
    t1 = threading.Thread(target=lambda: res_vals.append(holder.resident_vram_bytes()))
    t2 = threading.Thread(target=lambda: res_vals.append(holder.resident_vram_bytes()))
    t1.start()
    assert entered_1.wait(timeout=3.0)
    t2.start()
    assert entered_2.wait(timeout=3.0)

    # While both resident_vram_bytes() calls are active, retire_for_full_unload returns False -> request deferred retire
    assert holder.retire_for_full_unload(non_blocking=True, preserve_caches=True) is False
    holder.request_deferred_retire(preserve_caches=True)
    assert holder._deferred_soft_retire is True

    # Exiting first concurrent call (active_native_calls 2 -> 1) MUST NOT retire yet
    release_1.set()
    t1.join(timeout=3.0)
    assert holder.clip_handle is not None
    assert lib.destroy_calls == 0
    assert holder._deferred_soft_retire is True

    # Exiting last concurrent call (active_native_calls 1 -> 0) MUST immediately run deferred soft retire!
    release_2.set()
    t2.join(timeout=3.0)
    assert holder.clip_handle is None
    assert lib.destroy_calls == 1
    assert holder._deferred_soft_retire is False
    assert holder._retired_for_reopen is True
    assert res_vals == [128 << 20, 128 << 20]
    holder.close()


def test_mark_deferred_soft_retire_idle_toctou_stats_probe_and_connected_only_busy(tmp_path: Path):
    """Regression: (1) mark_deferred_soft_retire retires immediately if already idle (closes TOCTOU);
    (2) should_retire_on_idle_unload / _probe_stats_json_nonblocking consumes deferred retire registered during stats call;
    (3) unload_node._release_single_handle (connected_only) registers deferred retire when FastCLIP is busy."""
    from qf_internal.nodes import unload_node as unode

    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "clip_toctou.safetensors"
    ckpt.write_bytes(b"0" * 64)
    st = ckpt.stat()
    stat4 = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)

    # (1) mark_deferred_soft_retire when already idle retires immediately (0 stranding)
    lib1 = _FakeClipLib()
    h1 = _make_holder(mods, lib1, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    assert h1.mark_deferred_soft_retire(preserve_caches=True) is True
    assert h1.clip_handle is None
    assert lib1.destroy_calls == 1
    assert h1._deferred_soft_retire is False
    h1.close()

    # (2) Deferred retire registered while _probe_stats_json_nonblocking() runs executes immediately upon probe exit
    stats_entered = threading.Event()
    stats_release = threading.Event()

    class _BlockingStatsLib(_FakeClipLib):
        def qf_clip_get_stats(self, _h, buf, cap, out_len):
            stats_entered.set()
            assert stats_release.wait(timeout=3.0)
            payload = b'{"direct_streaming": false, "host_weight_backup_bytes": 1024}'
            ctypes.memmove(buf, payload, len(payload))
            ctypes.cast(out_len, ctypes.POINTER(ctypes.c_size_t)).contents.value = len(payload)
            return mods.cn._qf_capi.QF_OK

    lib2 = _BlockingStatsLib()
    h2 = _make_holder(mods, lib2, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    probe_out: list[Any] = []
    t_stats = threading.Thread(target=lambda: probe_out.append(h2._probe_stats_json_nonblocking()))
    t_stats.start()
    assert stats_entered.wait(timeout=3.0)
    assert h2.retire_for_full_unload(non_blocking=True, preserve_caches=True) is False
    assert h2.mark_deferred_soft_retire(preserve_caches=True) is False
    assert h2._deferred_soft_retire is True
    stats_release.set()
    t_stats.join(timeout=3.0)
    assert h2.clip_handle is None
    assert lib2.destroy_calls == 1
    assert h2._deferred_soft_retire is False
    h2.close()

    # (3) connected_only (_release_single_handle) registers deferred retire (preserve_caches=False) when FastCLIP is busy
    lib3 = _FakeClipLib()
    h3 = _make_holder(mods, lib3, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    h3._encoding_depth = 1
    try:
        f3, r3 = unode._release_single_handle(h3)
        assert (f3, r3) == (0, False)
        assert h3._deferred_soft_retire is True
        assert h3._deferred_soft_retire_preserve is False
    finally:
        h3._encoding_depth = 0
        h3.close()

    # (4) Consecutive overlapping queries A -> B handoff during deferred retire MUST NOT strand handle!
    q_a_in = threading.Event()
    q_a_go = threading.Event()
    q_b_in = threading.Event()
    q_b_go = threading.Event()

    class _TwoQueryLib(_FakeClipLib):
        def __init__(self):
            super().__init__()
            self.res_calls = 0

        def qf_clip_resident_vram_bytes(self, _h, out_bytes):
            self.res_calls += 1
            idx = self.res_calls
            if idx == 1:
                q_a_in.set()
                assert q_a_go.wait(timeout=3.0)
            elif idx == 2:
                q_b_in.set()
                assert q_b_go.wait(timeout=3.0)
            ctypes.cast(out_bytes, ctypes.POINTER(ctypes.c_uint64)).contents.value = 134217728
            return mods.cn._qf_capi.QF_OK

    lib4 = _TwoQueryLib()
    h4 = _make_holder(mods, lib4, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    t_a = threading.Thread(target=lambda: h4.resident_vram_bytes(non_blocking=False))
    t_a.start()
    assert q_a_in.wait(timeout=3.0)
    # Register deferred retire while A is active
    assert h4.mark_deferred_soft_retire(preserve_caches=True) is False
    assert h4._deferred_soft_retire is True
    # Start overlapping query B BEFORE A finishes
    t_b = threading.Thread(target=lambda: h4.resident_vram_bytes(non_blocking=False))
    t_b.start()
    assert q_b_in.wait(timeout=3.0)
    # Let A finish while B is still active -> handle stays alive until B exits
    q_a_go.set()
    t_a.join(timeout=3.0)
    assert h4.clip_handle is not None
    assert lib4.destroy_calls == 0
    # Let B finish -> deferred retire MUST fire now (zero stranding!)
    q_b_go.set()
    t_b.join(timeout=3.0)
    assert h4.clip_handle is None
    assert lib4.destroy_calls == 1
    assert h4._deferred_soft_retire is False
    h4.close()

    # (5) Live-snapshot busy->idle race in unload_all_cached_fast_clips reports true non-zero freed bytes!
    class _FixedVramLib(_FakeClipLib):
        def qf_clip_resident_vram_bytes(self, _h, out_bytes):
            ctypes.cast(out_bytes, ctypes.POINTER(ctypes.c_uint64)).contents.value = 134217728
            return mods.cn._qf_capi.QF_OK

    lib5 = _FixedVramLib()
    h5 = _make_holder(mods, lib5, real_path=str(ckpt), stat4=stat4, lazy_open=False)
    orig_mark = h5.mark_deferred_soft_retire

    def _race_idle_then_mark(*, preserve_caches=True, run_post_unload_cb=True):
        # Simulate Query A finishing right between the busy check and mark_deferred_soft_retire()
        h5._active_native_calls = 0
        return orig_mark(preserve_caches=preserve_caches, run_post_unload_cb=run_post_unload_cb)

    h5._active_native_calls = 1
    h5.mark_deferred_soft_retire = _race_idle_then_mark  # type: ignore[method-assign]
    cb_hits = [0]
    h5._post_unload_cb = lambda: cb_hits.__setitem__(0, cb_hits[0] + 1)
    try:
        ctx5 = types.SimpleNamespace(preserve_small_cpu_caches=False, keep_handles=(), device_id=None)
        freed_b = mods.cn._release_clip_caches(ctx5)
        assert freed_b == 134217728, f"expected 134217728 freed bytes on busy->idle race, got {freed_b}"
        assert h5.clip_handle is None
        assert lib5.destroy_calls == 1
        assert cb_hits[0] == 1
    finally:
        h5._active_native_calls = 0
        h5.close()


def test_p1_sub_forward_cache_mru_touch_and_capi_constants(tmp_path: Path) -> None:
    """P1: store_sub_forward_cache & lookup_sub_forward_cache update _last_cache_touch_ns for 256 MiB MRU selection."""
    import qf_capi
    from qf_internal.capi import structs as capi_structs

    # C-API constants & qf_clip_get_stats writable buffer arg1 (c_void_p) + frozen 35-symbol __all__
    assert len(qf_capi.__all__) == 35
    assert qf_capi.QF_DTYPE_FP4_E2M1_PACKED == 7
    assert capi_structs.QF_DTYPE_FP4_E2M1_PACKED == 7
    assert qf_capi.QF_VAE_COLOR_RGB_U8 == 2
    assert qf_capi.QF_VAE_COLOR_RGB_NEG1_1 == 3
    assert qf_capi.QF_VAE_TEMPORAL_AUTO == 0
    assert qf_capi.QF_VAE_TEMPORAL_SOL_ALIGNED == 1
    assert qf_capi.QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS == 2
    for sym in (
        "QF_VAE_COLOR_RGB_U8",
        "QF_VAE_COLOR_RGB_NEG1_1",
        "QF_VAE_TEMPORAL_AUTO",
        "QF_VAE_TEMPORAL_SOL_ALIGNED",
        "QF_VAE_TEMPORAL_CAUSAL_CONTINUOUS",
    ):
        assert getattr(capi_structs, sym) == getattr(qf_capi, sym)
    clip_sig_map = {n: (rt, ats) for n, rt, ats in qf_capi._OPTIONAL_CLIP_CAPI_SIGNATURES}
    assert clip_sig_map["qf_clip_get_stats"][1][1] is ctypes.c_void_p

    # FastCLIP sub_forward_cache MRU touch test driving real store_sub_forward_cache + lookup_sub_forward_cache
    mods = _load_comfy_stubs_and_modules()
    ckpt = tmp_path / "mru_clip.safetensors"
    ckpt.write_bytes(b"mru_clip")
    st = os.stat(ckpt)
    stat4 = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

    lib_a = _FakeClipLib()
    lib_b = _FakeClipLib()
    h_a = _make_holder(mods, lib_a, real_path=str(ckpt), stat4=stat4)
    h_b = _make_holder(mods, lib_b, real_path=str(ckpt), stat4=stat4)
    try:
        # Force deterministic monotonic clock so we test real store + lookup updates without sleep flakiness
        clock = [1000]

        def _tick() -> int:
            clock[0] += 100
            return clock[0]

        digest_a = b"a" * 16
        digest_b = b"b" * 16
        # ~100 bytes tensor each; we set max_bytes to fit exactly 1 holder so MRU tie-breaking is decisive
        t_a = torch.ones((1, 16, 16), dtype=torch.float32)
        t_b = torch.ones((1, 16, 16), dtype=torch.float32)

        with mock.patch.object(mods.hl.time, "monotonic_ns", side_effect=_tick):
            # 1) Store A first (t=1100), then store B (t=1200) -> B is MRU
            h_a.store_sub_forward_cache(digest_a, t_a, torch)
            t_after_store_a = h_a._last_cache_touch_ns
            h_b.store_sub_forward_cache(digest_b, t_b, torch)
            t_after_store_b = h_b._last_cache_touch_ns
            assert t_after_store_b > t_after_store_a

            cap_one = h_a.cache_ram_bytes()
            assert cap_one > 0 and cap_one == h_b.cache_ram_bytes()
            kept_before_lookup = mods.hl.select_soft_keep_holder_ids([h_a, h_b], max_bytes=cap_one)
            assert kept_before_lookup == {id(h_b)}, f"expected B kept before lookup, got {kept_before_lookup}"

            # 2) Lookup A hit -> updates h_a._last_cache_touch_ns (t=1300 > 1200) -> A becomes MRU!
            hit, val = h_a.lookup_sub_forward_cache(digest_a, torch)
            assert hit is True and isinstance(val, torch.Tensor)
            assert h_a._last_cache_touch_ns > t_after_store_b

            kept_after_lookup = mods.hl.select_soft_keep_holder_ids([h_a, h_b], max_bytes=cap_one)
            assert kept_after_lookup == {id(h_a)}, f"expected A kept after sub_forward lookup hit, got {kept_after_lookup}"

            # 3) Cache miss does NOT bump _last_cache_touch_ns
            prev_b = h_b._last_cache_touch_ns
            miss, _ = h_b.lookup_sub_forward_cache(b"z" * 16, torch)
            assert miss is False and h_b._last_cache_touch_ns == prev_b
    finally:
        h_a.close()
        h_b.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
