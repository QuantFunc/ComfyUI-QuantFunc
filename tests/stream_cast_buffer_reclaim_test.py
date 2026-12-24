#!/usr/bin/env python3
"""Unit and mutation tests for single-source `release_comfy_stream_cast_buffers()` lifecycle wiring."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import weakref

_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

import torch  # noqa: E402

import qf_engine as qfe  # noqa: E402
from qf_internal.clip import comfy_adapter as qf_ca  # noqa: E402
from qf_internal.runtime_policy import handle as qf_hd  # noqa: E402


class _FakeStream:
    """Hashable stream stub matching torch.cuda.Stream dict-key semantics."""

    def __init__(self, on_sync) -> None:
        self._on_sync = on_sync

    def synchronize(self) -> None:
        self._on_sync()


class _FakeHolder:
    """Weak-referenceable holder stub."""

    def __init__(self, on_unload) -> None:
        self._on_unload = on_unload

    def unload_vram(self) -> None:
        self._on_unload()


class _FakeCastBuf:
    """Weak-referenceable buffer stub simulating a large GPU int8 cast buffer."""

    def __init__(self, nbytes: int) -> None:
        self._nbytes = int(nbytes)

    def numel(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return 1


def _make_cmm(
    buf_map,
    *,
    largest=("ref_obj", 1024),
    sync_log: list[str] | None = None,
    with_largest: bool = True,
    soft_raises: Exception | None = None,
):
    log = sync_log if sync_log is not None else []
    cmm = types.SimpleNamespace(
        STREAM_CAST_BUFFERS=buf_map,
        CROSS_STEP_STATE={"keep": 1},
        DIRTY_MMAPS={"keep": 2},
        STREAM_AIMDO_CAST_BUFFERS={"keep": 3},
        current_loaded_models=[],
        synchronize=lambda: log.append("cmm_sync"),
        soft_empty_cache=(
            (lambda: (_ for _ in ()).throw(soft_raises))
            if soft_raises is not None
            else (lambda: log.append("soft_empty_cache"))
        ),
    )
    if with_largest:
        cmm.LARGEST_CASTED_WEIGHT = largest
    return cmm, log


def _compile_mutated(func, transform):
    fn = inspect.unwrap(func)
    src = inspect.getsource(fn)
    mutated = transform(src)
    assert mutated != src, f"mutation had no effect on {fn.__name__}"
    ns = dict(fn.__globals__)
    exec(compile(mutated, f"<mutant:{fn.__name__}>", "exec"), ns)  # noqa: S102
    return ns[fn.__name__]


class StreamCastBufferReclaimTests(unittest.TestCase):
    def test_release_syncs_before_clear_resets_largest_and_drops_refs(self) -> None:
        events: list[str] = []

        class _TrackedDict(dict):
            def clear(self) -> None:
                events.append("clear")
                super().clear()

        s1 = _FakeStream(lambda: events.append("s1_sync"))
        s2 = _FakeStream(lambda: events.append("s2_sync"))
        b1 = _FakeCastBuf(1470 * 1024 * 1024)
        b2 = _FakeCastBuf(735 * 1024 * 1024)
        r1, r2 = weakref.ref(b1), weakref.ref(b2)
        buf_map = _TrackedDict({s1: b1, s2: b2})
        cmm, _ = _make_cmm(buf_map, largest=(object(), 1470 * 1024 * 1024), sync_log=events)
        del b1, b2

        empty_calls = [0]

        def _empty_check() -> None:
            empty_calls[0] += 1
            # Refs MUST already be gone when empty_cache runs
            self.assertIsNone(r1())
            self.assertIsNone(r2())
            events.append("empty_cache")

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                synchronize=lambda: events.append("cuda_sync"),
                empty_cache=_empty_check,
            )
        )

        self.assertEqual(qfe.comfy_stream_cast_buffer_bytes(cmm), (1470 + 735) * 1024 * 1024)
        freed = qfe.release_comfy_stream_cast_buffers(
            cmm, fake_torch, flush_cache=True, use_soft_empty_cache=False
        )
        self.assertEqual(freed, (1470 + 735) * 1024 * 1024)
        self.assertEqual(events, ["s1_sync", "s2_sync", "cmm_sync", "clear", "empty_cache"])
        self.assertEqual(buf_map, {})
        self.assertEqual(cmm.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertEqual(empty_calls[0], 1)
        # Surgical: untouched ComfyUI state
        self.assertEqual(cmm.CROSS_STEP_STATE, {"keep": 1})
        self.assertEqual(cmm.DIRTY_MMAPS, {"keep": 2})
        self.assertEqual(cmm.STREAM_AIMDO_CAST_BUFFERS, {"keep": 3})

    def test_empty_stream_cast_buffers_is_zero_sync_noop(self) -> None:
        events: list[str] = []
        sentinel_largest = ("keep_ref", 999)
        cmm, _ = _make_cmm({}, largest=sentinel_largest, sync_log=events)
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                synchronize=lambda: events.append("cuda_sync"),
                empty_cache=lambda: events.append("empty_cache"),
            )
        )
        self.assertEqual(qfe.comfy_stream_cast_buffer_bytes(cmm), 0)
        self.assertEqual(
            qfe.release_comfy_stream_cast_buffers(cmm, fake_torch, flush_cache=True, use_soft_empty_cache=True),
            0,
        )
        self.assertEqual(events, [])
        self.assertEqual(cmm.LARGEST_CASTED_WEIGHT, sentinel_largest)

    def test_reclaim_comfy_vram_for_stage_clears_cast_buffers_before_model_eviction(self) -> None:
        gib = 1024 * 1024 * 1024
        buf_bytes = 2 * gib
        evict_calls = [0]
        events: list[str] = []
        buf_map = {_FakeStream(lambda: events.append("stream_sync")): _FakeCastBuf(buf_bytes)}
        lm = types.SimpleNamespace(
            model=types.SimpleNamespace(load_device=torch.device("cpu")),
            model_memory=lambda: 4 * gib,
            model_loaded_weight_memory=4 * gib,
            is_dead=lambda: False,
            model_unload=lambda *_a, **_kw: evict_calls.__setitem__(0, evict_calls[0] + 1),
        )
        cmm, _ = _make_cmm(buf_map, largest=("ref", buf_bytes), sync_log=events)
        cmm.current_loaded_models = [lm]

        def _mem_info(_dev):
            # Free rises from 3.2 GiB to 5.2 GiB once STREAM_CAST_BUFFERS is cleared
            free = 3_200_000_000 if buf_map else 5_200_000_000
            return (free, 6 * gib)

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            mem_get_info=_mem_info,
            memory_reserved=lambda _d: 0,
            memory_allocated=lambda _d: 0,
            empty_cache=lambda: events.append("empty_cache"),
            synchronize=lambda: events.append("cuda_sync"),
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda, device=torch.device)

        with (
            mock.patch.dict(sys.modules, {"torch": fake_torch, "comfy.model_management": cmm}),
            mock.patch.object(qf_hd, "_idle_eviction_candidates", return_value=[lm]),
        ):
            got = qf_hd.reclaim_comfy_vram_for_stage(4_500_000_000, torch.device("cuda", 0))

        self.assertEqual(got, 5_200_000_000)
        self.assertEqual(buf_map, {})
        self.assertEqual(cmm.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertEqual(evict_calls[0], 0)  # Satisfied without evicting resident model!
        self.assertIn("stream_sync", events)
        self.assertIn("soft_empty_cache", events)

    def test_host_oom_reclaim_trampoline_clears_cast_buffers_without_soft_empty_cache(self) -> None:
        events: list[str] = []
        buf_map = {_FakeStream(lambda: events.append("s_sync")): _FakeCastBuf(512 * 1024 * 1024)}
        cmm, _ = _make_cmm(buf_map, largest=("big", 512 * 1024 * 1024), sync_log=events)
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                empty_cache=lambda: events.append("empty_cache"),
                synchronize=lambda: events.append("cuda_sync"),
            ),
            device=torch.device,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "comfy.model_management": cmm}):
            qf_hd._host_oom_reclaim_trampoline(None)

        self.assertEqual(buf_map, {})
        self.assertEqual(cmm.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertIn("empty_cache", events)
        self.assertNotIn("soft_empty_cache", events)

    def test_aux_vram_guard_cast_buffer_release_matrix_and_oom_retry(self) -> None:
        mib = 1024 * 1024
        cuda_dev = torch.device("cuda", 0)

        class _CudaArg:
            def __init__(self) -> None:
                self.device = cuda_dev

        class _AuxMod(torch.nn.Module):
            def __init__(self, on_fwd) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((18 * mib,), dtype=torch.float32), requires_grad=False)
                self._on_fwd = on_fwd

            def forward(self, x=None, **kwargs):
                return self._on_fwd(x, **kwargs)

        class _Host(torch.nn.Module):
            def __init__(self, aux) -> None:
                super().__init__()
                self.proj = aux

        def _make_fake_torch(free_box: list[int], events: list[str]):
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
            return types.SimpleNamespace(
                nn=torch.nn,
                Tensor=torch.Tensor,
                device=torch.device,
                cuda=types.SimpleNamespace(
                    OutOfMemoryError=oom_cls,
                    is_available=lambda: True,
                    is_initialized=lambda: True,
                    mem_get_info=lambda _d: (free_box[0], 6 * 1024 * mib),
                    empty_cache=lambda: events.append("empty_cache"),
                    synchronize=lambda: events.append("cuda_sync"),
                ),
            )

        # (a) frame[0] == True (_post_cleanup) releases STREAM_CAST_BUFFERS before cache flush
        events_a: list[str] = []
        free_a = [64 * mib]
        buf_a = {_FakeStream(lambda: events_a.append("s_sync")): _FakeCastBuf(200 * mib)}
        cmm_a, _ = _make_cmm(buf_a, sync_log=events_a)
        holder_a = _FakeHolder(lambda: events_a.append("unload_holder"))
        host_a = _Host(_AuxMod(lambda _x: "ok_a"))
        fake_t_a = _make_fake_torch(free_a, events_a)
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_a}):
            qf_ca.install_aux_vram_guard(host_a, holder_a, fake_t_a, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                self.assertEqual(host_a.proj(_CudaArg()), "ok_a")
        self.assertEqual(buf_a, {})
        self.assertEqual(cmm_a.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertIn("s_sync", events_a)
        self.assertIn("soft_empty_cache", events_a)

        # (b) frame[0] == False (pre-fwd ample, post-fwd 2.2 GiB cast buf pushes phys_free < req_free) + kwargs-only
        events_b: list[str] = []
        free_b = [4096 * mib]
        buf_b: dict[object, object] = {}
        cmm_b, _ = _make_cmm(buf_b, sync_log=events_b)

        def _alloc_cast_b(_x, **_kw):
            buf_b[_FakeStream(lambda: events_b.append("s_sync"))] = _FakeCastBuf(2205 * mib)
            cmm_b.LARGEST_CASTED_WEIGHT = ("big_w", 1470 * mib)
            free_b[0] = 300 * mib  # below req_free
            return "ok_b"

        holder_b = _FakeHolder(lambda: events_b.append("unload_holder"))
        host_b = _Host(_AuxMod(_alloc_cast_b))
        fake_t_b = _make_fake_torch(free_b, events_b)
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_b}):
            qf_ca.install_aux_vram_guard(host_b, holder_b, fake_t_b, min_aux_bytes=64 * mib)
            with mock.patch.object(
                qf_ca,
                "_find_cuda_device_for_call",
                side_effect=lambda _m, a, kw: cuda_dev if (a or kw) else None,
            ):
                self.assertEqual(host_b.proj(inp=_CudaArg()), "ok_b")
        self.assertNotIn("unload_holder", events_b)
        self.assertEqual(buf_b, {})
        self.assertEqual(cmm_b.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertIn("soft_empty_cache", events_b)

        # (c) Ample VRAM post-forward (phys_free >= req_free): STREAM_CAST_BUFFERS stays WARM (zero churn)
        events_c: list[str] = []
        free_c = [16 * 1024 * mib]
        buf_c: dict[object, object] = {}
        cmm_c, _ = _make_cmm(buf_c, sync_log=events_c)

        def _alloc_cast_c(_x, **_kw):
            buf_c[_FakeStream(lambda: events_c.append("s_sync"))] = _FakeCastBuf(2205 * mib)
            cmm_c.LARGEST_CASTED_WEIGHT = ("warm_w", 1470 * mib)
            free_c[0] = 14 * 1024 * mib
            return "ok_c"

        holder_c = _FakeHolder(lambda: events_c.append("unload_holder"))
        host_c = _Host(_AuxMod(_alloc_cast_c))
        fake_t_c = _make_fake_torch(free_c, events_c)
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_c}):
            qf_ca.install_aux_vram_guard(host_c, holder_c, fake_t_c, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                self.assertEqual(host_c.proj(_CudaArg()), "ok_c")
        self.assertEqual(len(buf_c), 1)
        self.assertEqual(cmm_c.LARGEST_CASTED_WEIGHT, ("warm_w", 1470 * mib))
        self.assertEqual(events_c, [])

        # (d) Direct aux_mod.forward() (bypassing nn.Module hooks) releases cast buffers post-aux when tight
        events_d: list[str] = []
        free_d = [4096 * mib]
        buf_d: dict[object, object] = {}
        cmm_d, _ = _make_cmm(buf_d, sync_log=events_d)

        def _alloc_cast_d(_x, **_kw):
            buf_d[_FakeStream(lambda: events_d.append("s_sync"))] = _FakeCastBuf(200 * mib)
            free_d[0] = 128 * mib
            return "ok_d"

        host_d = _Host(_AuxMod(_alloc_cast_d))
        fake_t_d = _make_fake_torch(free_d, events_d)
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_d}):
            qf_ca.install_aux_vram_guard(host_d, holder_c, fake_t_d, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                self.assertEqual(host_d.proj.forward(_CudaArg()), "ok_d")
        self.assertEqual(buf_d, {})
        self.assertIn("s_sync", events_d)

        # (e) _guarded_forward OOM retry releases STREAM_CAST_BUFFERS BEFORE unloading holder & retrying
        events_e: list[str] = []
        free_e = [4096 * mib]
        buf_e = {_FakeStream(lambda: events_e.append("s_sync")): _FakeCastBuf(300 * mib)}
        cmm_e, _ = _make_cmm(buf_e, sync_log=events_e)
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        attempts = [0]

        def _oom_once(_x, **_kw):
            attempts[0] += 1
            if attempts[0] == 1:
                raise oom_cls("CUDA out of memory")
            return "recovered"

        holder_e = _FakeHolder(lambda: events_e.append("unload_holder"))
        host_e = _Host(_AuxMod(_oom_once))
        fake_t_e = _make_fake_torch(free_e, events_e)
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_e}):
            qf_ca.install_aux_vram_guard(host_e, holder_e, fake_t_e, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                self.assertEqual(host_e.proj(_CudaArg()), "recovered")
        self.assertEqual(attempts[0], 2)
        self.assertEqual(buf_e, {})
        self.assertLess(events_e.index("s_sync"), events_e.index("unload_holder"))

    def test_negative_edge_cases_and_mutations(self) -> None:
        # Missing / non-dict STREAM_CAST_BUFFERS -> returns 0 safely
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(types.SimpleNamespace()), 0)
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(types.SimpleNamespace(STREAM_CAST_BUFFERS=[])), 0)
        self.assertEqual(qfe.comfy_stream_cast_buffer_bytes(types.SimpleNamespace(STREAM_CAST_BUFFERS="bad")), 0)

        # Minimal mock without LARGEST_CASTED_WEIGHT is NOT polluted; stream sync error still clears dict
        bad_stream = _FakeStream(lambda: (_ for _ in ()).throw(RuntimeError("sync boom")))
        buf_map = {bad_stream: _FakeCastBuf(256)}
        minimal_cmm = types.SimpleNamespace(STREAM_CAST_BUFFERS=buf_map)
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(minimal_cmm, flush_cache=False), 256)
        self.assertEqual(buf_map, {})
        self.assertFalse(hasattr(minimal_cmm, "LARGEST_CASTED_WEIGHT"))

        # soft_empty_cache error falls back to torch.cuda.empty_cache()
        ec_calls = [0]
        buf_map2 = {_FakeStream(lambda: None): _FakeCastBuf(128)}
        cmm_err, _ = _make_cmm(buf_map2, soft_raises=RuntimeError("soft boom"))
        fake_t = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: ec_calls.__setitem__(0, ec_calls[0] + 1)))
        self.assertEqual(
            qfe.release_comfy_stream_cast_buffers(cmm_err, fake_t, flush_cache=True, use_soft_empty_cache=True),
            128,
        )
        self.assertEqual(ec_calls[0], 1)

        # Mutation M1: omitting largest-marker reset leaves stale (ref, size)
        mut_m1 = _compile_mutated(
            qf_hd._release_comfy_cast_buffer_map,
            lambda s: s.replace("setattr(eff_cmm, largest_attr, (None, 0))", "pass", 1),
        )
        bm = {None: _FakeCastBuf(64)}
        cmm_m1, _ = _make_cmm(bm, largest=("stale_ref", 64))
        mut_m1(
            cmm_m1,
            None,
            map_attr="STREAM_CAST_BUFFERS",
            largest_attr="LARGEST_CASTED_WEIGHT",
            flush_cache=False,
        )
        self.assertEqual(bm, {})
        self.assertEqual(cmm_m1.LARGEST_CASTED_WEIGHT, ("stale_ref", 64))

        # Mutation M2: removing _maybe_release_cast_buffers_post_aux call leaks 2.2 GiB when frame[0] == False
        mut_m2 = _compile_mutated(
            qf_ca.install_aux_vram_guard,
            lambda s: s.replace(
                "_maybe_release_cast_buffers_post_aux(m, cuda_dev, _t_mod)",
                "pass",
                1,
            ),
        )
        mib = 1024 * 1024
        cuda_dev = torch.device("cuda", 0)
        free_m = [4096 * mib]
        buf_m: dict[object, object] = {}
        cmm_m, _ = _make_cmm(buf_m)

        class _Aux(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((18 * mib,), dtype=torch.float32), requires_grad=False)

            def forward(self, _x):
                buf_m[None] = _FakeCastBuf(2205 * mib)
                free_m[0] = 200 * mib
                return "ok"

        class _H(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = _Aux()

        host_m = _H()
        fake_t_m = types.SimpleNamespace(
            nn=torch.nn,
            Tensor=torch.Tensor,
            device=torch.device,
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                mem_get_info=lambda _d: (free_m[0], 6 * 1024 * mib),
                empty_cache=lambda: None,
                synchronize=lambda: None,
            ),
        )
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_m}):
            mut_m2(host_m, _FakeHolder(lambda: None), fake_t_m, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                host_m.proj(types.SimpleNamespace(device=cuda_dev))
        self.assertEqual(len(buf_m), 1)  # mutant leaked 2205 MiB!

    def test_defect_l1_l2_c1_branches_capture_guard_and_recursive_hooks(self) -> None:
        mib = 1024 * 1024
        cuda_dev = torch.device("cuda", 0)

        # (1) Broken buffer object whose numel() raises -> _stream_cast_buf_nbytes returns 0 safely
        class _BrokenBuf:
            def numel(self) -> int:
                raise RuntimeError("numel boom")

            def element_size(self) -> int:
                return 4

        self.assertEqual(qf_hd._stream_cast_buf_nbytes(_BrokenBuf()), 0)
        bm_broken = {_FakeStream(lambda: None): _BrokenBuf()}
        cmm_broken, _ = _make_cmm(bm_broken, largest=("r", 10))
        self.assertEqual(qfe.comfy_stream_cast_buffer_bytes(cmm_broken), 0)
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(cmm_broken, None, flush_cache=False), 0)
        self.assertEqual(bm_broken, {})
        self.assertEqual(cmm_broken.LARGEST_CASTED_WEIGHT, (None, 0))

        # (2) eff_cmm lacking .synchronize falls back to torch_mod.cuda.synchronize() gated by is_available + is_initialized
        sync_events: list[str] = []
        bm_fb = {None: _FakeCastBuf(64)}
        cmm_no_sync = types.SimpleNamespace(STREAM_CAST_BUFFERS=bm_fb)
        torch_uninit = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: False,
                synchronize=lambda: sync_events.append("uninit_sync"),
            )
        )
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(cmm_no_sync, torch_uninit, flush_cache=False), 64)
        self.assertEqual(sync_events, [])

        bm_fb2 = {None: _FakeCastBuf(128)}
        cmm_no_sync2 = types.SimpleNamespace(STREAM_CAST_BUFFERS=bm_fb2)
        torch_init = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                synchronize=lambda: sync_events.append("init_sync"),
            )
        )
        self.assertEqual(qfe.release_comfy_stream_cast_buffers(cmm_no_sync2, torch_init, flush_cache=False), 128)
        self.assertEqual(sync_events, ["init_sync"])

        # (3) CUDA Graph capture fail-closed + M3 mutation kill
        cap_events: list[str] = []
        bm_cap = {_FakeStream(lambda: cap_events.append("s_sync")): _FakeCastBuf(256 * mib)}
        cmm_cap, _ = _make_cmm(bm_cap, largest=("cap_ref", 256 * mib), sync_log=cap_events)
        torch_cap = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                is_current_stream_capturing=lambda: True,
                synchronize=lambda: cap_events.append("cuda_sync"),
                empty_cache=lambda: cap_events.append("empty_cache"),
            ),
            device=torch.device,
        )
        self.assertEqual(
            qfe.release_comfy_stream_cast_buffers(cmm_cap, torch_cap, flush_cache=True, use_soft_empty_cache=True),
            0,
        )
        self.assertEqual(cap_events, [])
        self.assertEqual(len(bm_cap), 1)
        self.assertEqual(cmm_cap.LARGEST_CASTED_WEIGHT, ("cap_ref", 256 * mib))

        evict_spy = [0]
        with (
            mock.patch.dict(sys.modules, {"torch": torch_cap, "comfy.model_management": cmm_cap}),
            mock.patch.object(
                qf_hd,
                "_evict_idle_comfy_models_for_oom",
                side_effect=lambda _t: evict_spy.__setitem__(0, evict_spy[0] + 1),
            ),
        ):
            qf_hd._host_oom_reclaim_trampoline(None)
        self.assertEqual(cap_events, [])
        self.assertEqual(evict_spy[0], 0)
        self.assertEqual(len(bm_cap), 1)

        # Capture helper edge cases: missing attr / exception -> False
        self.assertFalse(qf_hd._is_cuda_stream_capturing(None))
        self.assertFalse(qf_hd._is_cuda_stream_capturing(types.SimpleNamespace(cuda=types.SimpleNamespace())))
        self.assertFalse(
            qf_hd._is_cuda_stream_capturing(
                types.SimpleNamespace(
                    cuda=types.SimpleNamespace(
                        is_available=lambda: True,
                        is_initialized=lambda: True,
                        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("cap boom")),
                    )
                )
            )
        )

        # M3: removing capture guard in _release_comfy_cast_buffer_map syncs and clears mid-capture
        mut_m3 = _compile_mutated(
            qf_hd._release_comfy_cast_buffer_map,
            lambda s: s.replace("if _is_cuda_stream_capturing(eff_torch):\n        return 0, False", "pass", 1),
        )
        bm_m3 = {_FakeStream(lambda: cap_events.append("m3_sync")): _FakeCastBuf(64)}
        cmm_m3, _ = _make_cmm(bm_m3, largest=("m3_ref", 64), sync_log=cap_events)
        mut_m3(
            cmm_m3,
            torch_cap,
            map_attr="STREAM_CAST_BUFFERS",
            largest_attr="LARGEST_CASTED_WEIGHT",
            flush_cache=False,
        )
        self.assertEqual(bm_m3, {})
        self.assertIn("m3_sync", cap_events)

        # (4) _maybe_release_cast_buffers_post_aux all 3 early-return branches
        class _DummyMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((18 * mib,), dtype=torch.float32), requires_grad=False)

        dummy_mod = _DummyMod()
        mem_calls = [0]
        torch_mem = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                mem_get_info=lambda _d: (mem_calls.__setitem__(0, mem_calls[0] + 1) or (128 * mib, 6 * 1024 * mib)),
            )
        )
        # CPU / None device -> False, 0 mem_get_info calls
        self.assertFalse(qf_ca._maybe_release_cast_buffers_post_aux(dummy_mod, None, torch_mem))
        self.assertFalse(qf_ca._maybe_release_cast_buffers_post_aux(dummy_mod, torch.device("cpu"), torch_mem))
        self.assertEqual(mem_calls[0], 0)
        # cast_bytes < min_aux_bytes -> False, 0 mem_get_info calls
        cmm_small, _ = _make_cmm({None: _FakeCastBuf(1 * mib)})
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_small}):
            self.assertFalse(qf_ca._maybe_release_cast_buffers_post_aux(dummy_mod, cuda_dev, torch_mem))
        self.assertEqual(mem_calls[0], 0)
        # mem_get_info raises -> False
        cmm_big, _ = _make_cmm({None: _FakeCastBuf(200 * mib)})
        torch_mem_err = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                mem_get_info=lambda _d: (_ for _ in ()).throw(RuntimeError("nvml err")),
            )
        )
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_big}):
            self.assertFalse(qf_ca._maybe_release_cast_buffers_post_aux(dummy_mod, cuda_dev, torch_mem_err))
        self.assertEqual(len(cmm_big.STREAM_CAST_BUFFERS), 1)

        # (5a) Recursive hooked self() defers cleanup & cast-buffer release until outermost frame exits, propagating triggered=True
        rec_events: list[str] = []
        free_rec = [4096 * mib]
        buf_rec: dict[object, object] = {}
        cmm_rec, _ = _make_cmm(buf_rec, sync_log=rec_events)

        class _RecAux(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((18 * mib,), dtype=torch.float32), requires_grad=False)

            def forward(self, x, _inner: bool = False):
                if not _inner:
                    buf_rec[_FakeStream(lambda: rec_events.append("s_sync"))] = _FakeCastBuf(200 * mib)
                    free_rec[0] = 64 * mib  # inner pre-hook triggers!
                    inner_out = self(x, _inner=True)
                    # At this point outer forward is still running: inner _post_hook MUST NOT have cleared cast buf or offloaded!
                    rec_events.append(f"after_inner_bufs={len(buf_rec)}")
                    return inner_out + "_outer"
                return "inner"

        class _RecHost(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = _RecAux()

        host_rec = _RecHost()
        holder_rec = _FakeHolder(lambda: rec_events.append("unload_holder"))
        torch_rec = types.SimpleNamespace(
            nn=torch.nn,
            Tensor=torch.Tensor,
            device=torch.device,
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                mem_get_info=lambda _d: (free_rec[0], 6 * 1024 * mib),
                empty_cache=lambda: rec_events.append("empty_cache"),
                synchronize=lambda: rec_events.append("cuda_sync"),
            ),
        )
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_rec}):
            qf_ca.install_aux_vram_guard(host_rec, holder_rec, torch_rec, min_aux_bytes=64 * mib)
            with (
                mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev),
                mock.patch.object(
                    qf_ca,
                    "_offload_single_aux_module",
                    side_effect=lambda *_a: (rec_events.append("offload_aux") or True),
                ),
            ):
                self.assertEqual(host_rec.proj(types.SimpleNamespace(device=cuda_dev)), "inner_outer")
        self.assertIn("after_inner_bufs=1", rec_events)
        self.assertEqual(rec_events.count("offload_aux"), 1)
        self.assertLess(rec_events.index("after_inner_bufs=1"), rec_events.index("offload_aux"))
        self.assertEqual(buf_rec, {})
        self.assertEqual(len(host_rec.proj._qf_aux_vram_guard_tls.stack), 0)

        # (5b) _guarded_forward double-OOM failure clears STREAM_CAST_BUFFERS cleanly before re-raising OOM
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        dbl_events: list[str] = []
        buf_dbl = {_FakeStream(lambda: dbl_events.append("dbl_sync")): _FakeCastBuf(200 * mib)}
        cmm_dbl, _ = _make_cmm(buf_dbl, sync_log=dbl_events)

        class _AlwaysOomAux(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.empty((18 * mib,), dtype=torch.float32), requires_grad=False)

            def forward(self, _x):
                raise oom_cls("CUDA out of memory")

        class _DblHost(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = _AlwaysOomAux()

        host_dbl = _DblHost()
        torch_dbl = types.SimpleNamespace(
            nn=torch.nn,
            Tensor=torch.Tensor,
            device=torch.device,
            cuda=types.SimpleNamespace(
                OutOfMemoryError=oom_cls,
                is_available=lambda: True,
                is_initialized=lambda: True,
                mem_get_info=lambda _d: (4096 * mib, 6 * 1024 * mib),
                empty_cache=lambda: dbl_events.append("empty_cache"),
                synchronize=lambda: dbl_events.append("cuda_sync"),
            ),
        )
        with mock.patch.dict(sys.modules, {"comfy.model_management": cmm_dbl}):
            qf_ca.install_aux_vram_guard(host_dbl, _FakeHolder(lambda: dbl_events.append("unload")), torch_dbl, min_aux_bytes=64 * mib)
            with mock.patch.object(qf_ca, "_find_cuda_device_for_call", return_value=cuda_dev):
                with self.assertRaises(oom_cls):
                    host_dbl.proj(types.SimpleNamespace(device=cuda_dev))
        self.assertEqual(buf_dbl, {})
        self.assertEqual(cmm_dbl.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertIn("dbl_sync", dbl_events)
        self.assertEqual(len(host_dbl.proj._qf_aux_vram_guard_tls.stack), 0)

    def test_unload_all_models_and_unload_vram_clear_stream_and_aimdo_cast_buffers(self) -> None:
        """Both POST /free (unload_all_models hook) and QuantFuncUnloadVRAM(release_all) clear cast buffers."""
        mib = 1024 * 1024
        # (A) utility_nodes.unload_all_models hook clears STREAM_CAST_BUFFERS & STREAM_AIMDO_CAST_BUFFERS
        events_a: list[str] = []
        s1 = _FakeStream(lambda: events_a.append("s1_sync"))
        s2 = _FakeStream(lambda: events_a.append("s2_sync"))
        buf_std = {s1: _FakeCastBuf(2205 * mib)}
        buf_aimdo = {s2: _FakeCastBuf(512 * mib)}
        cmm_a = types.SimpleNamespace(
            STREAM_CAST_BUFFERS=buf_std,
            LARGEST_CASTED_WEIGHT=(s1, 2205 * mib),
            STREAM_AIMDO_CAST_BUFFERS=buf_aimdo,
            LARGEST_AIMDO_CASTED_WEIGHT=(s2, 512 * mib),
            unload_all_models=lambda: events_a.append("orig_unload"),
            soft_empty_cache=lambda *_a, **_kw: events_a.append("orig_soft_empty"),
            free_memory=lambda *_a, **_kw: None,
            load_models_gpu=lambda *_a, **_kw: None,
            current_loaded_models=[],
        )
        fake_mem = types.SimpleNamespace(aimdo_enabled=True)
        fake_comfy = types.ModuleType("comfy")
        fake_comfy.model_management = cmm_a
        fake_comfy.memory_management = fake_mem
        fake_fp = types.ModuleType("folder_paths")
        with mock.patch.dict(
            sys.modules,
            {
                "comfy": fake_comfy,
                "comfy.model_management": cmm_a,
                "comfy.memory_management": fake_mem,
                "folder_paths": fake_fp,
            },
        ):
            from qf_internal.nodes import unload_node as qf_un
            from qf_internal.nodes import utility_nodes as qf_ut

            with (
                mock.patch.object(qf_ut, "qfmp", types.SimpleNamespace(), create=True),
                mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: events_a.append("cuda_empty")),
            ):
                qf_ut._install_vram_lifecycle_hooks()
                cmm_a.unload_all_models()
        self.assertEqual(buf_std, {})
        self.assertEqual(buf_aimdo, {})
        self.assertEqual(cmm_a.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertEqual(cmm_a.LARGEST_AIMDO_CASTED_WEIGHT, (None, 0))
        self.assertIn("orig_unload", events_a)
        self.assertIn("s1_sync", events_a)
        self.assertIn("s2_sync", events_a)

        # (B) Negative isolation: if stream helper raises, aimdo helper still executes cleanly
        events_neg: list[str] = []
        cmm_neg = types.SimpleNamespace(
            unload_all_models=lambda: events_neg.append("orig_unload"),
            soft_empty_cache=lambda *_a, **_kw: None,
            free_memory=lambda *_a, **_kw: None,
            load_models_gpu=lambda *_a, **_kw: None,
            current_loaded_models=[],
        )
        fake_comfy_neg = types.ModuleType("comfy")
        fake_comfy_neg.model_management = cmm_neg
        with (
            mock.patch.dict(
                sys.modules,
                {"comfy": fake_comfy_neg, "comfy.model_management": cmm_neg, "folder_paths": fake_fp},
            ),
            mock.patch.object(qf_ut, "qfmp", types.SimpleNamespace(), create=True),
            mock.patch.object(qf_ut.qfe, "release_comfy_stream_cast_buffers", side_effect=RuntimeError("boom")),
            mock.patch.object(
                qf_ut.qfe,
                "release_comfy_aimdo_cast_buffers",
                side_effect=lambda *_a, **_kw: events_neg.append("aimdo_ok") or 0,
            ),
        ):
            qf_ut._install_vram_lifecycle_hooks()
            cmm_neg.unload_all_models()
        self.assertEqual(events_neg, ["orig_unload", "aimdo_ok"])

        # (C) QuantFuncUnloadVRAM(mode="release_all", target="all") clears cast buffers even if mm.unload_all_models is unhooked
        events_c: list[str] = []
        sc = _FakeStream(lambda: events_c.append("sc_sync"))
        buf_c = {sc: _FakeCastBuf(2205 * mib)}
        cmm_c = types.SimpleNamespace(
            STREAM_CAST_BUFFERS=buf_c,
            LARGEST_CASTED_WEIGHT=(sc, 2205 * mib),
            unload_all_models=lambda: events_c.append("raw_unload"),
            soft_empty_cache=lambda *_a, **_kw: events_c.append("soft_empty"),
            current_loaded_models=[],
        )
        fake_comfy_c = types.ModuleType("comfy")
        fake_comfy_c.model_management = cmm_c
        with mock.patch.dict(
            sys.modules,
            {"comfy": fake_comfy_c, "comfy.model_management": cmm_c, "folder_paths": fake_fp},
        ):
            qf_un.unload_quantfunc_vram(mode="release_all", target="all")
        self.assertEqual(buf_c, {})
        self.assertEqual(cmm_c.LARGEST_CASTED_WEIGHT, (None, 0))
        self.assertIn("sc_sync", events_c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
