"""Unit and mutation tests for ComfyUI v0.0.31 metadata caches, background preload/warmup, Vision/upscaler residency, and universal VSR headroom coordination."""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import json
import os
from pathlib import Path
import struct
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from unittest import mock
import weakref

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TESTS_DIR = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))


@contextlib.contextmanager
def _ensure_comfy_stubs():
    """Install minimal ComfyUI stubs only when real ComfyUI is absent so this file runs 100% standalone."""
    try:
        import comfy.conds  # noqa: F401, PLC0415
        yield
        return
    except ImportError:
        pass
    from _source_map import install_comfy_stubs  # noqa: PLC0415

    with install_comfy_stubs():
        yield


def _compile_mutated_fn(fn, old_src: str, new_src: str, *, count: int = 1):
    """Compile a mutated copy of ``fn`` in its own globals dict for concrete behavioral mutation testing."""
    src = textwrap.dedent(inspect.getsource(fn))
    assert old_src in src, f"mutation anchor not found in {fn.__name__}: {old_src!r}"
    mut_src = src.replace(old_src, new_src, count) if count >= 0 else src.replace(old_src, new_src)
    ns = dict(fn.__globals__)
    exec(compile(mut_src, f"<mutated:{fn.__name__}>", "exec"), ns)  # noqa: S102
    return ns[fn.__name__]


def _make_sparse_ckpt(tmp_path: Path, name: str, cold_bytes: int) -> str:
    """Create a 0-block sparse checkpoint file whose `round(1.15 * st_size) == cold_bytes`."""
    p = tmp_path / name
    target_sz = max(1, int(round(int(cold_bytes) / 1.15)))
    with open(p, "wb") as fh:
        fh.truncate(target_sz)
    return str(p)


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    hdr: dict[str, object] = {}
    if metadata is not None:
        hdr["__metadata__"] = dict(metadata)
    off = 0
    chunks: list[bytes] = []
    for name, (dt, shape, payload) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(payload)]}
        off += len(payload)
        chunks.append(payload)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(chunks))
    return path


def _make_clip_ckpt(path: Path) -> Path:
    cq_bytes = json.dumps({"format": "int8_tensorwise"}).encode("utf-8")
    return _write_safetensors(
        path,
        {
            "model.layers.0.self_attn.q_proj.weight": ("I8", [4, 4], bytes(16)),
            "model.layers.0.self_attn.q_proj.comfy_quant": ("U8", [len(cq_bytes)], cq_bytes),
            "model.layers.0.input_layernorm.weight": ("BF16", [4], bytes(8)),
        },
    )


def _make_sealed_h3_vae_ckpt(path: Path) -> Path:
    return _write_safetensors(
        path,
        {
            "encoder.conv_in.weight": ("BF16", [2, 3, 3, 3, 3], bytes(2 * 3 * 3 * 3 * 3 * 2)),
            "encoder.down.0.block.0.conv1.weight": ("BF16", [2, 2, 3, 3, 3], bytes(2 * 2 * 3 * 3 * 3 * 2)),
            "encoder.conv_out.weight": ("BF16", [48, 2, 3, 3, 3], bytes(48 * 2 * 3 * 3 * 3 * 2)),
            "qf_sealed_payload": ("U8", [16], bytes(16)),
        },
        metadata={
            "quantfunc_metadata_kv": "sealed-kv-stub",
            "quantfunc_model_id": "minimax_h3_video_vae_r4l_test",
            "qf_sealed_temporal_ratio": "4",
        },
    )


def _make_fp8_rejected_vae_ckpt(path: Path) -> Path:
    return _write_safetensors(
        path,
        {
            "decoder.conv_in.weight": ("F8_E4M3", [4, 16, 3, 3], bytes(4 * 16 * 3 * 3)),
            "decoder.conv_out.weight": ("BF16", [3, 4, 3, 3], bytes(3 * 4 * 3 * 3 * 2)),
        },
    )


def _make_unload_ctx(*, mode: str = "release_all", device_id: int | None = None, preserve_small: bool = False):
    from qf_internal.runtime_policy.cache_registry import UnloadContext

    return UnloadContext(
        mode=mode,  # type: ignore[arg-type]
        device_id=device_id,
        active_ids=frozenset(),
        active_idents=frozenset(),
        preserve_small_cpu_caches=preserve_small,
    )


# ── U2b / U4b / U6b: P1 stat4 metadata LRUs, deepcopy, <=10 MiB, st_ino==0, 1-open H3 ──


def test_p1_clip_inspect_cache_deepcopy_bytecap_ino0_and_zero_open_peek(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qf_internal.clip import node as clip_node
    from qf_internal.clip import probe_config as pc
    from qf_internal.runtime_policy import cache_registry as creg

    ckpt = _make_clip_ckpt(tmp_path / "clip_r4l.safetensors")
    pc.clear_clip_inspect_cache()
    open_cnt = [0]
    orig_open = pc._open_regular_ro

    def _spy_open(p: str):
        open_cnt[0] += 1
        return orig_open(p)

    monkeypatch.setattr(pc, "_open_regular_ro", _spy_open)

    # 1. Cold inspect reads once; warm inspect hits cache (0 extra opens); peek_cached returns resolved_type with 0 opens!
    info1 = pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    assert open_cnt[0] == 1
    s4 = clip_node._ckpt_stat4(str(ckpt))
    assert s4 is not None
    # Single-stat4 binding: passing stat4 into peek_cached_clip_resolved_type performs ZERO extra os.stat calls!
    stat_calls = [0]
    real_stat = os.stat
    with mock.patch.object(os, "stat", side_effect=lambda *a, **kw: (stat_calls.__setitem__(0, stat_calls[0] + 1), real_stat(*a, **kw))[1]):
        assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax", stat4=s4) == "minimax"
        assert stat_calls[0] == 0
        # st_ino == 0 in explicit stat4 tuple is rejected fail-closed!
        assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax", stat4=(s4[0], s4[1], 0, s4[3])) is None
    assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax") == "minimax"
    info2 = pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    assert open_cnt[0] == 1

    # 2. Deep-copy isolation: mutating nested tensor shape & comfy_quant_entries MUST NOT pollute cache.
    info1["tensors"]["model.layers.0.input_layernorm.weight"]["shape"] = [9999]
    info1["comfy_quant_entries"][0][1]["format"] = "corrupted"
    info3 = pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    assert list(info3["tensors"]["model.layers.0.input_layernorm.weight"]["shape"]) == [4]
    assert info3["comfy_quant_entries"][0][1]["format"] == "int8_tensorwise"

    # 3. Byte cap <= 10 MiB: single > 10 MiB entry skipped; release_all_caches empties _CLIP_INSPECT_CACHE.
    creg.CACHE_REGISTRY.release_all_caches(_make_unload_ctx(mode="release_all", preserve_small=False))
    assert len(pc._CLIP_INSPECT_CACHE) == 0
    monkeypatch.setattr(pc._qfe, "estimate_python_object_bytes", lambda _o: (11 << 20))
    pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    assert len(pc._CLIP_INSPECT_CACHE) == 0

    # 4. st_ino == 0 fail-closed across inspect AND _ckpt_stat4!
    orig_stat = os.stat
    monkeypatch.setattr(
        os,
        "stat",
        lambda p, *a, **kw: SimpleNamespace(
            st_mode=orig_stat(p, *a, **kw).st_mode,
            st_ino=0,
            st_dev=orig_stat(p, *a, **kw).st_dev,
            st_size=orig_stat(p, *a, **kw).st_size,
            st_mtime_ns=orig_stat(p, *a, **kw).st_mtime_ns,
        ),
    )
    assert clip_node._ckpt_stat4(str(ckpt)) is None
    assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax") is None
    open_cnt[0] = 0
    pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
    assert open_cnt[0] == 2
    assert len(pc._CLIP_INSPECT_CACHE) == 0
    pc.clear_clip_inspect_cache()


def test_p1_h3_and_fast_vae_spec_caches_single_open_reject_detail_and_ino0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qf_internal.runtime_policy import cache_registry as creg
    from qf_internal.vae import fast_vae_core as fvc
    from qf_internal.vae import h3_audio_vae as h3a
    from qf_internal.vae import h3_image_vae as h3i

    h3_ckpt = _make_sealed_h3_vae_ckpt(tmp_path / "h3_sealed_r4l.safetensors")
    fp8_ckpt = _make_fp8_rejected_vae_ckpt(tmp_path / "fp8_rej_r4l.safetensors")
    h3a.clear_h3_vae_header_cache()
    fvc.clear_fast_vae_spec_cache()

    # 1. Cold detect_fast_vae_checkpoint on H3 checkpoint opens file STRICTLY ONCE (single FD reuse!)
    #    AND backfills _H3_VAE_SPEC_CACHE so subsequent detect_h3_vae_checkpoint performs ZERO opens!
    open_cnt = [0]
    orig_open_fd = h3a._open_validated_safetensors_fd

    def _spy_open_fd(p):
        open_cnt[0] += 1
        return orig_open_fd(p)

    monkeypatch.setattr(h3a, "_open_validated_safetensors_fd", _spy_open_fd)
    spec1 = fvc.detect_fast_vae_checkpoint(str(h3_ckpt))
    assert open_cnt[0] == 1
    assert spec1.family == "h3" and spec1.h3_spec is not None
    assert len(h3a._H3_VAE_SPEC_CACHE) == 1
    # Direct H3 detect hits backfilled _H3_VAE_SPEC_CACHE (0 extra opens!)
    h3_hit = h3a.detect_h3_vae_checkpoint(str(h3_ckpt), validate_scales=True)
    assert open_cnt[0] == 1
    assert h3_hit.arch == spec1.h3_spec.arch
    # Warm hit: 0 opens!
    spec2 = fvc.detect_fast_vae_checkpoint(str(h3_ckpt))
    assert open_cnt[0] == 1
    assert spec2.family == "h3"

    # 2. Rejected checkpoint preserves exact (code, detail) when cached and raise_on_unsupported=True,
    #    AND lives in a separate 4-slot _FAST_VAE_REJECT_CACHE that NEVER evicts valid _FAST_VAE_SPEC_CACHE entries!
    open_cnt[0] = 0
    rej_spec = fvc.detect_fast_vae_checkpoint(str(fp8_ckpt), raise_on_unsupported=False)
    assert open_cnt[0] == 1
    assert rej_spec.family == "unsupported" and rej_spec.unsupported_reason == "VF_REJ_FP8"
    assert len(fvc._FAST_VAE_REJECT_CACHE) == 1
    with pytest.raises(ValueError, match=r"VF_REJ_FP8.*FP8 VAE checkpoints are not supported"):
        fvc.detect_fast_vae_checkpoint(str(fp8_ckpt), raise_on_unsupported=True)
    assert open_cnt[0] == 1  # zero extra open!
    # Probing 6 distinct rejected files caps _FAST_VAE_REJECT_CACHE at 4 without evicting valid h3_ckpt!
    for idx in range(6):
        bad_p = _make_fp8_rejected_vae_ckpt(tmp_path / f"fp8_extra_{idx}.safetensors")
        fvc.detect_fast_vae_checkpoint(str(bad_p), raise_on_unsupported=False)
    assert len(fvc._FAST_VAE_REJECT_CACHE) == 4
    assert len(fvc._FAST_VAE_SPEC_CACHE) == 1
    open_cnt[0] = 0
    assert fvc.detect_fast_vae_checkpoint(str(h3_ckpt)).family == "h3"
    assert open_cnt[0] == 0

    # 3. H3 validate_scales weak->strong miss, strong->weak hit!
    h3a.clear_h3_vae_header_cache()
    open_cnt[0] = 0
    h3a.detect_h3_vae_checkpoint(str(h3_ckpt), validate_scales=False)
    assert open_cnt[0] == 1
    h3a.detect_h3_vae_checkpoint(str(h3_ckpt), validate_scales=True)
    assert open_cnt[0] == 2
    h3a.detect_h3_vae_checkpoint(str(h3_ckpt), validate_scales=False)
    assert open_cnt[0] == 2

    # 4. CACHE_REGISTRY real pool release empties _H3_VAE_SPEC_CACHE, _FAST_VAE_SPEC_CACHE, AND _FAST_VAE_REJECT_CACHE!
    assert len(h3a._H3_VAE_SPEC_CACHE) == 1
    assert len(fvc._FAST_VAE_SPEC_CACHE) >= 1
    assert len(fvc._FAST_VAE_REJECT_CACHE) >= 1
    creg.CACHE_REGISTRY.release_all_caches(_make_unload_ctx(mode="release_all", preserve_small=False))
    assert len(h3a._H3_VAE_SPEC_CACHE) == 0
    assert len(fvc._FAST_VAE_SPEC_CACHE) == 0
    assert len(fvc._FAST_VAE_REJECT_CACHE) == 0

    # 5. H3 native handle cache key returns None on st_ino == 0 (fail-closed) while still raising ValueError on non-regular!
    orig_stat = os.stat
    monkeypatch.setattr(
        os,
        "stat",
        lambda p, *a, **kw: SimpleNamespace(
            st_mode=orig_stat(p, *a, **kw).st_mode,
            st_ino=0,
            st_dev=orig_stat(p, *a, **kw).st_dev,
            st_size=orig_stat(p, *a, **kw).st_size,
            st_mtime_ns=orig_stat(p, *a, **kw).st_mtime_ns,
        ),
    )
    assert h3i._vae_cache_key(object(), str(h3_ckpt), 0, {}) is None
    monkeypatch.setattr(os, "stat", orig_stat)
    with pytest.raises(ValueError, match="not a regular file"):
        h3i._vae_stat_for_cache(str(tmp_path))


# ── U11b-U14b: P2 bg DiT preload, auth coalescing, reservation ledger, peek_lib, LoRA join ──


def test_p2_bg_dit_preload_gates_reservation_lora_join_cancel_and_auth_coalesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import auth_ui as au
        from qf_internal.runtime_policy import cuda_warmup as cw
        from qf_internal.runtime_policy import _engine_facade as qfe

        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )

        # 1. Continuous proportional VRAM (alpha=0.88/0.82) & host RAM (k_ram=1.25/1.50, rho_ram=0.10/0.15):
        #    (a) 28G total / 20G free (live_used=8G): 8+12+6=26G > 0.88*28G (24.64G) -> REJECT
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (20 << 30, 28 << 30))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=12 << 30, enc_reserve_bytes=6 << 30) is False
        #    (b) 96G total / 14G free (prealloc, live_used=82G): 82+10+4=96G > 0.88*96G (84.48G) -> REJECT
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (14 << 30, 96 << 30))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=10 << 30, enc_reserve_bytes=4 << 30) is False
        #    (c) 48G proportional headroom (0.88*48G = 42.24G, 12% margin = 5.76G):
        #        25G free (live_used=23G): 23+10+10=43G > 42.24G -> REJECT; 27G free (live_used=21G): 41G <= 42.24G -> ADMIT!
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (25 << 30, 48 << 30))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=10 << 30, enc_reserve_bytes=10 << 30) is False
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (27 << 30, 48 << 30))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=10 << 30, enc_reserve_bytes=10 << 30) is True
        #    (d) Windows WDDM host RAM check (k_ram=1.50, rho_ram=0.15, total=64G):
        #        eff_ram=16G < 1.50*12G (18G) -> REJECT; eff_ram=24G >= 18G & 24-12=12G >= 9.6G -> ADMIT!
        monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (60 << 30, 96 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 64 << 30, "effective_available_bytes": 16 << 30},
        )
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=12 << 30, enc_reserve_bytes=4 << 30) is False
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 64 << 30, "effective_available_bytes": 24 << 30},
        )
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=12 << 30, enc_reserve_bytes=4 << 30) is True
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        #    (e) 31.6G total / 30G free (live_used=1.6G): 1.6+10+4=15.6G <= 0.88*31.6G (27.8G) -> ADMIT!
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (30 << 30, int(31.6 * (1 << 30))))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=10 << 30, enc_reserve_bytes=4 << 30) is True

        # 2. Reservation ledger on 48G: 2nd concurrent DiT preload rejected due to 1st reservation;
        #    LoRA rebuild (same recipe_key) joins 1st flight (only 1 factory call!);
        #    _peek_cached() already warm skips thread spawn; worker runs with inference_mode=False & grad=False!
        monkeypatch.setattr(
            cw,
            "query_effective_cuda_vram",
            lambda _d, _t=None, *, vram_budget_mb=0, extra_used_bytes=0: (max(0, (44 << 30) - extra_used_bytes), 48 << 30),
        )
        entered_f = threading.Event()
        release_f = threading.Event()
        factory_calls = [0]
        worker_flags: list[tuple[bool, bool]] = []

        class _FakeReal(qfe.QFEngineHandle):
            def __init__(self):
                self.lib = SimpleNamespace(_tag="fake_lib")
                self.xfm = ctypes.c_void_p(0x5555)
                self.capacity_bytes = 20 << 30
                self.host_weight_bytes = 20 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"
                self.destroyed = 0

            def destroy(self):
                self.destroyed += 1
                self.xfm = None

        fake_real = _FakeReal()

        def _factory1():
            factory_calls[0] += 1
            worker_flags.append((bool(torch.is_inference_mode_enabled()), bool(torch.is_grad_enabled())))
            entered_f.set()
            assert release_f.wait(timeout=5.0)
            return fake_real, ("ckey", "m1")

        cold20 = SimpleNamespace(bytes=20 << 30)
        wp20 = _make_sparse_ckpt(tmp_path, "dit20.safetensors", 20 << 30)
        # Already cached via _peek_cached() -> skip spawning thread/reservation!
        eng_warm = le.QFLazyEngine(
            _factory1,
            peek_cached=lambda: (fake_real, ("ckey", "warm")),
            estimate_cold=lambda: cold20,
            recipe_key=("r", "warm"),
            device_id=0,
            weights_path=wp20,
        )
        assert eng_warm.start_bg_preload() is False
        assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) == 0

        eng1 = le.QFLazyEngine(_factory1, estimate_cold=lambda: cold20, recipe_key=("r", "m1"), device_id=0, weights_path=wp20)
        eng_other = le.QFLazyEngine(lambda: (_FakeReal(), ("ckey", "m2")), estimate_cold=lambda: cold20, recipe_key=("r", "m2"), device_id=0, weights_path=wp20)
        eng_lora = le.QFLazyEngine(_factory1, estimate_cold=lambda: cold20, recipe_key=("r", "m1"), device_id=0, weights_path=wp20)
        eng_key = le.QFLazyEngine(lambda: (_FakeReal(), ("ckey", "m3")), api_key="explicit_key", estimate_cold=lambda: cold20, recipe_key=("r", "m3"), device_id=0, weights_path=wp20)

        # Explicit api_key is admitted under R4o with cross-consumer auth-error isolation!
        assert eng_key.start_bg_preload() is True
        assert eng_key.cancel_bg_preload(wait=True) is True
        # Start eng1 -> succeeds and reserves 20G; eng_other sees 4G+20G+20G=44G > 0.88*48G (42.24G) -> rejected!
        assert eng1.start_bg_preload() is True
        assert entered_f.wait(timeout=5.0)
        assert eng_other.start_bg_preload() is False
        assert eng1.peek_lib() is getattr(qfe, "_LIB", None)  # peek_lib did NOT materialize!

        # Foreground eng_lora.ensure() (LoRA.rebuild wrapper with same recipe_key) joins eng1's flight!
        got_lora: list[object] = []
        th_join = threading.Thread(target=lambda: got_lora.append(eng_lora.ensure()))
        th_join.start()
        time.sleep(0.05)
        release_f.set()
        th_join.join(timeout=5.0)
        assert factory_calls[0] == 1
        assert worker_flags == [(False, False)]
        assert got_lora == [fake_real]
        assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) == 0

        # 3. Unload barrier blocks new bg preloads AND foreground ensure() penetration cross-thread!
        with le.bg_preload_unload_barrier():
            eng_blk = le.QFLazyEngine(lambda: (_FakeReal(), ("ckey", "blk")), estimate_cold=lambda: cold20, recipe_key=("r", "blk"), device_id=0, weights_path=wp20)
            assert eng_blk.start_bg_preload() is False
            with pytest.raises(RuntimeError, match="VRAM unload is active"):
                eng_blk.ensure()

        # 4. peek_lib() in _plan_shared_model_refine_split: non-zero refine_steps calls load_lib() with 0 ensure()!
        import qf_h3_progressive_sampler as prog

        ensure_hits = [0]
        load_lib_hits = [0]
        fake_v030_lib = SimpleNamespace(version=(0, 0, 31))
        fake_qfe_mod = SimpleNamespace(
            compute_refine_step_count=lambda pct, total: max(1, int(round(pct * total / 100.0))),
            load_lib=lambda dev=0: load_lib_hits.__setitem__(0, load_lib_hits[0] + 1) or fake_v030_lib,
            is_real_or_versioned_engine_lib=lambda l: l is fake_v030_lib,
            engine_supports_v030=lambda l: l is fake_v030_lib,
            VALID_REFINE_STEP_ANCHORS=("auto", "first", "last", "ends"),
        )
        unmat_qf = SimpleNamespace(
            peek_lib=lambda: None,
            device_id=0,
            lib=property(lambda _s: ensure_hits.__setitem__(0, ensure_hits[0] + 1)),
        )
        mm_shared = SimpleNamespace(_qf=unmat_qf, _qf_refine_steps=2, _qf_refine_step_pct=None, _qf_refine_step_anchor=None)
        with mock.patch.object(prog, "_import_qf_modules", return_value=(None, fake_qfe_mod, None)):
            plan = prog._plan_shared_model_refine_split(mm_shared, mm_shared, 8, 3, low_nested=True)
        assert plan == ((1, "first"), (1, "last"))
        assert load_lib_hits[0] == 1 and ensure_hits[0] == 0

        # 5. Cold concurrent auth_ui coalescing: identical fp calls qf_auth_configure ONCE!
        au._AUTH_SYNC_CACHE.clear()
        au._AUTH_SYNC_INFLIGHT.clear()
        cfg_calls = [0]
        in_auth = threading.Event()
        rel_auth = threading.Event()

        class _FakeCdLL(ctypes.CDLL):
            def __init__(self):
                pass

            def qf_auth_configure(self, _ptr):
                cfg_calls[0] += 1
                in_auth.set()
                assert rel_auth.wait(timeout=5.0)
                return 0

        class _FakeCfg(ctypes.Structure):
            _fields_ = [("struct_size", ctypes.c_uint32)]

        fake_cdll = _FakeCdLL()
        with (
            mock.patch.object(au, "_read_auth_config_defaults", return_value=("k_coal", "https://api.example", "/tmp/c")),
            mock.patch.object(au, "_read_fallback_endpoints_defaults", return_value=()),
            mock.patch.object(au, "_refresh_stale_cached_bundles_cached"),
            mock.patch.object(au, "get_plugin_code", return_value=""),
            mock.patch.object(
                au._cs,
                "_bind_and_build_auth_config",
                return_value=(_FakeCfg(struct_size=64), fake_cdll.qf_auth_configure),
            ),
        ):
            r_auth: list[bool] = []
            t_a = threading.Thread(target=lambda: r_auth.append(au._sync_native_auth_config(fake_cdll, device_id=0)))
            t_b = threading.Thread(target=lambda: r_auth.append(au._sync_native_auth_config(fake_cdll, device_id=0)))
            t_a.start()
            assert in_auth.wait(timeout=5.0)
            t_b.start()
            time.sleep(0.05)
            rel_auth.set()
            t_a.join(timeout=5.0)
            t_b.join(timeout=5.0)
        assert r_auth == [True, True]
        assert cfg_calls[0] == 1


# ── U17b-U18b: P3 Vision resident policy, cancel_hits==1, clip_handle=None unload, cuda_warmup 6 guards ──


def test_p3_vision_resident_guards_single_cancel_and_cuda_warmup_6_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qf_internal.clip import comfy_adapter as ca
    from qf_internal.clip import holder as hl
    from qf_internal.clip import node as clip_node
    from qf_internal.runtime_policy import _engine_facade as qfe
    from qf_internal.runtime_policy import cache_registry as creg
    from qf_internal.runtime_policy import cuda_warmup as cw

    # 1. _should_offload_vision_after_preprocess respects _vram_budget_mb and QF_KEEP_VISION_RESIDENT=0!
    monkeypatch.delenv("QF_KEEP_VISION_RESIDENT", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    h_budget = SimpleNamespace(_vram_budget_mb=8192, info=SimpleNamespace(estimated_weight_bytes=4 << 30))
    fake_torch_96g = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda _d: (80 << 30, 96 << 30),
        )
    )
    # holder._vram_budget_mb=8192 caps eff_total=8G < 30G -> MUST offload!
    assert ca._should_offload_vision_after_preprocess(h_budget, torch.device("cuda", 0), (), fake_torch_96g) is True
    # No budget on 96G -> keep resident!
    h_96g = SimpleNamespace(_vram_budget_mb=0, info=SimpleNamespace(estimated_weight_bytes=4 << 30))
    assert ca._should_offload_vision_after_preprocess(h_96g, torch.device("cuda", 0), (), fake_torch_96g) is False
    # QF_KEEP_VISION_RESIDENT=0 forces offload even on 96G!
    monkeypatch.setenv("QF_KEEP_VISION_RESIDENT", "0")
    assert ca._should_offload_vision_after_preprocess(h_96g, torch.device("cuda", 0), (), fake_torch_96g) is True
    monkeypatch.delenv("QF_KEEP_VISION_RESIDENT", raising=False)

    # 2. _BgVisionPrefetcher.cancel_and_discard invalidates gen so in-flight worker never late-publishes!
    pf = ca._BgVisionPrefetcher(real_path="/tmp/none.st", hdr_info={}, torch_mod=torch, aux_dtype=torch.float32)
    pf._prefetched_sd = {"visual.w": torch.zeros(1)}
    pf.cancel_and_discard()
    assert pf._prefetched_sd is None
    assert pf._cancel_ev.is_set() is True

    # 3. Single cancel_hits==1 & aux_offload_hits==1 strictly OUTSIDE holder._lock, INCLUDING clip_handle=None!
    cancel_hits = [0]
    aux_hits = [0]
    lock_held_during_cb = [True]  # must be actively proven False by cross-thread non-blocking acquire!
    h_lock = threading.RLock()

    def _post_cb():
        probe_res = [True]

        def _probe_lock():
            got = h_lock.acquire(blocking=False)
            if got:
                h_lock.release()
                probe_res[0] = False
            else:
                probe_res[0] = True

        pt = threading.Thread(target=_probe_lock)
        pt.start()
        pt.join(timeout=2.0)
        lock_held_during_cb[0] = probe_res[0]
        cancel_hits[0] += 1
        aux_hits[0] += 1

    _post_cb._qf_bg_cancel = lambda: cancel_hits.__setitem__(0, cancel_hits[0] + 1)  # type: ignore[attr-defined]
    idle_none_hld = SimpleNamespace(
        clip_handle=None,
        _closed=False,
        _retire_when_idle=False,
        _encoding_depth=0,
        _active_native_calls=0,
        _lock=h_lock,
        device_id=0,
        _post_unload_cb=_post_cb,
        clear_caches=lambda: None,
        cache_ram_bytes=lambda: 0,
        retire_for_full_unload=lambda *, non_blocking=False, preserve_caches=None, run_bg_cancel=True: False,
    )
    fake_clip = SimpleNamespace(_qf_fast_clip_holder=idle_none_hld)
    clip_node._CLIP_CACHE.clear()
    clip_node._CLIP_CACHE[("test_p3_none",)] = fake_clip
    with mock.patch.object(clip_node._pc, "live_clip_holders", return_value=[idle_none_hld]):
        creg.CACHE_REGISTRY.release_pool(
            "qf_fast_clip.clip_caches",
            _make_unload_ctx(mode="release_all", preserve_small=True),
        )
    assert cancel_hits[0] == 1 and aux_hits[0] == 1 and not lock_held_during_cb[0]
    clip_node._CLIP_CACHE.clear()

    # 4. cuda_warmup 6 guards + _ENGINE_OWNERS ordering (after _hd):
    owner_names = [m.__name__.rsplit(".", 1)[-1] for m in qfe._ENGINE_OWNERS]
    assert owner_names.index("cuda_warmup") > owner_names.index("handle")
    cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)

    # (a) is_initialized()==False -> skip
    t_uninit = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_initialized=lambda: False)
    )
    assert cw.schedule_async_torch_cuda_warmup(0, t_uninit) is False

    # (b) strict 0-arg is_current_stream_capturing()==True -> skip!
    cap_arg_counts: list[int] = []

    class _DevCtx:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            return None

        def __exit__(self, *_a):
            return False

    t_cap = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            device=lambda d: _DevCtx(d),
            is_current_stream_capturing=lambda *a: cap_arg_counts.append(len(a)) or True,
            mem_get_info=lambda _d: (80 << 30, 96 << 30),
        )
    )
    assert cw.schedule_async_torch_cuda_warmup(0, t_cap) is False
    assert cap_arg_counts == [0]

    # (c) QF_VRAM_BUDGET_MB=6144 -> skip!
    monkeypatch.setenv("QF_VRAM_BUDGET_MB", "6144")
    t_ok = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            device=lambda d: _DevCtx(d),
            is_current_stream_capturing=lambda: False,
            mem_get_info=lambda _d: (80 << 30, 96 << 30),
        )
    )
    assert cw.schedule_async_torch_cuda_warmup(0, t_ok) is False
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    # (d) prealloc free=24G < 26G -> skip!
    t_prealloc = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            device=lambda d: _DevCtx(d),
            is_current_stream_capturing=lambda: False,
            mem_get_info=lambda _d: (24 << 30, 96 << 30),
        )
    )
    assert cw.schedule_async_torch_cuda_warmup(0, t_prealloc) is False


# ── U20b / U22b: P4 upscaler resident + P5a VSR headroom + P5b qf_sol ──


def test_p4_upscaler_handoff_resident_and_dit_deficit(monkeypatch: pytest.MonkeyPatch) -> None:
    import qf_h3_progressive_sampler as prog
    from qf_internal.runtime_policy import _engine_facade as qfe

    fake_up = SimpleNamespace(native_upscaler_cache_resident_bytes=lambda _d=0: 700 << 20)
    x = torch.zeros((1, 24, 16, 16, 16), dtype=torch.float32)

    # 96G with 60G free and DiT already resident (weight_deficit=0) -> KEEP resident (should_unload=False)!
    eng_res = SimpleNamespace(
        vram_budget_bytes=0,
        capacity_bytes=20 << 30,
        resident_vram_bytes=lambda non_blocking=True: 20 << 30,
        cold_vram_need_bytes=lambda: SimpleNamespace(bytes=20 << 30, working_set_floor_bytes=0),
        vram_need_bytes=lambda _sh: 16 << 30,
    )
    patcher = SimpleNamespace(model=SimpleNamespace(_qf=eng_res, _qf_peak_activation_bytes=0))
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(60 << 30, 96 << 30)):
        assert prog._should_unload_upscaler_after_handoff(
            qfe, fake_up, video_storage=x, target_h=32, target_w=32, keep_patchers=(patcher,)
        ) is False

    # Same 96G but DiT evicted (weight_deficit=20G) & free=35G (live_used=61G): 61+20+16=97G > 0.88*96G -> MUST unload!
    eng_ev = SimpleNamespace(
        vram_budget_bytes=0,
        capacity_bytes=20 << 30,
        resident_vram_bytes=lambda non_blocking=True: 0,
        cold_vram_need_bytes=lambda: SimpleNamespace(bytes=20 << 30, working_set_floor_bytes=0),
        vram_need_bytes=lambda _sh: 16 << 30,
    )
    patcher_ev = SimpleNamespace(model=SimpleNamespace(_qf=eng_ev, _qf_peak_activation_bytes=0))
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(35 << 30, 96 << 30)):
        assert prog._should_unload_upscaler_after_handoff(
            qfe, fake_up, video_storage=x, target_h=32, target_w=32, keep_patchers=(patcher_ev,)
        ) is True

    # Unknown next-stage consumer (keep_patchers=None): 24G (700 MiB > 0.025*24G=614.4 MiB) -> MUST unload;
    # 96G/60G free (live_used=36G <= 0.50*96G=48G & 700 MiB <= 2.4G) -> KEEP!
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(20 << 30, 24 << 30)):
        assert prog._should_unload_upscaler_after_handoff(
            qfe, fake_up, video_storage=x, target_h=32, target_w=32, keep_patchers=None
        ) is True
    with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(60 << 30, 96 << 30)):
        assert prog._should_unload_upscaler_after_handoff(
            qfe, fake_up, video_storage=x, target_h=32, target_w=32, keep_patchers=None
        ) is False


def test_p5_vsr_shared_headroom_single_probe_same_device_budget_and_qf_sol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qf_sol
    from qf_internal.runtime_policy import _engine_facade as qfe
    from qf_internal.vsr import capi_abi as vabi

    # 1. safe_resident_vram_bytes_or_none returns None on error/missing, int on success.
    assert qfe.safe_resident_vram_bytes_or_none(SimpleNamespace()) is None
    assert qfe.safe_resident_vram_bytes_or_none(SimpleNamespace(resident_vram_bytes=lambda: (_ for _ in ()).throw(RuntimeError("e")))) is None
    assert qfe.safe_resident_vram_bytes_or_none(SimpleNamespace(resident_vram_bytes=lambda: 4096)) == 4096

    # 2. ensure_stage_cuda_headroom single probe + cross-device guard + min(env, node) budget + dit_res double control + did_empty_cache_out!
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    events: list[str] = []
    cuda0 = torch.device("cuda", 0)

    def _mk_t(phys_free_b: int, res_b: int = 0):
        return SimpleNamespace(
            cuda=SimpleNamespace(
                mem_get_info=lambda _d: events.append("mem_get_info") or (phys_free_b, 24 << 30),
                memory_reserved=lambda _d: res_b,
                empty_cache=lambda: events.append("empty_cache"),
            )
        )

    vae0 = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30)
    vae1 = SimpleNamespace(device_id=1, resident_vram_bytes=lambda: 2 << 30)
    did_ec: list[bool] = [False]
    ok = vabi.ensure_stage_cuda_headroom(
        None,
        peer_ctx=vae0,
        peer_kind="vae",
        extra_peers=((vae1, "vae"),),
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_t(4 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        offload_peer_fn=lambda _l, p, k: events.append(f"offload:{k}:dev{p.device_id}"),
        empty_cache_fn=lambda _t, _d: events.append("empty_cache"),
        did_empty_cache_out=did_ec,
    )
    assert ok is True
    assert did_ec == [True]
    assert events == ["mem_get_info", "offload:vae:dev0", "empty_cache"]

    # dit_res=5G already resident -> 4G+5G >= 7G -> NO offload!
    events.clear()
    did_ec = [False]
    ok2 = vabi.ensure_stage_cuda_headroom(
        None,
        peer_ctx=vae0,
        peer_kind="vae",
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_t(4 << 30),
        dit_resident_bytes=5 << 30,
        dit_ws_bytes=5 << 30,
        offload_peer_fn=lambda _l, p, k: events.append(f"offload:{k}"),
        empty_cache_fn=lambda _t, _d: events.append("empty_cache"),
        did_empty_cache_out=did_ec,
    )
    assert ok2 is False and did_ec == [False] and events == ["mem_get_info"]

    # 3. qf_sol.Options.native Stage 2 fast -> first_layers_dense=0; balanced/Stage 1 untouched!
    s2_fast = qf_sol.from_loader(sparse_attn="fast").native(total_steps=8, step_offset=3)
    assert s2_fast["first_steps_dense"] == 0 and s2_fast["first_layers_dense"] == 0
    s1_fast = qf_sol.from_loader(sparse_attn="fast").native(total_steps=8, step_offset=0)
    assert s1_fast["first_steps_dense"] == 1 and "first_layers_dense" not in s1_fast
    s2_bal = qf_sol.from_loader(sparse_attn="balanced").native(total_steps=8, step_offset=3)
    assert "first_layers_dense" not in s2_bal

    # 4. Real min(env, node) budget deduction + torch.cuda.memory_reserved + multi-GPU unknown-peer guard + default unload_vram!
    #    phys_free=20G (ample physically), but QF_VRAM_BUDGET_MB=6144 < vram_budget_mb=16384 -> eff_budget=6G;
    #    peer_known = dit_res(0) + vae_res(2G) + torch_reserved(1G) = 3G -> eff_free=3G < dit_ws(5G)+2G -> MUST offload!
    events.clear()
    monkeypatch.setenv("QF_VRAM_BUDGET_MB", "6144")
    ok_env_min = vabi.ensure_stage_cuda_headroom(
        None,
        peer_ctx=vae0,
        peer_kind="vae",
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_t(20 << 30, res_b=1 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        vram_budget_mb=16384,
        offload_peer_fn=lambda _l, p, k: events.append(f"offload:{k}:dev{p.device_id}"),
        empty_cache_fn=lambda _t, _d: events.append("empty_cache"),
    )
    assert ok_env_min is True and events == ["mem_get_info", "offload:vae:dev0", "empty_cache"]

    # Reverse: node budget (6144 MiB) stricter than QF_VRAM_BUDGET_MB (16384 MiB) -> still uses min=6G -> MUST offload!
    events.clear()
    monkeypatch.setenv("QF_VRAM_BUDGET_MB", "16384")
    ok_node_min = vabi.ensure_stage_cuda_headroom(
        None,
        peer_ctx=vae0,
        peer_kind="vae",
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_t(20 << 30, res_b=1 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        vram_budget_mb=6144,
        offload_peer_fn=lambda _l, p, k: events.append(f"offload:{k}:dev{p.device_id}"),
        empty_cache_fn=lambda _t, _d: events.append("empty_cache"),
    )
    assert ok_node_min is True and events == ["mem_get_info", "offload:vae:dev0", "empty_cache"]
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

    # Multi-GPU: peer with device_id=None MUST NOT be considered same-device!
    peer_unknown = SimpleNamespace(resident_vram_bytes=lambda: 2 << 30)
    t_mgpu = SimpleNamespace(
        cuda=SimpleNamespace(
            device_count=lambda: 2,
            mem_get_info=lambda _d: (4 << 30, 24 << 30),
            memory_reserved=lambda _d: 0,
            empty_cache=lambda: None,
        )
    )
    assert vabi._is_peer_same_cuda_device(peer_unknown, 0, torch_mod=t_mgpu) is False
    assert vabi._is_peer_same_cuda_device(peer_unknown, 1, torch_mod=None) is False
    t_1gpu = SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 1))
    assert vabi._is_peer_same_cuda_device(peer_unknown, 0, torch_mod=t_1gpu) is True

    # Default _do_offload (offload_peer_fn=None) probes callable p_ctx.unload_vram(0) FIRST before raw C-API!
    ul_calls: list[int] = []
    peer_ul = SimpleNamespace(
        device_id=0,
        resident_vram_bytes=lambda: 2 << 30,
        unload_vram=lambda req=0: ul_calls.append(int(req)) or (2 << 30),
    )
    ok_def = vabi.ensure_stage_cuda_headroom(
        None,
        peer_ctx=peer_ul,
        peer_kind="vae",
        device=cuda0,
        min_bytes=16 << 20,
        torch_mod=_mk_t(4 << 30),
        dit_resident_bytes=0,
        dit_ws_bytes=5 << 30,
        offload_peer_fn=None,
        empty_cache_fn=lambda _t, _d: None,
    )
    assert ok_def is True and ul_calls == [0]


# ── Process CR Confirmed Fix Coverage (Unload Barriers, UAF, ensure, Vision Reload, Warmup, Upscaler Pool) ──


def test_cr_fix_unload_barriers_post_free_free_memory_and_unload_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _ensure_comfy_stubs():
        import comfy.model_management as mm
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.nodes import unload_node as unode
        from qf_internal.nodes import utility_nodes as util_n
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cache_registry as creg

        # 1. utility_nodes._lazy_engine_mod resolves real lazy_engine (no typo "qf_model_patcher")!
        assert util_n._lazy_engine_mod() is le
        assert unode._lazy_engine_mod() is le

        # 2. POST /free (unload_all_models) enters bg_preload_unload_barrier(), calls BOTH
        #    cancel_all_bg_preloads(wait=True) AND cancel_torch_cuda_warmup(wait=True),
        #    and skips empty_cache / destructive pipeline sweep when either returns False!
        fake_mm = SimpleNamespace(
            free_memory=lambda *a, **kw: None,
            load_models_gpu=lambda *a, **kw: None,
            unload_all_models=lambda *a, **kw: None,
            soft_empty_cache=lambda *a, **kw: None,
            get_free_memory=lambda _d: 4 << 30,
            current_loaded_models=[],
            cleanup_models=lambda: None,
        )
        with (
            mock.patch.dict(sys.modules, {"comfy.model_management": fake_mm}),
            mock.patch.object(sys.modules["comfy"], "model_management", fake_mm, create=True),
        ):
            util_n._install_vram_lifecycle_hooks()

        seen_events: list[tuple[str, int]] = []
        sweep_calls = [0]
        untracked_sweep_calls = [0]
        drain_calls = [0]
        empty_calls = [0]

        def _fake_cancel_bg(*, wait=True, timeout_s=None):
            seen_events.append(("cancel_bg", le._BG_PRELOAD_ACTIVE_UNLOADS))
            return False  # simulate timeout

        def _fake_cancel_wu(*, device_id=None, wait=True, timeout_s=5.0, clear_done=True):
            seen_events.append(("cancel_wu", le._BG_PRELOAD_ACTIVE_UNLOADS))
            return True

        with (
            mock.patch.object(le, "cancel_all_bg_preloads", side_effect=_fake_cancel_bg),
            mock.patch.object(qfe, "cancel_torch_cuda_warmup", side_effect=_fake_cancel_wu),
            mock.patch.object(util_n, "_sweep_dead_pipelines", side_effect=lambda *a, **kw: sweep_calls.__setitem__(0, sweep_calls[0] + 1)),
            mock.patch.object(unode, "sweep_untracked_native_for_unload_all", side_effect=lambda *a, **kw: untracked_sweep_calls.__setitem__(0, untracked_sweep_calls[0] + 1)),
            mock.patch.object(creg.CACHE_REGISTRY, "release_pool", return_value=0),
            mock.patch.object(creg.CACHE_REGISTRY, "offload_all_vram", return_value=0),
            mock.patch.object(qfe, "_drain_deferred_raw_c_destroys", side_effect=lambda: drain_calls.__setitem__(0, drain_calls[0] + 1)),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()),
            mock.patch.object(util_n, "_active_cuda_device_indices", return_value=[0]),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.__setitem__(0, empty_calls[0] + 1)),
        ):
            fake_mm.unload_all_models()
        # Barrier MUST have been active (>0) during cancel calls (pre-unload cancel_bg + cancel_wu first)
        # and restored to 0 after exit!
        assert seen_events == [("cancel_bg", 1), ("cancel_wu", 1)]
        assert le._BG_PRELOAD_ACTIVE_UNLOADS == 0
        # Because cancel_bg timed out returning False -> destructive pipeline sweep, untracked sweep, drain, and empty_cache SKIPPED!
        assert sweep_calls[0] == 0 and untracked_sweep_calls[0] == 0 and drain_calls[0] == 0 and empty_calls[0] == 0

        # Positive control: when BOTH cancel_bg & cancel_wu return True, teardown + drain + empty_cache ALL execute!
        with (
            mock.patch.object(le, "cancel_all_bg_preloads", return_value=True),
            mock.patch.object(qfe, "cancel_torch_cuda_warmup", return_value=True),
            mock.patch.object(util_n, "_sweep_dead_pipelines", side_effect=lambda *a, **kw: sweep_calls.__setitem__(0, sweep_calls[0] + 1)),
            mock.patch.object(unode, "sweep_untracked_native_for_unload_all", side_effect=lambda *a, **kw: untracked_sweep_calls.__setitem__(0, untracked_sweep_calls[0] + 1)),
            mock.patch.object(creg.CACHE_REGISTRY, "release_pool", return_value=0),
            mock.patch.object(creg.CACHE_REGISTRY, "offload_all_vram", return_value=0),
            mock.patch.object(qfe, "_drain_deferred_raw_c_destroys", side_effect=lambda: drain_calls.__setitem__(0, drain_calls[0] + 1)),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()),
            mock.patch.object(util_n, "_active_cuda_device_indices", return_value=[0]),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.__setitem__(0, empty_calls[0] + 1)),
        ):
            fake_mm.unload_all_models()
        assert sweep_calls[0] == 2 and untracked_sweep_calls[0] == 1 and drain_calls[0] == 1 and empty_calls[0] == 1

        # Warmup timeout alone skips empty_cache() while allowing safe pipeline sweep!
        seen_events.clear()
        empty_calls[0] = 0
        with (
            mock.patch.object(le, "cancel_all_bg_preloads", return_value=True),
            mock.patch.object(qfe, "cancel_torch_cuda_warmup", return_value=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device", side_effect=lambda _d: contextlib.nullcontext()),
            mock.patch.object(util_n, "_active_cuda_device_indices", return_value=[0]),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_calls.__setitem__(0, empty_calls[0] + 1)),
        ):
            fake_mm.unload_all_models()
        assert empty_calls[0] == 0

        # 3. mm.free_memory hook: under pressure enters barrier & cancels bg preloads; ample VRAM preserves overlap!
        fm_events: list[tuple[str, int]] = []
        with mock.patch.object(
            le,
            "cancel_all_bg_preloads",
            side_effect=lambda *, wait=True, timeout_s=None: fm_events.append(("fm_cancel", le._BG_PRELOAD_ACTIVE_UNLOADS)) or True,
        ):
            # Ample VRAM (free=4G >= req=1G, no reservation) -> does NOT kill bg preload overlap!
            fake_mm.free_memory(1 << 30, torch.device("cuda", 0))
            assert fm_events == []
            # Under VRAM pressure (free=4G < req=8G) -> enters barrier & cancels bg preloads!
            fake_mm.free_memory(8 << 30, torch.device("cuda", 0))
            assert fm_events == [("fm_cancel", 1)]
            assert le._BG_PRELOAD_ACTIVE_UNLOADS == 0

        # 4. unload_node.unload_quantfunc_vram (offload_to_ram & release_all & connected_only):
        #    enters bg_preload_unload_barrier() and cancels bg preloads STRICTLY BEFORE offload_all_vram!
        order: list[tuple[str, int]] = []
        fake_wrp = SimpleNamespace(
            materialized=False,
            cancel_bg_preload=lambda *, wait=True: order.append(("cancel_bg", le._BG_PRELOAD_ACTIVE_UNLOADS)) or True,
        )
        fake_prov = SimpleNamespace(name="test_lw", kind="xfm", list_handles=lambda: [fake_wrp])
        with (
            mock.patch.object(creg.CACHE_REGISTRY, "list_lazy_wrapper_providers", return_value=[fake_prov]),
            mock.patch.object(
                creg.CACHE_REGISTRY,
                "offload_all_vram",
                side_effect=lambda _ctx: order.append(("offload_all_vram", le._BG_PRELOAD_ACTIVE_UNLOADS)) or 0,
            ),
            mock.patch.object(creg.CACHE_REGISTRY, "list_handle_providers", return_value=[]),
            mock.patch.object(qfe, "cancel_torch_cuda_warmup", return_value=True),
        ):
            unode.unload_quantfunc_vram(mode="offload_to_ram", target="all")
        assert order == [("cancel_bg", 1), ("offload_all_vram", 1)]
        assert le._BG_PRELOAD_ACTIVE_UNLOADS == 0

        # connected_only enters barrier too
        conn_events: list[int] = []
        conn_wrp = SimpleNamespace(
            _qf=SimpleNamespace(
                cancel_bg_preload=lambda *, wait=True: conn_events.append(le._BG_PRELOAD_ACTIVE_UNLOADS) or True,
                resident_vram_bytes=lambda: 0,
                unload_vram=lambda *a, **kw: 0,
            )
        )
        unode.unload_quantfunc_vram(mode="offload_to_ram", target="connected_only", model=conn_wrp)
        assert conn_events == [1]
        assert le._BG_PRELOAD_ACTIVE_UNLOADS == 0


def test_cr_fix_lazy_engine_no_uaf_on_retire_false_and_ensure_error_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (60 << 30, 96 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        wp10 = _make_sparse_ckpt(tmp_path, "dit10_uaf.safetensors", 10 << 30)

        class _FakeReal(qfe.QFEngineHandle):
            def __init__(self):
                self.lib = SimpleNamespace()
                self.xfm = ctypes.c_void_p(0x7777)
                self.capacity_bytes = 10 << 30
                self.host_weight_bytes = 10 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"
                self.destroyed = 0

            def destroy(self):
                self.destroyed += 1
                self.xfm = None

        # 1. CRITICAL UAF FIX: cancelled worker with ckey_out != None where _retire returns False
        #    (another live consumer adopted handle in _PIPELINE_CACHE) MUST NOT call real_out.destroy()!
        in_f = threading.Event()
        rel_f = threading.Event()
        shared_real = _FakeReal()
        retire_calls = [0]

        def _retire_adopted(_ck, _r, _req):
            retire_calls[0] += 1
            return False  # shared with another live consumer

        def _slow_factory():
            in_f.set()
            assert rel_f.wait(timeout=5.0)
            return shared_real, ("ckey", "shared_uaf")

        cold10 = SimpleNamespace(bytes=10 << 30)
        eng_uaf = le.QFLazyEngine(
            _slow_factory,
            estimate_cold=lambda: cold10,
            recipe_key=("r", "shared_uaf"),
            retire=_retire_adopted,
            device_id=0,
            weights_path=wp10,
        )
        assert eng_uaf.start_bg_preload() is True
        assert in_f.wait(timeout=5.0)
        t_cancel = threading.Thread(target=lambda: eng_uaf.cancel_bg_preload(wait=True))
        t_cancel.start()
        time.sleep(0.05)
        rel_f.set()
        t_cancel.join(timeout=5.0)
        assert retire_calls[0] == 1
        assert shared_real.destroyed == 0, "UAF: destroyed shared handle after _retire returned False!"

        # Contrast: when ckey_out is None (unpooled handle), discard MUST call real_out.destroy() once!
        in_f2 = threading.Event()
        rel_f2 = threading.Event()
        priv_real = _FakeReal()

        def _slow_priv():
            in_f2.set()
            assert rel_f2.wait(timeout=5.0)
            return priv_real, None

        eng_priv = le.QFLazyEngine(
            _slow_priv,
            estimate_cold=lambda: cold10,
            recipe_key=("r", "priv_destroy"),
            retire=_retire_adopted,
            device_id=0,
            weights_path=wp10,
        )
        assert eng_priv.start_bg_preload() is True
        assert in_f2.wait(timeout=5.0)
        t_cancel2 = threading.Thread(target=lambda: eng_priv.cancel_bg_preload(wait=True))
        t_cancel2.start()
        time.sleep(0.05)
        rel_f2.set()
        t_cancel2.join(timeout=5.0)
        assert priv_real.destroyed == 1

        # 2. CRITICAL ensure() FIX: non-OOM error with unchanged auth epoch re-raises without 2nd _factory() call!
        bad_calls = [0]

        def _auth_fail():
            bad_calls[0] += 1
            raise RuntimeError("QF_ERR_AUTH: invalid license key")

        eng_err = le.QFLazyEngine(_auth_fail, estimate_cold=lambda: cold10, recipe_key=("r", "err_prop"), device_id=0, weights_path=wp10)
        assert eng_err.start_bg_preload() is True
        with pytest.raises(RuntimeError, match="QF_ERR_AUTH"):
            eng_err.ensure()
        assert bad_calls[0] == 1, "ensure() must re-raise deterministic non-OOM bg error without calling _factory() twice"

        # OOM error in bg preload IS swallowed and retried synchronously in ensure()!
        oom_calls = [0]
        good_real = _FakeReal()

        def _oom_then_ok():
            oom_calls[0] += 1
            if oom_calls[0] == 1:
                raise RuntimeError("CUDA out of memory")
            return good_real, ("ckey", "oom_ok")

        eng_oom = le.QFLazyEngine(_oom_then_ok, estimate_cold=lambda: cold10, recipe_key=("r", "oom_retry"), device_id=0, weights_path=wp10)
        assert eng_oom.start_bg_preload() is True
        assert eng_oom.ensure() is good_real
        assert oom_calls[0] == 2


def test_cr_fix_fastclip_vision_reload_offload_prefetch_auto_and_cuda_warmup_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qf_internal.clip import comfy_adapter as ca
    from qf_internal.clip import node as clip_node
    from qf_internal.introspection import telemetry as tel
    from qf_internal.nodes import unload_node as unode
    from qf_internal.runtime_policy import cuda_warmup as cw

    # 1. _retired_for_reopen=True + _qf_post_unload_idle_ran reset on Vision GPU reload -> offloads Vision ViT!
    aux_offloads = [0]
    hld = SimpleNamespace(
        clip_handle=None,
        _retired_for_reopen=True,
        _qf_post_unload_idle_ran=True,
        _encoding_depth=0,
        _active_native_calls=0,
        _lock=threading.RLock(),
        device_id=0,
        _post_unload_cb=lambda: aux_offloads.__setitem__(0, aux_offloads[0] + 1),
    )
    clip_node._CLIP_CACHE.clear()
    clip_node._CLIP_CACHE[("reopen_vis",)] = SimpleNamespace(_qf_fast_clip_holder=hld)
    ctx_off = _make_unload_ctx(mode="offload_to_ram", preserve_small=True)
    # Already ran -> idempotent no-op!
    clip_node._offload_clip_caches(ctx_off)
    assert aux_offloads[0] == 0
    # Vision ViT reloaded onto CUDA via _move_vision_root_to_device_fast -> resets _qf_post_unload_idle_ran=False!
    dummy_mod = SimpleNamespace(parameters=lambda: (), buffers=lambda: ())
    ca._move_vision_root_to_device_fast(dummy_mod, torch.device("cuda", 0), torch, holder=hld)
    assert hld._qf_post_unload_idle_ran is False
    # Now _offload_clip_caches MUST fire _post_unload_cb even though _retired_for_reopen=True!
    clip_node._offload_clip_caches(ctx_off)
    assert aux_offloads[0] == 1
    assert hld._qf_post_unload_idle_ran is True
    # Subsequent offload without another reload stays idempotent (0 extra calls)!
    clip_node._offload_clip_caches(ctx_off)
    assert aux_offloads[0] == 1
    # Also verify sweep_untracked_native_for_unload_all honors reset latch when _retired_for_reopen=True!
    hld._qf_post_unload_idle_ran = False
    with mock.patch.object(unode, "_loaded_submodule", return_value=SimpleNamespace(live_clip_holders=lambda: [hld])):
        unode.sweep_untracked_native_for_unload_all()
    assert aux_offloads[0] == 2 and hld._qf_post_unload_idle_ran is True
    clip_node._CLIP_CACHE.clear()

    # 2. _bg_vision_prefetch_enabled: None, "", and "auto" all enter proportional host RAM gate!
    monkeypatch.setattr(
        tel,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 64 << 30, "effective_available_bytes": 16 << 30},
    )
    for raw_val in (None, "", "auto", "  AUTO "):
        if raw_val is None:
            monkeypatch.delenv("QF_CLIP_BG_VISION_PREFETCH", raising=False)
        else:
            monkeypatch.setenv("QF_CLIP_BG_VISION_PREFETCH", raw_val)
        assert ca._bg_vision_prefetch_enabled(1 << 30) is True
    # Low cgroup/commit effective RAM disables auto/""/None!
    monkeypatch.setattr(
        tel,
        "_read_host_ram_readonly",
        lambda: {"total_bytes": 64 << 30, "effective_available_bytes": 4 << 30},
    )
    for raw_val in (None, "", "auto"):
        if raw_val is None:
            monkeypatch.delenv("QF_CLIP_BG_VISION_PREFETCH", raising=False)
        else:
            monkeypatch.setenv("QF_CLIP_BG_VISION_PREFETCH", raw_val)
        assert ca._bg_vision_prefetch_enabled(1 << 30) is False
    # Invalid env value fails closed!
    monkeypatch.setenv("QF_CLIP_BG_VISION_PREFETCH", "maybe")
    assert ca._bg_vision_prefetch_enabled(1 << 30) is False
    monkeypatch.delenv("QF_CLIP_BG_VISION_PREFETCH", raising=False)

    # _BgVisionPrefetcher.start() clears self._thread = None if th.start() fails!
    pf = ca._BgVisionPrefetcher(real_path="/tmp/none.st", hdr_info={}, torch_mod=torch, aux_dtype=torch.float32)
    with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread cap")):
        assert pf.start() is False
    assert pf._thread is None

    # 3. cuda_warmup dedicated Stream + Conv3d + Matmul + SDPA + BF16 fallback + empty_cache BEFORE thread clear!
    cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
    op_log: list[tuple[str, object]] = []
    empty_saw_thread_set = [False]
    default_sync_calls = [0]

    class _FakeStream:
        def __init__(self, device=0):
            op_log.append(("stream_init", device))

        def synchronize(self):
            op_log.append(("stream_sync", True))

    @contextlib.contextmanager
    def _dev_cm(d):
        yield d

    @contextlib.contextmanager
    def _stream_cm(s):
        op_log.append(("stream_enter", isinstance(s, _FakeStream)))
        yield s

    def _spy_empty():
        with cw._TORCH_WARMUP_LOCK:
            cur = cw._TORCH_WARMUP_CACHE.get(0)
            empty_saw_thread_set[0] = bool(cur is not None and cur.get("thread") is not None)
        op_log.append(("empty_cache", True))

    fake_torch_sm75 = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        device=lambda kind, idx: (kind, idx),
        zeros=lambda shape, device=None, dtype=None: SimpleNamespace(shape=shape, device=device, dtype=dtype),
        matmul=lambda a, b: op_log.append(("matmul", (a.shape, a.dtype))) or a,
        nn=SimpleNamespace(
            functional=SimpleNamespace(
                conv3d=lambda x, w: op_log.append(("conv3d", (x.shape, w.shape, x.dtype))) or x,
                scaled_dot_product_attention=lambda q, k, v: op_log.append(("sdpa", (q.shape, q.dtype))) or q,
            )
        ),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            device=lambda d: _dev_cm(d),
            is_current_stream_capturing=lambda: False,
            mem_get_info=lambda _d: (80 << 30, 96 << 30),
            get_device_capability=lambda _d: (7, 5),  # SM75 -> MUST fall back to float16!
            Stream=_FakeStream,
            stream=_stream_cm,
            synchronize=lambda _d: default_sync_calls.__setitem__(0, default_sync_calls[0] + 1),
            empty_cache=_spy_empty,
        ),
    )
    assert not hasattr(cw, "wait_torch_cuda_warmup")
    assert cw.schedule_async_torch_cuda_warmup(0, fake_torch_sm75) is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = cw._TORCH_WARMUP_CACHE.get(0)
        if st is not None and st.get("finished"):
            break
        time.sleep(0.005)
    assert cw._TORCH_WARMUP_CACHE.get(0, {}).get("finished") is True
    assert default_sync_calls[0] == 0, "warmup must synchronize dedicated Stream, not default stream"
    assert empty_saw_thread_set[0] is True, "empty_cache() MUST run before cur['thread'] is cleared!"
    assert ("stream_init", 0) in op_log
    assert ("conv3d", ((1, 4, 2, 4, 4), (4, 4, 1, 1, 1), "fp16")) in op_log
    assert ("matmul", ((16, 16), "fp16")) in op_log
    assert ("sdpa", ((1, 1, 8, 16), "fp16")) in op_log
    op_names = [name for name, _payload in op_log]
    assert op_names.index("matmul") < op_names.index("conv3d") < op_names.index("sdpa")
    assert ("stream_sync", True) in op_log
    cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)


def test_cr_fix_upscaler_residency_killswitch_cpu_guard_and_pool_ino0_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _ensure_comfy_stubs():
        import qf_h3_progressive_sampler as prog
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.vsr import _upscaler_pool as up_pool
        from qf_internal.vsr import h3_upscaler as h3up

        # 1. Single-source entry type (no duplicate _CachedUpscalerEntry class)!
        assert h3up._CachedUpscalerEntry is up_pool.NativeUpscalerEntry

        # 2. native_upscaler_cache_resident_bytes queries C-API when present and returns 0 when empty!
        h3up.clear_native_upscaler_cache()
        assert h3up.native_upscaler_cache_resident_bytes(0) == 0

        def _fake_res(_h, out_ptr):
            out_ptr._obj.value = 687 << 20
            return 0

        fake_lib = SimpleNamespace(qf_upscaler_resident_vram_bytes=_fake_res, qf_upscaler_destroy=lambda _h: 0)
        k0 = ("lib", "/tmp/up.st", (1, 123), (100, 100), 0, b"{}")
        e0 = up_pool.NativeUpscalerEntry(k0, fake_lib, ctypes.c_void_p(0x1234))
        h3up._NATIVE_UPSCALER_CACHE[k0] = e0
        try:
            assert h3up.native_upscaler_cache_resident_bytes(0) == (687 << 20)
            assert h3up.native_upscaler_cache_resident_bytes(1) == 0
        finally:
            h3up.clear_native_upscaler_cache()

        # 3. QF_UPSCALER_KEEP_RESIDENT=0 kill switch in BOTH progressive AND standalone!
        monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "0")
        with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(80 << 30, 96 << 30)):
            assert h3up.should_keep_upscaler_resident(dev_id=0, qfe_mod=qfe) is False
            assert qfe.should_keep_standalone_upscaler_resident(0) is False
            assert prog._should_unload_upscaler_after_handoff(
                qfe, h3up, video_storage=torch.zeros((1, 24, 4, 8, 8)), target_h=16, target_w=16, keep_patchers=None
            ) is True
        monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)

        # 4. parallel_config dev_id resolution + CPU tensor does NOT probe GPU 0 when dev_id omitted!
        probed_devs: list[int] = []

        def _spy_qecv(dev_id, _t=None, *, vram_budget_mb=0):
            probed_devs.append(int(dev_id))
            return (80 << 30, 96 << 30)

        with mock.patch.object(qfe, "query_effective_cuda_vram", side_effect=_spy_qecv):
            # CPU video_storage with allow_default_dev0=False (standalone) -> MUST NOT probe GPU 0!
            assert h3up.should_keep_upscaler_resident(video_storage=torch.zeros((1, 24, 4, 8, 8)), qfe_mod=qfe) is False
            assert probed_devs == []
            # With parallel_config devices=[2] -> probes device 2!
            assert h3up.should_keep_upscaler_resident(
                video_storage=torch.zeros((1, 24, 4, 8, 8)),
                parallel_config={"devices": [2, 3]},
                qfe_mod=qfe,
            ) is True
            assert probed_devs == [2]

        # 6. default_bg_dit_enc_reserve_bytes: continuous dimensionless ratios of eff_total_b (zero GB cliffs):
        #    multimodal=0.25*total, non-multimodal=0.15*total, live CLIP=pending_deficit + 0.06*total!
        from qf_internal.runtime_policy import cache_registry as creg
        from qf_internal.runtime_policy import cuda_warmup as cw

        tot_96 = 96 << 30
        with (
            mock.patch.object(cw, "query_effective_cuda_vram", return_value=(80 << 30, tot_96)),
            mock.patch.object(creg.CACHE_REGISTRY, "list_handle_providers", return_value=[]),
        ):
            assert cw.default_bg_dit_enc_reserve_bytes(0, is_multimodal=True) == int(round(0.25 * tot_96))
            assert cw.default_bg_dit_enc_reserve_bytes(0, is_multimodal=False) == int(round(0.15 * tot_96))
        fake_clip_h = SimpleNamespace(
            _closed=False,
            device_id=0,
            info=SimpleNamespace(estimated_weight_bytes=14 << 30),
            resident_vram_bytes=lambda *, non_blocking=True: 14 << 30,
        )
        fake_clip_prov = SimpleNamespace(kind="clip", list_handles=lambda: [fake_clip_h])
        with (
            mock.patch.object(cw, "query_effective_cuda_vram", return_value=(80 << 30, tot_96)),
            mock.patch.object(creg.CACHE_REGISTRY, "list_handle_providers", return_value=[fake_clip_prov]),
        ):
            assert cw.default_bg_dit_enc_reserve_bytes(0, is_multimodal=True) == int(round(0.06 * tot_96))
        fake_clip_evicted = SimpleNamespace(
            _closed=False,
            device_id=0,
            info=SimpleNamespace(estimated_weight_bytes=14 << 30),
            resident_vram_bytes=lambda *, non_blocking=True: 2 << 30,
        )
        fake_clip_prov2 = SimpleNamespace(kind="clip", list_handles=lambda: [fake_clip_evicted])
        with (
            mock.patch.object(cw, "query_effective_cuda_vram", return_value=(80 << 30, tot_96)),
            mock.patch.object(creg.CACHE_REGISTRY, "list_handle_providers", return_value=[fake_clip_prov2]),
        ):
            assert cw.default_bg_dit_enc_reserve_bytes(0, is_multimodal=True) == (12 << 30) + int(round(0.06 * tot_96))

        # 5. _upscaler_pool.acquire_isolated bypasses pool fail-closed on st_ino == 0 or os.stat failure!
        pool = up_pool.NativeUpscalerPool(name="test_ino0", isolate_by_auth=True, register_atexit=False)
        creates = [0]
        destroys = [0]

        def _mk_up(_cp_ptr, out_h):
            creates[0] += 1
            out_h._obj.value = 0x9000 + creates[0]
            return 0

        def _rm_up(_h):
            destroys[0] += 1
            return 0

        mock_lib = SimpleNamespace(qf_upscaler_create=_mk_up, qf_upscaler_destroy=_rm_up)
        missing_path = str(tmp_path / "does_not_exist.safetensors")
        with mock.patch.object(up_pool, "_sync_auth_with_resolved_key", return_value=None):
            e_miss = pool.acquire_isolated(mock_lib, model_path=missing_path, device_id=0, config_json={"a": 1})
            assert len(pool.entries) == 0, "os.stat failure MUST bypass pool (never key on (0,0,0,0))"
            pool.release(e_miss)
            assert destroys[0] == 1

            real_f = tmp_path / "ino0.safetensors"
            real_f.write_bytes(b"0" * 16)
            orig_stat = os.stat
            orig_st = orig_stat(real_f)

            def _ino0_stat(p, *a, **kw):
                if os.fspath(p) == str(real_f):
                    return SimpleNamespace(
                        st_mode=orig_st.st_mode,
                        st_dev=orig_st.st_dev,
                        st_ino=0,
                        st_size=orig_st.st_size,
                        st_mtime_ns=orig_st.st_mtime_ns,
                        st_ctime_ns=orig_st.st_ctime_ns,
                    )
                return orig_stat(p, *a, **kw)

            with mock.patch.object(os, "stat", side_effect=_ino0_stat):
                e_ino0 = pool.acquire_isolated(mock_lib, model_path=str(real_f), device_id=0, config_json={"a": 1})
                assert len(pool.entries) == 0, "st_ino == 0 MUST bypass pool!"
                pool.release(e_ino0)
                assert destroys[0] == 2


# ── Concrete Mutation Arms (M-P1 .. M-P5): breaking each production rule MUST turn RED ──


def test_mutation_arms_m_p1_through_m_p5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _ensure_comfy_stubs():
        import qf_sol
        from qf_internal.clip import comfy_adapter as ca
        from qf_internal.clip import node as clip_node
        from qf_internal.clip import probe_config as pc
        from qf_internal.introspection import telemetry as tel
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw
        from qf_internal.vsr import capi_abi as vabi
        from qf_internal.vsr import h3_upscaler as h3up

        # M-P1: dropping st_ino==0 rejection in peek_cached_clip_resolved_type allows poisoned zero-inode hit!
        ckpt = _make_clip_ckpt(tmp_path / "mut_p1.safetensors")
        pc.clear_clip_inspect_cache()
        pc.inspect_clip_checkpoint(str(ckpt), type_name="minimax")
        s4 = clip_node._ckpt_stat4(str(ckpt))
        assert s4 is not None
        assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax", stat4=(s4[0], s4[1], 0, s4[3])) is None
        mut_peek = _compile_mutated_fn(
            pc.peek_cached_clip_resolved_type,
            "if len(stat4) != 4 or int(stat4[2]) == 0:\n            return None",
            "if len(stat4) != 4:\n            return None",
        )
        # Seed a zero-inode key and prove real peek rejects it while mutated peek would accept it!
        z_ckey = (pc._clip_canon_path(str(ckpt)), (s4[0], s4[1], 0, s4[3]), "minimax")
        pc._CLIP_INSPECT_CACHE[z_ckey] = ({"resolved_type": "minimax"}, 64)
        try:
            assert pc.peek_cached_clip_resolved_type(str(ckpt), "minimax", stat4=(s4[0], s4[1], 0, s4[3])) is None
            with pytest.raises(AssertionError):
                assert mut_peek(str(ckpt), "minimax", stat4=(s4[0], s4[1], 0, s4[3])) is None
        finally:
            pc.clear_clip_inspect_cache()

        # M-P2: dropping proportional alpha ceiling in can_admit_co_residency admits over-subscribed 28G GPU (turns RED)!
        # Choose total=28G, free=16G (live_used=12G), cand=8G, next_need=5G:
        # Check 1: 12+8+5=25G > 0.88*28G (24.64G) -> False; Check 2: 8+5=13G <= 0.88*16G (14.08G) -> isolates Check 1!
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (16 << 30, 28 << 30))
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=8 << 30, enc_reserve_bytes=5 << 30) is False
        mut_co = _compile_mutated_fn(
            cw.can_admit_co_residency,
            "if (used_plus_known + cand_delta + next_need) > alpha * eff_total_b:",
            "if False:",
        )
        with pytest.raises(AssertionError):
            assert mut_co(0, candidate_bytes=8 << 30, next_stage_need_bytes=5 << 30) is False

        # M-P3: dropping host RAM headroom gate in _bg_vision_prefetch_enabled turns low-RAM rejection RED!
        monkeypatch.delenv("QF_CLIP_BG_VISION_PREFETCH", raising=False)
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 64 << 30, "effective_available_bytes": 4 << 30},
        )
        assert ca._bg_vision_prefetch_enabled(1 << 30) is False
        mut_pf = _compile_mutated_fn(
            ca._bg_vision_prefetch_enabled,
            "return bool(check_ram(vis_est, min_ram_mult=_BG_VISION_RAM_SAFETY_MULT))",
            "return True",
        )
        with pytest.raises(AssertionError):
            assert mut_pf(1 << 30) is False

        # M-P4: dropping QF_UPSCALER_KEEP_RESIDENT kill switch in should_keep_upscaler_resident &
        # should_keep_standalone_upscaler_resident turns RED!
        monkeypatch.setenv("QF_UPSCALER_KEEP_RESIDENT", "0")
        eng_m4 = SimpleNamespace(
            vram_budget_bytes=0,
            capacity_bytes=12 << 30,
            resident_vram_bytes=lambda non_blocking=True: 12 << 30,
            cold_vram_need_bytes=lambda: SimpleNamespace(bytes=12 << 30, working_set_floor_bytes=0),
            vram_need_bytes=lambda _sh: 16 << 30,
        )
        p_m4 = SimpleNamespace(model=SimpleNamespace(_qf=eng_m4, _qf_peak_activation_bytes=0))
        with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(80 << 30, 96 << 30)):
            assert h3up.should_keep_upscaler_resident(dev_id=0, keep_patchers=(p_m4,), qfe_mod=qfe) is False
            mut_keep = _compile_mutated_fn(
                h3up.should_keep_upscaler_resident,
                'if raw_kill in ("0", "false", "no", "off"):\n        return False',
                "if False:\n        return False",
            )
            with pytest.raises(AssertionError):
                assert mut_keep(dev_id=0, keep_patchers=(p_m4,), qfe_mod=qfe) is False
            assert cw.should_keep_standalone_upscaler_resident(0) is False
            mut_keep_sa = _compile_mutated_fn(
                cw.should_keep_standalone_upscaler_resident,
                "if raw_kill in _FALSY_ENV_VALUES:\n        return False",
                "if False:\n        return False",
            )
            with pytest.raises(AssertionError):
                assert mut_keep_sa(0) is False
        monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)

        # M-P5a: dropping coexistence check in ensure_stage_cuda_headroom breaks 6G/8G peer offload!
        cuda0 = torch.device("cuda", 0)
        vae0 = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30)
        t_4g = SimpleNamespace(
            cuda=SimpleNamespace(
                mem_get_info=lambda _d: (4 << 30, 24 << 30),
                memory_reserved=lambda _d: 0,
                empty_cache=lambda: None,
            )
        )
        assert vabi.ensure_stage_cuda_headroom(
            None,
            peer_ctx=vae0,
            peer_kind="vae",
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=t_4g,
            dit_resident_bytes=0,
            dit_ws_bytes=5 << 30,
            offload_peer_fn=lambda *_a: None,
            empty_cache_fn=lambda *_a: None,
        ) is True
        mut_hr = _compile_mutated_fn(
            vabi.ensure_stage_cuda_headroom,
            "need_coexist = _coexist_needs_reclaim(phys_free)",
            "need_coexist = False",
        )
        with pytest.raises(AssertionError):
            assert mut_hr(
                None,
                peer_ctx=vae0,
                peer_kind="vae",
                device=cuda0,
                min_bytes=16 << 20,
                torch_mod=t_4g,
                dit_resident_bytes=0,
                dit_ws_bytes=5 << 30,
                offload_peer_fn=lambda *_a: None,
                empty_cache_fn=lambda *_a: None,
            ) is True

        # M-P5b: dropping profile == "fast" guard in qf_sol.Options.native leaks first_layers_dense=0 to balanced!
        bal_opt = qf_sol.from_loader(sparse_attn="balanced")
        assert "first_layers_dense" not in bal_opt.native(total_steps=8, step_offset=3)
        mut_native = _compile_mutated_fn(
            qf_sol.Options.native,
            'if self.profile == "fast" and offset > 0 and first_steps_dense == 0:',
            "if offset > 0 and first_steps_dense == 0:",
        )
        with pytest.raises(AssertionError):
            assert "first_layers_dense" not in mut_native(bal_opt, total_steps=8, step_offset=3)


def test_p1_fastclip_load_clip_e2e_warm_zero_open_and_wddm_coexist_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real QuantFuncFastCLIP.load_clip() warm call hits REAL _CLIP_CACHE via _try_reuse_clip_cache
    with 0 inspect & 0 os.open, and WDDM coexist margin scales against eff_total."""
    with _ensure_comfy_stubs():
        from qf_internal.clip import node as clip_node
        from qf_internal.clip import probe_config as pc
        from qf_internal.vsr import capi_abi

        ckpt = _make_clip_ckpt(tmp_path / "qwen3_vl_clip.safetensors")
        real_p = os.path.realpath(str(ckpt))
        s4 = pc._clip_stat4_regular(real_p)
        assert s4 is not None

        pc.clear_clip_inspect_cache()
        with clip_node._CLIP_CACHE_LOCK:
            saved_cache = dict(clip_node._CLIP_CACHE)
            clip_node._CLIP_CACHE.clear()
        try:
            class _FakeLib:
                pass

            fake_lib = _FakeLib()
            def_attn = pc._DEFAULT_ATTN_BACKEND
            fake_holder = SimpleNamespace(
                clip_handle=object(),
                _closed=False,
                _retire_when_idle=False,
                _retired_for_reopen=False,
                device_id=0,
                lib=fake_lib,
                attention_backend=def_attn,
                sparse_attn="off",
            )
            fake_clip_obj = SimpleNamespace(_qf_fast_clip_holder=fake_holder)

            # Populate inspect cache AND REAL _CLIP_CACHE with exact _build_clip_cache_key (NO mock of _try_reuse_clip_cache!)
            pc._put_cached_clip_inspect(
                (pc._clip_canon_path(real_p), s4, "auto"),
                {"real_path": real_p, "resolved_type": "minimax", "is_standard_fp_or_fp8": True, "quant_formats": []},
            )
            pc._put_cached_clip_inspect(
                (pc._clip_canon_path(real_p), s4, "minimax"),
                {"real_path": real_p, "resolved_type": "minimax", "is_standard_fp_or_fp8": True, "quant_formats": []},
            )
            real_ckey = clip_node._build_clip_cache_key(
                fake_lib,
                real_p,
                s4,
                "minimax",
                attention_backend=def_attn,
                sparse_attn="off",
                dev_id=0,
                vram_budget_mb=0,
                enable_cuda_graph="auto",
                unload_after_encode=False,
                emb_dir=str(tmp_path),
            )
            assert real_ckey is not None
            with clip_node._CLIP_CACHE_LOCK:
                clip_node._CLIP_CACHE[real_ckey] = fake_clip_obj

            monkeypatch.setattr(clip_node._qfe, "has_native_clip_api", lambda _l: True)
            monkeypatch.setattr(clip_node._qfe, "say", lambda *_a, **_kw: None)

            inspect_calls = [0]
            orig_inspect = pc.inspect_clip_checkpoint

            def _spy_inspect(*a, **kw):
                inspect_calls[0] += 1
                return orig_inspect(*a, **kw)

            open_calls = [0]
            orig_open = os.open

            def _spy_open(path, *a, **kw):
                if os.path.realpath(str(path)) == real_p:
                    open_calls[0] += 1
                return orig_open(path, *a, **kw)

            monkeypatch.setattr(pc, "inspect_clip_checkpoint", _spy_inspect)
            monkeypatch.setattr(os, "open", _spy_open)

            loader = clip_node.QuantFuncFastCLIP()
            fake_fp = SimpleNamespace(
                get_full_path_or_raise=lambda _cat, name: name,
                get_folder_paths=lambda _cat: [str(tmp_path)],
            )
            # Both type="auto" and explicit type="minimax" hit REAL _CLIP_CACHE with 0 inspect & 0 open!
            out_auto = loader.load_clip(
                clip_name=str(ckpt),
                type="auto",
                device="default",
                _folder_paths=fake_fp,
                _lib=fake_lib,
            )
            assert out_auto == (fake_clip_obj,)
            out_explicit = loader.load_clip(
                clip_name=str(ckpt),
                type="minimax",
                device="default",
                _folder_paths=fake_fp,
                _lib=fake_lib,
            )
            assert out_explicit == (fake_clip_obj,)
            assert inspect_calls[0] == 0
            assert open_calls[0] == 0

            # Negative control: closed holder in _CLIP_CACHE is evicted & NOT reused
            fake_holder._closed = True
            assert (
                clip_node._try_reuse_clip_cache(
                    real_ckey,
                    fake_lib,
                    real_path=real_p,
                    resolved_type="minimax",
                    attention_backend="auto",
                    sparse_attn="off",
                    dev_id=0,
                )
                is None
            )
            assert real_ckey not in clip_node._CLIP_CACHE

            # WDDM coexist margin: on 16 GiB WDDM, 18% = 2.88 GiB > 2.0 GiB so phys_free=7.5G < 5G+2.88G triggers reclaim!
            monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
            monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
            reclaimed = []
            fake_torch = SimpleNamespace(
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    mem_get_info=lambda _d=None: (int(7.5 * (1 << 30)), 16 << 30),
                    memory_reserved=lambda _d=None: 0,
                    device_count=lambda: 1,
                )
            )
            peer = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 2 << 30, unload_vram=lambda _r: reclaimed.append("p") or (2 << 30))
            did = capi_abi.ensure_stage_cuda_headroom(
                None,
                peer_ctx=peer,
                peer_kind="vae",
                device=torch.device("cuda", 0),
                min_bytes=1 << 20,
                torch_mod=fake_torch,
                dit_ws_bytes=5 << 30,
                dit_resident_bytes=0,
                empty_cache_fn=lambda *_a: None,
            )
            assert did is True and reclaimed == ["p"]
        finally:
            with clip_node._CLIP_CACHE_LOCK:
                clip_node._CLIP_CACHE.clear()
                clip_node._CLIP_CACHE.update(saved_cache)
            pc.clear_clip_inspect_cache()


# ── Comprehensive Cold/Warm, VSR & Pool Regression, Boundary & Mutation Suite ──


def test_bg_dit_preload_completed_before_ensure_retire_join_timeout_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (a) completed bg preload before ensure() retires cleanly on cancel/retire/POST /free/UnloadVRAM
    with 0 VRAM leak & 0 D2H; (b) 15.0s default join timeout; (c) cold_bytes<=0/None/exc fail-closed;
    (d) QF_BG_DIT_PRELOAD=maybe fail-closed; (e) unload epoch recorded before admission;
    (f) cancel checked before _PIPELINE_CACHE publish; (g) stabilized flight key across loaded_so_path();
    (h) ensure() falls back cleanly on non-unload cancel vs raises on actual unload barrier."""
    with _ensure_comfy_stubs():
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import _facade_ns as mp_ns
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.nodes import unload_node as un
        from qf_internal.nodes import utility_nodes as util
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw

        if getattr(util, "qfmp", None) is None:
            monkeypatch.setattr(util, "qfmp", mp_ns, raising=False)

        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (80 << 30, 96 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        wp10 = _make_sparse_ckpt(tmp_path, "dit10_comp.safetensors", 10 << 30)
        wp12 = _make_sparse_ckpt(tmp_path, "dit12_comp.safetensors", 12 << 30)

        # (b) Default join timeout constant is 15.0s
        assert cw._BG_DIT_PRELOAD_DEFAULT_JOIN_TIMEOUT_SEC == 15.0
        assert qfe._BG_DIT_PRELOAD_DEFAULT_JOIN_TIMEOUT_SEC == 15.0

        # (c) cold_bytes is None / <= 0 / estimate_cold raises -> fail-closed (False, 0 reserved)
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=None, enc_reserve_bytes=4 << 30) is False
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=0, enc_reserve_bytes=4 << 30) is False
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=-1024, enc_reserve_bytes=4 << 30) is False
        assert cw.can_admit_bg_dit_preload(0, cold_bytes=True, enc_reserve_bytes=4 << 30) is False
        for bad_est in (
            None,
            lambda: SimpleNamespace(bytes=None),
            lambda: SimpleNamespace(bytes=0),
            lambda: SimpleNamespace(bytes=-5),
            lambda: (_ for _ in ()).throw(RuntimeError("est boom")),
        ):
            eng_bad = le.QFLazyEngine(
                lambda: (None, None),
                estimate_cold=bad_est,
                recipe_key=("bad_est", id(bad_est)),
                device_id=0,
            )
            assert eng_bad.start_bg_preload() is False
            assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) == 0

        # (d) QF_BG_DIT_PRELOAD=maybe / invalid -> fail-closed!
        calls_maybe = [0]
        for bad_val in ("maybe", "2", "invalid", "0", "off", "false", "no"):
            monkeypatch.setenv("QF_BG_DIT_PRELOAD", bad_val)
            eng_m = le.QFLazyEngine(
                lambda: (calls_maybe.__setitem__(0, calls_maybe[0] + 1), (None, None))[1],
                estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
                recipe_key=("bad_env", bad_val),
                device_id=0,
                weights_path=wp10,
            )
            assert eng_m.start_bg_preload() is False, f"QF_BG_DIT_PRELOAD={bad_val!r} must fail closed"
        assert calls_maybe[0] == 0
        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)

        # (a) Completed bg preload BEFORE ensure(): cancel_bg_preload / retire_for_full_unload /
        #     POST /free / QuantFuncUnloadVRAM(release_all) all retire & destroy handle and pop
        #     _PIPELINE_CACHE & _PIPELINE_MODELS with ZERO D2H unload_vram calls!
        class _FakeRealHandle(qfe.QFEngineHandle):
            def __init__(self):
                self.lib = SimpleNamespace()
                self.xfm = ctypes.c_void_p(0xBEEF)
                self.device_id = 0
                self.capacity_bytes = 12 << 30
                self.host_weight_bytes = 12 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"
                self.current_session = None
                self.destroyed = 0
                self.unloaded = 0

            def destroy(self):
                self.destroyed += 1
                self.xfm = None

            def unload_vram(self, _req=0):
                self.unloaded += 1
                return 12 << 30

        def _make_completed_bg_case(tag: str):
            ckey = ("bg_comp_test", tag)
            real_h = _FakeRealHandle()

            class _ModelStub:
                def __init__(self):
                    self._qf = None

            model_stub = _ModelStub()

            def _factory():
                with util._ENGINE_IDENTITY_LOCK:
                    util._PIPELINE_CACHE[ckey] = real_h
                    util._pin_pipeline_consumer_locked(ckey)
                util._bind_pipeline_model(ckey, model_stub)
                return real_h, ckey

            eng = le.QFLazyEngine(
                _factory,
                estimate_cold=lambda: SimpleNamespace(bytes=12 << 30),
                recipe_key=("bg_comp_rk", tag),
                retire=lambda ck, rl, rq: util._retire_handle(ck, rl, rq, keep_binding=False, reason="test"),
                device_id=0,
                weights_path=wp12,
            )
            model_stub._qf = eng
            assert eng.start_bg_preload() is True
            eng._preload_flight["done_ev"].wait(timeout=5.0)
            eng._preload_flight["thread"].join(timeout=5.0)
            assert eng.materialized is False
            assert ckey in util._PIPELINE_CACHE and ckey in util._PIPELINE_MODELS
            return eng, real_h, ckey, model_stub

        # (a1) Direct cancel_bg_preload()
        eng1, h1, ck1, _m1 = _make_completed_bg_case("cancel")
        assert eng1.cancel_bg_preload(wait=True) is True
        assert h1.destroyed == 1 and h1.unloaded == 0
        assert ck1 not in util._PIPELINE_CACHE and ck1 not in util._PIPELINE_MODELS

        # (a2) Direct retire_for_full_unload()
        eng2, h2, ck2, _m2 = _make_completed_bg_case("retire")
        assert eng2.retire_for_full_unload() is True
        assert h2.destroyed == 1 and h2.unloaded == 0
        assert ck2 not in util._PIPELINE_CACHE and ck2 not in util._PIPELINE_MODELS

        # (a3) QuantFuncUnloadVRAM(mode="release_all", target="all")
        eng3, h3, ck3, _m3 = _make_completed_bg_case("unload_node")
        fake_mm = SimpleNamespace(
            current_loaded_models=[],
            unload_all_models=lambda: None,
            soft_empty_cache=lambda: None,
        )
        un._unload_quantfunc_vram_under_barrier(
            mode="release_all",
            target="all",
            mm=fake_mm,
            active_ids=set(),
            active_idents=set(),
        )
        assert h3.destroyed == 1 and h3.unloaded == 0
        assert ck3 not in util._PIPELINE_CACHE and ck3 not in util._PIPELINE_MODELS

        # (a4) POST /free path (cancel_all_bg_preloads under bg_preload_unload_barrier)
        eng4, h4, ck4, _m4 = _make_completed_bg_case("post_free")
        with le.bg_preload_unload_barrier():
            assert le.cancel_all_bg_preloads(wait=True) is True
        assert h4.destroyed == 1 and h4.unloaded == 0
        assert ck4 not in util._PIPELINE_CACHE and ck4 not in util._PIPELINE_MODELS

        # (b2) Verify default join timeout passed to Thread.join is 15.0s!
        gate_to = threading.Event()
        seen_join_timeouts: list[float] = []
        orig_join = threading.Thread.join

        def _spy_join(self_t, timeout=None):
            if self_t.name == "qf-bg-dit-preload" and timeout is not None:
                seen_join_timeouts.append(float(timeout))
                gate_to.set()
            return orig_join(self_t, timeout=timeout)

        eng_to = le.QFLazyEngine(
            lambda: (gate_to.wait(timeout=5.0), (None, None))[1],
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("bg_to_15s",),
            device_id=0,
            weights_path=wp10,
        )
        assert eng_to.start_bg_preload() is True
        with mock.patch.object(threading.Thread, "join", _spy_join):
            assert eng_to.cancel_bg_preload(wait=True) is True
        assert seen_join_timeouts and seen_join_timeouts[0] == 15.0

        # (e) Record unload epoch BEFORE admission check: unload barrier crossing pre-publish peek blocks start!
        est_entered = threading.Event()
        est_release = threading.Event()
        fac_ran = [0]

        def _slow_peek():
            est_entered.set()
            est_release.wait(timeout=5.0)
            return None

        eng_ep = le.QFLazyEngine(
            lambda: (fac_ran.__setitem__(0, fac_ran[0] + 1), (None, None))[1],
            peek_cached=_slow_peek,
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("bg_ep_before_admit",),
            device_id=0,
            weights_path=wp10,
        )
        start_res = [None]
        t_start = threading.Thread(target=lambda: start_res.__setitem__(0, eng_ep.start_bg_preload()))
        t_start.start()
        assert est_entered.wait(timeout=5.0)
        with le.bg_preload_unload_barrier():
            assert le.cancel_all_bg_preloads(wait=True) is True
        est_release.set()
        t_start.join(timeout=5.0)
        assert start_res[0] is False and fac_ran[0] == 0

        # (f) Re-check cancel BEFORE publishing to _PIPELINE_CACHE in _get_engine!
        create_entered = threading.Event()
        create_release = threading.Event()
        fake_created = _FakeRealHandle()
        ck_no_pub = ("/fake.so", "/w_no_pub.st", 0, "{}")

        def _fake_create_blocking(*_a, **_kw):
            create_entered.set()
            create_release.wait(timeout=5.0)
            return fake_created

        with (
            mock.patch.object(util, "_engine_recipe", return_value=(fake_created.lib, ck_no_pub, {})),
            mock.patch.object(util, "_prepare_params", return_value=SimpleNamespace()),
            mock.patch.object(util, "_estimate_vram_cached", return_value=SimpleNamespace(bytes=10 << 30)),
            mock.patch.object(util, "_cancel_os_pagecache_prefetch", return_value=False),
            mock.patch.object(qfe.QFEngineHandle, "create", side_effect=_fake_create_blocking),
            mock.patch.object(qfe, "loaded_so_path", return_value="/fake.so"),
        ):
            eng_np = le.QFLazyEngine(
                lambda: util._get_engine("/w_no_pub.st", {}, 0),
                peek_cached=lambda: util._peek_engine("/w_no_pub.st", {}, 0),
                estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
                recipe_key=("bg_no_early_pub",),
                retire=lambda ck, rl, rq: util._retire_handle(ck, rl, rq, keep_binding=False),
                device_id=0,
                weights_path=wp10,
            )
            assert eng_np.start_bg_preload() is True
            assert create_entered.wait(timeout=5.0)
            # Cancel BEFORE releasing create; sibling ensure_if_cached() must NEVER observe it!
            t_cancel = threading.Thread(target=lambda: eng_np.cancel_bg_preload(wait=True))
            t_cancel.start()
            # Give cancel a moment to set cancel_ev before unblocking create
            deadline = time.monotonic() + 2.0
            while not eng_np._preload_flight["cancel_ev"].is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
            create_release.set()
            t_cancel.join(timeout=5.0)
            assert ck_no_pub not in util._PIPELINE_CACHE
            assert eng_np.ensure_if_cached() is None
            assert fake_created.destroyed == 1

        # (g) Stabilized _preload_flight_key: loaded_so_path changing None -> "/lib.so" keeps exact match!
        so_box = [None]
        with mock.patch.object(qfe, "loaded_so_path", side_effect=lambda: so_box[0]):
            e_so1 = le.QFLazyEngine(lambda: (None, None), recipe_key=("rk_so",), device_id=0)
            k_before = e_so1._preload_flight_key()
            so_box[0] = "/opt/libquantfunc.so"
            e_so2 = le.QFLazyEngine(lambda: (None, None), recipe_key=("rk_so",), device_id=0)
            k_after = e_so2._preload_flight_key()
            assert k_before == k_after == (("rk_so",), 0)

        # (h) ensure(): manual cancel WITHOUT unload barrier falls back cleanly to self._factory();
        #     unload barrier during live wait raises "aborted while VRAM unload is active"!
        h_fb = _FakeRealHandle()
        fb_calls = [0]
        g_fb = threading.Event()

        def _fac_fb():
            fb_calls[0] += 1
            if fb_calls[0] == 1:
                g_fb.wait(timeout=5.0)
                return _FakeRealHandle(), ("ck_fb_1",)
            return h_fb, ("ck_fb_2",)

        eng_fb = le.QFLazyEngine(
            _fac_fb,
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("rk_fb_non_unload",),
            device_id=0,
            weights_path=wp10,
        )
        assert eng_fb.start_bg_preload() is True
        g_fb.set()
        assert eng_fb.cancel_bg_preload(wait=True) is True
        # No unload barrier ran -> ensure() cleanly falls back to _factory() and succeeds!
        got_fb = eng_fb.ensure()
        assert got_fb is h_fb and fb_calls[0] == 2

        # Contrast: actual unload barrier advancing epoch while ensure() waits -> MUST raise!
        g_ub_in = threading.Event()
        g_ub_out = threading.Event()
        eng_ub = le.QFLazyEngine(
            lambda: (g_ub_in.set(), g_ub_out.wait(timeout=5.0), (_FakeRealHandle(), ("ck_ub",)))[2],
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("rk_fb_unload_bar",),
            device_id=0,
            weights_path=wp10,
        )
        assert eng_ub.start_bg_preload() is True
        assert g_ub_in.wait(timeout=5.0)
        ensure_err = [None]

        def _run_ens():
            try:
                eng_ub.ensure()
            except BaseException as exc:  # noqa: BLE001
                ensure_err[0] = exc

        t_ens = threading.Thread(target=_run_ens)
        t_ens.start()
        time.sleep(0.03)
        with le.bg_preload_unload_barrier():
            g_ub_out.set()
            assert le.cancel_all_bg_preloads(wait=True) is True
        t_ens.join(timeout=5.0)
        assert isinstance(ensure_err[0], RuntimeError) and "aborted while VRAM unload is active" in str(ensure_err[0])


def test_cuda_warmup_vram_budget_thread_publish_deep_billing_and_14_family_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (a) query_effective_cuda_vram subtracts extra_used_bytes even when eff_budget > phys_total;
    (b) warmup thread published only after start() & timed-out thread record never overwritten;
    (c) deep-nested >10 MiB metadata rejected by estimate_python_object_bytes;
    (d) all 14 loader families map dynamically to multimodal (18G) vs text-only (8G) reserve."""
    with _ensure_comfy_stubs():
        from qf_internal.clip import probe_config as pc
        from qf_internal.nodes import loaders as ld
        from qf_internal.runtime_policy import cuda_warmup as cw

        # (a) eff_budget (64G) > phys_total (48G): phys_free=40G, extra_used=12G -> MUST return 28G (not 40G!)
        monkeypatch.setenv("QF_VRAM_BUDGET_MB", str(64 * 1024))
        t_48 = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (40 << 30, 48 << 30)))
        eff_free, eff_total = cw.query_effective_cuda_vram(0, t_48, extra_used_bytes=12 << 30)
        assert eff_total == (48 << 30)
        assert eff_free == (28 << 30)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

        # (b1) Cancel interposed right before Thread.start() MUST NOT raise RuntimeError('cannot join thread before it is started')
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        cancel_ran_before_start = [False]
        orig_th_start = threading.Thread.start

        def _interpose_start(self_t):
            if self_t.name.startswith("qf-torch-cuda-warmup-") and not cancel_ran_before_start[0]:
                cancel_ran_before_start[0] = True
                # Cancel from another thread concurrently while start is about to run
                t_c = threading.Thread(target=lambda: cw.cancel_torch_cuda_warmup(device_id=0, wait=True, timeout_s=2.0))
                t_c.start()
                time.sleep(0.02)
                orig_th_start(self_t)
                t_c.join(timeout=2.0)
                return
            orig_th_start(self_t)

        t_ok = SimpleNamespace(
            float16="fp16",
            float32="fp32",
            device=lambda k, i: (k, i),
            zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
            matmul=lambda a, b: a,
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                is_current_stream_capturing=lambda: False,
                mem_get_info=lambda _d: (80 << 30, 96 << 30),
                empty_cache=lambda: None,
            ),
        )
        with mock.patch.object(threading.Thread, "start", _interpose_start):
            assert cw.schedule_async_torch_cuda_warmup(0, t_ok) is True
        assert cancel_ran_before_start[0] is True
        assert cw.cancel_torch_cuda_warmup(device_id=0, wait=True) is True

        # (b2) Timed-out warmup thread record MUST NOT be overwritten by a subsequent schedule!
        blk_in = threading.Event()
        blk_out = threading.Event()
        t_slow = SimpleNamespace(
            float16="fp16",
            float32="fp32",
            device=lambda k, i: (k, i),
            zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
            matmul=lambda a, b: (blk_in.set(), blk_out.wait(timeout=5.0), a)[2],
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                is_current_stream_capturing=lambda: False,
                mem_get_info=lambda _d: (80 << 30, 96 << 30),
                empty_cache=lambda: None,
            ),
        )
        assert cw.schedule_async_torch_cuda_warmup(0, t_slow) is True
        assert blk_in.wait(timeout=5.0)
        assert cw.cancel_torch_cuda_warmup(device_id=0, wait=True, timeout_s=0.02) is False
        orig_entry = cw._TORCH_WARMUP_CACHE.get(0)
        assert orig_entry is not None and orig_entry["thread"] is not None and orig_entry["thread"].is_alive()
        # Re-scheduling MUST return False and preserve orig_entry!
        assert cw.schedule_async_torch_cuda_warmup(0, t_ok) is False
        assert cw._TORCH_WARMUP_CACHE.get(0) is orig_entry
        blk_out.set()
        assert cw.cancel_torch_cuda_warmup(device_id=0, wait=True, timeout_s=5.0) is True
        assert 0 not in cw._TORCH_WARMUP_CACHE

        # (c) Deeply nested >10 MiB object accurately billed and rejected by _CLIP_INSPECT_CACHE!
        deep_entries = []
        for idx in range(768):
            leaf = {"payload": f"{idx:04d}_" + ("x" * 14336)}
            node = leaf
            for _ in range(6):
                node = {"wrap": node}
            deep_entries.append((f"l{idx}.comfy_quant", {"format": "int8_tensorwise", "extra": node}))
        deep_obj = {"resolved_type": "minimax", "comfy_quant_entries": deep_entries}
        billed = cw.estimate_python_object_bytes(deep_obj)
        assert billed > (10 << 20), f"deep object must exceed 10 MiB cap, got {billed}"
        pc.clear_clip_inspect_cache()
        pc._put_cached_clip_inspect(("deep_test_k",), deep_obj)
        assert len(pc._CLIP_INSPECT_CACHE) == 0

        # (d) 14-family dynamic multimodal classification in loaders.py
        expected_vlm = {
            "minimax-h3", "minimax-h3-image", "qwen-image", "qwenimage21",
            "moss-image", "ideogram46", "fibo2", "flux3", "krea2",
        }
        expected_text = {"flux2", "ltx2", "wan", "scail2", "zimage"}
        assert ld._MULTIMODAL_VLM_FAMILIES == expected_vlm
        loaders_src = Path(ld.__file__).read_text(encoding="utf-8")
        assert "is_multimodal=(family in _MULTIMODAL_VLM_FAMILIES)" in loaders_src
        if getattr(ld._util, "_IMPORT_OK", False):
            # Some older local ComfyUI checkouts may omit QwenImage21; verify every loaded family is classified.
            assert set(ld._FAMILY_BUILDERS.keys()).issubset(expected_vlm | expected_text)
            assert len(ld._FAMILY_BUILDERS) >= 13
            # Verify _run_family_load passes is_multimodal=False for single-encoder text family (wan) and True for minimax-h3
            seen_mm: list[tuple[str, bool]] = []
            orig_enc_res = cw.default_bg_dit_enc_reserve_bytes

            def _spy_enc_res(dev_id, *, is_multimodal=False):
                seen_mm.append((cur_fam[0], bool(is_multimodal)))
                return orig_enc_res(dev_id, is_multimodal=is_multimodal)

            fake_eng = SimpleNamespace(device_id=0, start_bg_preload=lambda *, enc_reserve_bytes=0: True)
            fake_patcher = SimpleNamespace(model=SimpleNamespace(_qf=fake_eng))
            cur_fam = [""]
            with (
                mock.patch.object(ld._util, "_family_preset", side_effect=lambda f: f"{f}-preset"),
                mock.patch.object(ld._util, "_load_model_config", side_effect=lambda mc: ("/b", {"family": mc.replace("-preset", "")})),
                mock.patch.object(ld._util, "_resolve_transformer", return_value="/tmp/w.safetensors"),
                mock.patch.object(ld._util.qfe, "default_bg_dit_enc_reserve_bytes", side_effect=_spy_enc_res),
                mock.patch.dict(ld._FAMILY_BUILDERS, {"wan": lambda **kw: fake_patcher, "minimax-h3": lambda **kw: fake_patcher}),
            ):
                for fam in ("wan", "minimax-h3"):
                    cur_fam[0] = fam
                    ld._run_family_load(fam, "w.safetensors")
            assert seen_mm == [("wan", False), ("minimax-h3", True)]


def test_vision_offload_holder_none_unload_after_encode_and_16g_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_should_offload_vision_after_preprocess MUST return True for holder=None, unload_after_encode=True,
    invalid QF_KEEP_VISION_RESIDENT, and fall back to conservative 16 GiB when estimated_weight_bytes==0."""
    from qf_internal.clip import comfy_adapter as ca

    monkeypatch.delenv("QF_KEEP_VISION_RESIDENT", raising=False)
    monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
    cuda0 = torch.device("cuda", 0)
    t_96g = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (80 << 30, 96 << 30)))

    # holder is None -> ALWAYS True (prevent orphaned 1.4 GiB Vision ViT leak!)
    assert ca._should_offload_vision_after_preprocess(None, cuda0, (), t_96g) is True

    # unload_after_encode=True -> ALWAYS True even on 96G/80G free!
    h_unload = SimpleNamespace(
        _vram_budget_mb=0,
        unload_after_encode=True,
        info=SimpleNamespace(estimated_weight_bytes=4 << 30),
    )
    assert ca._should_offload_vision_after_preprocess(h_unload, cuda0, (), t_96g) is True

    # Invalid QF_KEEP_VISION_RESIDENT="maybe" -> fail-closed True!
    h_keep = SimpleNamespace(
        _vram_budget_mb=0,
        unload_after_encode=False,
        info=SimpleNamespace(estimated_weight_bytes=4 << 30),
    )
    monkeypatch.setenv("QF_KEEP_VISION_RESIDENT", "maybe")
    assert ca._should_offload_vision_after_preprocess(h_keep, cuda0, (), t_96g) is True
    monkeypatch.delenv("QF_KEEP_VISION_RESIDENT", raising=False)

    # estimated_weight_bytes == 0 -> falls back to conservative 16 GiB (with 0.5 GiB vis + 4 GiB margin = 20.5 GiB,
    # plus 26 GiB min_free floor -> check 27 GiB free on 48G with llm_res=0: need = 16+0.5+4=20.5 <= 27 -> False;
    # with vis_bytes=8G -> need = 16+8+4=28 > 27 -> True, whereas llm_est=0 would falsely compute 8+4=12 <= 27 -> False!)
    h_zero_est = SimpleNamespace(
        _vram_budget_mb=0,
        unload_after_encode=False,
        info=SimpleNamespace(estimated_weight_bytes=0),
        resident_vram_bytes=lambda *, non_blocking=True: 0,
    )
    t_48g_27f = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (27 << 30, 48 << 30)))
    with mock.patch.object(ca, "_estimate_vision_aux_bytes", return_value=8 << 30):
        assert ca._should_offload_vision_after_preprocess(h_zero_est, cuda0, (), t_48g_27f) is True


def test_all_6_vsr_sr_families_shared_headroom_wddm_eff_total_and_pool_lu_res(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (a) SeedVR2, FlashVSR, RelayVSR, PSSR, Kandinsky ImageSR, Kandinsky VSR all invoke
    shared capi_abi.ensure_stage_cuda_headroom; (b) WDDM 18% margin uses eff_total under budget;
    (c) single-probe skip when need_coexist=True; (d) Kandinsky _PoolLuPeer returns actual resident bytes."""
    with _ensure_comfy_stubs():
        from qf_internal.vsr import _upscaler_pool as up_pool
        from qf_internal.vsr import capi_abi as vabi
        from qf_internal.vsr import execute_step as ex
        from qf_internal.vsr import kandinsky_sr as ksr
        from qf_internal.vsr import pssr

        cuda0 = torch.device("cuda", 0)

        # (b) WDDM 18% coexist margin against eff_total = min(phys_total, eff_budget):
        #     phys_total=96G, QF_VRAM_BUDGET_MB=8192 (8G) -> eff_total=8G -> 18%=1.44G -> margin=2G (NOT 3G from 96G!).
        #     dit_ws=5G, dit_res=0, vae_res=1G, phys_free=20G -> eff_free = min(20G, 8G-1G) = 7G.
        #     With margin=2G: 7G < 5G+2G (7G) is False -> NO reclaim; with 96G bug margin=3G: 7G < 8G -> false reclaim!
        monkeypatch.setenv("QF_WDDM_SIMULATE", "1")
        monkeypatch.setenv("QF_VRAM_BUDGET_MB", "8192")
        t_96_20 = SimpleNamespace(
            cuda=SimpleNamespace(
                mem_get_info=lambda _d: (20 << 30, 96 << 30),
                memory_reserved=lambda _d: 0,
                empty_cache=lambda: None,
            )
        )
        vae_1g = SimpleNamespace(device_id=0, resident_vram_bytes=lambda: 1 << 30, unload_vram=lambda _r: 1 << 30)
        assert vabi.ensure_stage_cuda_headroom(
            None,
            peer_ctx=vae_1g,
            peer_kind="vae",
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=t_96_20,
            dit_ws_bytes=5 << 30,
            dit_resident_bytes=0,
            empty_cache_fn=lambda *_a: None,
        ) is False
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)

        # (c) When BOTH need_stage=True AND need_coexist=True on first probe, skip redundant intermediate empty_cache/re-probe!
        ev_c: list[str] = []
        t_tiny = SimpleNamespace(
            cuda=SimpleNamespace(
                mem_get_info=lambda _d: ev_c.append("mem") or (16 << 20, 8 << 30),
                memory_reserved=lambda _d: 0,
                empty_cache=lambda: ev_c.append("ec"),
            )
        )
        assert vabi.ensure_stage_cuda_headroom(
            None,
            peer_ctx=vae_1g,
            peer_kind="vae",
            device=cuda0,
            min_bytes=16 << 20,
            torch_mod=t_tiny,
            dit_ws_bytes=5 << 30,
            dit_resident_bytes=0,
            offload_peer_fn=lambda _l, _p, k: ev_c.append(f"off:{k}"),
            empty_cache_fn=lambda _t, _d: ev_c.append("ec"),
        ) is True
        assert ev_c == ["mem", "off:vae", "ec"]

        # (d) Kandinsky _PoolLuPeer returns actual resident bytes (1 GiB) from pool handle -> triggers reclaim!
        ksr.clear_upscaler_cache()
        reclaim_log: list[str] = []

        class _FakeKsrLib:
            def qf_upscaler_resident_vram_bytes(self, _h, out_ptr):
                out_ptr._obj.value = 1 << 30
                return 0

            def qf_upscaler_unload_vram(self, _h, req, out_ptr):
                req_val = int(req.value) if hasattr(req, "value") else int(req)
                reclaim_log.append(f"lu_unload:{req_val}")
                out_ptr._obj.value = 1 << 30
                return 0

            def qf_upscaler_destroy(self, _h):
                return 0

            def qf_xfm_session_begin(self, _x, _bp, out_s):
                reclaim_log.append("session_begin")
                out_s._obj.value = 0x5555
                return 0

            def qf_xfm_session_end(self, _s):
                return 0

        fk_lib = _FakeKsrLib()
        lu_key = (("lib", "fk"), 0, "cfgh", "authd", 0)
        ksr._KANDINSKY_UPSCALER_POOL.entries[lu_key] = up_pool.NativeUpscalerEntry(
            lu_key, fk_lib, ctypes.c_void_p(0x7777)
        )
        try:
            assert ksr.upscaler_cache_resident_vram_bytes(0) == (1 << 30)
            xfm_ctx = SimpleNamespace(
                xfm=ctypes.c_void_p(0x1111),
                capacity_bytes=6 << 30,
                vram_budget_bytes=10 << 30,
                resident_vram_bytes=lambda *, non_blocking=True: 0,
            )
            vae_ctx = SimpleNamespace(
                device_id=0,
                resident_vram_bytes=lambda *, non_blocking=True: 2 << 30,
                unload_vram=lambda req=0: reclaim_log.append(f"vae_unload:{int(req)}") or (2 << 30),
            )
            t_20 = SimpleNamespace(
                float16=torch.float16,
                bfloat16=torch.bfloat16,
                float32=torch.float32,
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    mem_get_info=lambda _d: (20 << 30, 24 << 30),
                    memory_reserved=lambda _d: 0,
                    empty_cache=lambda: None,
                    current_stream=lambda _d=None: SimpleNamespace(cuda_stream=0),
                ),
            )
            ksr._native_dit_session_steps(
                fk_lib,
                xfm_ctx,
                num_frames_lat=2,
                height_lat=8,
                width_lat=8,
                spatial_scale=8,
                temporal_scale=4,
                num_steps=1,
                act_dtype=torch.float16,
                step_device=cuda0,
                step_callback=lambda _s: "ok",
                torch_mod=t_20,
                peer_ctx=vae_ctx,
                peer_kind="vae",
                in_channels=64,
                out_channels=64,
            )
            assert reclaim_log == ["vae_unload:0", "lu_unload:0", "session_begin"]
        finally:
            ksr.clear_upscaler_cache()

        # (a) SeedVR2, FlashVSR, RelayVSR (execute_step.py) AND PSSR (pssr.py) call ensure_stage_cuda_headroom before session_begin!
        headroom_calls: list[tuple[str, int, int]] = []

        def _spy_headroom(_lib, *, peer_ctx=None, dit_ws_bytes=0, vram_budget_bytes=0, **_kw):
            headroom_calls.append(("headroom", int(dit_ws_bytes or 0), int(vram_budget_bytes or 0)))
            return False

        import qf_capi

        class _MockVsrLib:
            def qf_version(self):
                return b"0.0.31"

            def qf_default_step_vsr_params(self):
                return qf_capi.QFStepVsrParams()

            def qf_xfm_session_begin(self, _x, _bp, out_s):
                headroom_calls.append(("begin", 0, 0))
                out_s._obj.value = 0x1001
                return 0

            def qf_xfm_step_vsr(self, _s, _sp):
                return 0

            def qf_xfm_step(self, _s, _sp):
                return 0

            def qf_xfm_session_end(self, _s):
                return 0

            def qf_vae_encode(self, _v, _ep):
                return 0

            def qf_vae_decode(self, _v, _dp):
                return 0

            def qf_enhance_vsr_postprocess(self, _p):
                return 0

            def qf_vae_decode(self, _v, _dp):
                return 0

            def qf_vae_decode_cond(self, _v, _dp):
                return 0

            def qf_enhance_vsr_postprocess(self, _p):
                return 0

        mv_lib = _MockVsrLib()
        fake_xfm = SimpleNamespace(xfm=ctypes.c_void_p(0x22), capacity_bytes=5 << 30, vram_budget_bytes=8 << 30, device_id=0)
        fake_vae = SimpleNamespace(vae=ctypes.c_void_p(0x33), device_id=0)
        lq = torch.zeros((2, 32, 32, 3), dtype=torch.float32)

        with (
            mock.patch.object(vabi, "has_vsr_capi", return_value=True),
            mock.patch.object(vabi, "ensure_stage_cuda_headroom", side_effect=_spy_headroom),
            mock.patch.object(ex, "_encode_seedvr2_cond_17ch", return_value=torch.zeros((1, 17, 1, 8, 8), dtype=torch.bfloat16)),
            mock.patch.object(ex, "_decode_vsr_latent", return_value=torch.zeros((2, 64, 64, 3), dtype=torch.float32)),
        ):
            for arch_name in ("seedvr2", "relayvsr", "flashvsr"):
                headroom_calls.clear()
                ex.execute_native_vsr_step(
                    mv_lib,
                    xfm_ctx=fake_xfm,
                    vae_ctx=fake_vae,
                    tile_rgb=lq,
                    out_h=64,
                    out_w=64,
                    sigma=0.8,
                    seed=0,
                    arch=arch_name,
                    torch_mod=torch,
                    phase="dit",
                )
                assert headroom_calls == [("headroom", 5 << 30, 8 << 30), ("begin", 0, 0)], f"{arch_name}: {headroom_calls}"

        # PSSR window tile calls ensure_stage_cuda_headroom before session_begin!
        headroom_calls.clear()
        with (
            mock.patch.object(vabi, "ensure_stage_cuda_headroom", side_effect=_spy_headroom),
            mock.patch.object(pssr, "_decode_pssr_latent", return_value=torch.zeros((1, 16, 16, 3), dtype=torch.float32)),
        ):
            pssr._execute_native_pssr_window_tile(
                mv_lib,
                xfm_ptr=fake_xfm.xfm,
                vae_ptr=fake_vae.vae,
                tile_rgb=lq,
                tile_out_h=16,
                tile_out_w=16,
                nominal_times=[500],
                pssr_cfg={
                    "latent_channels": 16,
                    "spatial_scale": 8,
                    "temporal_scale": 4,
                    "flow_shift": 5.0,
                    "dit_in_channels": 32,
                },
                attention_backend="auto",
                static_stabilize=0.0,
                detail_restore=0.0,
                conditioning=None,
                device_id=0,
                torch_mod=torch,
                mid_vram_mode=False,
                xfm_ctx=fake_xfm,
                vae_ctx=fake_vae,
                vram_budget_mb=8192,
            )
        assert headroom_calls == [("headroom", 5 << 30, 8 << 30), ("begin", 0, 0)], f"pssr: {headroom_calls}"


def test_upscaler_cap_vs_cold_auth_isolation_and_h3_vae_ino0_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (a) h3_upscaler uses cap_b when capacity_bytes > 0 (not max(cap, cold));
    (b) h3_upscaler & openh3_regen enforce isolate_by_auth=True, library_identity, & st_ino==0 bypass;
    (c) h3_image_vae preserves unique ('oneshot_vae', id(handle)) for non-live-defaults st_ino==0 VAE."""
    with _ensure_comfy_stubs():
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.vae import h3_image_vae as h3i
        from qf_internal.vsr import h3_upscaler as h3up
        from qf_internal.vsr import openh3_regen as ohr

        monkeypatch.delenv("QF_UPSCALER_KEEP_RESIDENT", raising=False)

        # (a) 48/32 GiB, cap=12G, res=4G, act=16G, up=1G, margin=4G -> need=29G <= 32G EVEN WHEN cold_est=20G!
        eng_cap = SimpleNamespace(
            vram_budget_bytes=0,
            capacity_bytes=12 << 30,
            resident_vram_bytes=lambda non_blocking=True: 4 << 30,
            cold_vram_need_bytes=lambda: SimpleNamespace(bytes=20 << 30, working_set_floor_bytes=0),
            vram_need_bytes=lambda _sh: 16 << 30,
        )
        p_cap = SimpleNamespace(model=SimpleNamespace(_qf=eng_cap, _qf_peak_activation_bytes=0))
        fake_up = SimpleNamespace(native_upscaler_cache_resident_bytes=lambda _d=0: 1 << 30)
        with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(32 << 30, 48 << 30)):
            assert h3up.should_keep_upscaler_resident(
                video_storage=torch.zeros((1, 24, 4, 8, 8)),
                target_h=16,
                target_w=16,
                keep_patchers=(p_cap,),
                dev_id=0,
                qfe_mod=qfe,
                qfh3up_mod=fake_up,
            ) is True

        # Standalone branch delegates directly to qfe.should_keep_standalone_upscaler_resident!
        sa_calls: list[tuple[int, int]] = []
        with mock.patch.object(
            qfe,
            "should_keep_standalone_upscaler_resident",
            side_effect=lambda d, *, vram_budget_mb=0, torch_mod=None: sa_calls.append((d, vram_budget_mb)) or True,
        ):
            assert h3up.should_keep_upscaler_resident(dev_id=0, vram_budget_mb=4096, qfe_mod=qfe) is True
        assert sa_calls == [(0, 4096)]

        # (b) Auth isolation + library_identity + st_ino==0 bypass on BOTH h3_upscaler and openh3_regen!
        assert h3up._NATIVE_UPSCALER_POOL.isolate_by_auth is True
        assert ohr._UPSCALER_POOL.isolate_by_auth is True
        up_file = tmp_path / "up_iso.safetensors"
        up_file.write_bytes(b"\x00" * 32)
        lib_a = SimpleNamespace(_name="lib_a")
        k_h3_1 = h3up._upscaler_cache_key(lib_a, str(up_file), 0, b"{}", api_key_override="qf_key_1")
        k_h3_2 = h3up._upscaler_cache_key(lib_a, str(up_file), 0, b"{}", api_key_override="qf_key_2")
        assert k_h3_1 != k_h3_2
        k_oh_1 = ohr._upscaler_cache_key(lib_a, str(up_file), 0, 0, api_key_override="qf_key_1")
        k_oh_2 = ohr._upscaler_cache_key(lib_a, str(up_file), 0, 0, api_key_override="qf_key_2")
        assert k_oh_1 != k_oh_2

        # OpenH3 st_ino == 0 bypasses pool and destroys immediately on release!
        oh_destroys = [0]

        class _OhIno0Lib:
            def qf_auth_configure(self, _c):
                return 0

            def qf_default_upscaler_create_params(self):
                return ohr.QFUpscalerCreateParams()

            def qf_upscaler_create(self, _p, out_h):
                out_h._obj.value = 0x8888
                return 0

            def qf_upscaler_destroy(self, _h):
                oh_destroys[0] += 1

        ohr.clear_upscaler_cache()
        orig_stat = os.stat
        real_st = orig_stat(up_file)

        def _ino0_stat(p, *a, **kw):
            if os.path.realpath(os.fspath(p)) == os.path.realpath(str(up_file)):
                return SimpleNamespace(
                    st_mode=real_st.st_mode,
                    st_dev=real_st.st_dev,
                    st_ino=0,
                    st_size=real_st.st_size,
                    st_mtime_ns=real_st.st_mtime_ns,
                )
            return orig_stat(p, *a, **kw)

        with (
            mock.patch.object(os, "stat", side_effect=_ino0_stat),
            mock.patch.object(qfe, "_sync_native_auth_config", return_value=None),
        ):
            ent = ohr._acquire_upscaler_entry(_OhIno0Lib(), str(up_file), 0)
            assert len(ohr._UPSCALER_CACHE) == 0
            ohr._release_upscaler_entry(ent)
            assert oh_destroys[0] == 1

        # (c) h3_image_vae non-live-defaults VAE with st_ino == 0 gets unique ('oneshot_vae', id(handle))!
        vae_f = tmp_path / "vae_ino0.safetensors"
        vae_f.write_bytes(b"\x00" * 32)
        fake_spec = SimpleNamespace(
            path=str(vae_f),
            arch="vit2d",
            is_sealed=False,
            is_4bit=False,
            quant="dense",
            latent_channels=16,
            latents_mean=[0.0] * 16,
            latents_std=[1.0] * 16,
            has_encoder=True,
            vae_ratio=8,
            vae_ratio_t=1,
        )
        fake_lib_v = SimpleNamespace()
        with (
            mock.patch.object(qfe, "has_ready_so", return_value=True),
            mock.patch.object(qfe, "load_lib", return_value=fake_lib_v),
            mock.patch.object(qfe, "has_native_vae_api", return_value=True),
            mock.patch.object(h3i, "_vae_cache_key", return_value=None),
            mock.patch.object(h3i, "_QuantFuncNativeVaeModel", side_effect=lambda spec, dt, am, handle, **kw: handle),
        ):
            h_a = h3i._try_load_native_vae_model(
                fake_spec, torch.device("cuda", 0), torch.float16, dtype="fp16", attention_mode="auto", lazy=True
            )
            h_b = h3i._try_load_native_vae_model(
                fake_spec, torch.device("cuda", 0), torch.float16, dtype="fp16", attention_mode="auto", lazy=True
            )
            assert h_a._recipe_key == ("oneshot_vae", id(h_a))
            assert h_b._recipe_key == ("oneshot_vae", id(h_b))
            assert h_a._engine_identity() != h_b._engine_identity()


def test_mutation_arms_cold_warm_and_vsr_invariants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicitly compile and kill mutation arms covering cold/warm preload, VAE, and VSR invariants."""
    with _ensure_comfy_stubs():
        from qf_internal.clip import comfy_adapter as ca
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw
        from qf_internal.vae import fast_vae_comfy as fvc_comfy
        from qf_internal.vae import fast_vae_core as fvc_core
        from qf_internal.vae import h3_audio_vae as h3a
        from qf_internal.vae import h3_image_vae as h3i
        from qf_internal.vsr import execute_step as ex
        from qf_internal.vsr import h3_upscaler as h3up
        from qf_internal.vsr import kandinsky_sr as ksr
        from qf_internal.vsr import pssr

        # 1. fast_vae_comfy pre_detected_spec passthrough (clear _H3_VAE_SPEC_CACHE right before delegation -> open stays 1,
        #    dropping pre_detected_spec makes open jump to 2 -> RED!)
        h3_ckpt = _make_sealed_h3_vae_ckpt(tmp_path / "mut_passthru_h3.safetensors")
        h3a.clear_h3_vae_header_cache()
        fvc_core.clear_fast_vae_spec_cache()
        open_n = [0]
        orig_open_fd = h3a._open_validated_safetensors_fd

        def _spy_open_fd(p):
            open_n[0] += 1
            return orig_open_fd(p)

        def _run_load_fast(fn):
            h3a.clear_h3_vae_header_cache()
            fvc_core.clear_fast_vae_spec_cache()
            open_n[0] = 0
            orig_load_h3_comfy = h3i.load_h3_comfy_vae

            def _clearing_delegate(path, **kw):
                h3a.clear_h3_vae_header_cache()
                # Exercise real load_h3_vae_model spec detection gate with stubbed native builder
                with mock.patch.object(h3i, "_try_load_native_vae_model", return_value=SimpleNamespace(eval=lambda: "ok")):
                    return h3i.load_h3_vae_model(path, pre_detected_spec=kw.get("pre_detected_spec"))

            with (
                mock.patch.object(h3a, "_open_validated_safetensors_fd", side_effect=_spy_open_fd),
                mock.patch.object(h3i, "load_h3_comfy_vae", side_effect=_clearing_delegate),
            ):
                fn(str(h3_ckpt))
            return open_n[0]

        assert _run_load_fast(fvc_comfy.load_fast_comfy_vae) == 1
        mut_fast_vae = _compile_mutated_fn(
            fvc_comfy.load_fast_comfy_vae,
            'pre_detected_spec=getattr(spec, "h3_spec", None),',
            "pre_detected_spec=None,",
        )
        with pytest.raises(AssertionError):
            assert _run_load_fast(mut_fast_vae) == 1

        # 2. lazy_engine._bg_preload_env_disabled -> qfe.bg_preload_env_disabled: dropping disable guard breaks QF_BG_DIT_PRELOAD=maybe!
        monkeypatch.setenv("QF_BG_DIT_PRELOAD", "maybe")
        assert le._bg_preload_env_disabled() is True
        mut_bg_env = _compile_mutated_fn(
            cw.bg_preload_env_disabled,
            "return raw_comp not in _TRUTHY_PRELOAD_ENV_VALUES",
            "return False",
        )
        with pytest.raises(AssertionError):
            assert mut_bg_env(component="dit") is True
        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)

        # 3. cuda_warmup.schedule_async_torch_cuda_warmup: dropping QF_ASYNC_TORCH_WARMUP=0 guard turns RED!
        cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
        monkeypatch.setenv("QF_ASYNC_TORCH_WARMUP", "0")
        t_wu = SimpleNamespace(
            float16="fp16",
            float32="fp32",
            device=lambda k, i: (k, i),
            zeros=lambda s, device=None, dtype=None: SimpleNamespace(shape=s),
            matmul=lambda a, b: a,
            cuda=SimpleNamespace(
                is_available=lambda: True,
                is_initialized=lambda: True,
                is_current_stream_capturing=lambda: False,
                mem_get_info=lambda _d: (80 << 30, 96 << 30),
                empty_cache=lambda: None,
            ),
        )
        assert cw.schedule_async_torch_cuda_warmup(0, t_wu) is False
        mut_wu = _compile_mutated_fn(
            cw.schedule_async_torch_cuda_warmup,
            "if raw_env in _FALSY_ENV_VALUES:\n        return False",
            "if False:\n        return False",
        )
        try:
            with pytest.raises(AssertionError):
                assert mut_wu(0, t_wu) is False
        finally:
            cw.cancel_torch_cuda_warmup(wait=True, clear_done=True)
            monkeypatch.delenv("QF_ASYNC_TORCH_WARMUP", raising=False)

        # 4. h3_upscaler.should_keep_upscaler_resident & cw.can_admit_co_residency: BOTH beta_unk (0.025)
        #    AND proportional alpha (0.88) are killed independently (also verifies working_set_floor_bytes read)!
        eng_ok = SimpleNamespace(
            vram_budget_bytes=0,
            capacity_bytes=12 << 30,
            resident_vram_bytes=lambda non_blocking=True: 12 << 30,
            cold_vram_need_bytes=lambda: SimpleNamespace(bytes=12 << 30, working_set_floor_bytes=16 << 30),
            vram_need_bytes=lambda _sh: 16 << 30,
        )
        p_ok = SimpleNamespace(model=SimpleNamespace(_qf=eng_ok, _qf_peak_activation_bytes=0))
        fake_up1 = SimpleNamespace(native_upscaler_cache_resident_bytes=lambda _d=0: 1 << 30)
        # 4a: standalone 24G with 700 MiB > 0.025*24G (614.4 MiB) -> independently kills beta_unk check!
        with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(20 << 30, 24 << 30)):
            assert cw.can_admit_co_residency(0, candidate_bytes=700 << 20, unknown_next_stage=True, check_host_ram=False) is False
            mut_beta = _compile_mutated_fn(
                cw.can_admit_co_residency,
                "if cand > beta_unk * eff_total_b:",
                "if False:",
            )
            with pytest.raises(AssertionError):
                assert mut_beta(0, candidate_bytes=700 << 20, unknown_next_stage=True, check_host_ram=False) is False
        # 4b: progressive 96G with 24G free (live_used=72G) + working_set_floor_bytes=16G:
        #     Check 1: 72+16=88G > 0.88*96G (84.48G) -> False; Check 2: 16G <= 0.88*24G (21.12G) -> isolates alpha!
        with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(24 << 30, 96 << 30)):
            assert h3up.should_keep_upscaler_resident(
                keep_patchers=(p_ok,), dev_id=0, qfe_mod=qfe, qfh3up_mod=fake_up1
            ) is False
            mut_alpha = _compile_mutated_fn(
                cw.can_admit_co_residency,
                "if (used_plus_known + cand_delta + next_need) > alpha * eff_total_b:",
                "if False:",
            )
            with pytest.raises(AssertionError):
                assert mut_alpha(0, candidate_bytes=1 << 30, next_stage_need_bytes=16 << 30, candidate_already_resident=True, check_host_ram=False) is False

        # 5. kandinsky_sr._native_dit_session_steps: removing _ensure_stage_cuda_headroom call turns RED!
        ksr_hr = [0]
        class _MinKsrLib:
            def qf_xfm_session_begin(self, _x, _bp, out_s):
                out_s._obj.value = 0x123
                return 0
            def qf_xfm_session_end(self, _s):
                return 0

        def _call_ksr(fn):
            ksr_hr[0] = 0
            with mock.patch.object(ksr, "_ensure_stage_cuda_headroom", side_effect=lambda *_a, **_kw: ksr_hr.__setitem__(0, ksr_hr[0] + 1) or False):
                fn(
                    _MinKsrLib(),
                    SimpleNamespace(xfm=ctypes.c_void_p(0x1), capacity_bytes=5 << 30),
                    num_frames_lat=1,
                    height_lat=4,
                    width_lat=4,
                    spatial_scale=8,
                    temporal_scale=4,
                    num_steps=1,
                    act_dtype=torch.float16,
                    step_device=torch.device("cpu"),
                    step_callback=lambda _s: None,
                    torch_mod=torch,
                )
            return ksr_hr[0]

        assert _call_ksr(ksr._native_dit_session_steps) == 1
        mut_ksr = _compile_mutated_fn(
            ksr._native_dit_session_steps,
            "_ensure_stage_cuda_headroom(",
            "(lambda *_a, **_kw: False)(",
        )
        with pytest.raises(AssertionError):
            assert _call_ksr(mut_ksr) == 1

        # 6. comfy_adapter._should_offload_vision_after_preprocess: dropping unload_after_encode guard turns RED!
        t_96 = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda _d: (80 << 30, 96 << 30)))
        h_u = SimpleNamespace(_vram_budget_mb=0, unload_after_encode=True, info=SimpleNamespace(estimated_weight_bytes=4 << 30))
        assert ca._should_offload_vision_after_preprocess(h_u, torch.device("cuda", 0), (), t_96) is True
        mut_vis = _compile_mutated_fn(
            ca._should_offload_vision_after_preprocess,
            'if holder is None or bool(getattr(holder, "unload_after_encode", False)):',
            "if False:",
        )
        with pytest.raises(AssertionError):
            assert mut_vis(h_u, torch.device("cuda", 0), (), t_96) is True

        # 7. execute_step & pssr: behavioral mutation killing removal of ensure_stage_cuda_headroom call!
        from qf_internal.vsr import capi_abi as vabi_m

        import qf_capi

        ex_hr = [0]
        class _MinExLib:
            def qf_version(self):
                return b"0.0.31"

            def qf_default_step_vsr_params(self):
                return qf_capi.QFStepVsrParams()

            def qf_xfm_session_begin(self, _x, _bp, out_s):
                out_s._obj.value = 0x101
                return 0
            def qf_xfm_step_vsr(self, _s, _sp):
                return 0
            def qf_xfm_step(self, _s, _sp):
                return 0
            def qf_xfm_session_end(self, _s):
                return 0
            def qf_vae_encode(self, _v, _ep):
                return 0

            def qf_vae_decode(self, _v, _dp):
                return 0

            def qf_enhance_vsr_postprocess(self, _p):
                return 0

        min_ex_lib = _MinExLib()
        f_xfm = SimpleNamespace(xfm=ctypes.c_void_p(0x22), capacity_bytes=5 << 30, vram_budget_bytes=8 << 30, device_id=0)
        f_vae = SimpleNamespace(vae=ctypes.c_void_p(0x33), device_id=0)
        tile_ex = torch.zeros((2, 32, 32, 3), dtype=torch.float32)

        def _call_ex(fn):
            ex_hr[0] = 0
            with (
                mock.patch.object(vabi_m, "has_vsr_capi", return_value=True),
                mock.patch.object(vabi_m, "ensure_stage_cuda_headroom", side_effect=lambda *_a, **_kw: ex_hr.__setitem__(0, ex_hr[0] + 1) or False),
                mock.patch.object(ex, "_encode_seedvr2_cond_17ch", return_value=torch.zeros((1, 17, 1, 8, 8), dtype=torch.bfloat16)),
                mock.patch.object(ex, "_decode_vsr_latent", return_value=torch.zeros((2, 64, 64, 3), dtype=torch.float32)),
            ):
                fn(
                    min_ex_lib,
                    xfm_ctx=f_xfm,
                    vae_ctx=f_vae,
                    tile_rgb=tile_ex,
                    out_h=64,
                    out_w=64,
                    sigma=0.8,
                    seed=0,
                    arch="seedvr2",
                    torch_mod=torch,
                    phase="dit",
                )
            return ex_hr[0]

        assert _call_ex(ex.execute_native_vsr_step) == 1
        mut_ex = _compile_mutated_fn(
            ex.execute_native_vsr_step,
            "_vabi.ensure_stage_cuda_headroom(",
            "(lambda *_a, **_kw: False)(",
        )
        with pytest.raises(AssertionError):
            assert _call_ex(mut_ex) == 1

        def _call_pssr(fn):
            ex_hr[0] = 0
            with (
                mock.patch.object(vabi_m, "ensure_stage_cuda_headroom", side_effect=lambda *_a, **_kw: ex_hr.__setitem__(0, ex_hr[0] + 1) or False),
                mock.patch.object(pssr, "_decode_pssr_latent", return_value=torch.zeros((1, 16, 16, 3), dtype=torch.float32)),
            ):
                fn(
                    min_ex_lib,
                    xfm_ptr=f_xfm.xfm,
                    vae_ptr=f_vae.vae,
                    tile_rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                    tile_out_h=16,
                    tile_out_w=16,
                    nominal_times=[500],
                    pssr_cfg={
                        "latent_channels": 16,
                        "spatial_scale": 8,
                        "temporal_scale": 4,
                        "flow_shift": 5.0,
                        "dit_in_channels": 32,
                    },
                    attention_backend="auto",
                    static_stabilize=0.0,
                    detail_restore=0.0,
                    conditioning=None,
                    device_id=0,
                    torch_mod=torch,
                    mid_vram_mode=False,
                    xfm_ctx=f_xfm,
                    vae_ctx=f_vae,
                )
            return ex_hr[0]

        assert _call_pssr(pssr._execute_native_pssr_window_tile) == 1
        mut_pssr = _compile_mutated_fn(
            pssr._execute_native_pssr_window_tile,
            "_qf_vsr.ensure_stage_cuda_headroom(",
            "(lambda *_a, **_kw: False)(",
        )
        with pytest.raises(AssertionError):
            assert _call_pssr(mut_pssr) == 1


def test_bg_preload_local_cancel_epoch_start_timeout_ensure_retire_and_depth_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (1a) _local_cancel_epoch blocks start_bg_preload when cancel runs during _estimate_cold;
    (1b) start_done.wait timeout keeps reservation & returns False without swallowing join errors;
    (1c) ensure() retires completed flight['result'] when rejected by unload barrier/epoch;
    (2a) estimate_python_object_bytes fails closed on max_depth truncation (returns cap + 1);
    plus compiled mutation arms for each guard."""
    with _ensure_comfy_stubs():
        from qf_internal.clip import probe_config as pc
        from qf_internal.introspection import telemetry as tel
        from qf_internal.model_patchers import lazy_engine as le
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.delenv("QF_BG_DIT_PRELOAD", raising=False)
        monkeypatch.delenv("QF_ASYNC_PRELOAD", raising=False)
        monkeypatch.delenv("QF_WDDM_SIMULATE", raising=False)
        monkeypatch.delenv("QF_VRAM_BUDGET_MB", raising=False)
        monkeypatch.setattr(cw, "query_effective_cuda_vram", lambda *_a, **_kw: (80 << 30, 96 << 30))
        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        wp10_lc = _make_sparse_ckpt(tmp_path, "dit10_lc.safetensors", 10 << 30)
        wp8_lc = _make_sparse_ckpt(tmp_path, "dit8_lc.safetensors", 8 << 30)

        # (1a) Concurrent cancel_bg_preload() while start_bg_preload() is inside pre-publish peek_cached()
        est_in = threading.Event()
        est_go = threading.Event()
        fac_calls = [0]

        def _blocking_peek():
            est_in.set()
            assert est_go.wait(timeout=5.0)
            return None

        eng_1a = le.QFLazyEngine(
            lambda: (fac_calls.__setitem__(0, fac_calls[0] + 1), (None, None))[1],
            peek_cached=_blocking_peek,
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("r", "local_cancel_epoch"),
            device_id=0,
            weights_path=wp10_lc,
        )
        start_res: list[bool] = []
        t_start = threading.Thread(target=lambda: start_res.append(eng_1a.start_bg_preload()))
        t_start.start()
        assert est_in.wait(timeout=5.0)
        # Cancel runs while flight is still None -> increments _local_cancel_epoch
        assert eng_1a.cancel_bg_preload(wait=True) is True
        assert eng_1a._local_cancel_epoch == 1
        est_go.set()
        t_start.join(timeout=5.0)
        assert start_res == [False]
        assert fac_calls[0] == 0
        assert eng_1a._preload_flight is None

        # Mutation M-1a: ignoring _local_cancel_epoch lets start_bg_preload launch after cancel!
        mut_start = _compile_mutated_fn(
            le.QFLazyEngine.start_bg_preload,
            'or int(getattr(self, "_local_cancel_epoch", 0)) != local_ep',
            'or False',
            count=-1,
        )
        est_in.clear()
        est_go.clear()
        fac_m = [0]
        eng_m = le.QFLazyEngine(
            lambda: (fac_m.__setitem__(0, fac_m[0] + 1), (None, None))[1],
            peek_cached=_blocking_peek,
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            recipe_key=("r", "local_cancel_epoch_mut"),
            device_id=0,
            weights_path=wp10_lc,
        )
        m_res: list[bool] = []
        t_m = threading.Thread(target=lambda: m_res.append(mut_start(eng_m)))
        t_m.start()
        assert est_in.wait(timeout=5.0)
        assert eng_m.cancel_bg_preload(wait=True) is True
        est_go.set()
        t_m.join(timeout=5.0)
        try:
            with pytest.raises(AssertionError):
                assert m_res == [False]
        finally:
            eng_m.cancel_bg_preload(wait=True)

        # (1b) start_done.wait(timeout) returning False preserves reservation & returns False without early settle
        eng_1b = le.QFLazyEngine(
            lambda: (None, None),
            estimate_cold=lambda: SimpleNamespace(bytes=6 << 30),
            recipe_key=("r", "start_done_timeout"),
            device_id=0,
        )
        fkey_1b = eng_1b._preload_flight_key()
        fake_th = threading.Thread(target=lambda: None, daemon=True)  # intentionally NOT started
        unstarted_flight = {
            "fkey": fkey_1b,
            "dev_id": 0,
            "reserved_bytes": 6 << 30,
            "cancel_ev": threading.Event(),
            "done_ev": threading.Event(),
            "start_done": threading.Event(),  # unset -> simulates starter blocked before start()
            "started": False,
            "thread": fake_th,
            "result": None,
            "adopted": False,
            "owner": weakref.ref(eng_1b),
            "error": None,
            "error_epoch": None,
            "settled": False,
            "unload_epoch": le._BG_PRELOAD_UNLOAD_EPOCH,
        }
        with le._BG_PRELOAD_COORD_LOCK:
            le._INFLIGHT_PRELOAD_BY_CKEY[fkey_1b] = unstarted_flight
            le._INFLIGHT_PRELOAD_RESERVED_BYTES[0] = le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) + (6 << 30)
        eng_1b._preload_flight = unstarted_flight
        try:
            assert eng_1b.cancel_bg_preload(wait=True, timeout_s=0.01) is False
            assert unstarted_flight["settled"] is False
            assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) >= (6 << 30)
            assert eng_1b._preload_flight is unstarted_flight
            # Non-blocking wait=False must also leave reservation intact until starter finishes
            assert eng_1b.cancel_bg_preload(wait=False) is True
            assert unstarted_flight["settled"] is False
            assert le._INFLIGHT_PRELOAD_RESERVED_BYTES.get(0, 0) >= (6 << 30)
            # Mutation M-1b: ignoring start_done.wait timeout falls through and prematurely fails/clears!
            mut_cancel = _compile_mutated_fn(
                le.QFLazyEngine._cancel_bg_preload_with_retired,
                "if not start_done.wait(timeout=max(0.0, eff_to)):\n            return False, False",
                "start_done.wait(timeout=max(0.0, eff_to))",
            )
            with pytest.raises((RuntimeError, AssertionError)):
                stopped_m, _ = mut_cancel(eng_1b, wait=True, timeout_s=0.01)
                assert stopped_m is False and unstarted_flight["settled"] is False
        finally:
            unstarted_flight["start_done"].set()
            assert eng_1b.cancel_bg_preload(wait=True, timeout_s=1.0) is True
            assert unstarted_flight["settled"] is True

        # (1c) ensure() retires completed flight['result'] immediately when rejected by unload barrier/epoch!
        class _FakeReal1c(qfe.QFEngineHandle):
            def __init__(self):
                self.lib = SimpleNamespace()
                self.xfm = ctypes.c_void_p(0x1C1C)
                self.capacity_bytes = 8 << 30
                self.host_weight_bytes = 8 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"
                self.destroyed = 0

            def destroy(self):
                self.destroyed += 1
                self.xfm = None

        real_1c = _FakeReal1c()
        retired_1c: list[tuple[object, object]] = []
        eng_1c = le.QFLazyEngine(
            lambda: (real_1c, ("ckey", "1c")),
            estimate_cold=lambda: SimpleNamespace(bytes=8 << 30),
            recipe_key=("r", "ensure_reject_retire"),
            retire=lambda ck, r, _req: (retired_1c.append((ck, r)), r.destroy(), True)[2],
            device_id=0,
            weights_path=wp8_lc,
        )
        assert eng_1c.start_bg_preload() is True
        assert eng_1c._preload_flight is not None
        assert eng_1c._preload_flight["done_ev"].wait(timeout=5.0)
        assert eng_1c._preload_flight["result"] is not None
        # Enter unload barrier WITHOUT calling cancel_bg_preload -> ensure() MUST reject, retire real_1c, and raise!
        with le.bg_preload_unload_barrier():
            with pytest.raises(RuntimeError, match="aborted while VRAM unload is active"):
                eng_1c.ensure()
        assert len(retired_1c) == 1 and retired_1c[0][0] == ("ckey", "1c")
        assert real_1c.destroyed == 1 and real_1c.xfm is None
        assert eng_1c._preload_flight is None

        # Mutation M-1c: dropping rejected_bg retirement in ensure() leaks completed handle!
        real_1c_m = _FakeReal1c()
        retired_1c_m: list[object] = []
        eng_1c_m = le.QFLazyEngine(
            lambda: (real_1c_m, ("ckey", "1c_m")),
            estimate_cold=lambda: SimpleNamespace(bytes=8 << 30),
            recipe_key=("r", "ensure_reject_retire_mut"),
            retire=lambda ck, r, _req: (retired_1c_m.append(ck), r.destroy(), True)[2],
            device_id=0,
            weights_path=wp8_lc,
        )
        assert eng_1c_m.start_bg_preload() is True
        assert eng_1c_m._preload_flight["done_ev"].wait(timeout=5.0)
        with le.bg_preload_unload_barrier():
            mut_ensure = _compile_mutated_fn(
                le.QFLazyEngine.ensure,
                "if rejected_bg is not None:",
                "if False:",
            )
            with pytest.raises(RuntimeError, match="aborted while VRAM unload is active"):
                mut_ensure(eng_1c_m)
        with pytest.raises(AssertionError):
            assert real_1c_m.destroyed == 1
        real_1c_m.destroy()

        # (2a) estimate_python_object_bytes fails closed on max_depth truncation!
        deep_chain: dict[str, object] = {"leaf": "tiny"}
        for _ in range(40):
            deep_chain = {"nested": deep_chain}
        billed_trunc = cw.estimate_python_object_bytes(deep_chain, max_depth=32)
        assert billed_trunc > (10 << 20), f"truncated object must fail closed >10 MiB, got {billed_trunc}"
        billed_custom = cw.estimate_python_object_bytes(deep_chain, max_depth=8, max_bytes=4096)
        assert billed_custom >= 4097
        # Deeply nested >32 levels is rejected by _CLIP_INSPECT_CACHE
        pc.clear_clip_inspect_cache()
        pc._put_cached_clip_inspect(("trunc_k",), deep_chain)
        assert len(pc._CLIP_INSPECT_CACHE) == 0
        # Mutation M-2a: skipping depth truncation instead of failing closed drops billed size below 10 MiB
        mut_est = _compile_mutated_fn(
            cw.estimate_python_object_bytes,
            "return int(max(total, cap + 1))",
            "continue",
        )
        assert mut_est(deep_chain, max_depth=32) < (10 << 20)


def test_u3_metadata_caches_invalidate_on_inplace_write_and_atomic_replace(
    tmp_path: Path,
) -> None:
    """U3: Both in-place file modification (size/mtime_ns) and os.replace (inode swap) invalidate & re-read
    _CLIP_INSPECT_CACHE, _H3_VAE_SPEC_CACHE, and _FAST_VAE_SPEC_CACHE."""
    with _ensure_comfy_stubs():
        from qf_internal.clip import probe_config as pc
        from qf_internal.vae import fast_vae_core as fvc_core
        from qf_internal.vae import h3_audio_vae as h3a

        def _make_clip_ckpt(dst: Path, *, hidden_size: int) -> Path:
            hdr = {
                "model.layers.0.mlp.gate_proj.weight": {"dtype": "F16", "shape": [hidden_size * 2, hidden_size], "data_offsets": [0, 8]},
                "model.layers.0.self_attn.q_norm.weight": {"dtype": "F16", "shape": [128], "data_offsets": [8, 16]},
                "model.embed_tokens.weight": {"dtype": "F16", "shape": [100, hidden_size], "data_offsets": [16, 24]},
                "__metadata__": {"format": "pt"},
            }
            hb = json.dumps(hdr).encode("utf-8")
            dst.write_bytes(struct.pack("<Q", len(hb)) + hb + (b"\x00" * 24))
            return dst

        # 1) _CLIP_INSPECT_CACHE
        pc.clear_clip_inspect_cache()
        c_path = _make_clip_ckpt(tmp_path / "clip_u3.safetensors", hidden_size=2560)
        r1 = pc.inspect_clip_checkpoint(str(c_path), type_name="flux2")
        assert r1["tensors"]["model.embed_tokens.weight"]["shape"][1] == 2560
        # In-place rewrite (size/mtime change, same inode)
        _make_clip_ckpt(c_path, hidden_size=4096)
        st_cur = os.stat(c_path)
        os.utime(c_path, ns=(st_cur.st_atime_ns, st_cur.st_mtime_ns + 5_000_000_000))
        r2 = pc.inspect_clip_checkpoint(str(c_path), type_name="flux2")
        assert r2["tensors"]["model.embed_tokens.weight"]["shape"][1] == 4096
        # Atomic os.replace (new inode)
        tmp_swap = _make_clip_ckpt(tmp_path / "clip_u3_new.safetensors", hidden_size=5120)
        os.replace(tmp_swap, c_path)
        r3 = pc.inspect_clip_checkpoint(str(c_path), type_name="flux2")
        assert r3["tensors"]["model.embed_tokens.weight"]["shape"][1] == 5120

        # 2) _H3_VAE_SPEC_CACHE
        def _write_sealed_h3_img(dst: Path) -> Path:
            return _write_safetensors(
                dst,
                {
                    "encoder.conv_in.weight": ("BF16", [2, 3, 3, 3, 3], bytes(2 * 3 * 3 * 3 * 3 * 2)),
                    "encoder.down.0.block.0.conv1.weight": ("BF16", [2, 2, 3, 3, 3], bytes(2 * 2 * 3 * 3 * 3 * 2)),
                    "encoder.conv_out.weight": ("BF16", [48, 2, 3, 3, 3], bytes(48 * 2 * 3 * 3 * 3 * 2)),
                    "qf_sealed_payload": ("U8", [16], bytes(16)),
                },
                metadata={
                    "quantfunc_metadata_kv": "sealed-kv-stub",
                    "quantfunc_model_id": "minimax_h3_image_vae_u3_test",
                    "vae_ratio_t": "1",
                },
            )

        h3a.clear_h3_vae_header_cache()
        v_path = _make_sealed_h3_vae_ckpt(tmp_path / "h3vae_u3.safetensors")
        s1 = h3a.detect_h3_vae_checkpoint(str(v_path))
        assert s1.vae_ratio_t == 4
        # Rewrite in-place with vae_ratio_t="1" (image VAE)
        _write_sealed_h3_img(v_path)
        st_v = os.stat(v_path)
        os.utime(v_path, ns=(st_v.st_atime_ns, st_v.st_mtime_ns + 5_000_000_000))
        s2 = h3a.detect_h3_vae_checkpoint(str(v_path))
        assert s2.vae_ratio_t == 1
        # Atomic os.replace back to video ratio_t=4
        v_swap = _make_sealed_h3_vae_ckpt(tmp_path / "h3vae_u3_swap.safetensors")
        os.replace(v_swap, v_path)
        s3 = h3a.detect_h3_vae_checkpoint(str(v_path))
        assert s3.vae_ratio_t == 4

        # 3) _FAST_VAE_SPEC_CACHE
        fvc_core.clear_fast_vae_spec_cache()
        f_path = _make_sealed_h3_vae_ckpt(tmp_path / "fastvae_u3.safetensors")
        f1 = fvc_core.detect_fast_vae_checkpoint(str(f_path))
        assert f1.h3_spec.vae_ratio_t == 4
        _write_sealed_h3_img(f_path)
        st_f = os.stat(f_path)
        os.utime(f_path, ns=(st_f.st_atime_ns, st_f.st_mtime_ns + 5_000_000_000))
        f2 = fvc_core.detect_fast_vae_checkpoint(str(f_path))
        assert f2.h3_spec.vae_ratio_t == 1
        f_swap = _make_sealed_h3_vae_ckpt(tmp_path / "fastvae_u3_swap.safetensors")
        os.replace(f_swap, f_path)
        f3 = fvc_core.detect_fast_vae_checkpoint(str(f_path))
        assert f3.h3_spec.vae_ratio_t == 4


def test_u22b_vsr_pssr_reuse_session_skips_headroom_and_openh3_single_auth_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify: (U22b) execute_step (SeedVR2/FlashVSR/RelayVSR) & pssr skip redundant ensure_stage_cuda_headroom
    on hoisted session reuse (calls==0 vs cold calls==1); (openh3_regen) single pre-yield resolve_auth_snapshot
    is reused consistently across headroom check and _acquire_upscaler_entry even if epoch advances mid-yield."""
    with _ensure_comfy_stubs():
        import qf_capi
        from qf_internal.vsr import _upscaler_pool as up_pool
        from qf_internal.vsr import capi_abi as vabi_m
        from qf_internal.vsr import execute_step as ex
        from qf_internal.vsr import openh3_regen as ohr
        from qf_internal.vsr import pssr

        # (U22b) Hoisted session reuse skips ensure_stage_cuda_headroom on BOTH execute_step & pssr!
        hr_calls = [0]

        class _ReuseLib:
            def qf_version(self):
                return b"0.0.31"

            def qf_default_step_vsr_params(self):
                return qf_capi.QFStepVsrParams()

            def qf_xfm_session_begin(self, _x, _bp, out_s):
                out_s._obj.value = 0x5151
                return 0

            def qf_xfm_step_vsr(self, _s, _sp):
                return 0

            def qf_xfm_step(self, _s, _sp):
                return 0

            def qf_xfm_session_end(self, _s):
                return 0

            def qf_vae_encode(self, _v, _ep):
                return 0

            def qf_vae_decode(self, _v, _dp):
                return 0

            def qf_enhance_vsr_postprocess(self, _p):
                return 0

        rlib = _ReuseLib()
        f_xfm = SimpleNamespace(xfm=ctypes.c_void_p(0x501), capacity_bytes=5 << 30, vram_budget_bytes=8 << 30, device_id=0)
        f_vae = SimpleNamespace(vae=ctypes.c_void_p(0x502), device_id=0)
        tile_ex = torch.zeros((2, 32, 32, 3), dtype=torch.float32)

        # execute_step (seedvr2): 2 calls inside one vsr_session_scope -> cold calls headroom ONCE, reuse calls 0!
        hr_calls[0] = 0
        with (
            mock.patch.object(vabi_m, "has_vsr_capi", return_value=True),
            mock.patch.object(vabi_m, "ensure_stage_cuda_headroom", side_effect=lambda *_a, **_kw: hr_calls.__setitem__(0, hr_calls[0] + 1) or False),
            mock.patch.object(ex, "_encode_seedvr2_cond_17ch", return_value=torch.zeros((1, 17, 1, 8, 8), dtype=torch.bfloat16)),
            mock.patch.object(ex, "_decode_vsr_latent", return_value=torch.zeros((2, 64, 64, 3), dtype=torch.float32)),
            vabi_m.vsr_session_scope(max_tile_w=64, max_tile_h=64, low_vram_mode=False),
        ):
            for _ in range(2):
                ex.execute_native_vsr_step(
                    rlib,
                    xfm_ctx=f_xfm,
                    vae_ctx=f_vae,
                    tile_rgb=tile_ex,
                    out_h=64,
                    out_w=64,
                    sigma=0.8,
                    seed=0,
                    arch="seedvr2",
                    torch_mod=torch,
                    phase="dit",
                )
        assert hr_calls[0] == 1, f"hoisted execute_step reuse must skip 2nd headroom check, got {hr_calls[0]}"

        # pssr: 2 window tiles inside one vsr_session_scope -> cold calls headroom ONCE, reuse calls 0!
        hr_calls[0] = 0
        with (
            mock.patch.object(vabi_m, "ensure_stage_cuda_headroom", side_effect=lambda *_a, **_kw: hr_calls.__setitem__(0, hr_calls[0] + 1) or False),
            mock.patch.object(pssr, "_decode_pssr_latent", return_value=torch.zeros((1, 16, 16, 3), dtype=torch.float32)),
            vabi_m.vsr_session_scope(max_tile_w=64, max_tile_h=64, low_vram_mode=False),
        ):
            for _ in range(2):
                pssr._execute_native_pssr_window_tile(
                    rlib,
                    xfm_ptr=f_xfm.xfm,
                    vae_ptr=f_vae.vae,
                    tile_rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                    tile_out_h=16,
                    tile_out_w=16,
                    nominal_times=[500],
                    pssr_cfg={
                        "latent_channels": 16,
                        "spatial_scale": 8,
                        "temporal_scale": 4,
                        "flow_shift": 5.0,
                        "dit_in_channels": 32,
                    },
                    attention_backend="auto",
                    static_stabilize=0.0,
                    detail_restore=0.0,
                    conditioning=None,
                    device_id=0,
                    torch_mod=torch,
                    mid_vram_mode=False,
                    xfm_ctx=f_xfm,
                    vae_ctx=f_vae,
                )
        assert hr_calls[0] == 1, f"hoisted pssr reuse must skip 2nd headroom check, got {hr_calls[0]}"

        # (openh3_regen) Single pre-yield resolve_auth_snapshot reused across headroom probe and _acquire_upscaler_entry!
        ohr.clear_upscaler_cache()
        up_file = tmp_path / "oh3_snap_up.safetensors"
        up_file.write_bytes(b"oh3_snap")
        snap_calls: list[int] = []
        ep_state = [10]

        def _spy_snap(ov=None):
            snap_calls.append(ep_state[0])
            return ("k_same", f"dig_{ep_state[0]}", ep_state[0])

        seen_acquire_snaps: list[object] = []

        class _StopAfterAcquire(Exception):
            pass

        def _fake_yield(*_a, **_kw):
            # Simulate concurrent key rotation during surgical_yield_native_vram!
            ep_state[0] = 99
            return 0

        def _spy_acquire(*_a, auth_snapshot=None, **_kw):
            seen_acquire_snaps.append(auth_snapshot)
            raise _StopAfterAcquire()

        class _FakeCudaLat:
            def __init__(self, shape=(1, 16, 2, 4, 4)):
                self.shape = shape
                self.dtype = torch.float16
                self.device = SimpleNamespace(type="cuda", index=0)

            def to(self, **_kw):
                return self

            def contiguous(self):
                return self

            def float(self):
                return self

            def __sub__(self, _o):
                return self

            def __truediv__(self, _o):
                return self

        fake_t = SimpleNamespace(
            float32=torch.float32,
            float16=torch.float16,
            bfloat16=torch.bfloat16,
            device=lambda k, i=0: SimpleNamespace(type=k, index=i),
        )
        fake_mdl = SimpleNamespace(model=SimpleNamespace(_qf=SimpleNamespace(_api_key=None)))
        with (
            mock.patch.object(ohr, "bind_openh3_regen_capi", return_value=True),
            mock.patch.object(up_pool, "resolve_auth_snapshot", side_effect=_spy_snap),
            mock.patch.object(ohr._qfe, "surgical_yield_native_vram", side_effect=_fake_yield),
            mock.patch.object(ohr, "_acquire_upscaler_entry", side_effect=_spy_acquire),
            mock.patch.object(ohr, "_resolve_openh3_norm_stats", return_value=(0.0, 1.0)),
            mock.patch.object(ohr, "_query_effective_vram_bytes", return_value=24 << 30),
            mock.patch.object(ohr._qf_vsr, "_resolve_vsr_step_device", return_value=SimpleNamespace(type="cuda", index=0)),
        ):
            with pytest.raises(_StopAfterAcquire):
                ohr._execute_native_openh3_regenerate(
                    rlib,
                    xfm_ptr=ctypes.c_void_p(0x1),
                    vid_lat=_FakeCudaLat(),
                    aud_lat=None,
                    positive=[],
                    sigmas=[1.0, 0.0],
                    geom={"lat_h": 8, "lat_w": 8, "pad_h": 0, "pad_w": 0, "out_h": 64, "out_w": 64},
                    upscale_path=str(up_file),
                    upscale_method="nearest-exact",
                    sharp_path=None,
                    curve_path=None,
                    sharp_strength=0.0,
                    sharpness=1,
                    tile_mode="full",
                    latent_tile_size=64,
                    latent_tile_overlap=8,
                    video_cond_noise_aug=0.0,
                    hyperflow_endpoint_mode="auto",
                    freeze_clean_audio=False,
                    primary_device=0,
                    set_roi_fn=None,
                    torch_mod=fake_t,
                    model=fake_mdl,
                    vae=None,
                )
        assert snap_calls == [10], f"resolve_auth_snapshot must be called ONCE pre-yield, got {snap_calls}"
        assert seen_acquire_snaps == [("k_same", "dig_10", 10)]


def test_r3_lazy_engine_loaded_size_before_ensure_adopts_bg_flight_and_lock_free_retire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P0/P1 regression & lock-order tests:
    (1) Calling loaded_size() -> ensure_if_cached() after bg preload finishes MUST mark the bg flight
        adopted so subsequent ensure() + partially_unload() performs real partial unload instead of
        destroying the live handle and returning 0.
    (2) Rejecting a completed bg preload inside bg_preload_unload_barrier() during ensure() MUST
        invoke eng.destroy() completely OUTSIDE _ensure_lock, _preload_lock, and _BG_PRELOAD_COORD_LOCK.
    """
    with _ensure_comfy_stubs():
        import qf_engine as qfe
        from qf_internal.model_patchers import lazy_engine as le
        wp10_r3 = _make_sparse_ckpt(tmp_path, "dit10_r3.safetensors", 10 << 30)

        # Case 1: loaded_size() -> ensure() -> partially_unload(1 GiB) preserves live handle & unloads 1 GiB
        cache_store: dict[str, object] = {}
        owners: dict[str, set[object]] = {}
        unload_calls: list[int] = []
        destroy_calls: list[int] = []

        class _StubHandle(qfe.QFEngineHandle):
            def __init__(self) -> None:
                self.lib = object()
                self.xfm = ctypes.c_void_p(0xCAFE1234)
                self.capacity_bytes = 10 << 30
                self.host_weight_bytes = 10 << 30
                self.step_count = 0
                self.sampler_step_count = 0
                self.current_session = None
                self.applied_api_key = None
                self.applied_api_key_epoch = 0
                self.applied_lora_sig = "[]"

            def resident_vram_bytes(self) -> int:
                return 10 << 30 if self.xfm is not None else 0

            def unload_vram(self, req: int) -> int:
                unload_calls.append(int(req))
                return min(int(req), 10 << 30)

            def set_api_key(self, _k: str) -> None:
                pass

            def set_loras(self, _l) -> None:
                pass

            def destroy(self) -> None:
                destroy_calls.append(1)
                self.xfm = None

        ckey = "r3-bg-adopt-key"
        eng = _StubHandle()

        def _factory():
            cache_store[ckey] = eng
            owners.setdefault(ckey, set()).add(proxy)
            return eng, ckey

        def _peek():
            e = cache_store.get(ckey)
            return (e, ckey) if e is not None else None

        def _bind(k):
            owners.setdefault(k, set()).add(proxy)

        def _retire(k, real_h, requester):
            cur = owners.get(k, set())
            cur.discard(requester)
            if cur:
                return False
            cache_store.pop(k, None)
            real_h.destroy()
            return True

        proxy = le.QFLazyEngine(
            factory=_factory,
            api_key=None,
            device_id=0,
            read_auth=lambda: ("", None),
            peek_cached=_peek,
            bind_cached=_bind,
            retire=_retire,
            recipe_key=ckey,
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            weights_path=wp10_r3,
        )
        with (
            mock.patch.object(qfe, "can_admit_bg_dit_preload", return_value=True),
            torch.inference_mode(),
        ):
            assert proxy.start_bg_preload() is True
            fl = proxy._preload_flight
            assert fl is not None
            assert fl["done_ev"].wait(timeout=5.0) is True
            # Query resident size BEFORE ensure() (simulates ComfyUI loaded_size() probe)
            assert proxy.ensure_if_cached() is eng
            assert proxy.ensure() is eng
            freed = proxy.unload_vram(1 << 30)
            assert freed == (1 << 30), f"expected 1 GiB partial unload, got {freed}"
            assert unload_calls == [1 << 30]
            assert destroy_calls == [], f"live handle must NOT be destroyed on partial unload: {destroy_calls}"
            assert proxy.materialized is True and eng.xfm is not None
            assert ckey in cache_store

        # Case 2: ensure() rejecting completed bg preload inside unload barrier destroys OUTSIDE _ensure_lock
        lock_states_at_destroy: list[tuple[bool, bool, bool]] = []
        eng2 = _StubHandle()
        cache_store2: dict[str, object] = {}

        def _factory2():
            cache_store2["k2"] = eng2
            return eng2, "k2"

        def _retire2(_k, real_h, _req):
            lock_states_at_destroy.append(
                (
                    bool(proxy2._ensure_lock.locked()),
                    bool(proxy2._preload_lock.locked()),
                    bool(le._BG_PRELOAD_COORD_LOCK.locked()),
                )
            )
            cache_store2.pop("k2", None)
            real_h.destroy()
            return True

        proxy2 = le.QFLazyEngine(
            factory=_factory2,
            api_key=None,
            device_id=0,
            read_auth=lambda: ("", None),
            peek_cached=lambda: None,
            bind_cached=lambda _k: None,
            retire=_retire2,
            recipe_key="k2",
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            weights_path=wp10_r3,
        )
        with mock.patch.object(qfe, "can_admit_bg_dit_preload", return_value=True):
            assert proxy2.start_bg_preload() is True
            fl2 = proxy2._preload_flight
            assert fl2 is not None and fl2["done_ev"].wait(timeout=5.0) is True
            with le.bg_preload_unload_barrier():
                with pytest.raises(RuntimeError, match="VRAM unload is active"):
                    proxy2.ensure()
        assert lock_states_at_destroy == [(False, False, False)], (
            f"destroy must run with ZERO preload/ensure locks held, got {lock_states_at_destroy}"
        )
        assert len(destroy_calls) == 1 and eng2.xfm is None

        # Case 3 (mid-worker-exit adoption race): _factory publishes to global cache, worker pauses
        # BEFORE its finally block; main thread adopts via ensure_if_cached() then calls unload_vram(1 GiB)
        # which sets cancel_ev & joins worker -> worker finally MUST detect self._real is real_out and
        # NOT destroy the adopted live handle!
        published_ev = threading.Event()
        release_worker_ev = threading.Event()
        eng3 = _StubHandle()
        cache_store3: dict[str, object] = {}
        owners3: dict[str, set[object]] = {}
        unload_calls.clear()
        destroy_calls.clear()

        def _factory3():
            cache_store3["k3"] = eng3
            owners3.setdefault("k3", set()).add(proxy3)
            published_ev.set()
            assert release_worker_ev.wait(timeout=5.0)
            return eng3, "k3"

        def _retire3(k, real_h, requester):
            cur = owners3.get(k, set())
            cur.discard(requester)
            if cur:
                return False
            cache_store3.pop(k, None)
            real_h.destroy()
            return True

        proxy3 = le.QFLazyEngine(
            factory=_factory3,
            api_key=None,
            device_id=0,
            read_auth=lambda: ("", None),
            peek_cached=lambda: (cache_store3["k3"], "k3") if "k3" in cache_store3 else None,
            bind_cached=lambda k: owners3.setdefault(k, set()).add(proxy3),
            retire=_retire3,
            recipe_key="k3",
            estimate_cold=lambda: SimpleNamespace(bytes=10 << 30),
            weights_path=wp10_r3,
        )
        with mock.patch.object(qfe, "can_admit_bg_dit_preload", return_value=True):
            assert proxy3.start_bg_preload() is True
            assert published_ev.wait(timeout=5.0) is True
            assert proxy3.ensure_if_cached() is eng3
            assert proxy3.ensure() is eng3
            # Trigger unload_vram(1 GiB) in background while unblocking worker right after cancel_ev is set
            unloaded_box: list[int] = []

            def _do_partial():
                unloaded_box.append(proxy3.unload_vram(1 << 30))

            t_part = threading.Thread(target=_do_partial)
            t_part.start()
            fl3 = proxy3._preload_flight
            deadline = time.monotonic() + 5.0
            while fl3 is not None and not fl3["cancel_ev"].is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
            release_worker_ev.set()
            t_part.join(timeout=5.0)
            assert not t_part.is_alive()
        assert unloaded_box == [1 << 30], f"mid-worker adopted handle must partially unload 1 GiB, got {unloaded_box}"
        assert unload_calls == [1 << 30]
        assert destroy_calls == [], f"mid-worker finally must NOT destroy adopted handle: {destroy_calls}"
        assert proxy3.materialized is True and eng3.xfm is not None
        assert "k3" in cache_store3


def test_r3_u3_isolated_stat_fields_probe_config_qnorm_v5_and_upscaler_unknown_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 mutation-tight unit tests covering:
    (1) U3 H3 VAE & FastVAE spec caches invalidate independently on size-only, mtime-only, and inode-only changes.
    (2) FastCLIP probe_config auto-detection depends on BOTH has_q_norm and has_l5_vproj (rejects bad types).
    (3) Same-GPU mixed known+unknown/busy upscaler pool resident bytes applies fallback_per_unknown_bytes
        and flips H3 retain->evict decision on a 48 GiB GPU.
    """
    with _ensure_comfy_stubs():
        import qf_engine as qfe
        from qf_internal.clip import probe_config as pc
        from qf_internal.vae import fast_vae_core as fvc_core
        from qf_internal.vae import h3_audio_vae as h3a
        from qf_internal.vsr import _upscaler_pool as up_pool
        from qf_internal.vsr import h3_upscaler as h3u

        # (1) Isolated size-only, mtime-only, inode-only invalidation for H3 VAE & FastVAE spec caches
        def _write_h3_ratio(dst: Path, ratio_t: str, pad_bytes: int = 0) -> Path:
            tensors = {
                "encoder.conv_in.weight": ("BF16", [2, 3, 3, 3, 3], bytes(2 * 3 * 3 * 3 * 3 * 2)),
                "encoder.down.0.block.0.conv1.weight": ("BF16", [2, 2, 3, 3, 3], bytes(2 * 2 * 3 * 3 * 3 * 2)),
                "encoder.conv_out.weight": ("BF16", [48, 2, 3, 3, 3], bytes(48 * 2 * 3 * 3 * 3 * 2)),
                "qf_sealed_payload": ("U8", [16 + pad_bytes], bytes(16 + pad_bytes)),
            }
            return _write_safetensors(
                dst,
                tensors,
                metadata={
                    "quantfunc_metadata_kv": "sealed-kv-stub",
                    "quantfunc_model_id": "minimax_h3_u3_iso_test",
                    "vae_ratio_t": ratio_t,
                },
            )

        for label, clear_fn, detect_fn, get_ratio in (
            ("h3", h3a.clear_h3_vae_header_cache, h3a.detect_h3_vae_checkpoint, lambda s: s.vae_ratio_t),
            ("fastvae", fvc_core.clear_fast_vae_spec_cache, fvc_core.detect_fast_vae_checkpoint, lambda s: s.h3_spec.vae_ratio_t),
        ):
            clear_fn()
            p = _write_h3_ratio(tmp_path / f"{label}_iso.safetensors", "4", pad_bytes=0)
            st0 = os.stat(p)
            assert get_ratio(detect_fn(str(p))) == 4

            # (a) Size-only change: same inode, restore exact mtime_ns!
            _write_h3_ratio(p, "1", pad_bytes=32)
            os.utime(p, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            st_sz = os.stat(p)
            assert st_sz.st_ino == st0.st_ino and st_sz.st_mtime_ns == st0.st_mtime_ns and st_sz.st_size != st0.st_size
            assert get_ratio(detect_fn(str(p))) == 1, f"{label}: size-only mutation failed"

            # (b) Mtime-only change: same inode, exact same file size (pad_bytes=32, "4" same 1-byte len as "1")!
            _write_h3_ratio(p, "4", pad_bytes=32)
            os.utime(p, ns=(st_sz.st_atime_ns, st_sz.st_mtime_ns + 2_000_000_000))
            st_mt = os.stat(p)
            assert st_mt.st_ino == st_sz.st_ino and st_mt.st_size == st_sz.st_size and st_mt.st_mtime_ns != st_sz.st_mtime_ns
            assert get_ratio(detect_fn(str(p))) == 4, f"{label}: mtime-only mutation failed"

            # (c) Inode-only change: exact same size & exact same mtime_ns via os.replace!
            p_swap = _write_h3_ratio(tmp_path / f"{label}_iso_swap.safetensors", "1", pad_bytes=32)
            os.utime(p_swap, ns=(st_mt.st_atime_ns, st_mt.st_mtime_ns))
            os.replace(p_swap, p)
            st_ino = os.stat(p)
            assert st_ino.st_size == st_mt.st_size and st_ino.st_mtime_ns == st_mt.st_mtime_ns and st_ino.st_ino != st_mt.st_ino
            assert get_ratio(detect_fn(str(p))) == 1, f"{label}: inode-only mutation failed"

        # (2) FastCLIP probe_config: has_q_norm and has_l5_vproj must reject non-matching auto-detect inputs
        base_flux2_tensors = {
            "model.embed_tokens.weight": {"shape": [32000, 5120], "dtype": "BF16"},
            "model.layers.0.mlp.gate_proj.weight": {"shape": [14336, 5120], "dtype": "BF16"},
            "model.layers.0.self_attn.q_proj.weight": {"shape": [5120, 5120], "dtype": "BF16"},
        }
        assert pc._resolve_auto_clip_type(base_flux2_tensors) == "flux2"
        with_qnorm = dict(base_flux2_tensors)
        with_qnorm["model.layers.0.self_attn.q_norm.weight"] = {"shape": [128], "dtype": "BF16"}
        with pytest.raises(RuntimeError):
            pc._resolve_auto_clip_type(with_qnorm)

        gemma_ltx_tensors = {
            "model.embed_tokens.weight": {"shape": [262144, 3840], "dtype": "BF16"},
            "model.layers.47.self_attn.q_norm.weight": {"shape": [256], "dtype": "BF16"},
        }
        assert pc._resolve_auto_clip_type(gemma_ltx_tensors) == "ltxv"
        with_l5_vproj = dict(gemma_ltx_tensors)
        with_l5_vproj["model.layers.5.self_attn.v_proj.weight"] = {"shape": [1024, 3840], "dtype": "BF16"}
        with pytest.raises(RuntimeError):
            pc._resolve_auto_clip_type(with_l5_vproj)

        # (3) Mixed known + busy/unknown same-GPU upscaler pool resident bytes flips H3 retain -> evict
        pool = up_pool.NativeUpscalerPool(
            name="r3_test",
            max_entries=4,
            device_id_from_key=lambda k: int(k[0]),
            register_atexit=False,
        )
        known_lib = SimpleNamespace(
            qf_upscaler_resident_vram_bytes=lambda _h, out_ptr: (
                setattr(out_ptr._obj, "value", 1 << 30) or 0
            )
        )
        busy_lib = SimpleNamespace(
            qf_upscaler_resident_vram_bytes=lambda _h, _out_ptr: 1
        )
        e_known = SimpleNamespace(handle=ctypes.c_void_p(0x11), lib=known_lib, lock=threading.Lock(), refcount=0)
        e_busy = SimpleNamespace(handle=ctypes.c_void_p(0x22), lib=busy_lib, lock=threading.Lock(), refcount=0)
        pool.entries[(0, "known")] = e_known
        pool.entries[(0, "busy")] = e_busy
        fallback_b = int(h3u._UPSCALER_SURGICAL_WEIGHT_BYTES_BF16)
        tot_b = pool.resident_vram_bytes(device_id=0, fallback_per_unknown_bytes=fallback_b)
        assert tot_b == (1 << 30) + fallback_b

        # On 48 GiB GPU (alpha=0.88 -> 42.24 GiB ceiling) with 29.25 GiB free (live_used=18.75 GiB),
        # 1 GiB known alone stays <= 42.24 GiB (True), while 1 GiB + ~730 MiB fallback pushes over ceiling (False)!
        from qf_internal.introspection import telemetry as tel
        from qf_internal.runtime_policy import cuda_warmup as cw

        monkeypatch.setattr(
            tel,
            "_read_host_ram_readonly",
            lambda: {"total_bytes": 128 << 30, "effective_available_bytes": 96 << 30},
        )
        free_b = int(29.25 * (1 << 30))
        total_b = 48 << 30
        live_used = total_b - free_b
        dit_deficit = int(cw._CO_RES_ALPHA_LINUX * total_b) - live_used - (1 << 30) - (fallback_b // 2)
        assert dit_deficit > 0
        with mock.patch.object(h3u, "_NATIVE_UPSCALER_POOL", pool):
            fake_mod = SimpleNamespace(
                native_upscaler_cache_resident_bytes=lambda dev: pool.resident_vram_bytes(
                    device_id=dev, fallback_per_unknown_bytes=fallback_b
                )
            )
            fake_dit = SimpleNamespace(
                model=SimpleNamespace(
                    _qf=SimpleNamespace(
                        device_id=0,
                        capacity_bytes=dit_deficit + (1 << 30),
                        host_weight_bytes=dit_deficit + (1 << 30),
                        resident_vram_bytes=lambda: 1 << 30,
                    )
                )
            )
            with mock.patch.object(qfe, "query_effective_cuda_vram", return_value=(free_b, total_b)):
                assert h3u.should_keep_upscaler_resident(
                    dev_id=0,
                    keep_patchers=(fake_dit,),
                    qfe_mod=qfe,
                    qfh3up_mod=fake_mod,
                    candidate_already_resident=False,
                ) is False
                # Control: if busy entry is removed (only 1 GiB known), retain is True!
                pool.entries.pop((0, "busy"))
                assert h3u.should_keep_upscaler_resident(
                    dev_id=0,
                    keep_patchers=(fake_dit,),
                    qfe_mod=qfe,
                    qfh3up_mod=fake_mod,
                    candidate_already_resident=False,
                ) is True


def test_p0_1_vsr_pssr_kandinsky_lazy_reopen_after_release_all_and_post_free(tmp_path: Path) -> None:
    """Positive + negative + mutation coverage: VSR / PSSR / Kandinsky-SR Run 2 succeeds after release_all & POST /free."""
    import struct
    import types
    with _ensure_comfy_stubs():
        from qf_internal.nodes import unload_node as unode
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.runtime_policy import cache_registry as creg
        from qf_internal.vsr import execute_step as vsr_exec
        from qf_internal.vsr import kandinsky_sr as ksr
        from qf_internal.vsr import pssr as pssr_mod

        def _write_st(p: Path, tensors: dict[str, list[int]]) -> str:
            hdr = {k: {"dtype": "F32", "shape": list(v), "data_offsets": [0, 0]} for k, v in tensors.items()}
            raw = json.dumps(hdr).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(raw)) + raw)
            return str(p)

        dit_p = _write_st(tmp_path / "vsr_dit.safetensors", {"blocks.0.weight": [16, 16]})
        vae_p = _write_st(tmp_path / "vsr_vae.safetensors", {"decoder.conv_in.weight": [16, 16, 3, 3]})

        events: list[tuple[str, int]] = []
        seq = {"xfm": 0x5100, "vae": 0x6100}
        live_xfms: set[int] = set()
        live_vaes: set[int] = set()

        class _ReopenNativeLib:
            def qf_version(self) -> bytes:
                return b"0.0.31"

            def qf_last_error(self) -> bytes:
                return b""

            def qf_auth_configure(self, _cfg) -> int:
                return 0

            def qf_default_xfm_create_params(self):
                return qfe.QFXfmCreateParams(struct_size=ctypes.sizeof(qfe.QFXfmCreateParams))

            def qf_xfm_create(self, _params, out_ptr) -> int:
                seq["xfm"] += 1
                tok = seq["xfm"]
                live_xfms.add(tok)
                events.append(("xfm_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_xfm_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_xfms.discard(tok)
                events.append(("xfm_destroy", tok))

            def qf_xfm_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (2 << 30) if tok in live_xfms else 0
                return 0

            def qf_xfm_unload_vram(self, ptr, req, out_freed) -> int:
                events.append(("xfm_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_xfm_session_begin(self, xfm_ptr, _bp, out_sess) -> int:
                tok = int(getattr(xfm_ptr, "value", xfm_ptr) or 0)
                if tok not in live_xfms:
                    return 1
                events.append(("xfm_session_begin", tok))
                out_sess._obj.value = tok + 0x10000
                return 0

            def qf_xfm_session_end(self, _sess) -> int:
                return 0

            def qf_xfm_step_vsr(self, _sess, _sp) -> int:
                return 0

            def qf_xfm_step(self, _sess, _sp) -> int:
                return 0

            def qf_default_session_begin_params(self):
                return qfe.QFSessionBeginParams(struct_size=ctypes.sizeof(qfe.QFSessionBeginParams))

            def qf_default_step_params(self):
                return qfe.QFStepParams(struct_size=ctypes.sizeof(qfe.QFStepParams))

            def qf_default_vae_create_params(self):
                return qfe._QFVaeCreateParams(struct_size=ctypes.sizeof(qfe._QFVaeCreateParams))

            def qf_vae_create(self, _vp, out_ptr) -> int:
                seq["vae"] += 1
                tok = seq["vae"]
                live_vaes.add(tok)
                events.append(("vae_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_vae_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_vaes.discard(tok)
                events.append(("vae_destroy", tok))

            def qf_vae_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (512 << 20) if tok in live_vaes else 0
                return 0

            def qf_vae_unload_vram(self, ptr, req, out_freed) -> int:
                events.append(("vae_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_vae_encode(self, vae_ptr, _ep) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_encode", tok))
                return 0

            def qf_vae_decode(self, vae_ptr, _dp) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_decode", tok))
                return 0

            def qf_default_vae_encode_params(self):
                return qfe.QFVaeEncodeParams(struct_size=ctypes.sizeof(qfe.QFVaeEncodeParams))

            def qf_default_vae_decode_params(self):
                return qfe.QFVaeDecodeParams(struct_size=ctypes.sizeof(qfe.QFVaeDecodeParams))

            def qf_default_step_vsr_params(self):
                return qfe.QFStepVsrParams(struct_size=ctypes.sizeof(qfe.QFStepVsrParams))

            def qf_default_vae_decode_cond_params(self):
                return qfe.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(qfe.QFVaeDecodeCondParams))

            def qf_vae_decode_cond(self, _v, _dp) -> int:
                return 0

            def qf_default_vsr_color_fix_params(self):
                return qfe.QFVsrColorFixParams(struct_size=ctypes.sizeof(qfe.QFVsrColorFixParams))

            def qf_vsr_color_fix(self, _p) -> int:
                return 0

            def qf_enhance_vsr_postprocess(self, _p) -> int:
                return 0

            def qf_default_upscale_tile_plan_params(self):
                return qfe.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfe.QFUpscaleTilePlanParams))

            def qf_upscale_plan_tiles(self, _p) -> int:
                return 0

        lib = _ReopenNativeLib()

        # 1) Standard VSR pipe bundle (SeedVR2 / RelayVSR / FlashVSR / Kandinsky-SR share create_vsr_pipe_bundle):
        #    Loader -> release_all (target="all" & target="connected_only") -> POST /free -> Run 2 reopens!
        mf_k = ksr._imagesr_manifest()
        bundle = vsr_exec.create_vsr_pipe_bundle(
            family="kandinsky_imagesr",
            manifest=mf_k,
            dit_path=dit_p,
            vae_path=vae_p,
            attention_backend="auto",
            offload_mode="auto",
            vram_budget_mb=0,
            extra={"variant": "base_4b", "vae_arch": "flux1"},
            lib=lib,
        )
        try:
            assert isinstance(bundle["_xfm_ctx"], vsr_exec.QFLazyVsrXfmHandle)
            assert isinstance(bundle["_vae_ctx"], vsr_exec.QFLazyVsrVaeHandle)
            first_xfm_ptr = int(bundle["_xfm_ctx"].xfm.value)
            first_vae_ptr = int(bundle["_vae_ctx"].vae.value)

            # (a) QuantFuncUnloadVRAM(mode="release_all", target="connected_only", any=bundle)
            unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=bundle)
            assert not bundle["_xfm_ctx"].materialized
            assert not bundle["_vae_ctx"].materialized
            assert ("xfm_destroy", first_xfm_ptr) in events
            assert ("vae_destroy", first_vae_ptr) in events
            assert not any(e[0] in ("xfm_unload_vram", "vae_unload_vram") for e in events)

            # Run 2 Kandinsky native VAE encode, DiT session, VAE decode all transparently reopen!
            px = torch.zeros((1, 3, 1, 16, 16), dtype=torch.float32)
            lat = ksr._native_vae_encode(
                lib, bundle["_vae_ctx"], px, c_lat=16, t_lat=1, h_lat=2, w_lat=2,
                act_dtype=torch.float32, step_device=torch.device("cpu"), torch_mod=torch,
            )
            assert tuple(lat.shape) == (1, 16, 1, 2, 2)
            assert bundle["_vae_ctx"].materialized
            second_vae_ptr = int(bundle["_vae_ctx"].vae.value)
            assert second_vae_ptr != first_vae_ptr

            sess_ok = ksr._native_dit_session_steps(
                lib, bundle["_xfm_ctx"], num_frames_lat=1, height_lat=2, width_lat=2,
                spatial_scale=8, temporal_scale=1, num_steps=1, act_dtype=torch.float32,
                step_device=torch.device("cpu"), step_callback=lambda s: int(s.value), torch_mod=torch,
            )
            assert sess_ok > 0 and bundle["_xfm_ctx"].materialized
            second_xfm_ptr = int(bundle["_xfm_ctx"].xfm.value)
            assert second_xfm_ptr != first_xfm_ptr

            dec = ksr._native_vae_decode(
                lib, bundle["_vae_ctx"], lat, out_t=1, out_h=16, out_w=16, pixel_channels=3,
                act_dtype=torch.float32, step_device=torch.device("cpu"), torch_mod=torch,
            )
            assert tuple(dec.shape) == (1, 3, 1, 16, 16)

            # (b) QuantFuncUnloadVRAM(mode="release_all", target="all") retires via lazy wrapper provider (0 D2H)
            events.clear()
            isolated_mm = SimpleNamespace(current_loaded_models=[], unload_all_models=lambda: None, soft_empty_cache=lambda: None)
            isolated_comfy = types.ModuleType("comfy")
            isolated_comfy.model_management = isolated_mm
            with mock.patch.dict(sys.modules, {"comfy": isolated_comfy, "comfy.model_management": isolated_mm}):
                freed_all = unode.unload_quantfunc_vram(mode="release_all", target="all")
            assert freed_all >= (2 << 30) + (512 << 20)
            assert not bundle["_xfm_ctx"].materialized and not bundle["_vae_ctx"].materialized
            assert ("xfm_destroy", second_xfm_ptr) in events and ("vae_destroy", second_vae_ptr) in events
            assert not any(e[0] in ("xfm_unload_vram", "vae_unload_vram") for e in events)

            # Reopen via Run 3, then POST /free (sweep_untracked_native_for_unload_all) retires with 0 D2H
            assert vsr_exec.ensure_vsr_handle(bundle["_xfm_ctx"]).xfm is not None
            assert vsr_exec.ensure_vsr_handle(bundle["_vae_ctx"]).vae is not None
            third_xfm_ptr = int(bundle["_xfm_ctx"].xfm.value)
            third_vae_ptr = int(bundle["_vae_ctx"].vae.value)
            events.clear()
            freed_pf = unode.sweep_untracked_native_for_unload_all()
            assert freed_pf >= (2 << 30) + (512 << 20)
            assert not bundle["_xfm_ctx"].materialized and not bundle["_vae_ctx"].materialized
            assert ("xfm_destroy", third_xfm_ptr) in events and ("vae_destroy", third_vae_ptr) in events
            assert not any(e[0] in ("xfm_unload_vram", "vae_unload_vram") for e in events)

            # Active session guard: materialized handle with open session refuses retirement
            live_h = vsr_exec.ensure_vsr_handle(bundle["_xfm_ctx"])
            live_h.current_session = ctypes.c_void_p(0x9999)
            assert bundle["_xfm_ctx"].retire_for_full_unload(non_blocking=True) is False
            assert bundle["_xfm_ctx"].materialized
            live_h.current_session = None
            assert bundle["_xfm_ctx"].retire_for_full_unload(non_blocking=True) is True

            # Negative arm 1: reopen refused while in_unload_all_models() is active
            with mock.patch.object(qfe, "in_unload_all_models", return_value=True):
                with pytest.raises(RuntimeError, match="VRAM unload is active"):
                    vsr_exec.ensure_vsr_handle(bundle["_xfm_ctx"])

            # Negative arm 2 / Mutation arm: destroyed non-lazy raw handle fails closed (no reopen)
            dead_raw_xfm = qfe.QFEngineHandle(lib, ctypes.c_void_p(0xDEAD1))
            dead_raw_xfm.device_id = 0
            dead_raw_xfm.destroy()
            with pytest.raises(RuntimeError, match="live xfm_ctx"):
                ksr._native_dit_session_steps(
                    lib, dead_raw_xfm, num_frames_lat=1, height_lat=2, width_lat=2,
                    spatial_scale=8, temporal_scale=1, num_steps=1, act_dtype=torch.float32,
                    step_device=torch.device("cpu"), step_callback=lambda s: s, torch_mod=torch,
                )
        finally:
            bundle["_xfm_ctx"].xfm = None
            bundle["_vae_ctx"].vae = None

        # 2) PSSR Loader -> release_all -> Run 2 reopens transparently
        pssr_base = _write_st(tmp_path / "pssr_base.safetensors", {"blocks.0.self_attn.q.weight": [16, 16]})
        pssr_vae = _write_st(tmp_path / "pssr_vae.safetensors", {"decoder.conv_in.weight": [16, 16, 3, 3]})
        fp_pssr = SimpleNamespace(
            get_full_path=lambda _f, n: {"pssr_base.safetensors": pssr_base, "pssr_vae.safetensors": pssr_vae}.get(n),
            get_folder_paths=lambda _f: [str(tmp_path)],
            get_filename_list=lambda _f: ["pssr_base.safetensors", "pssr_vae.safetensors"],
        )
        (pssr_bundle,) = pssr_mod.QuantFuncPSSRLoader().load(
            base_model="pssr_base.safetensors",
            draft_model="none",
            vae_name="pssr_vae.safetensors",
            empty_context_file="none",
            _folder_paths=fp_pssr,
            _lib=lib,
        )
        try:
            assert isinstance(pssr_bundle["_xfm_ctx"], vsr_exec.QFLazyVsrXfmHandle)
            assert isinstance(pssr_bundle["_vae_ctx"], vsr_exec.QFLazyVsrVaeHandle)
            p_xfm_1 = int(pssr_bundle["_xfm_ctx"].xfm.value)
            p_vae_1 = int(pssr_bundle["_vae_ctx"].vae.value)
            unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=pssr_bundle)
            assert not pssr_bundle["_xfm_ctx"].materialized
            assert not pssr_bundle["_vae_ctx"].materialized

            # Reopen via _execute_native_pssr_pipeline preamble (empty windows returns zero tensor after reopen)
            out_pssr = pssr_mod._execute_native_pssr_pipeline(
                lib,
                pssr_pipe=pssr_bundle,
                rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                out_h=32,
                out_w=32,
                tile_size=0,
                tile_overlap=0,
                windows=(),
                nominal_times=(),
                color_match="none",
                detail_restore=0.0,
                static_stabilize=0.0,
                conditioning=None,
                torch_mod=torch,
            )
            assert tuple(out_pssr.shape) == (1, 32, 32, 3)
            assert pssr_bundle["_xfm_ctx"].materialized and pssr_bundle["_vae_ctx"].materialized
            assert int(pssr_bundle["_xfm_ctx"].xfm.value) != p_xfm_1
            assert int(pssr_bundle["_vae_ctx"].vae.value) != p_vae_1
        finally:
            pssr_bundle["_xfm_ctx"].xfm = None
            pssr_bundle["_vae_ctx"].vae = None


def test_r2_p0_kandinsky_dit_session_protection_busy_vae_pssr_window_and_zero_refcycles(tmp_path: Path) -> None:
    """R2 CR closure:
    1) P0: Kandinsky DiT session protects xfm against concurrent unload_all/release_all/connected_only.
    2) P1: Busy lazy VAE handle never falls through to qf_vae_unload_vram(UINT64_MAX) or destroy.
    3) P0-1b: PSSR non-empty window Run 2 reopens handles & runs encode/step/decode with active session guard.
    4) P1: Factory closures hold zero cycles (3 create->drop->drain rounds with gc disabled leave 0 live handles).
    """
    import gc
    import struct

    with _ensure_comfy_stubs():
        from qf_internal.nodes import unload_node as unode
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.vsr import execute_step as vsr_exec
        from qf_internal.vsr import kandinsky_sr as ksr
        from qf_internal.vsr import pssr as pssr_mod

        def _write_st(p: Path, tensors: dict[str, list[int]]) -> str:
            hdr = {k: {"dtype": "F32", "shape": list(v), "data_offsets": [0, 0]} for k, v in tensors.items()}
            raw = json.dumps(hdr).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(raw)) + raw)
            return str(p)

        dit_p = _write_st(tmp_path / "r2_dit.safetensors", {"blocks.0.weight": [16, 16]})
        vae_p = _write_st(tmp_path / "r2_vae.safetensors", {"decoder.conv_in.weight": [16, 16, 3, 3]})
        pssr_base_p = _write_st(tmp_path / "r2_pssr_base.safetensors", {"blocks.0.self_attn.q.weight": [16, 16]})

        events: list[tuple[str, int]] = []
        seq = {"xfm": 0x7100, "vae": 0x8100}
        live_xfms: set[int] = set()
        live_vaes: set[int] = set()
        on_vae_decode_cb: list[Any] = []
        on_xfm_step_cb: list[Any] = []

        class _R2NativeLib:
            def qf_version(self) -> bytes:
                return b"0.0.31"

            def qf_last_error(self) -> bytes:
                return b""

            def qf_auth_configure(self, _cfg) -> int:
                return 0

            def qf_default_xfm_create_params(self):
                return qfe.QFXfmCreateParams(struct_size=ctypes.sizeof(qfe.QFXfmCreateParams))

            def qf_xfm_create(self, _params, out_ptr) -> int:
                seq["xfm"] += 1
                tok = seq["xfm"]
                live_xfms.add(tok)
                events.append(("xfm_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_xfm_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_xfms.discard(tok)
                events.append(("xfm_destroy", tok))

            def qf_xfm_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (2 << 30) if tok in live_xfms else 0
                return 0

            def qf_xfm_unload_vram(self, ptr, req, out_freed) -> int:
                events.append(("xfm_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_xfm_session_begin(self, xfm_ptr, _bp, out_sess) -> int:
                tok = int(getattr(xfm_ptr, "value", xfm_ptr) or 0)
                if tok not in live_xfms:
                    return 1
                events.append(("xfm_session_begin", tok))
                out_sess._obj.value = tok + 0x20000
                return 0

            def qf_xfm_session_end(self, sess) -> int:
                tok = int(getattr(sess, "value", sess) or 0)
                events.append(("xfm_session_end", tok))
                return 0

            def qf_xfm_step(self, sess, _sp) -> int:
                tok = int(getattr(sess, "value", sess) or 0)
                events.append(("xfm_step", tok))
                if on_xfm_step_cb:
                    on_xfm_step_cb[0]()
                return 0

            def qf_xfm_step_vsr(self, _sess, _sp) -> int:
                return 0

            def qf_xfm_vsr_postprocess(self, _xfm, _pp) -> int:
                return 0

            def qf_enhance_vsr_postprocess(self, _p) -> int:
                return 0

            def qf_default_upscale_tile_plan_params(self):
                return qfe.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfe.QFUpscaleTilePlanParams))

            def qf_upscale_plan_tiles(self, _p) -> int:
                return 0

            def qf_default_session_begin_params(self):
                return qfe.QFSessionBeginParams(struct_size=ctypes.sizeof(qfe.QFSessionBeginParams))

            def qf_default_step_params(self):
                return qfe.QFStepParams(struct_size=ctypes.sizeof(qfe.QFStepParams))

            def qf_default_vae_create_params(self):
                return qfe.QFVaeCreateParams(struct_size=ctypes.sizeof(qfe.QFVaeCreateParams))

            def qf_default_vae_encode_params(self):
                return qfe.QFVaeEncodeParams(struct_size=ctypes.sizeof(qfe.QFVaeEncodeParams))

            def qf_default_vae_decode_params(self):
                return qfe.QFVaeDecodeParams(struct_size=ctypes.sizeof(qfe.QFVaeDecodeParams))

            def qf_vae_create(self, _params, out_ptr) -> int:
                seq["vae"] += 1
                tok = seq["vae"]
                live_vaes.add(tok)
                events.append(("vae_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_vae_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_vaes.discard(tok)
                events.append(("vae_destroy", tok))

            def qf_vae_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (512 << 20) if tok in live_vaes else 0
                return 0

            def qf_vae_unload_vram(self, ptr, req, out_freed) -> int:
                events.append(("vae_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_vae_encode(self, vae_ptr, _ep) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_encode", tok))
                return 0

            def qf_vae_decode(self, vae_ptr, _dp) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_decode", tok))
                if on_vae_decode_cb:
                    on_vae_decode_cb[0]()
                return 0

            def qf_vae_query_output_shape(self, vae_ptr, _dp, out_dims, out_bytes) -> int:
                for i, v in enumerate((1, 1, 16, 16, 3)):
                    out_dims[i] = v
                out_bytes._obj.value = 1 * 1 * 16 * 16 * 3 * 4
                return 0

        lib = _R2NativeLib()
        manifest = ksr._imagesr_manifest()

        # 1) P0: Concurrent unload_all / release_all / connected_only inside _native_dit_session_steps
        bundle = vsr_exec.create_vsr_pipe_bundle(
            family="kandinsky_imagesr",
            manifest=manifest,
            dit_path=dit_p,
            vae_path=vae_p,
            offload_mode="auto",
            attention_backend="auto",
            vram_budget_mb=0,
            extra={"variant": "base_4b", "vae_arch": "flux1"},
            lib=lib,
        )
        try:
            real_xfm = vsr_exec.ensure_vsr_handle(bundle["_xfm_ctx"])

            def _mid_dit_step(sess_obj: Any) -> str:
                assert real_xfm._active_native_calls >= 1
                assert real_xfm.current_session == sess_obj.value
                # Trigger ALL THREE concurrent unload paths mid-session!
                unode.sweep_untracked_native_for_unload_all()
                unode.unload_quantfunc_vram(mode="release_all", target="all")
                unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=bundle)
                assert not any(ev[0] == "xfm_destroy" for ev in events), f"destroyed mid-session: {events}"
                assert not any(ev[0] == "xfm_session_end" for ev in events), f"ended mid-session: {events}"
                assert not any(ev[0] == "xfm_unload_vram" for ev in events), f"D2H mid-session: {events}"
                assert bundle["_xfm_ctx"].materialized
                return "dit_ok"

            res_dit = ksr._native_dit_session_steps(
                lib,
                bundle["_xfm_ctx"],
                num_frames_lat=1,
                height_lat=2,
                width_lat=2,
                spatial_scale=8,
                temporal_scale=1,
                num_steps=1,
                act_dtype=torch.float32,
                step_device=torch.device("cpu"),
                step_callback=_mid_dit_step,
                torch_mod=torch,
            )
            assert res_dit == "dit_ok"
            assert real_xfm.current_session is None
            assert real_xfm._active_native_calls == 0

            # Now idle -> release_all cleanly destroys xfm strictly AFTER session_end
            unode.unload_quantfunc_vram(mode="release_all", target="all")
            end_idx = next(i for i, e in enumerate(events) if e[0] == "xfm_session_end")
            dest_idx = next(i for i, e in enumerate(events) if e[0] == "xfm_destroy")
            assert dest_idx > end_idx

            # 2) P1: Busy lazy VAE during real decode callback MUST NOT trigger qf_vae_unload_vram(UINT64_MAX) or destroy
            events.clear()
            vsr_exec.ensure_vsr_handle(bundle["_vae_ctx"])
            real_vae = vsr_exec.ensure_vsr_handle(bundle["_vae_ctx"])

            def _mid_vae_decode() -> None:
                assert real_vae._active_native_calls >= 1
                unode.sweep_untracked_native_for_unload_all()
                unode.unload_quantfunc_vram(mode="release_all", target="all")
                unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=bundle)

            on_vae_decode_cb.append(_mid_vae_decode)
            try:
                dec_out = ksr._native_vae_decode(
                    lib,
                    bundle["_vae_ctx"],
                    torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32),
                    out_t=1,
                    out_h=16,
                    out_w=16,
                    pixel_channels=3,
                    act_dtype=torch.float32,
                    step_device=torch.device("cpu"),
                    torch_mod=torch,
                )
            finally:
                on_vae_decode_cb.clear()
            assert tuple(dec_out.shape) == (1, 3, 1, 16, 16)
            assert [e for e in events if e[0] == "vae_unload_vram"] == [], f"busy VAE hit D2H unload: {events}"
            assert [e for e in events if e[0] == "vae_destroy"] == [], f"busy VAE destroyed mid-decode: {events}"
            assert real_vae._active_native_calls == 0

            # Once decode finished, release_all retires VAE with 0 D2H
            unode.unload_quantfunc_vram(mode="release_all", target="all")
            assert not bundle["_vae_ctx"].materialized
            assert [e for e in events if e[0] == "vae_unload_vram"] == []
            assert any(e[0] == "vae_destroy" for e in events)
        finally:
            bundle["_xfm_ctx"].xfm = None
            bundle["_vae_ctx"].vae = None
            qfe._drain_deferred_raw_c_destroys()

        # 3) P0-1b: PSSR non-empty window Run-2 reopen + mid-step concurrent unload protection
        fp_pssr = SimpleNamespace(
            get_full_path=lambda _f, n: {"r2_pssr_base.safetensors": pssr_base_p, "r2_vae.safetensors": vae_p}.get(n),
            get_folder_paths=lambda _f: [str(tmp_path)],
            get_filename_list=lambda _f: ["r2_pssr_base.safetensors", "r2_vae.safetensors"],
        )
        (pssr_bundle,) = pssr_mod.QuantFuncPSSRLoader().load(
            base_model="r2_pssr_base.safetensors",
            draft_model="none",
            vae_name="r2_vae.safetensors",
            empty_context_file="none",
            _folder_paths=fp_pssr,
            _lib=lib,
        )
        try:
            old_px = int(pssr_bundle["_xfm_ctx"].xfm.value)
            old_pv = int(pssr_bundle["_vae_ctx"].vae.value)
            unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=pssr_bundle)
            assert not pssr_bundle["_xfm_ctx"].materialized
            assert not pssr_bundle["_vae_ctx"].materialized
            events.clear()

            def _mid_pssr_step() -> None:
                unode.sweep_untracked_native_for_unload_all()
                unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=pssr_bundle)
                assert not any(e[0] == "xfm_destroy" for e in events), f"PSSR xfm destroyed mid-step: {events}"

            on_xfm_step_cb.append(_mid_pssr_step)
            try:
                out_pssr = pssr_mod._execute_native_pssr_pipeline(
                    lib,
                    pssr_pipe=pssr_bundle,
                    rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                    out_h=16,
                    out_w=16,
                    tile_size=0,
                    tile_overlap=0,
                    windows=({"start": 0, "count": 1, "skip_leading": 0},),
                    nominal_times=(1000,),
                    color_match="none",
                    detail_restore=0.0,
                    static_stabilize=0.0,
                    conditioning=None,
                    torch_mod=torch,
                )
            finally:
                on_xfm_step_cb.clear()
            assert tuple(out_pssr.shape) == (1, 16, 16, 3)
            assert int(pssr_bundle["_xfm_ctx"].xfm.value) != old_px
            assert int(pssr_bundle["_vae_ctx"].vae.value) != old_pv
            ev_names = [e[0] for e in events]
            for req_ev in ("xfm_create", "vae_create", "vae_encode", "xfm_session_begin", "xfm_step", "xfm_session_end", "vae_decode"):
                assert req_ev in ev_names, f"expected {req_ev} in PSSR Run 2 events: {ev_names}"
            assert not any(e[0] == "xfm_destroy" for e in events)
        finally:
            pssr_bundle["_xfm_ctx"].xfm = None
            pssr_bundle["_vae_ctx"].vae = None
            qfe._drain_deferred_raw_c_destroys()

        # 4) P1: Zero reference cycles across 3 consecutive create -> drop -> drain rounds (GC DISABLED!)
        live_xfms.clear()
        live_vaes.clear()
        gc.collect()
        was_gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for _round in range(3):
                b_img = vsr_exec.create_vsr_pipe_bundle(
                    family="kandinsky_imagesr",
                    manifest=manifest,
                    dit_path=dit_p,
                    vae_path=vae_p,
                    offload_mode="auto",
                    attention_backend="auto",
                    vram_budget_mb=0,
                    extra={"variant": "base_4b", "vae_arch": "flux1"},
                    lib=lib,
                )
                assert len(live_xfms) == 1 and len(live_vaes) == 1
                del b_img
                qfe._drain_deferred_raw_c_destroys()
                assert len(live_xfms) == 0 and len(live_vaes) == 0, (
                    f"Kandinsky bundle refcycle leaked handles without GC: xfms={live_xfms}, vaes={live_vaes}"
                )

                (b_pssr,) = pssr_mod.QuantFuncPSSRLoader().load(
                    base_model="r2_pssr_base.safetensors",
                    draft_model="none",
                    vae_name="r2_vae.safetensors",
                    empty_context_file="none",
                    _folder_paths=fp_pssr,
                    _lib=lib,
                )
                assert len(live_xfms) == 1 and len(live_vaes) == 1
                del b_pssr
                qfe._drain_deferred_raw_c_destroys()
                assert len(live_xfms) == 0 and len(live_vaes) == 0, (
                    f"PSSR bundle refcycle leaked handles without GC: xfms={live_xfms}, vaes={live_vaes}"
                )
        finally:
            if was_gc_enabled:
                gc.enable()


def test_r3_final_pssr_vae_encode_reopen_flashvsr_relayvsr_decode_cond_and_openh3_session_guard(
    tmp_path: Path,
) -> None:
    """R3 Final micro-closure:
    1) [P0] PSSR concurrent 3-way unload inside qf_vae_encode reopens xfm cleanly before DiT session.
    2) [P0] FlashVSR & RelayVSR qf_vae_decode_cond hold _active_native_calls == 1 and block concurrent destroy.
    3) [P1] Open-H3-Regenerate qf_xfm_session_begin..end holds _active_native_calls & current_session against unload.
    """
    import struct

    with _ensure_comfy_stubs():
        from qf_internal.nodes import unload_node as unode
        from qf_internal.runtime_policy import _engine_facade as qfe
        from qf_internal.vsr import capi_abi as vabi
        from qf_internal.vsr import execute_step as vsr_exec
        from qf_internal.vsr import openh3_regen as ohr
        from qf_internal.vsr import pssr as pssr_mod

        def _write_st(p: Path, tensors: dict[str, list[int]]) -> str:
            hdr = {k: {"dtype": "F32", "shape": list(v), "data_offsets": [0, 0]} for k, v in tensors.items()}
            raw = json.dumps(hdr).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(raw)) + raw)
            return str(p)

        pssr_base_p = _write_st(tmp_path / "r3_pssr_base.safetensors", {"blocks.0.self_attn.q.weight": [16, 16]})
        vae_p = _write_st(tmp_path / "r3_vae.safetensors", {"decoder.conv_in.weight": [16, 16, 3, 3]})

        events: list[tuple[str, int]] = []
        seq = {"xfm": 0x9100, "vae": 0xA100}
        live_xfms: set[int] = set()
        live_vaes: set[int] = set()
        cb_vae_encode: list[Any] = []
        cb_vae_decode_cond: list[Any] = []
        cb_xfm_step: list[Any] = []

        class _R3Lib:
            def qf_version(self) -> bytes:
                return b"0.0.31"

            def qf_last_error(self) -> bytes:
                return b""

            def qf_auth_configure(self, _cfg) -> int:
                return 0

            def qf_default_xfm_create_params(self):
                return qfe.QFXfmCreateParams(struct_size=ctypes.sizeof(qfe.QFXfmCreateParams))

            def qf_xfm_create(self, _p, out_ptr) -> int:
                seq["xfm"] += 1
                tok = seq["xfm"]
                live_xfms.add(tok)
                events.append(("xfm_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_xfm_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_xfms.discard(tok)
                events.append(("xfm_destroy", tok))

            def qf_xfm_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (2 << 30) if tok in live_xfms else 0
                return 0

            def qf_xfm_unload_vram(self, _ptr, req, out_freed) -> int:
                events.append(("xfm_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_xfm_session_begin(self, xfm_ptr, _bp, out_sess) -> int:
                tok = int(getattr(xfm_ptr, "value", xfm_ptr) or 0)
                if tok not in live_xfms:
                    return 1
                events.append(("xfm_session_begin", tok))
                out_sess._obj.value = tok + 0x30000
                return 0

            def qf_xfm_session_end(self, sess) -> int:
                tok = int(getattr(sess, "value", sess) or 0)
                events.append(("xfm_session_end", tok))
                return 0

            def qf_xfm_step(self, sess, _sp) -> int:
                tok = int(getattr(sess, "value", sess) or 0)
                events.append(("xfm_step", tok))
                if cb_xfm_step:
                    cb_xfm_step[0](tok)
                return 0

            def qf_xfm_step_vsr(self, _s, _sp) -> int:
                return 0

            def qf_xfm_vsr_postprocess(self, _x, _pp) -> int:
                return 0

            def qf_enhance_vsr_postprocess(self, _p) -> int:
                return 0

            def qf_xfm_set_step_roi(self, _x, _r) -> int:
                return 0

            def qf_xfm_set_sharp_branches(self, *_a) -> int:
                return 0

            def qf_default_upscaler_create_params(self):
                return qfe.QFUpscalerCreateParams(struct_size=ctypes.sizeof(qfe.QFUpscalerCreateParams))

            def qf_default_upscaler_run_params(self):
                return qfe.QFUpscalerRunParams(struct_size=ctypes.sizeof(qfe.QFUpscalerRunParams))

            def qf_upscaler_create(self, *_a) -> int:
                return 0

            def qf_upscaler_destroy(self, *_a) -> None:
                return None

            def qf_upscaler_run(self, *_a) -> int:
                return 0

            def qf_upscaler_unload_vram(self, *_a) -> int:
                return 0

            def qf_upscaler_resident_vram_bytes(self, *_a) -> int:
                return 0

            def qf_default_session_begin_params(self):
                return qfe.QFSessionBeginParams(struct_size=ctypes.sizeof(qfe.QFSessionBeginParams))

            def qf_default_step_params(self):
                return qfe.QFStepParams(struct_size=ctypes.sizeof(qfe.QFStepParams))

            def qf_default_upscale_tile_plan_params(self):
                return qfe.QFUpscaleTilePlanParams(struct_size=ctypes.sizeof(qfe.QFUpscaleTilePlanParams))

            def qf_upscale_plan_tiles(self, _p) -> int:
                return 0

            def qf_default_vae_create_params(self):
                return qfe.QFVaeCreateParams(struct_size=ctypes.sizeof(qfe.QFVaeCreateParams))

            def qf_default_vae_encode_params(self):
                return qfe.QFVaeEncodeParams(struct_size=ctypes.sizeof(qfe.QFVaeEncodeParams))

            def qf_default_vae_decode_params(self):
                return qfe.QFVaeDecodeParams(struct_size=ctypes.sizeof(qfe.QFVaeDecodeParams))

            def qf_default_vae_decode_cond_params(self):
                return vabi.QFVaeDecodeCondParams(struct_size=ctypes.sizeof(vabi.QFVaeDecodeCondParams))

            def qf_vae_create(self, _p, out_ptr) -> int:
                seq["vae"] += 1
                tok = seq["vae"]
                live_vaes.add(tok)
                events.append(("vae_create", tok))
                out_ptr._obj.value = tok
                return 0

            def qf_vae_destroy(self, ptr) -> None:
                tok = int(getattr(ptr, "value", ptr) or 0)
                live_vaes.discard(tok)
                events.append(("vae_destroy", tok))

            def qf_vae_resident_vram_bytes(self, ptr, out_u64) -> int:
                tok = int(getattr(ptr, "value", ptr) or 0)
                out_u64._obj.value = (512 << 20) if tok in live_vaes else 0
                return 0

            def qf_vae_unload_vram(self, _ptr, req, out_freed) -> int:
                events.append(("vae_unload_vram", int(req)))
                out_freed._obj.value = 0
                return 0

            def qf_vae_encode(self, vae_ptr, _ep) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_encode", tok))
                if cb_vae_encode:
                    cb_vae_encode[0]()
                return 0

            def qf_vae_decode(self, vae_ptr, _dp) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_decode", tok))
                return 0

            def qf_vae_decode_cond(self, vae_ptr, _dp) -> int:
                tok = int(getattr(vae_ptr, "value", vae_ptr) or 0)
                if tok not in live_vaes:
                    return 1
                events.append(("vae_decode_cond", tok))
                if cb_vae_decode_cond:
                    cb_vae_decode_cond[0]()
                return 0

        lib = _R3Lib()

        # 1) [P0] PSSR: concurrent 3-way unload inside qf_vae_encode destroys idle xfm, then DiT reopens new xfm cleanly!
        fp_pssr = SimpleNamespace(
            get_full_path=lambda _f, n: {"r3_pssr_base.safetensors": pssr_base_p, "r3_vae.safetensors": vae_p}.get(n),
            get_folder_paths=lambda _f: [str(tmp_path)],
            get_filename_list=lambda _f: ["r3_pssr_base.safetensors", "r3_vae.safetensors"],
        )
        (pssr_bundle,) = pssr_mod.QuantFuncPSSRLoader().load(
            base_model="r3_pssr_base.safetensors",
            draft_model="none",
            vae_name="r3_vae.safetensors",
            empty_context_file="none",
            _folder_paths=fp_pssr,
            _lib=lib,
        )
        try:
            pre_xfm_tok = int(pssr_bundle["_xfm_ctx"].xfm.value)
            events.clear()

            def _unload_during_pssr_vae_encode() -> None:
                unode.sweep_untracked_native_for_unload_all()
                unode.unload_quantfunc_vram(mode="release_all", target="all")
                unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=pssr_bundle)
                assert not any(e[0] == "vae_destroy" for e in events), f"active VAE destroyed: {events}"
                assert ("xfm_destroy", pre_xfm_tok) in events, f"expected idle xfm retired during encode: {events}"

            cb_vae_encode.append(_unload_during_pssr_vae_encode)
            try:
                out_pssr = pssr_mod._execute_native_pssr_pipeline(
                    lib,
                    pssr_pipe=pssr_bundle,
                    rgb=torch.zeros((1, 16, 16, 3), dtype=torch.float32),
                    out_h=16,
                    out_w=16,
                    tile_size=0,
                    tile_overlap=0,
                    windows=({"start": 0, "count": 1, "skip_leading": 0},),
                    nominal_times=(1000,),
                    color_match="none",
                    detail_restore=0.0,
                    static_stabilize=0.0,
                    conditioning=None,
                    torch_mod=torch,
                )
            finally:
                cb_vae_encode.clear()
            assert tuple(out_pssr.shape) == (1, 16, 16, 3)
            new_xfm_tok = int(pssr_bundle["_xfm_ctx"].xfm.value)
            assert new_xfm_tok != pre_xfm_tok
            assert ("xfm_session_begin", new_xfm_tok) in events
            assert not any(e == ("xfm_session_begin", pre_xfm_tok) for e in events)
        finally:
            pssr_bundle["_xfm_ctx"].xfm = None
            pssr_bundle["_vae_ctx"].vae = None
            qfe._drain_deferred_raw_c_destroys()

        # 2) [P0] FlashVSR & RelayVSR qf_vae_decode_cond active native call protection
        for arch_name in ("flashvsr", "relayvsr"):
            events.clear()
            raw_v = qfe.QFVaeEngineHandle(lib, ctypes.c_void_p(0xA500 if arch_name == "flashvsr" else 0xA600), device_id=0)
            tok_v = int(raw_v.vae.value)
            live_vaes.add(tok_v)
            lazy_v = vsr_exec.QFLazyVsrVaeHandle(
                raw_v,
                factory=lambda: raw_v,
                lib=lib,
                device_id=0,
                arch=arch_name,
            )
            seen_active: list[int] = []

            def _mid_decode_cond() -> None:
                seen_active.append(int(raw_v._active_native_calls))
                unode.sweep_untracked_native_for_unload_all()
                unode.unload_quantfunc_vram(mode="release_all", target="all")
                unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val={"_vae_ctx": lazy_v})

            cb_vae_decode_cond.append(_mid_decode_cond)
            try:
                vsr_exec._decode_vsr_latent(
                    lib,
                    arch=arch_name,
                    vae_arch="tcdecoder",
                    vae_ctx=lazy_v,
                    velocity_buf=torch.zeros((1, 16, 1, 2, 2), dtype=torch.float32),
                    out_rgb=torch.zeros((1, 1, 16, 16, 3), dtype=torch.float32),
                    dec_cond=torch.zeros((1, 1, 16, 16, 3), dtype=torch.float32),
                    c_lat=16,
                    t_lat=1,
                    h_lat=2,
                    w_lat=2,
                    qf_dtype=qfe.QF_DTYPE_FP32,
                    tile_index=0,
                    detail=0.5,
                    reset_cache=True,
                    dec_bytes=b"",
                    vae_tile_size=0,
                    vae_overlap=0,
                    spatial_scale=8,
                    step_device=torch.device("cpu"),
                    torch_mod=torch,
                )
            finally:
                cb_vae_decode_cond.clear()
                lazy_v.vae = None
                qfe._drain_deferred_raw_c_destroys()
            assert seen_active == [1], f"{arch_name}: expected _active_native_calls == 1, got {seen_active}"
            assert not any(e[0] == "vae_destroy" for e in events), f"{arch_name}: destroyed mid decode_cond: {events}"
            assert not any(e[0] == "vae_unload_vram" for e in events), f"{arch_name}: D2H mid decode_cond: {events}"
            assert raw_v._active_native_calls == 0

        # 3) [P1] Open-H3-Regenerate qf_xfm_session_begin..end active session guard
        events.clear()
        raw_h3 = qfe.QFEngineHandle(lib, ctypes.c_void_p(0x9800))
        raw_h3.device_id = 0
        live_xfms.add(0x9800)
        fake_h3_model = SimpleNamespace(model=SimpleNamespace(_qf=raw_h3))
        seen_h3_active: list[tuple[int, Any]] = []

        def _mid_openh3_step(sess_tok: int) -> None:
            seen_h3_active.append((int(raw_h3._active_native_calls), raw_h3.current_session))
            unode.sweep_untracked_native_for_unload_all()
            unode.unload_quantfunc_vram(mode="release_all", target="all")
            unode.unload_quantfunc_vram(mode="release_all", target="connected_only", any_val=fake_h3_model)

        cb_xfm_step.append(_mid_openh3_step)
        try:
            out_h3 = ohr._execute_native_openh3_regenerate(
                lib,
                xfm_ptr=raw_h3.xfm,
                model=fake_h3_model,
                vid_lat=torch.zeros((1, 24, 1, 8, 8), dtype=torch.float32),
                aud_lat=None,
                positive=None,
                geom={"lat_h": 8, "lat_w": 8, "pad_h": 0, "pad_w": 0, "full_ph": 4, "full_pw": 4},
                sigmas=[1.0, 0.0],
                upscale_path=None,
                upscale_method="latent",
                sharpness=1,
                sharp_path=None,
                curve_path=None,
                sharp_strength=0.0,
                tile_mode="full",
                latent_tile_size=128,
                latent_tile_overlap=16,
                video_cond_noise_aug=0.0,
                hyperflow_endpoint_mode="x0",
                freeze_clean_audio=False,
                primary_device=0,
                set_roi_fn=lambda _r: None,
                torch_mod=torch,
            )
        finally:
            cb_xfm_step.clear()
            raw_h3.xfm = None
            qfe._drain_deferred_raw_c_destroys()
        assert tuple(out_h3.shape) == (1, 24, 1, 8, 8)
        assert len(seen_h3_active) == 1
        assert seen_h3_active[0][0] >= 1 and seen_h3_active[0][1] == 0x9800 + 0x30000
        assert not any(e[0] == "xfm_destroy" for e in events), f"OpenH3 xfm destroyed mid-session: {events}"
        assert not any(e[0] == "xfm_unload_vram" for e in events), f"OpenH3 xfm D2H mid-session: {events}"
        assert raw_h3.current_session is None
        assert raw_h3._active_native_calls == 0
