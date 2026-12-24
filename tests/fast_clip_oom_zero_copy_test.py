#!/usr/bin/env python3
"""Unit and mutation tests for FastCLIP holder 0-OOM zero-copy ownership transfer & elastic materialization."""
from __future__ import annotations

import ctypes
import inspect
import json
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

import qf_capi  # noqa: E402
from qf_internal.clip import holder as qf_holder  # noqa: E402


class _FakeOOM(RuntimeError):
    """Structured OOM matching qf_engine.is_oom_exception (QF_ERR_OOM)."""

    def __init__(self, msg: str = "CUDA out of memory") -> None:
        super().__init__(msg)
        self.qf_status = qf_capi.QF_ERR_OOM


class _FakeClipLib:
    def __init__(
        self,
        *,
        effective_seq_len: int | None = None,
        fill_fn=None,
        unload_error: Exception | None = None,
    ) -> None:
        self.effective_seq_len = effective_seq_len
        self.fill_fn = fill_fn
        self.unload_error = unload_error
        self.unload_calls: int = 0
        self.encode_ptrs: list[tuple[int, int]] = []
        self.resident: int = 4_000_000_000

    def qf_last_error(self) -> bytes:
        return b""

    def qf_clip_destroy(self, _h) -> None:
        pass

    def qf_clip_unload_vram(self, _h, out_freed) -> int:
        self.unload_calls += 1
        if self.unload_error is not None:
            raise self.unload_error
        out_freed._obj.value = self.resident
        self.resident = 0
        return qf_capi.QF_OK

    def qf_clip_encode(self, _h, ep_ptr) -> int:
        ep = ep_ptr._obj
        self.encode_ptrs.append((int(ep.out_hidden_dev), int(ep.out_pooled_dev or 0)))
        if self.fill_fn is not None:
            self.fill_fn(ep)
        return qf_capi.QF_OK

    def qf_clip_get_stats(self, _h, buf, buf_cap, out_len) -> int:
        if self.effective_seq_len is None:
            return qf_capi.QF_ERR_UNSUPPORTED
        payload = json.dumps({"effective_seq_len": int(self.effective_seq_len)}).encode("utf-8") + b"\x00"
        n = min(len(payload), int(buf_cap.value))
        ctypes.memmove(buf, payload, n)
        out_len._obj.value = n
        return qf_capi.QF_OK


def _make_holder(lib: _FakeClipLib, *, hidden: int = 8, num_layers: int = 2, act_dtype: int = qf_capi.QF_DTYPE_BF16):
    info = qf_capi.QFClipInfo()
    info.struct_size = ctypes.sizeof(qf_capi.QFClipInfo)
    info.arch = qf_capi.QF_CLIP_ARCH_GEMMA4
    info.hidden_size = hidden
    info.num_layers = num_layers
    info.act_dtype = act_dtype
    info.estimated_weight_bytes = 4_000_000_000
    h = qf_holder._FastClipHandleHolder(
        lib=lib,
        clip_handle=0xCAFE0001,
        info=info,
        device_id=0,
        unload_after_encode=False,
    )
    post_calls = [0]
    h._post_unload_cb = lambda: post_calls.__setitem__(0, post_calls[0] + 1)
    return h, post_calls


def _make_torch_proxy(*, empty_side_effect=None, zeros_side_effect=None):
    empty_cache_calls = [0]
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1),
        OutOfMemoryError=getattr(torch.cuda, "OutOfMemoryError", _FakeOOM),
    )

    def _empty(*args, **kwargs):
        if empty_side_effect is not None:
            res = empty_side_effect(*args, **kwargs)
            if res is not None:
                return res
        return torch.empty(*args, **kwargs)

    def _zeros(*args, **kwargs):
        if zeros_side_effect is not None:
            res = zeros_side_effect(*args, **kwargs)
            if res is not None:
                return res
        return torch.zeros(*args, **kwargs)

    proxy = types.SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        float16=torch.float16,
        int32=torch.int32,
        uint8=torch.uint8,
        device=torch.device,
        empty=_empty,
        zeros=_zeros,
        cuda=cuda_ns,
        inference_mode=torch.inference_mode,
        no_grad=torch.no_grad,
        is_inference_mode_enabled=torch.is_inference_mode_enabled,
        Tensor=torch.Tensor,
        _empty_cache_calls=empty_cache_calls,
    )
    return proxy


def _compile_mutated_method(cls, method_name: str, transform):
    fn = inspect.unwrap(getattr(cls, method_name))
    src = inspect.getsource(fn)
    dedented = "\n".join(line[4:] if line.startswith("    ") else line for line in src.splitlines())
    mutated = transform(dedented)
    assert mutated != dedented, f"mutation had no effect on {method_name}"
    ns = dict(fn.__globals__)
    exec(compile(mutated, f"<mutant:{method_name}>", "exec"), ns)  # noqa: S102
    return ns[method_name]


class FastClipOomZeroCopyTests(unittest.TestCase):
    def test_zero_copy_transfer_same_dtype_full_len_no_clone_no_alias(self) -> None:
        fill_val = [1.0]

        def _fill(ep):
            h_buf = torch.full((int(ep.out_hidden_bytes) // 2,), fill_val[0], dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(h_buf.data_ptr()), int(ep.out_hidden_bytes))
            p_buf = torch.full((int(ep.out_pooled_bytes) // 2,), fill_val[0] + 2.0, dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_pooled_dev), int(p_buf.data_ptr()), int(ep.out_pooled_bytes))

        lib = _FakeClipLib(fill_fn=_fill)
        holder, post_calls = _make_holder(lib)
        ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.int32)
        proxy = _make_torch_proxy()

        with mock.patch.object(torch.Tensor, "clone", side_effect=AssertionError("unexpected .clone()")):
            out1, _, pool1 = holder.encode(
                input_ids_host=ids, return_pooled=True, out_dtype=torch.bfloat16, torch_mod=proxy
            )
            self.assertEqual(int(out1.data_ptr()), lib.encode_ptrs[0][0])
            self.assertEqual(int(pool1.data_ptr()), lib.encode_ptrs[0][1])
            self.assertIsNone(holder._scratch_out_buf)
            self.assertIsNone(holder._scratch_out_key)
            self.assertIsNone(holder._scratch_pooled_buf)
            self.assertIsNone(holder._scratch_pooled_key)
            self.assertEqual(lib.unload_calls, 0)
            self.assertEqual(post_calls[0], 0)

            out1.zero_()
            pool1.zero_()
            fill_val[0] = 5.0
            out2, _, pool2 = holder.encode(
                input_ids_host=ids, return_pooled=True, out_dtype=torch.bfloat16, torch_mod=proxy
            )
            self.assertEqual(int(out2.data_ptr()), lib.encode_ptrs[1][0])
            self.assertNotEqual(lib.encode_ptrs[0][0], lib.encode_ptrs[1][0])
            self.assertNotEqual(lib.encode_ptrs[0][1], lib.encode_ptrs[1][1])
            self.assertEqual(float(out1.abs().max().item()), 0.0)
            self.assertEqual(float(pool1.abs().max().item()), 0.0)
            self.assertAlmostEqual(float(out2.mean().item()), 5.0, places=2)
            self.assertAlmostEqual(float(pool2.mean().item()), 7.0, places=2)

    def test_pre_encode_scratch_empty_oom_unloads_and_retries_once(self) -> None:
        lib = _FakeClipLib()
        holder, post_calls = _make_holder(lib)
        attempts = [0]

        def _empty_oom_once(*args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise _FakeOOM("scratch OOM")
            return torch.empty(*args, **kwargs)

        proxy = _make_torch_proxy(empty_side_effect=_empty_oom_once)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        out, _, pooled = holder.encode(
            input_ids_host=ids, return_pooled=True, out_dtype=torch.bfloat16, torch_mod=proxy
        )
        self.assertEqual(attempts[0], 3)  # out fail -> out retry -> pooled ok
        self.assertEqual(lib.unload_calls, 1)
        self.assertEqual(post_calls[0], 1)
        self.assertEqual(proxy._empty_cache_calls[0], 1)
        self.assertEqual(tuple(out.shape), (1, 3, 8))
        self.assertEqual(tuple(pooled.shape), (1, 8))

    def test_post_encode_truncated_slice_tier1_oom_retries_bitwise_exact(self) -> None:
        s_eff, seq_len, hidden = 2, 4, 8
        expected_vals = torch.arange(s_eff * hidden, dtype=torch.bfloat16).reshape(1, s_eff, hidden)

        def _fill(ep):
            flat = expected_vals.reshape(-1)
            ctypes.memmove(int(ep.out_hidden_dev), int(flat.data_ptr()), int(flat.numel() * 2))

        lib = _FakeClipLib(effective_seq_len=s_eff, fill_fn=_fill)
        holder, post_calls = _make_holder(lib, hidden=hidden)
        z_calls = [0]

        def _zeros_oom_once(*args, **kwargs):
            z_calls[0] += 1
            if z_calls[0] == 1:
                raise _FakeOOM("materialize Tier-0 OOM")
            return torch.zeros(*args, **kwargs)

        proxy = _make_torch_proxy(zeros_side_effect=_zeros_oom_once)
        ids = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)

        out, _, _ = holder.encode(
            input_ids_host=ids,
            attention_mask_host=mask,
            truncate_right_pad=True,
            out_dtype=torch.float32,
            torch_mod=proxy,
        )
        self.assertEqual(z_calls[0], 2)
        self.assertEqual(lib.unload_calls, 1)
        self.assertEqual(post_calls[0], 1)
        self.assertEqual(proxy._empty_cache_calls[0], 1)
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (1, seq_len, hidden))
        self.assertTrue(torch.equal(out[:, :s_eff, :], expected_vals.to(torch.float32)))
        self.assertEqual(float(out[:, s_eff:, :].abs().max().item()), 0.0)

    def test_post_encode_tier2_cpu_staging_releases_src_and_handles_final_gpu_oom(self) -> None:
        s_eff, seq_len, hidden = 2, 4, 8
        expected_vals = torch.arange(s_eff * hidden, dtype=torch.bfloat16).reshape(1, s_eff, hidden)

        def _fill(ep):
            flat = expected_vals.reshape(-1)
            ctypes.memmove(int(ep.out_hidden_dev), int(flat.data_ptr()), int(flat.numel() * 2))

        lib = _FakeClipLib(effective_seq_len=s_eff, fill_fn=_fill)
        holder, post_calls = _make_holder(lib, hidden=hidden)
        seen_src_ref: list[weakref.ReferenceType[torch.Tensor]] = []
        cpu_staged = [False]
        moved_back = [0]
        src_alive_on_final_move = [None]
        orig_build = holder._build_clip_output_tensor

        def _spy_build(src_buf, **kw):
            if not seen_src_ref:
                seen_src_ref.append(weakref.ref(src_buf))
            if kw.get("target_dev") == "cpu":
                cpu_staged[0] = True
            return orig_build(src_buf, **kw)

        z_calls = [0]

        def _zeros_fail_gpu(*args, **kwargs):
            if kwargs.get("device") != "cpu":
                z_calls[0] += 1
                raise _FakeOOM("persistent GPU OOM")
            return torch.zeros(*args, **kwargs)

        proxy = _make_torch_proxy(zeros_side_effect=_zeros_fail_gpu)
        ids = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)

        # (a) Persistent GPU OOM across Tier-0/Tier-1/move-back -> Tier-2 stages on CPU, frees src_buf, returns CPU tensor
        orig_to = torch.Tensor.to

        def _to_fail_final_move(self_t, *args, **kwargs):
            if cpu_staged[0] and kwargs.get("device") is not None and "dtype" not in kwargs:
                moved_back[0] += 1
                src_alive_on_final_move[0] = seen_src_ref[0]() is not None
                raise _FakeOOM("final move back OOM")
            return orig_to(self_t, *args, **kwargs)

        holder._build_clip_output_tensor = _spy_build
        try:
            with mock.patch.object(torch.Tensor, "to", new=_to_fail_final_move):
                out, _, _ = holder.encode(
                    input_ids_host=ids,
                    attention_mask_host=mask,
                    truncate_right_pad=True,
                    out_dtype=torch.float32,
                    torch_mod=proxy,
                )
        finally:
            holder._build_clip_output_tensor = orig_build

        self.assertEqual(z_calls[0], 2)
        self.assertEqual(moved_back[0], 1)
        self.assertFalse(src_alive_on_final_move[0])
        self.assertEqual(lib.unload_calls, 1)
        self.assertEqual(post_calls[0], 1)
        self.assertEqual(proxy._empty_cache_calls[0], 2)  # Tier-1 + Tier-2
        self.assertIsNone(holder._scratch_out_buf)
        # src_buf was genuinely freed before empty_cache / return (no dangling holder frame reference)
        self.assertIsNone(seen_src_ref[0]())
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(tuple(out.shape), (1, seq_len, hidden))
        self.assertTrue(torch.equal(out[:, :s_eff, :], expected_vals.to(torch.float32)))
        self.assertEqual(float(out[:, s_eff:, :].abs().max().item()), 0.0)

        # (b) When final CPU->run_dev move succeeds after releasing src_buf, returns result cleanly
        lib2 = _FakeClipLib(effective_seq_len=s_eff, fill_fn=_fill)
        holder2, _ = _make_holder(lib2, hidden=hidden)
        z2_calls = [0]
        src_alive_on_move_back = [None]
        seen2: list[weakref.ReferenceType[torch.Tensor]] = []
        orig_build2 = holder2._build_clip_output_tensor

        def _spy_build2(src_buf, **kw):
            if not seen2:
                seen2.append(weakref.ref(src_buf))
            return orig_build2(src_buf, **kw)

        def _zeros_fail_first_two(*args, **kwargs):
            if kwargs.get("device") != "cpu":
                z2_calls[0] += 1
                raise _FakeOOM("GPU OOM until src freed")
            return torch.zeros(*args, **kwargs)

        def _empty_check_released(*_args, **_kwargs):
            if seen2 and z2_calls[0] >= 2:
                src_alive_on_move_back[0] = seen2[0]() is not None

        proxy2 = _make_torch_proxy(zeros_side_effect=_zeros_fail_first_two)
        orig_ec = proxy2.cuda.empty_cache
        proxy2.cuda.empty_cache = lambda: (_empty_check_released(), orig_ec())

        holder2._build_clip_output_tensor = _spy_build2
        try:
            out2, _, _ = holder2.encode(
                input_ids_host=ids,
                attention_mask_host=mask,
                truncate_right_pad=True,
                out_dtype=torch.float32,
                torch_mod=proxy2,
            )
        finally:
            holder2._build_clip_output_tensor = orig_build2
        self.assertFalse(src_alive_on_move_back[0])
        self.assertTrue(torch.equal(out2[:, :s_eff, :], expected_vals.to(torch.float32)))

    def test_want_stack_tier2_uses_res_out_ndim_and_all_pad_zero_copy(self) -> None:
        hidden, num_layers = 8, 2
        lib = _FakeClipLib()
        holder, post_calls = _make_holder(lib, hidden=hidden, num_layers=num_layers)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        mask_all_zero = torch.tensor([[0, 0, 0]], dtype=torch.int32)

        # all_pad + same dtype -> zero_ in place and ownership transfer (no .zeros alloc)
        def _forbid_zeros(*_a, **_kw):
            raise AssertionError("all_pad same-dtype should reuse out_buf via zero_()")

        proxy_no_z = _make_torch_proxy(zeros_side_effect=_forbid_zeros)
        last, stack, _ = holder.encode(
            input_ids_host=ids,
            attention_mask_host=mask_all_zero,
            intermediate_output="all",
            truncate_right_pad=True,
            out_dtype=torch.bfloat16,
            torch_mod=proxy_no_z,
        )
        self.assertEqual(stack.ndim, 4)
        self.assertEqual(last.ndim, 3)
        self.assertEqual(float(stack.abs().max().item()), 0.0)
        self.assertIsNone(holder._scratch_out_buf)

        # want_stack with dtype conversion hitting Tier-0 & Tier-1 OOM -> Tier-2 succeeds using res_out.ndim
        to_fail_calls = [0]
        orig_to = torch.Tensor.to

        def _to_fail_gpu_cast(self_t, *args, **kwargs):
            if kwargs.get("dtype") == torch.float32 and kwargs.get("device") != "cpu":
                to_fail_calls[0] += 1
                raise _FakeOOM("stack cast OOM")
            return orig_to(self_t, *args, **kwargs)

        proxy_t2 = _make_torch_proxy()
        with mock.patch.object(torch.Tensor, "to", new=_to_fail_gpu_cast):
            last2, stack2, _ = holder.encode(
                input_ids_host=ids,
                intermediate_output="all",
                out_dtype=torch.float32,
                torch_mod=proxy_t2,
            )
        self.assertEqual(to_fail_calls[0], 2)
        self.assertEqual(lib.unload_calls, 1)
        self.assertEqual(post_calls[0], 1)
        self.assertEqual(proxy_t2._empty_cache_calls[0], 2)
        self.assertEqual(tuple(stack2.shape), (1, num_layers + 1, 3, hidden))
        self.assertEqual(tuple(last2.shape), (1, 3, hidden))
        self.assertEqual(stack2.dtype, torch.float32)

    def test_non_oom_exceptions_fail_closed_never_swallowed(self) -> None:
        lib = _FakeClipLib()
        holder, post_calls = _make_holder(lib)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)

        # Pre-encode non-OOM error
        proxy_pre = _make_torch_proxy(empty_side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-pre")))
        with self.assertRaisesRegex(RuntimeError, "boom-pre"):
            holder.encode(input_ids_host=ids, out_dtype=torch.bfloat16, torch_mod=proxy_pre)
        self.assertEqual(lib.unload_calls, 0)
        self.assertEqual(post_calls[0], 0)

        # Post-encode non-OOM error during all_pad dtype conversion
        mask_zero = torch.tensor([[0, 0, 0]], dtype=torch.int32)
        proxy_post = _make_torch_proxy(zeros_side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("boom-post")))
        with self.assertRaisesRegex(ValueError, "boom-post"):
            holder.encode(
                input_ids_host=ids,
                attention_mask_host=mask_zero,
                truncate_right_pad=True,
                out_dtype=torch.float32,
                torch_mod=proxy_post,
            )
        self.assertEqual(lib.unload_calls, 0)
        self.assertEqual(post_calls[0], 0)

    def test_inference_mode_all_pad_prefilled_and_zero_copy_writable(self) -> None:
        def _fill_nonzero(ep):
            vals = torch.full((int(ep.out_hidden_bytes) // 2,), 3.0, dtype=torch.bfloat16)
            ctypes.memmove(int(ep.out_hidden_dev), int(vals.data_ptr()), int(ep.out_hidden_bytes))

        lib = _FakeClipLib(fill_fn=_fill_nonzero)
        holder, _ = _make_holder(lib, hidden=8, num_layers=2)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        mask_all_zero = torch.tensor([[0, 0, 0]], dtype=torch.int32)
        proxy = _make_torch_proxy()

        with torch.inference_mode():
            # Same-dtype full-length zero-copy transfer inside ComfyUI inference_mode
            out_zc, _, _ = holder.encode(
                input_ids_host=ids,
                out_dtype=torch.bfloat16,
                torch_mod=proxy,
            )
            # all_pad=True with pre-filled 3.0 MUST zero in-place (hard-kills missing zero_())
            last_pad, stack_pad, _ = holder.encode(
                input_ids_host=ids,
                attention_mask_host=mask_all_zero,
                intermediate_output="all",
                truncate_right_pad=True,
                out_dtype=torch.bfloat16,
                torch_mod=proxy,
            )

        # Outside inference_mode: tensors allocated via _non_inference_ctx remain writable
        self.assertEqual(float(out_zc.mean().item()), 3.0)
        out_zc.zero_()
        self.assertEqual(float(out_zc.abs().max().item()), 0.0)
        self.assertEqual(float(stack_pad.abs().max().item()), 0.0)
        self.assertEqual(float(last_pad.abs().max().item()), 0.0)
        self.assertIsNone(holder._scratch_out_buf)

    def test_return_pooled_tier1_preserves_scratch_tier2_cpu_device_and_dev_mismatch(self) -> None:
        s_eff, seq_len, hidden = 2, 4, 8
        expected_vals = torch.arange(s_eff * hidden, dtype=torch.bfloat16).reshape(1, s_eff, hidden)
        expected_pool = torch.full((1, hidden), 2.5, dtype=torch.bfloat16)

        def _fill(ep):
            flat = expected_vals.reshape(-1)
            ctypes.memmove(int(ep.out_hidden_dev), int(flat.data_ptr()), int(flat.numel() * 2))
            if ep.out_pooled_dev:
                ctypes.memmove(
                    int(ep.out_pooled_dev), int(expected_pool.data_ptr()), int(expected_pool.numel() * 2)
                )

        # (a) Tier-1 OOM with return_pooled=True & clear_scratch=False preserves both scratch buffers
        lib1 = _FakeClipLib(effective_seq_len=s_eff, fill_fn=_fill)
        holder1, post1 = _make_holder(lib1, hidden=hidden)
        z1_calls = [0]

        def _zeros_oom_once(*args, **kwargs):
            z1_calls[0] += 1
            if z1_calls[0] == 1:
                raise _FakeOOM("tier1 pooled OOM")
            return torch.zeros(*args, **kwargs)

        proxy1 = _make_torch_proxy(zeros_side_effect=_zeros_oom_once)
        ids = torch.tensor([[1, 2, 0, 0]], dtype=torch.int32)
        mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.int32)
        out1, _, pool1 = holder1.encode(
            input_ids_host=ids,
            attention_mask_host=mask,
            truncate_right_pad=True,
            return_pooled=True,
            out_dtype=torch.float32,
            torch_mod=proxy1,
        )
        self.assertEqual(lib1.unload_calls, 1)
        self.assertEqual(post1[0], 1)
        self.assertIsNotNone(holder1._scratch_out_buf)
        self.assertIsNotNone(holder1._scratch_pooled_buf)
        self.assertTrue(torch.equal(out1[:, :s_eff, :], expected_vals.to(torch.float32)))
        self.assertTrue(torch.equal(pool1, expected_pool.to(torch.float32)))

        # (b) Tier-2 fallback returning res_out on CPU forces pooled_dev to CPU (no mixed CUDA/CPU tuple)
        lib2 = _FakeClipLib(effective_seq_len=s_eff, fill_fn=_fill)
        holder2, _ = _make_holder(lib2, hidden=hidden)
        seen_pooled_run_dev: list[object] = []
        orig_mat = holder2._materialize_clip_output
        cpu_staged = [False]
        orig_build = holder2._build_clip_output_tensor

        def _spy_build(src_buf, **kw):
            if kw.get("target_dev") == "cpu":
                cpu_staged[0] = True
            return orig_build(src_buf, **kw)

        def _spy_mat(src_ref, **kw):
            if kw.get("scratch_attr") == "_scratch_pooled_buf":
                seen_pooled_run_dev.append(kw.get("run_dev"))
            return orig_mat(src_ref, **kw)

        def _zeros_fail_gpu(*args, **kwargs):
            if kwargs.get("device") != "cpu":
                raise _FakeOOM("persistent gpu oom")
            return torch.zeros(*args, **kwargs)

        orig_to = torch.Tensor.to

        def _to_fail_final(self_t, *args, **kwargs):
            if cpu_staged[0] and kwargs.get("device") is not None and "dtype" not in kwargs:
                raise _FakeOOM("move back oom")
            return orig_to(self_t, *args, **kwargs)

        proxy2 = _make_torch_proxy(zeros_side_effect=_zeros_fail_gpu)
        holder2._build_clip_output_tensor = _spy_build
        holder2._materialize_clip_output = _spy_mat
        try:
            with mock.patch.object(torch.Tensor, "to", new=_to_fail_final):
                out2, _, pool2 = holder2.encode(
                    input_ids_host=ids,
                    attention_mask_host=mask,
                    truncate_right_pad=True,
                    return_pooled=True,
                    out_dtype=torch.float32,
                    torch_mod=proxy2,
                )
        finally:
            holder2._build_clip_output_tensor = orig_build
            holder2._materialize_clip_output = orig_mat

        self.assertEqual(tuple(out2.shape), (1, seq_len, hidden))
        self.assertEqual(out2.device.type, "cpu")
        self.assertEqual(pool2.device.type, "cpu")
        self.assertEqual(len(seen_pooled_run_dev), 1)
        self.assertEqual(getattr(seen_pooled_run_dev[0], "type", None), "cpu")

        # (c) Direct _materialize_clip_output with mismatched device skips zero-copy reuse
        lib3 = _FakeClipLib()
        holder3, _ = _make_holder(lib3, hidden=hidden)
        cpu_buf = torch.ones((1, 3, hidden), dtype=torch.bfloat16)
        holder3._scratch_out_buf = cpu_buf
        build_called = [0]
        orig_build3 = holder3._build_clip_output_tensor

        def _spy_build3(src_buf, **kw):
            build_called[0] += 1
            self.assertEqual(kw.get("target_dev"), "cuda:0")
            return torch.full_like(src_buf, 9.0)

        holder3._build_clip_output_tensor = _spy_build3
        try:
            res_mm = holder3._materialize_clip_output(
                [cpu_buf],
                scratch_attr="_scratch_out_buf",
                scratch_key_attr="_scratch_out_key",
                out_shape=(1, 3, hidden),
                target_dt=torch.bfloat16,
                run_dev="cuda:0",
                all_pad=False,
                bsz=1,
                seq_len=3,
                s_eff=3,
                hidden_sz=hidden,
                torch_mod=_make_torch_proxy(),
            )
        finally:
            holder3._build_clip_output_tensor = orig_build3
        self.assertEqual(build_called[0], 1)
        self.assertEqual(float(res_mm.mean().item()), 9.0)
        self.assertIsNotNone(holder3._scratch_out_buf)

    def test_shape_change_releases_old_scratch_before_new_empty_alloc(self) -> None:
        lib = _FakeClipLib()
        holder, _ = _make_holder(lib, hidden=8, num_layers=2)
        proxy = _make_torch_proxy()

        ids_a = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        holder.encode(
            input_ids_host=ids_a,
            return_pooled=True,
            out_dtype=torch.float32,
            torch_mod=proxy,
        )
        old_out_ref = weakref.ref(holder._scratch_out_buf)
        old_pool_ref = weakref.ref(holder._scratch_pooled_buf)

        observed: list[tuple[tuple[int, ...], bool, bool, bool, bool]] = []

        def _spy_empty(shape, *args, **kwargs):
            observed.append((
                tuple(int(d) for d in shape),
                holder._scratch_out_buf is None,
                old_out_ref() is None,
                holder._scratch_pooled_buf is None,
                old_pool_ref() is None,
            ))
            return torch.empty(shape, *args, **kwargs)

        proxy_b = _make_torch_proxy(empty_side_effect=_spy_empty)
        ids_b = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
        holder.encode(
            input_ids_host=ids_b,
            return_pooled=True,
            out_dtype=torch.float32,
            torch_mod=proxy_b,
        )
        self.assertEqual(len(observed), 2)
        # First empty allocates new out_buf: old _scratch_out_buf already released and GC'd
        self.assertEqual(observed[0][0], (2, 4, 8))
        self.assertTrue(observed[0][1])
        self.assertTrue(observed[0][2])
        # Second empty allocates new pooled_buf: old _scratch_pooled_buf already released and GC'd
        self.assertEqual(observed[1][0], (2, 8))
        self.assertTrue(observed[1][3])
        self.assertTrue(observed[1][4])

    def test_want_single_tap_zero_copy_and_tier2_plus_final_move_non_oom_fail_closed(self) -> None:
        hidden, num_layers = 8, 2
        lib = _FakeClipLib()
        holder, post_calls = _make_holder(lib, hidden=hidden, num_layers=num_layers)
        ids = torch.tensor([[1, 2, 3]], dtype=torch.int32)

        # (a) want_single_tap (intermediate_output=-1) same-dtype zero-copy
        t1, t2, _ = holder.encode(
            input_ids_host=ids,
            intermediate_output=-1,
            out_dtype=torch.bfloat16,
            torch_mod=_make_torch_proxy(),
        )
        self.assertEqual(tuple(t1.shape), (1, 3, hidden))
        self.assertEqual(int(t1.data_ptr()), int(t2.data_ptr()))
        self.assertIsNone(holder._scratch_out_buf)

        # (b) want_single_tap heterogenous dtype Tier-2
        to_fail_calls = [0]
        orig_to = torch.Tensor.to

        def _to_fail_cast(self_t, *args, **kwargs):
            if kwargs.get("dtype") == torch.float32 and kwargs.get("device") != "cpu":
                to_fail_calls[0] += 1
                raise _FakeOOM("single tap cast oom")
            return orig_to(self_t, *args, **kwargs)

        proxy_t2 = _make_torch_proxy()
        with mock.patch.object(torch.Tensor, "to", new=_to_fail_cast):
            s1, s2, _ = holder.encode(
                input_ids_host=ids,
                intermediate_output=-1,
                out_dtype=torch.float32,
                torch_mod=proxy_t2,
            )
        self.assertEqual(to_fail_calls[0], 2)
        self.assertEqual(lib.unload_calls, 1)
        self.assertEqual(post_calls[0], 1)
        self.assertEqual(tuple(s1.shape), (1, 3, hidden))
        self.assertEqual(s1.dtype, torch.float32)
        self.assertEqual(int(s1.data_ptr()), int(s2.data_ptr()))

        # (c) Tier-2 cpu_out.to(run_dev) non-OOM exception fails closed (never swallowed)
        lib_err = _FakeClipLib()
        holder_err, _ = _make_holder(lib_err, hidden=hidden, num_layers=num_layers)
        cpu_built = [False]
        orig_build_err = holder_err._build_clip_output_tensor

        def _spy_build_err(src_buf, **kw):
            if kw.get("target_dev") == "cpu":
                cpu_built[0] = True
            return orig_build_err(src_buf, **kw)

        def _to_boom_final(self_t, *args, **kwargs):
            if kwargs.get("dtype") == torch.float32 and kwargs.get("device") != "cpu":
                raise _FakeOOM("cast oom to reach tier2")
            if cpu_built[0] and kwargs.get("device") is not None and "dtype" not in kwargs:
                raise RuntimeError("boom-final-move")
            return orig_to(self_t, *args, **kwargs)

        holder_err._build_clip_output_tensor = _spy_build_err
        try:
            with mock.patch.object(torch.Tensor, "to", new=_to_boom_final):
                with self.assertRaisesRegex(RuntimeError, "boom-final-move"):
                    holder_err.encode(
                        input_ids_host=ids,
                        out_dtype=torch.float32,
                        torch_mod=_make_torch_proxy(),
                    )
        finally:
            holder_err._build_clip_output_tensor = orig_build_err

    def test_downstream_headroom_step1_step2_and_noop_guards(self) -> None:
        out_bytes = 1000
        pooled_bytes = 200
        total_out = out_bytes + pooled_bytes
        min_free = total_out * qf_holder._DOWNSTREAM_CAT_HEADROOM_FACTOR

        def _fake_cuda_tensor(nbytes: int, dev_type: str = "cuda"):
            return types.SimpleNamespace(
                device=types.SimpleNamespace(type=dev_type),
                numel=lambda: nbytes // 2,
                element_size=lambda: 2,
            )

        def _make_mem_proxy(free_seq: list[int | Exception]):
            empty_cache_calls = [0]
            mem_calls = [0]

            def _mem_get_info(_dev):
                idx = min(mem_calls[0], len(free_seq) - 1)
                mem_calls[0] += 1
                val = free_seq[idx]
                if isinstance(val, Exception):
                    raise val
                return (val, 12 * 1024 * 1024 * 1024)

            cuda_ns = types.SimpleNamespace(
                mem_get_info=_mem_get_info,
                empty_cache=lambda: empty_cache_calls.__setitem__(0, empty_cache_calls[0] + 1),
            )
            return types.SimpleNamespace(
                cuda=cuda_ns,
                _empty_cache_calls=empty_cache_calls,
                _mem_calls=mem_calls,
            )

        # (a0) Positive Step 0 sufficient: clearing scratch + CUDA caching allocator recovers headroom (0 unload_vram!)
        lib0 = _FakeClipLib()
        holder0, post0 = _make_holder(lib0)
        holder0._scratch_out_buf = torch.ones((1, 2, 8), dtype=torch.bfloat16)
        proxy0 = _make_mem_proxy([min_free - 1, min_free])
        holder0._ensure_downstream_output_headroom(
            proxy0, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes)
        )
        self.assertEqual(lib0.unload_calls, 0)
        self.assertEqual(proxy0._empty_cache_calls[0], 1)
        self.assertEqual(post0[0], 0)
        self.assertIsNone(holder0._scratch_out_buf)

        # (a) Positive Step 1 sufficient: still low after Step 0 -> unload_vram(_defer_retire=True, _clear_scratch=True) + empty_cache, NO aux offload
        lib1 = _FakeClipLib()
        holder1, post1 = _make_holder(lib1)
        holder1._scratch_out_buf = torch.ones((1, 2, 8), dtype=torch.bfloat16)
        unload_kwargs: list[dict[str, object]] = []
        orig_unload1 = holder1.unload_vram

        def _spy_unload1(**kw):
            unload_kwargs.append(dict(kw))
            return orig_unload1(**kw)

        holder1.unload_vram = _spy_unload1
        proxy1 = _make_mem_proxy([min_free - 1, min_free - 1, min_free])
        holder1._ensure_downstream_output_headroom(
            proxy1, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes)
        )
        self.assertEqual(unload_kwargs, [{"_defer_retire": True, "_clear_scratch": True}])
        self.assertEqual(lib1.unload_calls, 1)
        self.assertEqual(proxy1._empty_cache_calls[0], 2)  # Step 0 + Step 1
        self.assertEqual(post1[0], 0)
        self.assertIsNone(holder1._scratch_out_buf)

        # (b) Positive Step 2 triggered: free stays < min_free after Step 0 & Step 1 -> calls _post_unload_cb + 3rd empty_cache
        lib2 = _FakeClipLib()
        holder2, post2 = _make_holder(lib2)
        proxy2 = _make_mem_proxy([min_free - 10, min_free - 10, min_free - 5])
        holder2._ensure_downstream_output_headroom(
            proxy2, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes)
        )
        self.assertEqual(lib2.unload_calls, 1)
        self.assertEqual(post2[0], 1)
        self.assertEqual(proxy2._empty_cache_calls[0], 3)  # Step 0 + Step 1 + Step 2

        # (c) Negative: ample VRAM (free >= 2 * out_bytes) -> zero unload_vram / empty_cache / post_cb
        lib3 = _FakeClipLib()
        holder3, post3 = _make_holder(lib3)
        proxy3 = _make_mem_proxy([min_free])
        holder3._ensure_downstream_output_headroom(
            proxy3, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes)
        )
        self.assertEqual(proxy3._mem_calls[0], 1)
        self.assertEqual(lib3.unload_calls, 0)
        self.assertEqual(post3[0], 0)
        self.assertEqual(proxy3._empty_cache_calls[0], 0)

        # (d) Negative: CPU output, unload_after_encode=True, zero bytes, mem_get_info error -> no-op
        lib4 = _FakeClipLib()
        holder4, post4 = _make_holder(lib4)
        proxy4 = _make_mem_proxy([0])
        holder4._ensure_downstream_output_headroom(proxy4, _fake_cuda_tensor(out_bytes, dev_type="cpu"), None)
        self.assertEqual(proxy4._mem_calls[0], 0)
        holder4.unload_after_encode = True
        holder4._ensure_downstream_output_headroom(proxy4, _fake_cuda_tensor(out_bytes), None)
        self.assertEqual(proxy4._mem_calls[0], 0)
        holder4.unload_after_encode = False
        holder4._ensure_downstream_output_headroom(proxy4, _fake_cuda_tensor(0), None)
        self.assertEqual(proxy4._mem_calls[0], 0)
        proxy_err = _make_mem_proxy([RuntimeError("nvml unavailable")])
        holder4._ensure_downstream_output_headroom(proxy_err, _fake_cuda_tensor(out_bytes), None)
        self.assertEqual(lib4.unload_calls, 0)
        self.assertEqual(post4[0], 0)
        self.assertEqual(proxy_err._empty_cache_calls[0], 0)

        # (e) Mutations M3, M4 & M5: skipping initial / Step-1 / Step-0 guards triggers unwanted work
        mut_m3 = _compile_mutated_method(
            qf_holder._FastClipHandleHolder,
            "_ensure_downstream_output_headroom",
            lambda s: s.replace("if free_bytes >= min_free:\n        return", "pass", 1),
        )
        lib_m3 = _FakeClipLib()
        holder_m3, _ = _make_holder(lib_m3)
        proxy_m3 = _make_mem_proxy([min_free * 4])
        mut_m3(holder_m3, proxy_m3, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes))
        self.assertEqual(proxy_m3._empty_cache_calls[0], 1)  # mutant wrongly flushes cache on ample VRAM!
        self.assertEqual(lib_m3.unload_calls, 0)  # Step 0 still saves weights from unloading

        mut_m4 = _compile_mutated_method(
            qf_holder._FastClipHandleHolder,
            "_ensure_downstream_output_headroom",
            lambda s: s.replace("if free_after is not None and free_after >= min_free:\n        return", "pass", 1),
        )
        lib_m4 = _FakeClipLib()
        holder_m4, post_m4 = _make_holder(lib_m4)
        proxy_m4 = _make_mem_proxy([min_free - 1, min_free - 1, min_free * 4])
        mut_m4(holder_m4, proxy_m4, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes))
        self.assertEqual(post_m4[0], 1)  # mutant wrongly offloaded aux even after Step 1 succeeded!

        mut_m5 = _compile_mutated_method(
            qf_holder._FastClipHandleHolder,
            "_ensure_downstream_output_headroom",
            lambda s: s.replace(
                "if free_after_cache is None or free_after_cache >= min_free:\n        return",
                "pass",
                1,
            ),
        )
        lib_m5 = _FakeClipLib()
        holder_m5, _ = _make_holder(lib_m5)
        proxy_m5 = _make_mem_proxy([min_free - 1, min_free * 4])
        mut_m5(holder_m5, proxy_m5, _fake_cuda_tensor(out_bytes), _fake_cuda_tensor(pooled_bytes))
        self.assertEqual(lib_m5.unload_calls, 1)  # mutant wrongly unloaded weights even after Step 0 succeeded!

    def test_mutations_fail_controls(self) -> None:
        # M1: Skipping ownership clear in zero-copy direct reuse leaks _scratch_out_buf (aliasing next encode!)
        mut_keep_scratch = _compile_mutated_method(
            qf_holder._FastClipHandleHolder,
            "_materialize_clip_output",
            lambda s: s.replace("setattr(self, scratch_attr, None)", "pass", 1),
        )
        lib = _FakeClipLib()
        holder, _ = _make_holder(lib)
        buf = torch.ones((1, 3, 8), dtype=torch.bfloat16)
        holder._scratch_out_buf = buf
        res = mut_keep_scratch(
            holder,
            [buf],
            scratch_attr="_scratch_out_buf",
            scratch_key_attr="_scratch_out_key",
            out_shape=(1, 3, 8),
            target_dt=torch.bfloat16,
            run_dev="cpu",
            all_pad=False,
            bsz=1,
            seq_len=3,
            s_eff=3,
            hidden_sz=8,
            torch_mod=_make_torch_proxy(),
        )
        self.assertIs(holder._scratch_out_buf, res)  # mutant leaves alias!

        # M2: Swallowing non-OOM exceptions in _alloc_scratch_buf_oom_safe turns fail-closed test RED
        mut_swallow = _compile_mutated_method(
            qf_holder._FastClipHandleHolder,
            "_alloc_scratch_buf_oom_safe",
            lambda s: s.replace("if not _qfe.is_oom_exception(exc):\n            raise", "pass", 1),
        )
        proxy_boom = _make_torch_proxy(
            empty_side_effect=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("not-oom"))
        )
        with self.assertRaisesRegex(RuntimeError, "not-oom"):
            mut_swallow(holder, proxy_boom, (1, 3, 8), torch.bfloat16, "cpu")
        self.assertEqual(lib.unload_calls, 1)  # mutant wrongly triggered unload on non-OOM!


if __name__ == "__main__":
    unittest.main(verbosity=2)
