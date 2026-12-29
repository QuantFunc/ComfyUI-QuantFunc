"""L2 model_patchers submodule `session_mixin`."""
from ..capi import abi_helpers as _cabi
import hashlib
import json
import math
import os
import struct
import time
import weakref
import torch
import comfy.conds
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.nested_tensor
import comfy.patcher_extension

from .. import _facade as _qf_fac_mp
from ..runtime_policy import _engine_facade as qfe
from ..introspection import safetensors_header as _qfh
qf_sol = _qf_fac_mp.import_root_module("qf_sol", __name__)
from . import batch_algebra as _qf_batch_alg
from ..runtime_policy import cache_registry as _qf_cache_reg
from ..runtime_policy import refine_wire as _qf_refine_wire
from ..runtime_policy import sampler_policy as _qf_sampler_policy

from . import cfg_parallel as _cp
from . import lazy_engine as _le

@qfe.console_safe_methods
class QFSessionModelMixin:
    """Shared session dials, VRAM ledger, and qf_xfm_step* dispatch across all 13 model families."""

    _step_cache = 0.0
    _block_cache = 0.0
    _cond_select_options = None
    _loader_refs_speedup = False
    _SUPPORTS_COND_SELECT = False
    _SUPPORTS_AUDIO_COND_SELECT = False
    _COND_SELECT_VIDEO_SCHEDULE = False
    _stage_last_sigma = None
    _SCRATCH_ATTRS = ("_out", "_out_video", "_out_audio")
    _ENGINE_IGNORED_COND_KEYS = ()
    _TAG = ""
    _REFUSED_HINT = ""
    _ENGINE_HAS_DEFAULT_REFINE = False
    _qf_supports_rank_local = True

    def _init_session_state(self, engine, *, arm_concat_channels=None):
        self.diffusion_model = _cp._QFStub()
        if arm_concat_channels is not None:
            self.diffusion_model.arm_concat_shape(int(arm_concat_channels))
        self._qf = engine
        self._num_steps = 0
        self._stage_last_sigma = None
        self._step_i = 0
        self._sess_denoise = 0
        self._ctx_key_assigner = _cp._CtxKeyAssigner()
        self._out = None
        self._qf_conds_done = False
        self._qf_conds_run_id = None
        self._qf_conds_noise_ref = None
        self._sched_cache_key = None
        self._sched_cache_vals = None
        self._sched_src_ref = None
        self._qf_rank_pin = None
        self._qf_target_device_id = None
        self._qf_parallel_cfg = None
        self._qf_refine_steps = None
        self._qf_refine_step_pct = None
        self._qf_refine_step_anchor = None
        self._qf_sess_t0 = None
        self._reset_run_cond_state()

    def set_parallel_config(self, parallel_config):
        """Attach normalized QF_PARALLEL_CONFIG dictionary (pure-wire socket or None)."""
        if parallel_config is None:
            self._qf_parallel_cfg = None
            return
        if not isinstance(parallel_config, dict):
            raise TypeError(f"parallel_config must be a dict or None, got {type(parallel_config).__name__}")
        self._qf_parallel_cfg = dict(parallel_config)

    def _parallel_devices(self):
        cfg = getattr(self, "_qf_parallel_cfg", None)
        if not isinstance(cfg, dict):
            return []
        devs = cfg.get("devices") or []
        return [int(d) for d in devs if isinstance(d, int) and not isinstance(d, bool)]

    def _parallel_strategy(self):
        cfg = getattr(self, "_qf_parallel_cfg", None)
        if not isinstance(cfg, dict):
            return ""
        return str(cfg.get("strategy") or "").strip().lower()

    @staticmethod
    def _resolve_batch_chunk_mapping(batch, transformer_options=None):
        return _qf_batch_alg.resolve_batch_chunk_mapping(batch, transformer_options)

    @staticmethod
    def _resolve_item_ctx_key(cuuids, item_index, b_lat, chunks):
        return _qf_batch_alg.resolve_item_ctx_key(cuuids, item_index, b_lat, chunks)

    def _can_cfg_parallel_b2(self, batch, sig_vals, *, symmetric=True, transformer_options=None):
        """True only for symmetric B=2 Auto/CfgParallel/HybridCfgSp on eligible even multi-GPU counts."""
        if batch != 2 or not symmetric:
            return False
        if transformer_options is not None:
            _, _, is_true_b2_cfg = self._resolve_batch_chunk_mapping(batch, transformer_options)
            if not is_true_b2_cfg:
                return False
        if self._parallel_strategy() not in ("auto", "cfg_parallel", "hybrid_cfg_sp"):
            return False
        devs = self._parallel_devices()
        world = len(devs)
        if world < 2 or (world % 2) != 0:
            return False
        return len(sig_vals) < 2 or abs(float(sig_vals[0]) - float(sig_vals[1])) <= 1e-6

    def _engine_supports_cfg_context_pairs(self):
        lib = getattr(getattr(self, "_qf", None), "lib", None)
        fn = getattr(qfe, "engine_supports_cfg_context_pairs", None)
        return bool(callable(fn) and fn(lib))

    def _cfg_pairs_supported_without_materialize(self):
        qf = getattr(self, "_qf", None)
        if qf is not None and isinstance(qf, _le.QFLazyEngine) and not qf.materialized:
            lib = getattr(qfe, "_LIB", None)
            if lib is not None:
                fn = getattr(qfe, "engine_supports_cfg_context_pairs", None)
                return bool(callable(fn) and fn(lib))
            world = len(self._parallel_devices())
            return (
                world >= 2
                and (world % 2) == 0
                and self._parallel_strategy() in ("auto", "cfg_parallel", "hybrid_cfg_sp")
            )
        return self._engine_supports_cfg_context_pairs()

    def _make_cfg_crossattn_cond(self, cross_attn):
        """Wrap c_crossattn for uneven-length CFG-parallel B=2 batching when eligible."""
        world = len(self._parallel_devices())
        if (
            self._parallel_strategy() in ("auto", "cfg_parallel", "hybrid_cfg_sp")
            and world >= 2
            and (world % 2) == 0
            and torch.is_tensor(cross_attn)
            and cross_attn.ndim == 3
            and int(cross_attn.shape[0]) == 1
            and int(cross_attn.shape[1]) > 0
            and self._cfg_pairs_supported_without_materialize()
        ):
            ca_cls = _cp._get_cfg_crossattn_cond_cls()
            lens_cls = _cp._get_cfg_ctx_lens_cond_cls()
            return {
                "c_crossattn": ca_cls(cross_attn),
                "_qf_cfg_ctx_lens": lens_cls(int(cross_attn.shape[1])),
            }
        return {"c_crossattn": _cp._get_cond_regular_base()(cross_attn)}

    @staticmethod
    def _slice_ctx_row(ctx, idx, kwargs=None):
        """Return contiguous [1, S_eff, D] row, stripping right-zero-pad when _qf_cfg_ctx_lens matches batch."""
        row = ctx[idx:idx + 1] if int(ctx.shape[0]) > 1 else ctx[0:1]
        if isinstance(kwargs, dict):
            raw_lens = kwargs.get("_qf_cfg_ctx_lens")
            if raw_lens is not None:
                valid = False
                if isinstance(raw_lens, (tuple, list)):
                    len_idx = _qf_batch_alg.resolve_ctx_len_index(int(ctx.shape[0]), len(raw_lens), idx)
                    if len_idx is not None and 0 <= len_idx < len(raw_lens):
                        s_i = raw_lens[len_idx]
                        if isinstance(s_i, int) and not isinstance(s_i, bool) and 0 < s_i <= int(row.shape[1]):
                            row = row[:, :s_i, :]
                            valid = True
                elif isinstance(raw_lens, int) and not isinstance(raw_lens, bool) and int(ctx.shape[0]) == 1:
                    if 0 < raw_lens <= int(row.shape[1]):
                        row = row[:, :raw_lens, :]
                        valid = True
                if not valid:
                    _cp._log.warning(
                        "[qf_native] ignoring malformed _qf_cfg_ctx_lens=%r for ctx shape=%s (idx=%s)",
                        raw_lens,
                        tuple(ctx.shape),
                        idx,
                    )
        return row.contiguous()

    @staticmethod
    def _cfg_bias_digest(vals):
        if vals is None:
            return None
        return hashlib.sha256(struct.pack(f"<{len(vals)}f", *(float(v) for v in vals))).digest()

    @staticmethod
    def _trim_cfg_ctx_and_bias_row(ctx_row, am_row):
        """Trim trailing padding on one [1, S, D] context row from binary/additive attention_mask or zero pad."""
        seq = int(ctx_row.shape[1])
        if am_row is None:
            if seq > 1:
                nonzero_rows = (ctx_row[0].detach() != 0).any(dim=-1)
                nz = torch.nonzero(nonzero_rows, as_tuple=False)
                if nz.numel() > 0:
                    eff = int(nz[-1].item()) + 1
                    if eff < seq:
                        return ctx_row[:, :eff, :].contiguous(), None
            return ctx_row.contiguous(), None

        am_cpu = am_row.detach().to(device="cpu").contiguous()
        if am_cpu.ndim != 1 or int(am_cpu.shape[0]) != seq:
            return ctx_row.contiguous(), None
        if am_cpu.is_floating_point():
            if bool(torch.isnan(am_cpu).any().item()) or bool(torch.isposinf(am_cpu).any().item()):
                return None, None
            has_neg = bool((am_cpu < 0.0).any().item())
            if has_neg:
                neg_cap = -float(torch.finfo(torch.bfloat16).max)
                sat = torch.where(torch.isneginf(am_cpu), torch.full_like(am_cpu, neg_cap), am_cpu).to(torch.float32)
                if bool((sat == 0.0).all().item()):
                    return ctx_row.contiguous(), None
                vals = [0.0 if float(v) == 0.0 else float(v) for v in sat.tolist()]
                return ctx_row.contiguous(), vals
            if bool((am_cpu == 0.0).all().item()):
                return ctx_row.contiguous(), None
            elif bool(((am_cpu == 0.0) | (am_cpu == 1.0)).all().item()):
                active = am_cpu != 0.0
            else:
                if not bool(torch.isfinite(am_cpu).all().item()):
                    return None, None
                vals = [0.0 if float(v) == 0.0 else float(v) for v in am_cpu.to(torch.float32).tolist()]
                return ctx_row.contiguous(), vals
        else:
            active = am_cpu != 0

        nz = torch.nonzero(active, as_tuple=False)
        if nz.numel() == 0:
            eff = 1
        else:
            eff = int(nz[-1].item()) + 1
        trimmed = ctx_row[:, :eff, :].contiguous()
        act_prefix = active[:eff]
        if bool(act_prefix.all().item()):
            return trimmed, None
        neg_val = -float(torch.finfo(torch.bfloat16).max)
        vals = [0.0 if bool(ok) else neg_val for ok in act_prefix.tolist()]
        return trimmed, vals

    def _resolve_b2_cfg_pair_inputs(
        self,
        ctx,
        transformer_options=None,
        kwargs=None,
        *,
        ctx_pair=None,
        trim_by_mask=False,
        keys_pair=None,
        bias_pair=None,
        allow_none_ctx=False,
    ):
        """Extract normalized (c0, c1, k0, k1, b0, b1, d0, d1, s0, s1) or None if incompatible with B=2 dispatch."""
        kw = kwargs if isinstance(kwargs, dict) else {}
        topts = transformer_options if isinstance(transformer_options, dict) else {}
        if ctx_pair is not None:
            c0, c1 = ctx_pair
            if c0 is None and c1 is None:
                if not allow_none_ctx:
                    return None
            elif c0 is None or c1 is None:
                return None
            else:
                c0 = c0.contiguous()
                c1 = c1.contiguous()
            b0 = bias_pair[0] if bias_pair is not None else None
            b1 = bias_pair[1] if bias_pair is not None else None
        else:
            if ctx is None:
                if not allow_none_ctx:
                    return None
                c0 = c1 = None
                b0 = bias_pair[0] if bias_pair is not None else None
                b1 = bias_pair[1] if bias_pair is not None else None
            else:
                c0 = ctx[0:1]
                c1 = ctx[1:2] if int(ctx.shape[0]) > 1 else ctx[0:1]
                ctx_lens = kw.get("_qf_cfg_ctx_lens")
                used_ctx_lens = (
                    int(ctx.shape[0]) == 2
                    and isinstance(ctx_lens, (tuple, list))
                    and len(ctx_lens) == 2
                    and all(
                        isinstance(v, int) and not isinstance(v, bool) and 0 < v <= int(ctx.shape[1])
                        for v in ctx_lens
                    )
                )
                if used_ctx_lens:
                    s0_lim, s1_lim = int(ctx_lens[0]), int(ctx_lens[1])
                    c0 = c0[:, :s0_lim, :].contiguous()
                    c1 = c1[:, :s1_lim, :].contiguous()
                elif ctx_lens is not None:
                    _cp._log.warning(
                        "[qf_native] ignoring malformed _qf_cfg_ctx_lens=%r for ctx shape=%s",
                        ctx_lens,
                        tuple(ctx.shape),
                    )
                if bias_pair is not None:
                    b0, b1 = bias_pair[0], bias_pair[1]
                    if used_ctx_lens and (
                        (b0 is not None and len(b0) != int(c0.shape[1]))
                        or (b1 is not None and len(b1) != int(c1.shape[1]))
                    ):
                        _cp._log.warning(
                            "[qf_native] refusing B=2 CFG-parallel pair: bias lengths (%s, %s) "
                            "do not match sliced ctx lengths (%d, %d)",
                            len(b0) if b0 is not None else None,
                            len(b1) if b1 is not None else None,
                            int(c0.shape[1]),
                            int(c1.shape[1]),
                        )
                        return None
                    c0 = c0.contiguous()
                    c1 = c1.contiguous()
                elif trim_by_mask:
                    am = topts.get("attention_mask")
                    if am is None:
                        am = kw.get("attention_mask")
                    am0 = am1 = None
                    if am is not None:
                        if not torch.is_tensor(am):
                            return None
                        if am.ndim == 1:
                            am0 = am1 = am
                        elif am.ndim == 2:
                            if int(am.shape[0]) == 1:
                                am0 = am1 = am[0]
                            elif int(am.shape[0]) >= 2:
                                am0, am1 = am[0], am[1]
                            else:
                                return None
                        else:
                            return None
                        if used_ctx_lens:
                            if (
                                am0.ndim != 1
                                or am1.ndim != 1
                                or int(am0.shape[0]) < s0_lim
                                or int(am1.shape[0]) < s1_lim
                            ):
                                _cp._log.warning(
                                    "[qf_native] refusing B=2 CFG-parallel pair: attention_mask shapes "
                                    "(%s, %s) shorter than _qf_cfg_ctx_lens (%d, %d)",
                                    tuple(am0.shape),
                                    tuple(am1.shape),
                                    s0_lim,
                                    s1_lim,
                                )
                                return None
                            am0 = am0[:s0_lim]
                            am1 = am1[:s1_lim]
                    if used_ctx_lens and am is None:
                        b0 = b1 = None
                    else:
                        c0, b0 = self._trim_cfg_ctx_and_bias_row(c0, am0)
                        c1, b1 = self._trim_cfg_ctx_and_bias_row(c1, am1)
                        if c0 is None or c1 is None:
                            return None
                else:
                    c0 = c0.contiguous()
                    c1 = c1.contiguous()
                    b0 = b1 = None

        s0 = int(c0.shape[1]) if c0 is not None else 0
        s1 = int(c1.shape[1]) if c1 is not None else 0
        if keys_pair is not None:
            k0, k1 = int(keys_pair[0]), int(keys_pair[1])
        else:
            cuuids = topts.get("uuids")
            cuid0 = cuuids[0] if (cuuids is not None and len(cuuids) > 0) else None
            cuid1 = cuuids[1] if (cuuids is not None and len(cuuids) > 1) else None
            k0 = int(self._ctx_key_assigner.key(cuid0))
            k1 = int(self._ctx_key_assigner.key(cuid1))

        d0 = self._cfg_bias_digest(b0)
        d1 = self._cfg_bias_digest(b1)
        if k0 == k1 and (b0 is not None or b1 is not None):
            if d0 != d1 or s0 != s1:
                if b0 is not None:
                    k0 = int(self._ctx_key_assigner.key(("__qf_cfg_b0", s0, d0)))
                if b1 is not None:
                    k1 = int(self._ctx_key_assigner.key(("__qf_cfg_b1", s1, d1)))
        return c0, c1, k0, k1, b0, b1, d0, d1, s0, s1

    @staticmethod
    def _build_pending_cfg_begin_pairs(pairs_map):
        out = []
        for ps, pk in sorted(pairs_map.items(), key=lambda item: int(item[1])):
            s0, s1, k0, k1 = ps
            out.append({
                "pair_key": int(pk),
                "seq0": int(s0),
                "seq1": int(s1),
                "key_b0": int(k0),
                "key_b1": int(k1),
            })
        return out

    def _register_cfg_parallel_pair(
        self, s0, s1, k0, k1, b0, b1, d0, d1, *, reset_existing=False, preserve_step_state=False
    ):
        """Record cfg_context_pair & biases into pending session-begin staging slots."""
        if s0 <= 0 and s1 <= 0:
            return None
        supports_pairs = self._engine_supports_cfg_context_pairs()
        need_pair_opt = (s0 != s1) or (b0 is not None) or (b1 is not None) or (k0 != k1)
        if need_pair_opt and not supports_pairs:
            return None

        if reset_existing:
            pairs_map = {}
            biases_map = {}
            bias_digests = {}
        else:
            pairs_map = dict(getattr(self, "_sess_cfg_pairs", None) or {})
            biases_map = dict(getattr(self, "_sess_cfg_biases", None) or {})
            bias_digests = dict(getattr(self, "_sess_cfg_bias_digests", None) or {})

        pair_spec = (int(s0), int(s1), int(k0), int(k1))
        if need_pair_opt:
            pair_key = pairs_map.get(pair_spec)
            if pair_key is None:
                pair_base = int(getattr(qfe, "_CFG_PAIR_KEY_BASE", 0) or 0)
                pair_key = pair_base + len(pairs_map) + 1
                max_pairs = int(getattr(qfe, "_MAX_CFG_CONTEXT_PAIRS", 0) or 0)
                if max_pairs > 0 and len(pairs_map) >= max_pairs:
                    return None
                pairs_map[pair_spec] = pair_key
        else:
            pair_key = int(k0)

        for key_i, vals_i, dig_i in ((k0, b0, d0), (k1, b1, d1)):
            if vals_i is not None:
                biases_map[int(key_i)] = list(vals_i)
                bias_digests[int(key_i)] = dig_i

        self._sess_cfg_pairs = pairs_map
        self._sess_cfg_biases = biases_map
        self._sess_cfg_bias_digests = bias_digests

        req_seq = (s0 + s1) if s0 != s1 else max(s0, s1)
        prev_mcd = 0 if reset_existing else int(getattr(self, "_sess_max_context_seq", 0) or 0)
        self._pending_cfg_max_ctx_seq = max(int(getattr(self, "_max_ctx_seq", 0) or 0), prev_mcd, req_seq)
        self._max_ctx_seq = max(int(getattr(self, "_max_ctx_seq", 0) or 0), req_seq)

        if pairs_map and supports_pairs:
            self._pending_cfg_begin_pairs = self._build_pending_cfg_begin_pairs(pairs_map)
            self._pending_cfg_begin_pairs_map = dict(pairs_map)
        else:
            self._pending_cfg_begin_pairs = None
            self._pending_cfg_begin_pairs_map = {}

        if biases_map:
            self._pending_cfg_begin_biases = [
                {"cfg_context_key": int(k), "bias": list(v)}
                for k, v in sorted(biases_map.items())
            ]
            self._pending_cfg_begin_bias_digests = dict(bias_digests)
        else:
            self._pending_cfg_begin_biases = None
            self._pending_cfg_begin_bias_digests = {}

        self._pending_cfg_keep_keys = True
        if preserve_step_state:
            self._pending_cfg_preserve_step_state = True
        return int(pair_key), bool(need_pair_opt), int(req_seq)

    def _clear_pending_cfg_state(self, *, clear_session_cfg=False, restore_max_ctx_seq=None):
        self._pending_cfg_begin_pairs = None
        self._pending_cfg_begin_pairs_map = None
        self._pending_cfg_begin_biases = None
        self._pending_cfg_begin_bias_digests = None
        self._pending_cfg_max_ctx_seq = 0
        self._pending_cfg_keep_keys = False
        self._pending_cfg_preserve_step_state = False
        if clear_session_cfg:
            self._sess_cfg_pairs = {}
            self._sess_cfg_biases = {}
            self._sess_cfg_bias_digests = {}
            self._bound_cfg_pairs = {}
            self._bound_cfg_bias_digests = {}
            self._sess_max_context_seq = 0
            self._step0_b2_pre_parsed = None
            self._step0_b2_refused = False
        if restore_max_ctx_seq is not None:
            self._max_ctx_seq = int(restore_max_ctx_seq)

    def _cfg_pair_is_bound(self, s0, s1, k0, k1, b0, b1, d0, d1, need_pair_opt):
        pair_spec = (int(s0), int(s1), int(k0), int(k1))
        bound_pairs = getattr(self, "_bound_cfg_pairs", None) or {}
        bound_digs = getattr(self, "_bound_cfg_bias_digests", None) or {}
        sess_mcd = int(getattr(self, "_sess_max_context_seq", 0) or 0)
        req_seq = (s0 + s1) if s0 != s1 else max(s0, s1)
        pair_bound = (not need_pair_opt) or (pair_spec in bound_pairs)
        bias_bound = True
        for key_i, vals_i, dig_i in ((k0, b0, d0), (k1, b1, d1)):
            if vals_i is not None:
                if bound_digs.get(int(key_i)) != dig_i:
                    bias_bound = False
                    break
            elif int(key_i) in bound_digs:
                bias_bound = False
                break
        return (
            pair_spec,
            bound_pairs,
            pair_bound and bias_bound and not (sess_mcd > 0 and req_seq > sess_mcd),
        )

    def _prepare_cfg_parallel_pair_before_begin(
        self,
        batch,
        ctx,
        transformer_options=None,
        kwargs=None,
        *,
        sig_vals=None,
        symmetric=True,
        ctx_pair=None,
        trim_by_mask=False,
        keys_pair=None,
        bias_pair=None,
        allow_none_ctx=False,
        reset_existing=True,
        preserve_step_state=False,
        pre_parsed=None,
    ):
        """Stage Step-0 cfg_context_pairs and biases BEFORE _begin() so initial session_begin includes them."""
        if batch != 2 or not symmetric:
            return False
        if not self._engine_supports_cfg_context_pairs():
            return False
        if sig_vals is not None:
            if not self._can_cfg_parallel_b2(
                batch, sig_vals, symmetric=symmetric, transformer_options=transformer_options
            ):
                return False
        else:
            if self._parallel_strategy() not in ("auto", "cfg_parallel", "hybrid_cfg_sp"):
                return False
            devs = self._parallel_devices()
            world = len(devs)
            if world < 2 or (world % 2) != 0:
                return False

        if pre_parsed is None and reset_existing and keys_pair is None and not preserve_step_state:
            self._ctx_key_assigner.reset()

        parsed = pre_parsed if pre_parsed is not None else self._resolve_b2_cfg_pair_inputs(
            ctx,
            transformer_options,
            kwargs,
            ctx_pair=ctx_pair,
            trim_by_mask=trim_by_mask,
            keys_pair=keys_pair,
            bias_pair=bias_pair,
            allow_none_ctx=allow_none_ctx,
        )
        if parsed is None:
            return False
        c0, c1, k0, k1, b0, b1, d0, d1, s0, s1 = parsed
        if c0 is None and c1 is None:
            return True
        reg = self._register_cfg_parallel_pair(
            s0,
            s1,
            k0,
            k1,
            b0,
            b1,
            d0,
            d1,
            reset_existing=reset_existing,
            preserve_step_state=preserve_step_state,
        )
        if reg is None:
            return False
        if keys_pair is None and hasattr(self, "_bound_bias_digests") and hasattr(self, "_ctx_biases_by_key"):
            for key_i, vals_i, dig_i in ((k0, b0, d0), (k1, b1, d1)):
                if vals_i is not None:
                    self._ctx_biases_by_key[int(key_i)] = list(vals_i)
                    if hasattr(self, "_ctx_bias_digests"):
                        self._ctx_bias_digests[int(key_i)] = dig_i
        return True

    def _prepare_step0_b2_cfg_pair(
        self,
        batch,
        ctx,
        transformer_options=None,
        kwargs=None,
        *,
        sig_vals=None,
        symmetric=True,
        ctx_pair=None,
        trim_by_mask=False,
        keys_pair=None,
        bias_pair=None,
        allow_none_ctx=False,
        reset_existing=True,
        preserve_step_state=False,
        fill_slots=False,
        step_kwargs=None,
    ):
        """Run Step-0 B=2 CFG-parallel resolve + ref-compat check + pre-begin staging once.

        Returns (pre_parsed, refused_bool). On refusal, rolls back pending CFG staging and
        _max_ctx_seq (and clears session CFG state when reset_existing=True).
        """
        if not (
            batch == 2
            and symmetric
            and self._engine_supports_cfg_context_pairs()
            and self._can_cfg_parallel_b2(
                batch,
                sig_vals if sig_vals is not None else (),
                symmetric=symmetric,
                transformer_options=transformer_options,
            )
        ):
            return None, False
        step_max_ctx_before_reg = int(getattr(self, "_max_ctx_seq", 0) or 0)
        if reset_existing and keys_pair is None and not preserve_step_state:
            self._ctx_key_assigner.reset()
        pre_parsed = self._resolve_b2_cfg_pair_inputs(
            ctx,
            transformer_options,
            kwargs,
            ctx_pair=ctx_pair,
            trim_by_mask=trim_by_mask,
            keys_pair=keys_pair,
            bias_pair=bias_pair,
            allow_none_ctx=allow_none_ctx,
        )
        if pre_parsed is None:
            self._clear_pending_cfg_state(
                clear_session_cfg=reset_existing,
                restore_max_ctx_seq=step_max_ctx_before_reg,
            )
            return None, True
        eff_step_kwargs = kwargs if step_kwargs is None else step_kwargs
        if not self._can_b2_dispatch_step_refs(
            eff_step_kwargs, pre_parsed[-2], pre_parsed[-1], fill_slots=fill_slots
        ):
            self._clear_pending_cfg_state(
                clear_session_cfg=reset_existing,
                restore_max_ctx_seq=step_max_ctx_before_reg,
            )
            return None, True
        b2_pre = self._prepare_cfg_parallel_pair_before_begin(
            batch,
            ctx,
            transformer_options,
            kwargs,
            sig_vals=sig_vals,
            symmetric=symmetric,
            ctx_pair=ctx_pair,
            trim_by_mask=trim_by_mask,
            keys_pair=keys_pair,
            bias_pair=bias_pair,
            allow_none_ctx=allow_none_ctx,
            reset_existing=reset_existing,
            preserve_step_state=preserve_step_state,
            pre_parsed=pre_parsed,
        )
        if not b2_pre:
            self._clear_pending_cfg_state(
                clear_session_cfg=reset_existing,
                restore_max_ctx_seq=step_max_ctx_before_reg,
            )
            return None, True
        return pre_parsed, False

    @staticmethod
    def _normalize_image_slots_rows(raw):
        """Normalize image_slots into (ok, rows_or_None) where each row is list[int]."""
        if raw is None:
            return True, None

        def _is_int_tensor(t):
            return (
                torch.is_tensor(t)
                and not t.is_floating_point()
                and not t.is_complex()
                and t.dtype != torch.bool
            )

        if torch.is_tensor(raw):
            if not _is_int_tensor(raw):
                return False, None
            if raw.ndim == 1:
                return True, [[int(v) for v in raw.tolist()]]
            if raw.ndim == 2:
                return True, [[int(v) for v in raw[r].tolist()] for r in range(int(raw.shape[0]))]
            return False, None
        if not isinstance(raw, (list, tuple)):
            return False, None
        if len(raw) == 0:
            return True, [[]]

        def _is_row(item):
            return isinstance(item, (list, tuple)) or (torch.is_tensor(item) and item.ndim > 0)

        def _to_int(val):
            if isinstance(val, bool):
                return None
            if torch.is_tensor(val):
                if val.ndim != 0 or not _is_int_tensor(val):
                    return None
                return int(val.item())
            if isinstance(val, int):
                return int(val)
            idx_fn = getattr(val, "__index__", None)
            if callable(idx_fn):
                try:
                    iv = idx_fn()
                except (TypeError, ValueError):
                    return None
                if isinstance(iv, bool):
                    return None
                return int(iv)
            return None

        if any(_is_row(item) for item in raw):
            if not all(_is_row(item) for item in raw):
                return False, None
            rows = []
            for item in raw:
                if torch.is_tensor(item):
                    if item.ndim != 1 or not _is_int_tensor(item):
                        return False, None
                    rows.append([int(v) for v in item.tolist()])
                else:
                    row = []
                    for val in item:
                        iv = _to_int(val)
                        if iv is None:
                            return False, None
                        row.append(iv)
                    rows.append(row)
            return True, rows

        flat = []
        for val in raw:
            iv = _to_int(val)
            if iv is None:
                return False, None
            flat.append(iv)
        return True, [flat]

    @staticmethod
    def _validate_b2_image_slots_compat(step_kwargs, s0, s1):
        """Return (compatible_bool, normalized_flat_slots_or_None) for B=2 step_refs."""
        if not isinstance(step_kwargs, dict):
            return True, None
        raw = step_kwargs.get("image_slots", None)
        ok, rows = QFSessionModelMixin._normalize_image_slots_rows(raw)
        if not ok:
            return False, None
        if rows is None:
            return True, None
        if len(rows) == 2:
            r0, r1 = rows[0], rows[1]
            if r0 != r1:
                return False, None
            flat = r0
        elif len(rows) == 1:
            flat = rows[0]
        else:
            return False, None

        min_seq = min(int(s0), int(s1))
        for val in flat:
            if val < 0 or val > min_seq:
                return False, None
        return True, flat

    def _can_b2_dispatch_step_refs(self, step_kwargs, s0, s1, *, fill_slots=False):
        kw = step_kwargs if isinstance(step_kwargs, dict) else {}
        refs = kw.get("ref_latents", None) or []
        for r in refs:
            if int(r.shape[0]) not in (1, 2):
                return False
        if fill_slots or kw.get("image_slots") is not None:
            ok, _ = self._validate_b2_image_slots_compat(kw, s0, s1)
            if not ok:
                return False
        return True

    def _dispatch_cfg_parallel_b2(
        self,
        x_b2,
        out_b2,
        ctx,
        sig0,
        step_index,
        dev,
        *,
        transformer_options=None,
        kwargs=None,
        sig_vals=None,
        ctx_pair=None,
        trim_by_mask=False,
        keys_pair=None,
        bias_pair=None,
        allow_none_ctx=False,
        fill_slots=False,
        squeeze_t1=False,
        reopen_begin_fn=None,
        step_kwargs=None,
        pre_parsed=None,
    ):
        """Dispatch symmetric B=2 CfgParallel (equal or unequal length + dual biases) in one engine call."""
        batch = int(x_b2.shape[0])
        vals_for_check = [float(sig0)] if sig_vals is None else sig_vals
        if not self._can_cfg_parallel_b2(
            batch, vals_for_check, symmetric=True, transformer_options=transformer_options
        ):
            return False
        if not self._engine_supports_cfg_context_pairs():
            return False

        parsed = pre_parsed if pre_parsed is not None else self._resolve_b2_cfg_pair_inputs(
            ctx,
            transformer_options,
            kwargs,
            ctx_pair=ctx_pair,
            trim_by_mask=trim_by_mask,
            keys_pair=keys_pair,
            bias_pair=bias_pair,
            allow_none_ctx=allow_none_ctx,
        )
        if parsed is None:
            return False
        c0, c1, k0, k1, b0, b1, d0, d1, s0, s1 = parsed

        eff_step_kwargs = kwargs if step_kwargs is None else step_kwargs
        if not self._can_b2_dispatch_step_refs(eff_step_kwargs, s0, s1, fill_slots=fill_slots):
            return False

        need_pair_opt = (s0 != s1) or (b0 is not None) or (b1 is not None) or (k0 != k1)

        if c0 is not None and c1 is not None:
            pair_spec, bound_pairs, is_bound = self._cfg_pair_is_bound(
                s0, s1, k0, k1, b0, b1, d0, d1, need_pair_opt
            )
            if not is_bound:
                if reopen_begin_fn is None:
                    return False
                reg = self._register_cfg_parallel_pair(
                    s0, s1, k0, k1, b0, b1, d0, d1,
                    reset_existing=False,
                    preserve_step_state=True,
                )
                if reg is None:
                    return False
                if keys_pair is None and hasattr(self, "_ctx_biases_by_key"):
                    for key_i, vals_i, dig_i in ((k0, b0, d0), (k1, b1, d1)):
                        if vals_i is not None:
                            self._ctx_biases_by_key[int(key_i)] = list(vals_i)
                            if hasattr(self, "_ctx_bias_digests"):
                                self._ctx_bias_digests[int(key_i)] = dig_i
                reopen_begin_fn()
                bound_pairs = getattr(self, "_bound_cfg_pairs", None) or {}

            step_cfg_key = int(bound_pairs.get(pair_spec, k0)) if need_pair_opt else int(k0)
            if s0 != s1:
                ci = torch.cat([c0, c1], dim=1).contiguous()
            else:
                ci = torch.cat([c0, c1], dim=0).contiguous()
        else:
            step_cfg_key = int(k0)
            ci = None

        _cp._interrupt_poll_end_session_on_raise(self._qf)
        xi = x_b2[0:2].contiguous()
        oi = out_b2[0:2]
        if squeeze_t1 and xi.dim() == 5 and int(xi.shape[2]) == 1:
            xi = xi.squeeze(2).contiguous()
            oi = oi.squeeze(2)

        if ci is not None:
            p = self.build_step_params(xi, oi, ci, step_index, step_cfg_key, float(sig0), dev)
        else:
            build_empty = getattr(self, "_build_image_only_step_params", None)
            if not callable(build_empty):
                return False
            p = build_empty(xi, oi, step_index, step_cfg_key, float(sig0), dev)

        min_ctx = min(s0, s1) if (c0 is not None and c1 is not None) else None
        prev_min_ctx = getattr(self, "_active_b2_min_ctx_seq", None)
        self._active_b2_min_ctx_seq = min_ctx
        try:
            denoise_fn = getattr(self, "_denoise_group", None)
            if callable(denoise_fn):
                denoise_fn(p, 0, xi, ci, eff_step_kwargs, step_index, step_cfg_key)
            else:
                self._call_denoise_step(
                    p, f"{self._TAG} qf_xfm_step[step={step_index},group=cfg_b2,key={step_cfg_key}]"
                )
        finally:
            self._active_b2_min_ctx_seq = prev_min_ctx
        self._qf.step_count += 1
        self._sess_denoise += 1
        return True

    def _prepare_av_cfg_parallel_step(
        self, vemb, transformer_options, kwargs, cuuids, *, supports_pairs, reopen_begin_fn,
        pre_parsed=None,
    ):
        """Resolve (vi, ctx_key) for AV B=2 CfgParallel, or None to fall back to serial B=1x2."""
        resolve_fn = getattr(self, "_resolve_b2_cfg_pair_inputs", None)
        reg_fn = getattr(self, "_register_cfg_parallel_pair", None)
        if not (supports_pairs and callable(resolve_fn) and callable(reg_fn)):
            cuid = cuuids[0] if (cuuids is not None and len(cuuids) > 0) else None
            return vemb[0:2].contiguous(), self._ctx_key_assigner.key(cuid)
        parsed = pre_parsed if pre_parsed is not None else resolve_fn(vemb, transformer_options, kwargs, trim_by_mask=True)
        if parsed is None:
            return None
        c0, c1, k0, k1, b0, b1, d0, d1, s0, s1 = parsed
        need_pair_opt = (s0 != s1) or (b0 is not None) or (b1 is not None) or (k0 != k1)
        pair_spec, bound_pairs, is_bound = self._cfg_pair_is_bound(
            s0, s1, k0, k1, b0, b1, d0, d1, need_pair_opt
        )
        if not is_bound:
            if reopen_begin_fn is None:
                return None
            reg = reg_fn(
                s0, s1, k0, k1, b0, b1, d0, d1,
                reset_existing=False,
                preserve_step_state=True,
            )
            if reg is None:
                return None
            if hasattr(self, "_ctx_biases_by_key"):
                for key_i, vals_i, dig_i in ((k0, b0, d0), (k1, b1, d1)):
                    if vals_i is not None:
                        self._ctx_biases_by_key[int(key_i)] = list(vals_i)
                        if hasattr(self, "_ctx_bias_digests"):
                            self._ctx_bias_digests[int(key_i)] = dig_i
            reopen_begin_fn()
            bound_pairs = getattr(self, "_bound_cfg_pairs", None) or {}
        vi = (torch.cat([c0, c1], dim=1) if s0 != s1 else torch.cat([c0, c1], dim=0)).contiguous()
        ctx_key = int(bound_pairs.get(pair_spec, k0)) if need_pair_opt else int(k0)
        return vi, ctx_key

    def _has_engine_default_refine(self):
        qf_eng = getattr(self, "_qf", None)
        lib = getattr(qf_eng, "lib", None) if qf_eng is not None else None
        tag = getattr(self, "_TAG", None)
        if lib is not None and tag and qfe.has_introspection_capi(lib, "qf_query_model_runtime_policy_json"):
            try:
                from ..introspection import safetensors_header as _sh  # noqa: PLC0415

                pol_arch = _sh.engine_policy_arch_id(tag)
                pol = qfe.query_model_runtime_policy_json(pol_arch, 0, lib=lib)
                if isinstance(pol, dict) and "default_refine_steps" in pol:
                    return int(pol.get("default_refine_steps") or 0) > 0
            except Exception:  # noqa: BLE001
                pass
        return bool(getattr(self, "_ENGINE_HAS_DEFAULT_REFINE", False))

    def _supports_x0_space_cat(self) -> bool:
        """Query Engine #96 for `supports_x0_space_cat`, failing closed (False) when absent or errored."""
        qf_eng = getattr(self, "_qf", None)
        lib = getattr(qf_eng, "lib", None) if qf_eng is not None else None
        tag = getattr(self, "_TAG", None)
        if lib is not None and tag and qfe.has_introspection_capi(lib, "qf_query_model_runtime_policy_json"):
            try:
                from ..introspection import safetensors_header as _sh  # noqa: PLC0415

                pol_arch = _sh.engine_policy_arch_id(tag)
                pol = qfe.query_model_runtime_policy_json(pol_arch, 0, lib=lib)
                if isinstance(pol, dict) and "supports_x0_space_cat" in pol:
                    return pol.get("supports_x0_space_cat") is True
            except Exception:  # noqa: BLE001
                return False
        return False

    def _log_stochastic_guard_once(self, state, *, keep_cat: bool) -> None:
        run_id = _cp._QF_RUN_ID.get()
        dedup_key = run_id if run_id is not None else id(state)
        if getattr(self, "_stoch_guard_logged_run_id", None) == dedup_key:
            return
        self._stoch_guard_logged_run_id = dedup_key
        tag = getattr(self, "_TAG", "") or type(self).__name__
        declared = state.sampler_name
        if declared and state.reason.endswith(f":{declared}"):
            label = declared
        elif declared:
            label = f"{state.reason}, declared={declared}"
        else:
            label = state.reason
        if keep_cat:
            qfe.info(
                f"[qf_native] {tag}: stochastic sampler ({label}) active; "
                "step/block cache disabled, x0-space ratio kept"
            )
        else:
            qfe.info(
                f"[qf_native] {tag}: stochastic sampler ({label}) active; "
                "step/block cache disabled and quality ratio forced to 1.0"
            )

    def set_refine_options(self, refine_steps=None, refine_step_pct=None, refine_step_anchor=None):
        """Configure step-level precision refine options."""
        if refine_steps is not None and refine_step_pct is not None:
            raise ValueError(
                "CA_OPT_RCONFLICT: refine_steps and refine_step_pct are mutually exclusive; specify only one"
            )
        norm = qfe.normalize_refine_options(
            {
                "refine_steps": refine_steps,
                "refine_step_pct": refine_step_pct,
                "refine_step_anchor": refine_step_anchor,
            }
        )
        self._qf_refine_steps = norm.get("refine_steps")
        self._qf_refine_step_pct = norm.get("refine_step_pct")
        self._qf_refine_step_anchor = norm.get("refine_step_anchor")

    def _effective_refine_opts(self, total_steps=None):
        qf_eng = getattr(self, "_qf", None)
        lib = getattr(qf_eng, "lib", None) if qf_eng is not None else None
        return _qf_refine_wire.build_effective_refine_wire_opts(
            explicit_steps=getattr(self, "_qf_refine_steps", None),
            explicit_pct=getattr(self, "_qf_refine_step_pct", None),
            explicit_anc=getattr(self, "_qf_refine_step_anchor", None),
            total_steps=total_steps,
            num_steps_attr=getattr(self, "_num_steps", None),
            sample_sigmas=getattr(self, "_sched_cache_vals", None),
            engine_has_default_refine=self._has_engine_default_refine(),
            lib=lib,
            is_real_or_versioned_fn=qfe.is_real_or_versioned_engine_lib,
            supports_v028_fn=qfe.engine_supports_v028,
            supports_v030_fn=qfe.engine_supports_v030,
            assert_v028_fn=qfe.assert_engine_supports_v028,
            assert_v030_fn=qfe.assert_engine_supports_v030,
            steps_to_pct_fn=qfe.refine_steps_to_pct,
        )

    def _clear_schedule_cache(self):
        d = vars(self)
        for attr in ("_sched_cache_key", "_sched_cache_vals", "_sched_src_ref"):
            if attr in d:
                d[attr] = None

    def _reset_run_cond_state(self):
        self._max_ctx_seq = 0
        self._min_ctx_seq = None
        self._stage_last_sigma = None
        self._active_cond_select_options = None
        self._has_active_cond_select = False
        self._sess_cfg_pairs = {}
        self._bound_cfg_pairs = {}
        self._sess_cfg_biases = {}
        self._sess_cfg_bias_digests = {}
        self._bound_cfg_bias_digests = {}
        self._pending_cfg_begin_pairs = None
        self._pending_cfg_begin_pairs_map = None
        self._pending_cfg_begin_biases = None
        self._pending_cfg_begin_bias_digests = None
        self._pending_cfg_max_ctx_seq = 0
        self._pending_cfg_keep_keys = False
        self._pending_cfg_preserve_step_state = False
        self._sess_max_context_seq = 0
        self._active_b2_min_ctx_seq = None
        self._run_extra_cond_refs = None
        self._run_extra_minimax_payload = None
        self._stoch_guard_logged_run_id = None
        clr = getattr(self, "_clear_schedule_cache", None)
        if callable(clr):
            clr()

    def _release_run_tensor_refs(self):
        """Release heavy per-run tensor references after sampling while keeping scalar summary fields."""
        d = vars(self)
        self._run_extra_cond_refs = None
        self._run_extra_minimax_payload = None
        if "_begin_ref_latents" in d:
            d["_begin_ref_latents"] = None
        if "_kf_keep" in d:
            d["_kf_keep"] = []

    def _has_ref_only_lora(self):
        qf_eng = getattr(self, "_qf", None)
        loras = getattr(qf_eng, "_lora", None) or ()
        for entry in loras:
            scope = None
            if isinstance(entry, dict):
                scope = entry.get("scope")
            elif isinstance(entry, (list, tuple)) and len(entry) > 2:
                scope = entry[2]
            if isinstance(scope, str) and scope.strip().lower() in ("ref_only", "ref_visual_only", "ref_audio_only"):
                return True
        return False

    def _resolve_cond_select_options(self, transformer_options=None):
        if isinstance(transformer_options, dict) and "qf_cond_select" in transformer_options:
            return transformer_options.get("qf_cond_select")
        explicit = getattr(self, "_cond_select_options", None)
        if explicit is not None:
            return explicit
        if getattr(self, "_loader_refs_speedup", False) and getattr(self, "_SUPPORTS_COND_SELECT", False):
            from ..cond_select import _facade_ns as qf_cond_select  # noqa: PLC0415

            return qf_cond_select.build_loader_default_attachment(
                is_video_model=bool(getattr(self, "_COND_SELECT_VIDEO_SCHEDULE", False)),
                num_steps=getattr(self, "_num_steps", None),
                last_sigma=getattr(self, "_stage_last_sigma", None),
                supports_audio=bool(getattr(self, "_SUPPORTS_AUDIO_COND_SELECT", False)),
                has_exact_prefix_cache=bool(getattr(self, "_HAS_EXACT_PREFIX_CACHE", False)),
            )
        return None

    def _capture_cond_select_options(self, transformer_options=None):
        resolved = self._resolve_cond_select_options(transformer_options)
        self._active_cond_select_options = resolved
        self._has_active_cond_select = True
        return resolved

    def _effective_cond_select_options(self):
        if getattr(self, "_has_active_cond_select", False):
            return getattr(self, "_active_cond_select_options", None)
        return self._resolve_cond_select_options(None)

    def _begin_extra_conds_guard(self, tag, *, on_close=None, noise=None):
        was_open, ok = self._qf.end_session_if_open()
        self._qf_needs_begin = True
        if on_close is not None:
            on_close(was_open, ok)
        if was_open:
            qfe.info(f"[qf_native] {tag}: closed a pre-existing session at run start "
                     f"(prior run interrupted/uncleaned); end ok={ok}")
        run_id = _cp._QF_RUN_ID.get()
        if run_id is not None:
            fresh = (run_id != getattr(self, "_qf_conds_run_id", None))
            self._qf_conds_run_id = run_id
            if fresh:
                self._qf_conds_noise_ref = None
        elif noise is not None:
            prev_ref = getattr(self, "_qf_conds_noise_ref", None)
            prev = prev_ref() if callable(prev_ref) else None
            fresh = bool(was_open or getattr(self, "_qf_conds_done", False)
                         or (prev_ref is not None and prev is not noise))
            try:
                self._qf_conds_noise_ref = weakref.ref(noise)
            except TypeError:
                self._qf_conds_noise_ref = None
        else:
            fresh = bool(was_open or getattr(self, "_qf_conds_done", False))
        if fresh:
            self._reset_run_cond_state()
        self._qf_conds_done = False
        return fresh

    _ALLOW_FLOAT_NOOP_TEXT_MASK = False

    @staticmethod
    def _is_noop_all_ones_text_mask(val, *, allow_float=False):
        if (
            not torch.is_tensor(val)
            or val.ndim not in (1, 2)
            or val.numel() == 0
            or val.is_complex()
            or getattr(val, "is_meta", False)
            or getattr(val, "layout", torch.strided) != torch.strided
        ):
            return False
        if not allow_float and val.is_floating_point():
            return False
        return bool(torch.all(val == 1).item())

    def _reject_ignored_conds(self, kwargs, tag, hint=""):
        allow_float_mask = bool(getattr(self, "_ALLOW_FLOAT_NOOP_TEXT_MASK", False))
        for k in self._ENGINE_IGNORED_COND_KEYS:
            val = kwargs.get(k)
            if val is None:
                continue
            if k == "attention_mask" and self._is_noop_all_ones_text_mask(val, allow_float=allow_float_mask):
                continue
            raise RuntimeError(
                f"qf_native {tag}: '{k}' conditioning is wired, but the native session "
                f"cannot consume it - it would be silently ignored, so it is refused. "
                f"Remove the node feeding '{k}'{hint}.")

    def _ensure_scratch(self, attr, shape, dtype, device):
        buf = getattr(self, attr, None)
        target_shape = tuple(int(d) for d in shape)
        if buf is None or tuple(buf.shape) != target_shape or buf.dtype != dtype or buf.device != device:
            buf = torch.empty(target_shape, dtype=dtype, device=device)
            setattr(self, attr, buf)
        return buf

    def _release_scratch_buffers(self):
        d = vars(self)
        for attr in self._SCRATCH_ATTRS:
            if attr in d:
                setattr(self, attr, None)
        clr = getattr(self, "_clear_schedule_cache", None)
        if callable(clr):
            clr()

    _NON_BF16_STEP_DTYPE = None

    def _step_input_dtype(self, x):
        """Return target step input dtype (bf16 on native-BF16 GPUs, or _NON_BF16_STEP_DTYPE on SM75)."""
        fallback = self._NON_BF16_STEP_DTYPE
        if fallback is None:
            return torch.bfloat16
        qf_obj = getattr(self, "_qf", None)
        lib = getattr(qf_obj, "lib", None)
        if lib is None and qf_obj is not None:
            peek = getattr(qf_obj, "ensure_if_cached", None)
            if callable(peek):
                cached = peek()
                lib = getattr(cached, "lib", None)
        return torch.bfloat16 if qfe.device_supports_native_bf16(x.device, lib=lib) else fallback

    def _stage_keep_objects(self):
        """Return tuple of patchers, model, and engine handle to protect during stage/OOM VRAM reclaim."""
        kept = []
        seen = set()

        def _add(obj):
            if obj is not None:
                oid = id(obj)
                if oid not in seen:
                    seen.add(oid)
                    kept.append(obj)

        _add(getattr(self, "current_patcher", None))
        eng = getattr(self, "_qf", None)
        with _le._LIVE_PATCHERS_LOCK:
            live = list(_le._LIVE_PATCHERS)
        for p in live:
            if getattr(p, "model", None) is self or (eng is not None and p._engine() is eng):
                _add(p)
        _add(self)
        _add(eng)
        return tuple(kept)

    def _resolve_stage_cuda_device(self):
        target_did = getattr(self, "_qf_target_device_id", None)
        if isinstance(target_did, int) and not isinstance(target_did, bool) and target_did >= 0:
            if torch.cuda.is_available():
                return torch.device("cuda", target_did)
        dev = getattr(self, "device", None)
        if getattr(dev, "type", None) == "cuda":
            return dev
        patcher = getattr(self, "current_patcher", None)
        cand = getattr(patcher, "load_device", None) if patcher is not None else None
        if getattr(cand, "type", None) == "cuda":
            return cand
        load_dev = getattr(self, "_qf_load_device", None)
        if getattr(load_dev, "type", None) == "cuda":
            return load_dev
        did = getattr(getattr(self, "_qf", None), "device_id", None)
        if isinstance(did, int) and not isinstance(did, bool) and did >= 0:
            return torch.device("cuda", did)
        return None

    def _stage_needed_free_bytes(self, cuda_dev, width=0, height=0, *, latent_dims=None):
        """Compute cross-stage VRAM eviction target before qf_xfm_session_begin (capped at 90% total VRAM)."""
        if cuda_dev is None:
            return 0
        eng = getattr(self, "_qf", None)
        if eng is None:
            return 0
        total_vram = qfe.cuda_total_vram_bytes(cuda_dev)
        budget = int(getattr(eng, "vram_budget_bytes", 0) or 0)
        if latent_dims is not None:
            dims = [int(d) for d in latent_dims]
            self._qf_last_latent_dims = list(dims)
        else:
            dims = getattr(self, "_qf_last_latent_dims", None)
            if dims is None and width > 0 and height > 0:
                lf = getattr(self, "latent_format", None)
                scale = getattr(lf, "spacial_downscale_ratio", None)
                ch = getattr(lf, "latent_channels", None)
                if scale and ch:
                    dims = [1, int(ch), max(1, int(height) // int(scale)), max(1, int(width) // int(scale))]
        live_need = 0
        need_fn = getattr(eng, "vram_need_bytes", None)
        if dims is not None and callable(need_fn):
            try:
                live_need = int(need_fn(dims) or 0)
            except Exception:  # noqa: BLE001
                live_need = 0
        last_need = int(getattr(self, "_qf_last_vram_need_bytes", 0) or 0)
        cold_work = 0
        cold_eff = 0
        cold_fn = getattr(eng, "cold_vram_need_bytes", None)
        if callable(cold_fn):
            try:
                cold = cold_fn()
            except Exception:  # noqa: BLE001
                cold = None
            if cold is not None and getattr(cold, "bytes", None) is not None:
                cold_work = int(getattr(cold, "working_set_floor_bytes", 0) or 0)
                eff_fn = getattr(cold, "effective_model_bytes", None)
                cold_eff = (int(eff_fn(total_vram if total_vram > 0 else None, vram_budget_bytes=budget))
                            if callable(eff_fn) else int(getattr(cold, "bytes", 0) or 0))
        working_set = max(live_need, last_need, cold_work)
        current_resident = 0
        res_fn = getattr(eng, "resident_vram_bytes", None)
        if callable(res_fn):
            try:
                current_resident = int(res_fn() or 0)
            except Exception:  # noqa: BLE001
                current_resident = 0
        cap = int(getattr(eng, "capacity_bytes", 0) or 0)
        total_model_bytes = max(current_resident, cap, cold_eff)
        resident_weight_deficit = max(0, total_model_bytes - current_resident)
        if working_set <= 0 and resident_weight_deficit <= 0 and total_model_bytes <= 0:
            return 0
        safety_margin = qfe.stage_vram_safety_margin_bytes(
            cuda_dev, total_vram_bytes=total_vram, vram_budget_bytes=budget)
        raw_needed = working_set + resident_weight_deficit + safety_margin
        return qfe.compute_stage_vram_target_bytes(raw_needed, total_vram, is_vae=False)

    def _open_native_session(self, tag, max_context_dims, cond_dtype, width, height, opts,
                             *, allow_busy_retry=True, before_begin=None, after_begin=None,
                             skip_end_if_open=False, preserve_step_state=False, latent_dims=None):
        def _assert_not_sharp_dirty(qf_obj):
            if getattr(qf_obj, "_qf_sharp_dirty", False):
                raise RuntimeError(
                    f"QuantFunc native transformer handle ({tag}) is poisoned after a failed Sharp reset "
                    "and cannot be reused; reload the model before continuing."
                )
            real = getattr(qf_obj, "_real", None)
            if (
                real is not None
                and (not hasattr(real, "xfm") or getattr(real, "xfm", None) is not None)
                and getattr(real, "_qf_sharp_dirty", False)
            ):
                raise RuntimeError(
                    f"QuantFunc native transformer handle ({tag}) is poisoned after a failed Sharp reset "
                    "and cannot be reused; reload the model before continuing."
                )

        _assert_not_sharp_dirty(self._qf)
        lib = self._qf.lib
        _assert_not_sharp_dirty(self._qf)
        opts = dict(opts or {})
        pending_pairs = getattr(self, "_pending_cfg_begin_pairs", None)
        pending_pairs_map = getattr(self, "_pending_cfg_begin_pairs_map", None)
        pending_biases = getattr(self, "_pending_cfg_begin_biases", None)
        pending_bias_digests = getattr(self, "_pending_cfg_begin_bias_digests", None)
        pending_max_seq = int(getattr(self, "_pending_cfg_max_ctx_seq", 0) or 0)
        keep_keys = bool(getattr(self, "_pending_cfg_keep_keys", False))
        preserve_flag = bool(preserve_step_state or getattr(self, "_pending_cfg_preserve_step_state", False))
        self._clear_pending_cfg_state()

        supports_pairs_fn = getattr(qfe, "engine_supports_cfg_context_pairs", None)
        supports_pairs = bool(callable(supports_pairs_fn) and supports_pairs_fn(lib))
        if pending_pairs and supports_pairs:
            merged_pairs = {}
            for entry in (opts.get("cfg_context_pairs") or ()):
                if isinstance(entry, dict) and "pair_key" in entry:
                    merged_pairs[int(entry["pair_key"])] = dict(entry)
            for entry in pending_pairs:
                if isinstance(entry, dict) and "pair_key" in entry:
                    merged_pairs[int(entry["pair_key"])] = dict(entry)
            if merged_pairs:
                opts["cfg_context_pairs"] = [merged_pairs[k] for k in sorted(merged_pairs)]
        if pending_biases and supports_pairs:
            merged_biases = {}
            for entry in (opts.get("context_attention_biases") or ()):
                if isinstance(entry, dict) and "cfg_context_key" in entry:
                    merged_biases[int(entry["cfg_context_key"])] = list(entry.get("bias") or ())
            for entry in pending_biases:
                if isinstance(entry, dict) and "cfg_context_key" in entry:
                    merged_biases[int(entry["cfg_context_key"])] = list(entry.get("bias") or ())
            if merged_biases:
                opts["context_attention_biases"] = [
                    {"cfg_context_key": int(k), "bias": list(v)}
                    for k, v in sorted(merged_biases.items())
                ]

        dual_keys = ("release_on_last_step", "peer_policy")
        if any(k in opts and opts[k] is not None for k in dual_keys):
            assert_dual_fn = getattr(qfe, "assert_engine_supports_dual_xfm", None)
            if callable(assert_dual_fn):
                assert_dual_fn(lib, "dual-transformer weight handoff")
        elif "release_on_last_step" not in opts:
            supports_dual_fn = getattr(qfe, "engine_supports_dual_xfm", None)
            last_sig = getattr(self, "_stage_last_sigma", None)
            if (
                callable(supports_dual_fn)
                and supports_dual_fn(lib)
                and last_sig is not None
                and float(last_sig) > 0.0
                and _le.has_materialized_peer_on_device(self._qf)
            ):
                opts["release_on_last_step"] = True
        use_audio_cs = getattr(qfe, "options_use_audio_cond_select", None)
        has_audio_cs = bool(callable(use_audio_cs) and use_audio_cs(opts))
        has_cond_cs = bool(qfe.options_use_cond_select(opts))
        if tag in ("LTX", "LTX-AV") and (has_audio_cs or has_cond_cs):
            assert_v030 = getattr(qfe, "assert_engine_supports_v030", None)
            if callable(assert_v030):
                assert_v030(lib, "LTX-2.5 condition selection")
        if has_audio_cs:
            if not getattr(self, "_SUPPORTS_AUDIO_COND_SELECT", False):
                raise RuntimeError(
                    f"qf_native {tag}: audio condition selection is not supported for this model architecture"
                )
            qfe.assert_engine_supports_audio_cond_select(lib, "audio condition selection")
        if has_cond_cs:
            if not getattr(self, "_SUPPORTS_COND_SELECT", False):
                raise RuntimeError(
                    f"qf_native {tag}: condition selection is not supported for this model architecture"
                )
            qfe.assert_engine_supports_cond_select(lib, "condition selection")
        if not skip_end_if_open:
            self._qf.end_session_if_open()
        if not preserve_flag and not keep_keys:
            self._ctx_key_assigner.reset()
        prev_max_ctx = int(getattr(self, "_max_ctx_seq", 0) or 0)
        mcd0 = int(max_context_dims[0])
        mcd1 = int(max_context_dims[1])
        mcd2 = int(max_context_dims[2])
        if mcd0 > 0:
            mcd0 = 1
            mcd1 = max(mcd1, pending_max_seq)
        eff_max_context_dims = (mcd0, mcd1, mcd2)
        _abi = globals().get("_cabi") or globals().get("ctypes")
        bpx = qfe.QFSessionBeginParams()
        _abi.memset(_abi.byref(bpx), 0, _abi.sizeof(bpx))
        bpx.struct_size = _abi.sizeof(bpx)
        bpx.width = int(width)
        bpx.height = int(height)
        bpx.num_steps = self._num_steps
        bpx.max_context_dims = (_abi.c_int32 * len(eff_max_context_dims))(*eff_max_context_dims)
        self._max_ctx_seq = mcd1 if preserve_flag else 0
        bpx.cond_dtype = cond_dtype
        if (
            isinstance(opts, dict)
            and "refine_step_pct" not in opts
            and getattr(self, "_qf_refine_steps", None) is not None
            and isinstance(self._num_steps, int)
            and not isinstance(self._num_steps, bool)
            and self._num_steps > 0
        ):
            ref_fn = getattr(self, "_effective_refine_opts", None)
            if callable(ref_fn):
                ref_opts = ref_fn(total_steps=self._num_steps)
                if ref_opts:
                    opts = dict(opts)
                    opts.update(ref_opts)
        validate_sess_fn = getattr(qfe, "validate_session_options", None)
        if callable(validate_sess_fn):
            try:
                opts = validate_sess_fn(opts, lib=lib)
            except TypeError:
                opts = validate_sess_fn(opts)
        bpx._opts = json.dumps(opts).encode("utf-8")
        bpx.options_json = bpx._opts
        session = _abi.c_void_p()
        self._begin_keep = bpx
        if before_begin is not None:
            before_begin()
        _dev = getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _res_dev_fn = getattr(self, "_resolve_stage_cuda_device", None)
        _stage_dev = _res_dev_fn() if callable(_res_dev_fn) else None
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _keep_objs = _keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))
        _need_fn = getattr(self, "_stage_needed_free_bytes", None)
        _reclaim_fn = getattr(qfe, "reclaim_comfy_vram_for_stage", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = _active_cm_fn(*_keep_objs) if callable(_active_cm_fn) else None
        if _active_cm is not None:
            _active_cm.__enter__()
        try:
            _needed_free = 0
            if _stage_dev is not None and callable(_reclaim_fn) and callable(_need_fn):
                if latent_dims is not None:
                    _needed_free = _need_fn(_stage_dev, width=width, height=height, latent_dims=latent_dims)
                else:
                    _needed_free = _need_fn(_stage_dev, width=width, height=height)
                if _needed_free > 0:
                    _reclaim_fn(_needed_free, _stage_dev, keep_patchers=_keep_objs)
            _soft_empty_fn = getattr(_cp, "_maybe_soft_empty_torch_cache", None)
            if _soft_empty_fn is not None:
                _eng = getattr(self, "_qf", None)
                _res_fn = getattr(_eng, "resident_vram_bytes", None)
                _par_fn = getattr(self, "_parallel_devices", None)
                try:
                    _resident = int(_res_fn() or 0) if callable(_res_fn) else 0
                    _par_devs = list(_par_fn() or ()) if callable(_par_fn) else []
                except Exception:  # noqa: BLE001
                    _skip_soft_empty = False
                else:
                    _headroom_devs = _par_devs if _par_devs else (_stage_dev if _stage_dev is not None else _dev)
                    _evicted = bool(getattr(self, "_qf_evicted_since_last_session", False))
                    _skip_soft_empty = _cp._has_ample_vram_headroom_to_skip_soft_empty(
                        _headroom_devs,
                        _needed_free,
                        evicted_since_last=_evicted,
                        vram_budget_bytes=getattr(_eng, "vram_budget_bytes", 0),
                        resident_bytes=_resident,
                    )
                if not _skip_soft_empty:
                    _soft_empty_fn(_dev)
            # Drain any in-flight background PyTorch CUDA warmup BEFORE qf_xfm_session_begin /
            # CUDA Graph Capture so background empty_cache() (cudaFree) never races session begin.
            _cancel_wu = getattr(qfe, "cancel_torch_cuda_warmup", None)
            if callable(_cancel_wu):
                if isinstance(_dev, int) and not isinstance(_dev, bool):
                    _wu_dev_id = _dev
                elif _dev is not None:
                    _wu_dev_id = getattr(_dev, "index", None)
                else:
                    _wu_dev_id = None
                if _wu_dev_id is None:
                    _wu_dev_id = getattr(self._qf, "device_id", None)
                try:
                    _wu_stopped = bool(_cancel_wu(device_id=_wu_dev_id, wait=True, clear_done=False))
                except Exception as exc:
                    raise RuntimeError(
                        f"QuantFunc: failed to drain background PyTorch CUDA warmup before session begin: {exc}"
                    ) from exc
                if not _wu_stopped:
                    raise RuntimeError(
                        "QuantFunc: background PyTorch CUDA warmup did not stop before session begin; "
                        "aborting to avoid concurrent cudaFree / CUDA Graph capture race"
                    )
            _ps_fn = getattr(_cp, "_resolve_producer_stream_ptr", None)
            bpx.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
            sync_fn = getattr(qfe, "_sync_host_reserved_vram_env", None)
            if callable(sync_fn):
                sync_fn()
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            _begin_nc = getattr(self._qf, "_begin_native_call", None)
            _end_nc = getattr(self._qf, "_end_native_call", None)

            def _do_session_begin():
                if callable(_begin_nc) and callable(_end_nc):
                    _xfm_ptr = _begin_nc(missing_msg=f"qf_xfm_session_begin ({tag}): no live transformer")
                    try:
                        return lib.qf_xfm_session_begin(_xfm_ptr, _abi.byref(bpx), _abi.byref(session))
                    finally:
                        _end_nc()
                return lib.qf_xfm_session_begin(self._qf.xfm, _abi.byref(bpx), _abi.byref(session))

            st = _do_session_begin()
            _cached_err = None
            _did_key_refresh = False
            _did_busy_retry = False
            while st != qfe.QF_OK:
                if (not _did_key_refresh) and st == auth_code and auth_code is not None:
                    _cached_err = qfe.last_err(lib)
                    if "QF_KEY_CHANGED" in str(_cached_err or ""):
                        _did_key_refresh = True
                        _apply_key_fn = getattr(self._qf, "_apply_runtime_api_key", None)
                        if callable(_apply_key_fn):
                            try:
                                _apply_key_fn(force=True)
                            except TypeError:
                                _apply_key_fn()
                        else:
                            _sync_auth_fn = getattr(qfe, "_sync_native_auth_config", None)
                            if callable(_sync_auth_fn):
                                _sync_auth_fn(lib, device_id=max(0, int(getattr(self._qf, "device_id", 0) or 0)))
                        _cached_err = None
                        st = _do_session_begin()
                        continue
                    break
                if allow_busy_retry and (not _did_busy_retry) and (auth_code is None or st != auth_code):
                    _busy_match = st == qfe.QF_ERR_BUSY
                    if not _busy_match:
                        _cached_err = qfe.last_err(lib)
                        _busy_match = "busy" in str(_cached_err or "").lower()
                    if _busy_match:
                        _did_busy_retry = True
                        time.sleep(_cp._BUSY_BEGIN_RETRY_S)
                        self._qf.end_session_if_open()
                        _cached_err = None
                        st = _do_session_begin()
                        continue
                break
            if st != qfe.QF_OK:
                err = _cached_err if _cached_err is not None else qfe.last_err(lib)
                if auth_code is not None and st == auth_code:
                    fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                    if callable(fmt_auth):
                        key_hint = (
                            f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                            f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                        )
                        auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                        raise auth_cls(fmt_auth(err, key_hint, emit_event=True))
                raise qfe.make_status_runtime_error(f"qf_xfm_session_begin ({tag}) failed: {err}", st)
        except BaseException as exc:
            self._recover_after_error(exc, session_begin_failed=True)
            raise
        finally:
            if _active_cm is not None:
                _active_cm.__exit__(None, None, None)
        self._qf.current_session = session
        self._qf_sess_t0 = time.monotonic()
        self._qf_pending_warm_bytes = 0
        _set_ev = getattr(qfe, "set_qf_eviction_state", None)
        if callable(_set_ev):
            _set_ev(self, "clean")
        else:
            self._qf_eviction_state = "clean"
            self._qf_evicted_since_last_session = False
        self._sess_max_context_seq = mcd1
        self._bound_cfg_pairs = dict(pending_pairs_map) if isinstance(pending_pairs_map, dict) else {}
        self._bound_cfg_bias_digests = (
            dict(pending_bias_digests) if isinstance(pending_bias_digests, dict) else {}
        )
        if after_begin is not None:
            after_begin()
        if preserve_flag:
            self._max_ctx_seq = max(prev_max_ctx, mcd1)
        else:
            self._step_i = 0
            self._sess_denoise = 0
        self._qf_conds_done = True
        return session

    def _close_session_on_latent_out(self, tag, step_fn_name):
        try:
            if self._qf.current_session is not None:
                try:
                    t0 = getattr(self, "_qf_sess_t0", None)
                    elapsed_suffix = ""
                    if t0 is not None and os.environ.get("QF_TERMINAL_BENCH_HINT", "1").strip() != "0":
                        elapsed_suffix = f" in {max(0.0, time.monotonic() - t0):.2f}s"
                    qfe.info(f"[qf_native] {tag} SESSION CLOSED after {self._step_i} sampler steps, "
                             f"{self._sess_denoise} {step_fn_name} calls{elapsed_suffix}", flush=True)
                finally:
                    self._qf_sess_t0 = None
                    self._qf.end_session_if_open()
        finally:
            self._qf_pending_warm_bytes = 0
            _set_ev = getattr(qfe, "set_qf_eviction_state", None)
            if callable(_set_ev):
                _set_ev(self, "clean")
            else:
                self._qf_eviction_state = "clean"
                self._qf_evicted_since_last_session = False
            self._release_scratch_buffers()
            self._reset_run_cond_state()
            self._qf_conds_done = True

    def set_step_cache(self, t, diff_beta=0.0):
        if isinstance(t, bool):
            raise ValueError(f"qf_native: step_cache must be a finite number in [0.0, 1.0], got {t!r}")
        try:
            v = float(t)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"qf_native: step_cache must be a finite number in [0.0, 1.0], got {t!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"qf_native: step_cache={v!r} must be finite and in [0.0, 1.0]")
        beta = qfe.normalize_step_cache_diff_beta(diff_beta)
        self._step_cache = v
        self._step_cache_diff_beta = beta

    def set_block_cache(self, t):
        if isinstance(t, bool):
            raise ValueError(f"qf_native: block_cache must be a finite number in [0.0, 1.0], got {t!r}")
        try:
            v = float(t)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"qf_native: block_cache must be a finite number in [0.0, 1.0], got {t!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"qf_native: block_cache={v!r} must be finite and in [0.0, 1.0]")
        self._block_cache = v

    def set_attn_backend(self, v):
        if v is None or v == "":
            self._attn_backend = "i4xi8"
        elif isinstance(v, str):
            s = v.strip().lower()
            self._attn_backend = "i4xi8" if s == "auto" else (s if s else v)
        else:
            self._attn_backend = str(v)

    def set_sol_tau(self, v):
        if isinstance(v, str):
            try:
                self._sol_options = qf_sol.from_loader(sparse_attn=v)
                self._sol_tau = 1.0
                return
            except ValueError:
                pass
        self._sol_options = None
        try:
            self._sol_tau = float(v)
        except (TypeError, ValueError):
            self._sol_tau = 1.0

    def set_sol_options(self, options):
        if not isinstance(options, qf_sol.Options):
            raise TypeError("Sol options must be normalized before applying them")
        self._sol_options = options

    def set_video_enhance(self, on):
        self._video_enhance = bool(on)

    def set_refs_speedup(self, on):
        self._loader_refs_speedup = bool(on)

    _SESSION_DIALS = (
        "_step_cache", "_step_cache_diff_beta", "_block_cache", "_attn_backend", "_sol_tau",
        "_sol_options", "_video_enhance", "_cond_select_options", "_loader_refs_speedup",
        "_qf_parallel_cfg", "_qf_refine_steps", "_qf_refine_step_pct", "_qf_refine_step_anchor",
    )

    def _effective_cat_ratio(self, quality_enhance):
        """Return quality ratio: 1.0 when quality_enhance=True, else default (image/wan subclasses apply guards)."""
        return 1.0 if quality_enhance else _cp._CAT_KEEP_DEFAULT

    def _cached_cpu_schedule(self, transformer_options):
        sched = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        if sched is None:
            return None
        if torch.is_tensor(sched):
            is_inf = False
            try:
                is_inf = bool(sched.is_inference())
            except Exception:  # noqa: BLE001
                is_inf = False
            if not is_inf:
                try:
                    ver = int(getattr(sched, "_version", -1))
                except RuntimeError:
                    is_inf = True
            if is_inf:
                dev = getattr(sched, "device", None)
                if dev is not None and getattr(dev, "type", "cpu") == "cpu":
                    return tuple(float(v) for v in sched.detach().reshape(-1).tolist())
                # PyTorch inference tensors do not track _version; ComfyUI keeps sample_sigmas read-only
                # within a sampling run and _clear_schedule_cache() clears this cache on exit/error/unload.
                key = (id(sched), "inf", int(sched.numel()), int(sched.data_ptr()),
                       tuple(int(d) for d in sched.shape), tuple(int(s) for s in sched.stride()),
                       str(sched.dtype), str(dev))
            else:
                key = (id(sched), ver, int(sched.numel()))
            if (getattr(self, "_sched_cache_key", None) == key
                    and getattr(self, "_sched_src_ref", None) is sched):
                return getattr(self, "_sched_cache_vals", None)
            vals = tuple(float(v) for v in sched.detach().to("cpu", non_blocking=False).reshape(-1).tolist())
            self._sched_cache_key = key
            self._sched_src_ref = sched
            self._sched_cache_vals = vals
            return vals
        return tuple(float(v) for v in sched)

    def _stage_schedule(self, transformer_options, tag):
        sigmas = transformer_options.get("sample_sigmas") if isinstance(transformer_options, dict) else None
        if sigmas is None or len(sigmas) < 2:
            raise RuntimeError(
                f"qf_native {tag}: the sampler did not publish a sigma schedule "
                "(transformer_options['sample_sigmas']) - the engine session needs the step count. "
                "Use a stock KSampler / SamplerCustom on this model.")
        self._num_steps = len(sigmas) - 1
        self._stage_last_sigma = None
        try:
            cache_fn = getattr(self, "_cached_cpu_schedule", None)
            if callable(cache_fn):
                cpu_sched = cache_fn(transformer_options)
                first, last = cpu_sched[0], cpu_sched[-1]
            else:
                first, last = float(sigmas[0]), float(sigmas[-1])
        except (TypeError, ValueError, IndexError, KeyError):
            return None
        if first <= last:
            raise RuntimeError(
                f"qf_native {tag}: sigma schedule must be strictly DECREASING (got "
                f"{first:.4f}->{last:.4f}) - a non-decreasing schedule would drive the session backwards.")
        self._stage_last_sigma = float(last)
        return first, last

    def adopt_session_dials_from(self, src):
        for name in type(self)._SESSION_DIALS:
            if name in vars(src):
                setattr(self, name, vars(src)[name])

    def residency_opts(self):
        """Session options fragment across all families (optional cache thresholds + common dials)."""
        o = {}
        active_sampler = _qf_sampler_policy.get_active_sampler()
        is_stoch = bool(active_sampler is not None and active_sampler.is_stochastic)
        te = float(getattr(self, "_step_cache", 0.0) or 0.0)
        scb = float(getattr(self, "_step_cache_diff_beta", 0.0) or 0.0)
        tf = float(getattr(self, "_block_cache", 0.0) or 0.0)
        if not is_stoch:
            if te > 0.0:
                o["step_cache_thresh"] = te
                if scb > 0.0:
                    o["step_cache_diff_beta"] = scb
            if tf > 0.0:
                o["block_cache_thresh"] = tf
        rpin = getattr(self, "_qf_rank_pin", None)
        if rpin is not None:
            o["parallel_rank_pin"] = int(rpin)
        ref_fn = getattr(self, "_effective_refine_opts", None)
        if callable(ref_fn):
            ref_opts = ref_fn()
            if ref_opts:
                o.update(ref_opts)
        if getattr(self, "_run_has_refs", False) or self._has_ref_only_lora():
            qf_eng = getattr(self, "_qf", None)
            lib = getattr(qf_eng, "lib", None) if qf_eng is not None else None
            if (not qfe.is_real_or_versioned_engine_lib(lib)) or qfe.engine_supports_v030(lib):
                o["allow_empty_ref_step"] = True
        o.update(self.dial_opts())
        return o

    def dial_opts(self):
        """Common session options emitted for every family: attention_backend, quality ratio, optional sparse."""
        on = getattr(self, "_video_enhance", None)
        if on is None:
            raise RuntimeError(
                "QuantFunc: this model has no quality_enhance setting (the loader sets one on every model it "
                "builds; set_video_enhance was never called)")
        raw_v = getattr(self, "_attn_backend", None)
        if raw_v is None or raw_v == "":
            attn_backend = "i4xi8"
        elif isinstance(raw_v, str):
            s = raw_v.strip().lower()
            attn_backend = "i4xi8" if s == "auto" else (s if s else raw_v)
        else:
            attn_backend = str(raw_v)
        active_sampler = _qf_sampler_policy.get_active_sampler()
        is_stoch = bool(active_sampler is not None and active_sampler.is_stochastic)
        cat_ratio = float(self._effective_cat_ratio(on))
        if is_stoch:
            keep_cat = self._supports_x0_space_cat()
            if not keep_cat:
                cat_ratio = 1.0
            self._log_stochastic_guard_once(active_sampler, keep_cat=keep_cat)
        out = {
            "attention_backend": attn_backend,
            "cat_keep_ratio": cat_ratio,
        }
        options = getattr(self, "_sol_options", None)
        if options is None:
            options = qf_sol.from_loader(sol_tau=getattr(self, "_sol_tau", None))
        ns = getattr(self, "_num_steps", None)
        total_steps = ns if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0 else None
        raw_offset = getattr(self, "_qf_sparse_step_offset", 0)
        if isinstance(raw_offset, bool) or not isinstance(raw_offset, int) or raw_offset < 0:
            raise ValueError(f"QuantFunc: _qf_sparse_step_offset must be a non-negative int, got {raw_offset!r}")
        sparse = options.native(
            getattr(self, "model_sampling", None),
            total_steps=total_steps,
            step_offset=raw_offset,
        )
        if sparse is not None:
            out["sparse"] = sparse
        return out

    _QF_COMFY_SIDE_BASE_BYTES = 64 * 1024 * 1024
    _QF_COMFY_SIDE_LATENT_COPIES = 8
    _QF_COMFY_SIDE_COND_COPIES = 2
    _QF_COMFY_SIDE_ITEMSIZE = 2

    def _qf_comfy_side_bytes(self, input_shape, cond_shapes=None):
        n_lat = 1
        for d in list(input_shape):
            n_lat *= max(1, int(d))
        n_cond = 0
        for shapes in (cond_shapes or {}).values():
            for sh in (shapes or []):
                try:
                    n = 1
                    for d in list(sh):
                        n *= max(1, int(d))
                    n_cond += n
                except (TypeError, ValueError):
                    continue
        return int(self._QF_COMFY_SIDE_BASE_BYTES
                   + self._QF_COMFY_SIDE_ITEMSIZE * (n_lat * self._QF_COMFY_SIDE_LATENT_COPIES
                                                     + n_cond * self._QF_COMFY_SIDE_COND_COPIES))

    def _qf_engine_latent_dims(self, input_shape, *, strict=True):
        dims = [int(d) for d in input_shape]
        if len(dims) != 3 or dims[1] != 1:
            return dims
        request = _cp._QF_SAMPLING_GEOMETRY.get()
        ls = getattr(self, "latent_shapes", None)
        if request is not None and request[0] is self:
            ls = request[1]
        if ls:
            try:
                streams = [[int(d) for d in s] for s in ls]
                if streams and sum(math.prod(s[1:]) for s in streams) == dims[2]:
                    return [dims[0]] + streams[0][1:]
            except (TypeError, ValueError):
                pass
        if strict:
            raise RuntimeError(
                "QuantFunc packed AV demand requires current latent_shapes; "
                "invoke through ComfyUI's OUTER_SAMPLE hook or supply request geometry")
        return dims

    def extra_conds_shapes(self, **kwargs):
        base_fn = getattr(super(), "extra_conds_shapes", None)
        out = dict(base_fn(**kwargs)) if callable(base_fn) else {}
        cross_attn = kwargs.get("cross_attn")
        if torch.is_tensor(cross_attn):
            out["c_crossattn"] = tuple(int(d) for d in cross_attn.shape)
        return out

    def memory_required(self, input_shape, cond_shapes=None, **_kw):
        """Inference VRAM reserve: comfy-side copies + incremental engine working set (never triggers create)."""
        comfy_side = self._qf_comfy_side_bytes(input_shape, cond_shapes)
        lazy = eng = getattr(self, "_qf", None)
        need = 0
        cold_known = False
        cold_note = None
        if eng is not None:
            peek = getattr(eng, "ensure_if_cached", None)
            if callable(peek):
                eng = peek()
            if eng is not None:
                _eng_dims = self._qf_engine_latent_dims(input_shape)
                need = int(eng.vram_need_bytes(_eng_dims))
                self._qf_last_latent_dims = list(_eng_dims)
                self._qf_last_vram_need_bytes = need
            else:
                self._qf_last_latent_dims = list(self._qf_engine_latent_dims(input_shape, strict=False))
                cold = lazy.cold_vram_need_bytes()
                cold_note = cold.note
                if cold.bytes is not None:
                    # QFModelPatcher.model_size() already reports resident_weight_bytes to ComfyUI's
                    # LoadedModel (which adds model_size() - loaded_size()); report only the incremental
                    # working-set floor here so cold eviction targets ~1x instead of ~2.1x.
                    cold_known = True
                    need = int(cold.working_set_floor_bytes or 0)
        floor = int(super().memory_required(
            self._qf_engine_latent_dims(input_shape, strict=False),
            cond_shapes=cond_shapes or {})) if (eng is None and not cold_known) else 0
        dev = getattr(self, "device", None)
        if getattr(dev, "type", None) != "cuda":
            patcher = getattr(self, "current_patcher", None)
            cand = getattr(patcher, "load_device", None) if patcher is not None else None
            if getattr(cand, "type", None) != "cuda":
                cand = getattr(self, "_qf_load_device", None)
            if cand is not None:
                dev = cand
        budget = int(getattr(lazy, "vram_budget_bytes", 0) or 0) if lazy is not None else 0
        wddm_delta = (int(qfe.wddm_safety_margin_delta_bytes(dev, vram_budget_bytes=budget))
                      if (eng is not None or cold_known) else 0)
        total = int(max(floor, comfy_side + need + wddm_delta))
        sig = (tuple(int(d) for d in input_shape), comfy_side, need, floor, wddm_delta, eng is None, cold_known)
        if sig != getattr(self, "_qf_ledger_last", None):
            self._qf_ledger_last = sig
            try:
                hold = f"{int(eng.resident_vram_bytes()) >> 20} MB" if eng is not None else "0 MB"
            except Exception as error:  # noqa: BLE001
                hold = f"unknown ({type(error).__name__}: {error})"
            wddm_note = f", wddm delta {wddm_delta >> 20} MB" if wddm_delta else ""
            qfe.info(
                "[qf_native] VRAM ledger: memory_required%s = %d MB (comfy-side %d MB, engine need %d MB%s%s); "
                "engine hold %s"
                % (list(sig[0]), total >> 20, comfy_side >> 20, need >> 20,
                   (" (cold: incremental working set; resident weights reported via model_size)"
                    if cold_known else
                    " (cold: no pipeline yet; the engine's need is %s: comfy's own estimate %d MB is the floor)"
                    % (cold_note, floor >> 20) if cold_note else
                    " (cold: no pipeline yet; comfy's own estimate %d MB is the floor)" % (floor >> 20))
                   if eng is None else
                   ("" if need else " (0: covered by what it holds, or nothing measured yet)"),
                   wddm_note,
                   hold), flush=True)
        return total

    def _sigma_step_index(self, sigma, sig_all, transformer_options, sig_cur=None):
        step_index = self._step_i
        cpu_sched = self._cached_cpu_schedule(transformer_options)
        if cpu_sched is not None and len(cpu_sched) >= 2:
            if sig_cur is not None:
                cur = float(sig_cur)
            else:
                cur = self._extract_sigma_values(sigma, sig_all)[0]
            step_index = min(range(len(cpu_sched) - 1), key=lambda k: abs(cpu_sched[k] - cur))
        return step_index

    @staticmethod
    def _extract_sigma_values(sigma, sig_all):
        """Read sigma scalar(s) once per step before launching batch groups (avoids mid-CFG GPU->CPU sync)."""
        seq = sigma if (sig_all is None and isinstance(sigma, (list, tuple))) else sig_all
        if seq is None:
            return (float(sigma),)
        if torch.is_tensor(seq):
            if seq.numel() <= 0:
                return (float(sigma),)
            return tuple(float(v) for v in seq.detach().to("cpu", non_blocking=False).reshape(-1).tolist())
        vals = tuple(float(v) for v in seq)
        return vals if vals else (float(sigma),)

    def _recover_after_error(self, exc=None, *, is_oom=None, session_begin_failed=False):
        """Close active native session, clear transient scratch/caches, and release VRAM on OOM."""
        if exc is not None:
            try:
                import weakref as _wr  # noqa: PLC0415
                rec_refs = getattr(exc, "_qf_recovered_refs", None)
                if rec_refs is None:
                    rec_refs = []
                    exc._qf_recovered_refs = rec_refs
                alive = [r for r in rec_refs if r() is not None]
                rec_refs[:] = alive
                if any(r() is self for r in alive):
                    return
                rec_refs.append(_wr.ref(self))
            except Exception:  # noqa: BLE001
                pass

        eng = getattr(self, "_qf", None)
        was_open = False
        closed = True
        _log_obj = getattr(_cp, "_log", None)
        if eng is not None and callable(getattr(eng, "end_session_if_open", None)):
            try:
                res = eng.end_session_if_open()
                if isinstance(res, tuple) and len(res) == 2:
                    was_open, closed = bool(res[0]), bool(res[1])
            except Exception as close_exc:  # noqa: BLE001
                closed = False
                if _log_obj is not None:
                    _log_obj.warning("[qf_native] session close during error recovery failed: %s", close_exc)
        if hasattr(self, "_qf_needs_begin"):
            self._qf_needs_begin = True
        rel_fn = getattr(self, "_release_scratch_buffers", None)
        if callable(rel_fn):
            try:
                rel_fn()
            except Exception:  # noqa: BLE001
                pass
        else:
            clr_fn = getattr(self, "_clear_schedule_cache", None)
            if callable(clr_fn):
                try:
                    clr_fn()
                except Exception:  # noqa: BLE001
                    pass
        cfg_clr_fn = getattr(self, "_clear_pending_cfg_state", None)
        if callable(cfg_clr_fn):
            try:
                cfg_clr_fn(clear_session_cfg=True)
            except Exception:  # noqa: BLE001
                pass
        if hasattr(self, "_qf_conds_done"):
            self._qf_conds_done = True

        oom_fn = getattr(qfe, "is_oom_exception", None)
        eff_oom = bool(is_oom) if is_oom is not None else bool(callable(oom_fn) and oom_fn(exc))
        res_dev_fn = getattr(self, "_resolve_stage_cuda_device", None)
        cuda_dev = res_dev_fn() if callable(res_dev_fn) else None
        if eng is None:
            return

        if session_begin_failed and not was_open:
            auth_cls = getattr(qfe, "_AuthRuntimeError", None)
            is_auth = auth_cls is not None and isinstance(exc, auth_cls)
            ref_pending_fn = getattr(eng, "reference_audio_pending", None)
            ref_pending = False
            if callable(ref_pending_fn):
                try:
                    ref_pending = bool(ref_pending_fn())
                except Exception:  # noqa: BLE001
                    ref_pending = True
            if ref_pending:
                sync_fn = getattr(eng, "unload_sync", None)
                if callable(sync_fn):
                    try:
                        if int(sync_fn()) == qfe.QF_OK:
                            ref_pending = False
                            self._audio_reference = None
                            self._audio_reference_bound = False
                            self._audio_reference_begin_failed = False
                    except Exception as sync_exc:  # noqa: BLE001
                        if _log_obj is not None:
                            _log_obj.warning("[qf_native] ref-audio unload_sync during recovery failed: %s", sync_exc)
            if not ref_pending:
                reset_fn = getattr(self, "_reset_run_cond_state", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:  # noqa: BLE001
                        pass
            if not is_auth and not ref_pending:
                try:
                    if eff_oom:
                        offload_fn = getattr(qfe, "offload_handle_vram_with_oom_fallback", None)
                        if callable(offload_fn):
                            _freed, retired = offload_fn(eng, qfe.QF_UINT64_MAX, allow_retire=True)
                        elif callable(getattr(eng, "unload_vram", None)):
                            eng.unload_vram(qfe.QF_UINT64_MAX)
                            retired = False
                        else:
                            retired = False
                        _ev_st = "clean" if retired else "evicted"
                        _set_ev = getattr(qfe, "set_qf_eviction_state", None)
                        if callable(_set_ev):
                            _set_ev(self, _ev_st)
                        else:
                            self._qf_eviction_state = _ev_st
                            self._qf_evicted_since_last_session = not retired
                        self._qf_pending_warm_bytes = 0
                    elif callable(getattr(eng, "unload_vram", None)):
                        eng.unload_vram(0)
                except Exception as ul_exc:  # noqa: BLE001
                    if _log_obj is not None:
                        _log_obj.warning("[qf_native] session-begin recovery unload skipped: %s", ul_exc)
                if eff_oom and cuda_dev is not None:
                    try:
                        if torch.cuda.is_available():
                            with torch.cuda.device(cuda_dev):
                                torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
            return

        reset_fn = getattr(self, "_reset_run_cond_state", None)
        if closed and callable(reset_fn):
            try:
                reset_fn()
            except Exception:  # noqa: BLE001
                pass
        if eff_oom and cuda_dev is not None and closed:
            try:
                offload_fn = getattr(qfe, "offload_handle_vram_with_oom_fallback", None)
                if callable(offload_fn):
                    _freed, retired = offload_fn(eng, qfe.QF_UINT64_MAX, allow_retire=True)
                elif callable(getattr(eng, "unload_vram", None)):
                    eng.unload_vram(qfe.QF_UINT64_MAX)
                    retired = False
                else:
                    retired = False
                _ev_st = "clean" if retired else "evicted"
                _set_ev = getattr(qfe, "set_qf_eviction_state", None)
                if callable(_set_ev):
                    _set_ev(self, _ev_st)
                else:
                    self._qf_eviction_state = _ev_st
                    self._qf_evicted_since_last_session = not retired
                self._qf_pending_warm_bytes = 0
            except Exception as ul_exc:  # noqa: BLE001
                if _log_obj is not None:
                    _log_obj.warning("[qf_native] OOM recovery unload skipped: %s", ul_exc)
            try:
                if torch.cuda.is_available():
                    with torch.cuda.device(cuda_dev):
                        torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def _call_denoise_step(self, p, fail_prefix, fn_name="qf_xfm_step"):
        lib = self._qf.lib
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = (
            _active_cm_fn(*(_keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))))
            if callable(_active_cm_fn)
            else None
        )
        try:
            if _active_cm is not None:
                _active_cm.__enter__()
            try:
                _abi = globals().get("_cabi") or globals().get("ctypes")
                _begin_nc = getattr(self._qf, "_begin_native_call", None)
                _end_nc = getattr(self._qf, "_end_native_call", None)
                if callable(_begin_nc) and callable(_end_nc):
                    _begin_nc(missing_msg=f"{fail_prefix}: no live transformer")
                    try:
                        st = getattr(lib, fn_name)(self._qf.current_session, _abi.byref(p))
                    finally:
                        _end_nc()
                else:
                    st = getattr(lib, fn_name)(self._qf.current_session, _abi.byref(p))
            finally:
                if _active_cm is not None:
                    _active_cm.__exit__(None, None, None)
        except Exception as exc:
            self._recover_after_error(exc)
            raise
        if st != qfe.QF_OK:
            cancel_code = getattr(qfe, "QF_ERR_CANCELLED", None)
            if cancel_code is not None and st == cancel_code:
                self._recover_after_error(is_oom=False)
                import comfy.model_management as _cmm  # noqa: PLC0415
                _cmm.throw_exception_if_processing_interrupted()
                raise _cmm.InterruptProcessingException()
            err = qfe.last_err(lib)
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            if auth_code is not None and st == auth_code:
                if "QF_KEY_CHANGED" in str(err or ""):
                    _target_h = getattr(self._qf, "_real", self._qf)
                    if _target_h is not None:
                        try:
                            _target_h.applied_api_key_epoch = -1
                        except Exception:  # noqa: BLE001
                            pass
                fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                if callable(fmt_auth):
                    key_hint = (
                        f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                        f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                    )
                    auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                    auth_exc = auth_cls(fmt_auth(err, key_hint, emit_event=True))
                    self._recover_after_error(auth_exc, is_oom=False)
                    raise auth_exc
            step_exc = qfe.make_status_runtime_error(f"{fail_prefix} failed: {err}", st)
            self._recover_after_error(step_exc)
            raise step_exc

    def _call_denoise_step_av(self, mp, fail_prefix):
        lib = self._qf.lib
        _keep_fn = getattr(self, "_stage_keep_objects", None)
        _active_cm_fn = getattr(qfe, "active_stage_patchers", None)
        _active_cm = (
            _active_cm_fn(*(_keep_fn() if callable(_keep_fn) else (self, getattr(self, "_qf", None))))
            if callable(_active_cm_fn)
            else None
        )
        try:
            if _active_cm is not None:
                _active_cm.__enter__()
            try:
                _abi = globals().get("_cabi") or globals().get("ctypes")
                _begin_nc = getattr(self._qf, "_begin_native_call", None)
                _end_nc = getattr(self._qf, "_end_native_call", None)
                if callable(_begin_nc) and callable(_end_nc):
                    _begin_nc(missing_msg=f"{fail_prefix}: no live transformer")
                    try:
                        st = lib.qf_xfm_step_av(self._qf.current_session, _abi.byref(mp))
                    finally:
                        _end_nc()
                else:
                    st = lib.qf_xfm_step_av(self._qf.current_session, _abi.byref(mp))
            finally:
                if _active_cm is not None:
                    _active_cm.__exit__(None, None, None)
        except Exception as exc:
            self._recover_after_error(exc)
            raise
        if st != qfe.QF_OK:
            cancel_code = getattr(qfe, "QF_ERR_CANCELLED", None)
            if cancel_code is not None and st == cancel_code:
                self._recover_after_error(is_oom=False)
                import comfy.model_management as _cmm  # noqa: PLC0415
                _cmm.throw_exception_if_processing_interrupted()
                raise _cmm.InterruptProcessingException()
            err = qfe.last_err(lib)
            auth_code = getattr(qfe, "QF_ERR_AUTH", None)
            if auth_code is not None and st == auth_code:
                if "QF_KEY_CHANGED" in str(err or ""):
                    _target_h = getattr(self._qf, "_real", self._qf)
                    if _target_h is not None:
                        try:
                            _target_h.applied_api_key_epoch = -1
                        except Exception:  # noqa: BLE001
                            pass
                fmt_auth = getattr(qfe, "_format_license_auth_error", None)
                if callable(fmt_auth):
                    key_hint = (
                        f"bin/{getattr(qfe, '_BIN_SUBDIR', 'linux')}"
                        f"/{getattr(qfe, '_KEYFILE_BASENAME', 'config.json')}"
                    )
                    auth_cls = getattr(qfe, "_AuthRuntimeError", RuntimeError)
                    auth_exc = auth_cls(fmt_auth(err, key_hint, emit_event=True))
                    self._recover_after_error(auth_exc, is_oom=False)
                    raise auth_exc
            step_exc = qfe.make_status_runtime_error(f"{fail_prefix} failed: {err}", st)
            self._recover_after_error(step_exc)
            raise step_exc

    def build_step_params(self, xi, oi, ci, step_index, ctx_key, sig_i, dev):
        """Construct populated QFStepParams for one B=1 group forward without CUDA stream sync."""
        _abi = globals().get("_cabi") or globals().get("ctypes")
        p = qfe.QFStepParams()
        _abi.memset(_abi.byref(p), 0, _abi.sizeof(p))
        p.struct_size = _abi.sizeof(p)
        p.latent_in = xi.data_ptr()
        p.velocity_out = oi.data_ptr()
        p.velocity_out_capacity = oi.numel() * oi.element_size()
        p.dims[:xi.dim()] = list(xi.shape)
        p.dtype = _cp._qf_dtype(xi.dtype)
        p.sigma = sig_i
        p.step_index = step_index
        p.total_steps = self._num_steps
        p.context = ci.data_ptr()
        p.context_dims = (_abi.c_int32 * len(ci.shape))(*ci.shape)
        p.context_dtype = _cp._qf_dtype(ci.dtype)
        p.cfg_context_key = ctx_key
        _dev = dev if getattr(dev, "type", None) == "cuda" else getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _ps_fn = getattr(_cp, "_resolve_producer_stream_ptr", None)
        p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
        return p


@qfe.console_safe_methods
class QFImageSessionModel(QFSessionModelMixin):
    """Shared image-family model wrapper across image diffusion families."""

    _TAG = ""
    _NO_COND_HINT = ""
    _REFUSED_HINT = ""
    _ENGINE_IGNORED_COND_KEYS = ()
    _CHECK_STEP_CHANNELS_AND_CTX = False
    _CAT_KEEP_VALUE = _cp._CAT_KEEP_IMAGE

    def __init__(self, model_config, engine, device=None):
        super().__init__(model_config, device=device)
        self._init_session_state(engine, arm_concat_channels=int(self.latent_format.latent_channels))

    def _reset_run_cond_state(self):
        super()._reset_run_cond_state()
        self._run_has_refs = False
        self._run_batch = 1
        self._run_single_cond_group = True
        self._begin_ref_latents = None

    def _release_run_tensor_refs(self):
        super()._release_run_tensor_refs()
        self._begin_ref_latents = None

    def _effective_cat_ratio(self, quality_enhance):
        """Image quality ratio: 1.0 when quality_enhance=True, refs present, batch!=1, or multi-cond CFG."""
        if quality_enhance:
            return 1.0
        if (getattr(self, "_run_has_refs", False)
                or getattr(self, "_run_batch", 1) != 1
                or not getattr(self, "_run_single_cond_group", True)):
            return 1.0
        return float(self._CAT_KEEP_VALUE)

    def _check_conds(self, kwargs):
        """Per-family run-start conditioning validation (default: no-op)."""

    def _prepare_begin_context(self, xin, ctx, transformer_options, kwargs):
        """Capture batch, CFG, and reference-image guards before _begin() (subclasses must call super())."""
        batch = int(xin.shape[0]) if getattr(xin, "ndim", 0) >= 1 else 1
        cou = transformer_options.get("cond_or_uncond") if isinstance(transformer_options, dict) else None
        cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
        payload = kwargs.get("minimax_payload")
        payload_has_refs = isinstance(payload, dict) and bool(payload.get("refs"))
        self._run_has_refs = (
            bool(kwargs.get("ref_latents"))
            or bool(getattr(self, "_run_extra_cond_refs", None))
            or payload_has_refs
            or bool(getattr(self, "_run_extra_minimax_payload", None))
            or bool(getattr(self, "_run_has_refs", False))
        )
        if getattr(self, "_begin_ref_latents", None) is None and getattr(self, "_run_extra_cond_refs", None):
            self._begin_ref_latents = list(self._run_extra_cond_refs)
        self._run_batch = batch
        self._run_single_cond_group = (
            batch == 1
            and (cou is None or len(cou) <= 1)
            and (cuuids is None or len(cuuids) <= 1)
        )

    def extra_conds(self, **kwargs):
        self._begin_extra_conds_guard(self._TAG, noise=kwargs.get("noise"))
        try:
            self._reject_ignored_conds(kwargs, self._TAG, self._REFUSED_HINT)
            if (
                "attention_mask" in self._ENGINE_IGNORED_COND_KEYS
                and kwargs.get("attention_mask") is not None
            ):
                kwargs = {k: v for k, v in kwargs.items() if k != "attention_mask"}
            self._check_conds(kwargs)
            out = super().extra_conds(**kwargs)
            cross_attn = kwargs.get("cross_attn", None)
            if cross_attn is not None:
                if "c_crossattn" in out and out["c_crossattn"] is not None:
                    ca_val = getattr(out["c_crossattn"], "cond", cross_attn)
                    out.update(self._make_cfg_crossattn_cond(ca_val))
                self._max_ctx_seq = max(self._max_ctx_seq, int(cross_attn.shape[1]))
            return out
        except BaseException:
            self._reset_run_cond_state()
            self._qf_conds_done = True
            raise

    def _cond_select_session_opts(self):
        """Return optional condition-selection session options for step-ref models."""
        cp_opts = self._effective_cond_select_options()
        if cp_opts is None or not cp_opts.config.enabled:
            return {}
        from ..cond_select import _facade_ns as qf_cond_select  # noqa: PLC0415

        return qf_cond_select.build_step_ref_session_opts(
            cp_opts, getattr(self, "_begin_ref_latents", None)
        )

    def _validate_latent_geometry(self, xin):
        """Optional per-family latent geometry guard run before _begin() (default: no-op)."""

    def _begin(self, x_group, ctx_group):
        scale = int(self.latent_format.spacial_downscale_ratio)
        max_seq = max(self._max_ctx_seq, int(ctx_group.shape[1]))
        opts = dict(self.residency_opts())
        extra_opts = self._cond_select_session_opts()
        if extra_opts:
            opts.update(extra_opts)
        session = self._open_native_session(
            self._TAG,
            (int(ctx_group.shape[0]), max_seq, int(ctx_group.shape[2])),
            _cp._qf_dtype(ctx_group.dtype),
            int(x_group.shape[-1]) * scale,
            int(x_group.shape[-2]) * scale,
            opts,
            latent_dims=tuple(int(d) for d in x_group.shape),
        )
        qfe.info(f"[qf_native] {self._TAG.upper()} SESSION OPEN handle={session.value:#x} steps={self._num_steps} "
                 f"latent={tuple(x_group.shape)} cond={tuple(ctx_group.shape)}")

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        self._qf_conds_done = True
        sigma = t
        ctx = c_crossattn
        if ctx is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but the native session consumes no "
                "control input - it would be silently ignored, so it is refused.")
        if c_concat is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: c_concat conditioning is not part of the {self._TAG} seam - remove "
                "the node feeding it.")
        try:
            dev = x.device
            step_dtype_fn = getattr(self, "_step_input_dtype", None)
            step_dtype = step_dtype_fn(x) if callable(step_dtype_fn) else torch.bfloat16
            x_bf = x if x.dtype == step_dtype else x.to(step_dtype)
            if getattr(self, "_CHECK_STEP_CHANNELS_AND_CTX", False):
                if int(x_bf.shape[1]) != self._latent_channels:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: latent channels={int(x_bf.shape[1])} != {self._latent_channels}"
                    )
                if ctx.ndim != 3:
                    raise RuntimeError(
                        f"qf_native {self._TAG}: c_crossattn must be 3-D [B, S, D] (got {tuple(ctx.shape)})"
                    )
            if ctx.dtype != step_dtype or ctx.device != dev:
                ctx = ctx.to(device=dev, dtype=step_dtype)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            xin = x_bf
            batch = int(xin.shape[0])
            self._max_ctx_seq = max(int(getattr(self, "_max_ctx_seq", 0) or 0), int(ctx.shape[1]))
            cuuids = transformer_options.get("uuids") if isinstance(transformer_options, dict) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_vals[0])
            fill_slots = bool(getattr(self, "_FILL_STEP_REF_SLOTS", False))
            pre_parsed = None
            step0_b2_refused = False
            if getattr(self, "_qf_needs_begin", True) or self._qf.current_session is None:
                self._validate_latent_geometry(xin)
                self._stage_schedule(transformer_options, self._TAG)
                self._prepare_begin_context(xin, ctx, transformer_options, kwargs)
                pre_parsed, step0_b2_refused = self._prepare_step0_b2_cfg_pair(
                    batch,
                    ctx,
                    transformer_options,
                    kwargs,
                    sig_vals=sig_vals,
                    trim_by_mask=True,
                    reset_existing=True,
                    fill_slots=fill_slots,
                )
                self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs))
                self._qf_needs_begin = False
            self._out = self._ensure_scratch("_out", xin.shape, xin.dtype, xin.device)
            dispatched = (not step0_b2_refused) and self._dispatch_cfg_parallel_b2(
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
                fill_slots=fill_slots,
                squeeze_t1=(xin.dim() == 5 and int(xin.shape[2]) == 1),
                reopen_begin_fn=lambda: self._begin(xin[0:1], self._slice_ctx_row(ctx, 0, kwargs)),
                pre_parsed=pre_parsed,
            )
            if not dispatched:
                chunks, b_lat, _ = self._resolve_batch_chunk_mapping(batch, transformer_options)
                for i in range(batch):
                    _cp._interrupt_poll_end_session_on_raise(self._qf)
                    xi = xin[i:i + 1].contiguous()
                    oi = self._out[i:i + 1]
                    if xi.dim() == 5 and xi.shape[2] == 1:
                        xi = xi.squeeze(2).contiguous()
                        oi = oi.squeeze(2)
                    ci = self._slice_ctx_row(ctx, i, kwargs)
                    cuid = self._resolve_item_ctx_key(cuuids, i, b_lat, chunks)
                    ctx_key = self._ctx_key_assigner.key(cuid)
                    sig_i = sig_vals[i] if len(sig_vals) >= batch else sig_vals[0]
                    _abi = globals().get("_cabi") or globals().get("ctypes")
                    p = qfe.QFStepParams()
                    _abi.memset(_abi.byref(p), 0, _abi.sizeof(p))
                    p.struct_size = _abi.sizeof(p)
                    p.latent_in = xi.data_ptr()
                    p.velocity_out = oi.data_ptr()
                    p.velocity_out_capacity = oi.numel() * oi.element_size()
                    p.dims[:xi.dim()] = list(xi.shape)
                    p.dtype = _cp._qf_dtype(xi.dtype)
                    p.sigma = sig_i
                    p.step_index = step_index
                    p.total_steps = self._num_steps
                    p.context = ci.data_ptr()
                    p.context_dims = (_abi.c_int32 * len(ci.shape))(*ci.shape)
                    p.context_dtype = _cp._qf_dtype(ci.dtype)
                    p.cfg_context_key = ctx_key
                    _dev = dev if getattr(dev, "type", None) == "cuda" else getattr(self, "device", None)
                    if _dev is None or getattr(_dev, "type", None) != "cuda":
                        _did = getattr(getattr(self, "_qf", None), "device_id", None)
                        _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
                    _ps_fn = getattr(_cp, "_resolve_producer_stream_ptr", None)
                    p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
                    self._denoise_group(p, i, xi, ci, kwargs, step_index, ctx_key)
                    self._qf.step_count += 1
                    self._sess_denoise += 1
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self.model_sampling.calculate_denoised(sigma, self._out.float(), x)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def _denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key):
        self._call_denoise_step(p, f"{self._TAG} qf_xfm_step[step={step_index},group={i},key={ctx_key}]")

    def _require_step_refs_support(self, kwargs, *, key="reference_latents", detail=""):
        if kwargs.get(key) is not None:
            dev = getattr(self, "device", None)
            dev_id = dev.index if getattr(dev, "type", None) == "cuda" and dev.index is not None else None
            if not hasattr(qfe.load_lib(device_id=dev_id), "qf_xfm_step_refs"):
                extra = f" ({detail})" if detail else ""
                raise RuntimeError(
                    f"qf_native {self._TAG}: {key} are wired{extra}, but the loaded QuantFunc engine "
                    f"has no qf_xfm_step_refs - update the QuantFunc engine.")

    def _denoise_group_with_refs(self, p, i, xi, ci, kwargs, step_index, ctx_key, *, fill_slots=True):
        refs = kwargs.get("ref_latents", None) or []
        if not refs:
            return QFImageSessionModel._denoise_group(self, p, i, xi, ci, kwargs, step_index, ctx_key)
        n = len(refs)
        if n > qfe.QF_MAX_STEP_REFS:
            self._qf.end_session_if_open()
            raise RuntimeError(
                f"qf_native {self._TAG}: at most {qfe.QF_MAX_STEP_REFS} reference latents supported (got {n})")
        group_b = int(p.dims[0]) if int(p.dims[0]) > 0 else int(xi.shape[0])
        if group_b == 2:
            for r in refs:
                if int(r.shape[0]) not in (1, 2):
                    self._qf.end_session_if_open()
                    raise RuntimeError(
                        f"qf_native {self._TAG}: B=2 reference latents require batch 1 or 2 "
                        f"(got {tuple(r.shape)})"
                    )
            ref_i = [
                (r[0:2] if int(r.shape[0]) > 1 else r).to(device=xi.device, dtype=xi.dtype).contiguous()
                for r in refs
            ]
        else:
            ref_i = [
                (r[i:i + 1] if int(r.shape[0]) > 1 else r).to(device=xi.device, dtype=xi.dtype).contiguous()
                for r in refs
            ]
        if any(t.dim() != _cp._STEP_REF_LATENT_NDIM for t in ref_i):
            self._qf.end_session_if_open()
            raise RuntimeError(
                f"qf_native {self._TAG}: reference latents must be 4-D [B, C, h, w]; got "
                f"{[tuple(t.shape) for t in ref_i]}")
        _abi = globals().get("_cabi") or globals().get("ctypes")
        rp = qfe.QFStepRefsParams()
        _abi.memset(_abi.byref(rp), 0, _abi.sizeof(rp))
        rp.struct_size = _abi.sizeof(rp)
        rp.base = p
        ptrs = (_abi.c_void_p * n)(*[t.data_ptr() for t in ref_i])
        flat = [int(v) for t in ref_i for v in t.shape]
        dims = (_abi.c_int32 * len(flat))(*flat)
        if fill_slots:
            if group_b == 2:
                seq_cap = getattr(self, "_active_b2_min_ctx_seq", None)
                if seq_cap is None:
                    seq_cap = int(ci.shape[1]) if ci is not None else 0
                ok_slots, clean_slots = self._validate_b2_image_slots_compat(kwargs, seq_cap, seq_cap)
                if not ok_slots:
                    self._qf.end_session_if_open()
                    raise RuntimeError(
                        f"qf_native {self._TAG}: inconsistent or out-of-range image_slots for B=2 step_refs "
                        f"(min_ctx_seq={seq_cap})"
                    )
                slots = (list(clean_slots or []) + [int(seq_cap)] * n)[:n]
            else:
                raw_slots = kwargs.get("image_slots", None)
                ok_slots, rows = self._normalize_image_slots_rows(raw_slots)
                if not ok_slots:
                    self._qf.end_session_if_open()
                    raise RuntimeError(f"qf_native {self._TAG}: invalid image_slots for step_refs")
                if rows is None:
                    item_slots = []
                elif len(rows) == 1:
                    item_slots = list(rows[0])
                elif i < len(rows):
                    item_slots = list(rows[i])
                else:
                    self._qf.end_session_if_open()
                    raise RuntimeError(
                        f"qf_native {self._TAG}: image_slots row count {len(rows)} does not cover batch group {i}"
                    )
                slots = (item_slots + [int(ci.shape[1])] * n)[:n]
            sl = (_abi.c_int32 * n)(*[int(v) for v in slots])
        else:
            sl = (_abi.c_int32 * n)()
        rp.num_refs = n
        rp.ref_latents = _abi.cast(ptrs, _abi.POINTER(_abi.c_void_p))
        rp.ref_dims = _abi.cast(dims, _abi.POINTER(_abi.c_int32))
        rp.image_slots = _abi.cast(sl, _abi.POINTER(_abi.c_int32))
        self._call_denoise_step(
            rp, f"{self._TAG} qf_xfm_step_refs[step={step_index},group={i},key={ctx_key},refs={n}]",
            fn_name="qf_xfm_step_refs")

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG.upper(), "qf_xfm_step")
        return super().process_latent_out(latent)


@qfe.console_safe_methods
class QFAVSessionModel(QFSessionModelMixin):
    """Shared joint audio+video session template (MiniMax-H3, LTX-2.5 AV)."""

    def _unpack_av_latent(self, x):
        nested = getattr(x, "is_nested", False)
        if nested:
            streams = x.unbind()
            return True, streams[0], streams[1]
        ls = getattr(self, "latent_shapes", None)
        if not ls or len(ls) < 2:
            raise RuntimeError(
                f"qf_native {self._TAG}: packed latent (shape={tuple(getattr(x, 'shape', ()))}) "
                f"but model.latent_shapes is unset.")
        n = int(math.prod(ls[0][1:]))
        xf = x.reshape(int(x.shape[0]), -1)
        video_shape, audio_shape = list(ls[0]), list(ls[1])
        video_shape[0] = audio_shape[0] = int(x.shape[0])
        return False, xf[:, :n].reshape(video_shape), xf[:, n:].reshape(audio_shape)

    def _execute_av_group_step(self, *, vid_in, vid_dims, vid_out, aud_in, aud_dims, aud_out,
                               vi, sig_i, step_index, ctx_key, audio_scale, ref_active, group_i):
        _cp._interrupt_poll_end_session_on_raise(self._qf)
        _abi = globals().get("_cabi") or globals().get("ctypes")
        p = qfe.QFStepParams()
        _abi.memset(_abi.byref(p), 0, _abi.sizeof(p))
        p.struct_size = _abi.sizeof(p)
        p.latent_in = vid_in.data_ptr()
        p.velocity_out = vid_out.data_ptr()
        p.velocity_out_capacity = vid_out.numel() * vid_out.element_size()
        p.dims[:len(vid_dims)] = list(vid_dims)
        p.dtype = _cp._qf_dtype(vid_in.dtype)
        p.sigma = sig_i
        p.step_index = step_index
        p.total_steps = self._num_steps
        p.context = vi.data_ptr()
        p.context_dims = (_abi.c_int32 * len(vi.shape))(*vi.shape)
        p.context_dtype = _cp._qf_dtype(vi.dtype)
        p.cfg_context_key = ctx_key
        _dev = getattr(vid_in, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _dev = getattr(self, "device", None)
        if _dev is None or getattr(_dev, "type", None) != "cuda":
            _did = getattr(getattr(self, "_qf", None), "device_id", None)
            _dev = _did if isinstance(_did, int) and not isinstance(_did, bool) and _did >= 0 else None
        _ps_fn = getattr(_cp, "_resolve_producer_stream_ptr", None)
        p.producer_stream = _ps_fn(_dev) if _ps_fn is not None else 0
        mp = qfe.QFStepAvParams()
        _abi.memset(_abi.byref(mp), 0, _abi.sizeof(mp))
        mp.struct_size = _abi.sizeof(mp)
        mp.base = p
        mp.audio_latent_in = aud_in.data_ptr()
        mp.audio_velocity_out = aud_out.data_ptr()
        mp.audio_velocity_out_capacity = aud_out.numel() * aud_out.element_size()
        mp.audio_dims[:len(aud_dims)] = list(aud_dims)
        mp.audio_dtype = _cp._qf_dtype(aud_in.dtype)
        mp.audio_scale = float(audio_scale)
        mp.audio_reference_active = 1 if ref_active else 0
        self._call_denoise_step_av(mp, f"{self._TAG} qf_xfm_step_av[step={step_index},group={group_i}]")
        self._qf.step_count += 1
        self._sess_denoise += 1

    def _av_unpack_and_validate(self, x, c_crossattn, transformer_options):
        raise NotImplementedError

    def _av_prepare_session(self, x_vid, x_audio, vemb, transformer_options, kwargs, opening, sig_vals=None):
        raise NotImplementedError

    def _av_step_tensors(self, x_vid, x_audio, vemb, meta, sigma, sig_all, transformer_options, kwargs, step_index,
                         sig_vals=None):
        raise NotImplementedError

    def _av_repack_output(self, out_vid, out_audio, meta, sigma):
        if meta.nested:
            den_v = self.model_sampling.calculate_denoised(sigma, out_vid.float(), meta.orig_video)
            den_a = self.model_sampling.calculate_denoised(sigma, out_audio.float(), meta.orig_audio)
            return comfy.nested_tensor.NestedTensor((den_v, den_a))
        batch = int(out_vid.shape[0])
        vel_flat = torch.cat([out_vid.reshape(batch, -1), out_audio.reshape(batch, -1)], dim=1).reshape(
            meta.orig_x.shape)
        return self.model_sampling.calculate_denoised(sigma, vel_flat.float(), meta.orig_x)

    def _apply_model(self, x, t, c_concat=None, c_crossattn=None, control=None,
                     transformer_options={}, **kwargs):
        self._qf_conds_done = True
        sigma = t
        if c_crossattn is None:
            raise RuntimeError(f"qf_native {self._TAG}: no c_crossattn cond - {self._NO_COND_HINT}")
        if control is not None:
            raise RuntimeError(
                f"qf_native {self._TAG}: a ControlNet is wired, but this seam does not consume control hints.")
        opening = False
        sig_all = None
        sig_vals = None
        try:
            x_vid, x_audio, vemb, meta = self._av_unpack_and_validate(x, c_crossattn, transformer_options)
            opening = self._qf.current_session is None or getattr(self, "_qf_needs_begin", False)
            sig_all = sigma.reshape(-1) if torch.is_tensor(sigma) else None
            sig_vals = self._extract_sigma_values(sigma, sig_all)
            self._av_prepare_session(x_vid, x_audio, vemb, transformer_options, kwargs, opening, sig_vals=sig_vals)
        except BaseException as exc:
            oom_fn = getattr(qfe, "is_oom_exception", None)
            if opening or (callable(oom_fn) and oom_fn(exc)):
                self._recover_after_error(exc)
            raise
        try:
            step_index = self._sigma_step_index(sigma, sig_all, transformer_options, sig_vals[0])
            out_vid, out_audio = self._av_step_tensors(
                x_vid, x_audio, vemb, meta, sigma, sig_all, transformer_options, kwargs, step_index,
                sig_vals=sig_vals)
            self._step_i += 1
            self._qf.sampler_step_count += 1
            return self._av_repack_output(out_vid, out_audio, meta, sigma)
        except BaseException as exc:
            self._recover_after_error(exc)
            raise

    def process_latent_out(self, latent):
        self._close_session_on_latent_out(self._TAG, "qf_xfm_step_av")
        return super().process_latent_out(latent)


def _release_modelpatcher_cpu_caches(_ctx=None):
    n = len(_cp._FAMILY_MANIFEST_CACHE) + len(_cp._CFG_CROSSATTN_COND_CACHE) + len(_cp._CFG_CTX_LENS_COND_CACHE)
    _cp._FAMILY_MANIFEST_CACHE.clear()
    _cp._CFG_CROSSATTN_COND_CACHE.clear()
    _cp._CFG_CTX_LENS_COND_CACHE.clear()
    return n


_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_modelpatcher.cpu_metadata_caches",
    offload_vram=None,
    release_all=_release_modelpatcher_cpu_caches,
    holds_gpu_resources=False,
    symbols=("_FAMILY_MANIFEST_CACHE", "_CFG_CROSSATTN_COND_CACHE", "_CFG_CTX_LENS_COND_CACHE"),
)
