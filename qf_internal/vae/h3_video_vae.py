"""L2 H3 VAE submodule `h3_video_vae`."""
from contextlib import contextmanager, nullcontext
import gc
import math
import threading
import types
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import _facade as _qf_fac_vae
from ..runtime_policy import _engine_facade as qfe
_log = qfe.logger(__name__)
_console_safe_methods = qfe.console_safe_methods
try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None
try:
    _qfmg = _qf_fac_vae.import_root_module("qf_multigpu", __name__)
except Exception:  # noqa: BLE001
    _qfmg = None
from . import tile_algebra as _qf_tile_alg

from . import h3_audio_vae as _h3a

def fused_int8_linear(
    x,
    weight,
    weight_scale,
    bias=None,
    *,
    out_dtype=None,
    convrot=False,
    convrot_groupsize=256,
    input_act=None,
    input_act_weight=None,
    input_act_eps=0.0,
    residual=None,
    residual_scale=None,
    use_comfy_kitchen=True,
):
    """INT8 linear projection with explicit out_dtype, fused CUDA path, and pure PyTorch fallbacks."""
    if residual is not None and residual_scale is None:
        raise ValueError("QuantFuncH3VAE: residual requires residual_scale")
    target_out_dtype = x.dtype if out_dtype is None else out_dtype

    ck = _h3a._get_comfy_kitchen() if use_comfy_kitchen else None
    if (
        ck is not None
        and callable(getattr(ck, "int8_linear", None))
        and _h3a._is_cuda_tensor(x)
        and _h3a._cuda_supports_int8_fast(x.device)
    ):
        w_arg = weight if weight.device == x.device else weight.to(device=x.device)
        ws_arg = (
            weight_scale
            if (weight_scale.device == x.device and weight_scale.dtype == torch.float32)
            else weight_scale.to(device=x.device, dtype=torch.float32)
        )
        b_arg = (
            None
            if bias is None
            else (
                bias
                if (bias.device == x.device and bias.dtype == target_out_dtype)
                else bias.to(device=x.device, dtype=target_out_dtype)
            )
        )
        iaw_arg = (
            None
            if input_act_weight is None
            else (
                input_act_weight
                if (input_act_weight.device == x.device and input_act_weight.dtype == x.dtype)
                else input_act_weight.to(device=x.device, dtype=x.dtype)
            )
        )
        rs_arg = (
            None
            if residual_scale is None
            else (
                residual_scale
                if (residual_scale.device == x.device and residual_scale.dtype == target_out_dtype)
                else residual_scale.to(device=x.device, dtype=target_out_dtype)
            )
        )
        return ck.int8_linear(
            x,
            w_arg,
            ws_arg,
            bias=b_arg,
            out_dtype=target_out_dtype,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
            input_act=input_act,
            input_act_weight=iaw_arg,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=rs_arg,
        )

    # Pure PyTorch fallback path.
    x_act = _h3a._apply_input_act(x, input_act, input_act_weight, input_act_eps)
    if convrot:
        x_act = _h3a.rotate_activation(x_act, convrot_groupsize)

    orig_shape = x_act.shape
    x_2d = x_act.reshape(-1, orig_shape[-1])
    m, k = x_2d.shape
    n, k_w = weight.shape
    if k != k_w:
        raise ValueError(f"QuantFuncH3VAE: inner dim mismatch {k} != {k_w}")

    if (
        _h3a._is_cuda_tensor(x_2d)
        and m > 0
        and n % 8 == 0
        and k % 8 == 0
        and hasattr(torch, "_int_mm")
        and _h3a._cuda_supports_int8_fast(x_2d.device)
    ):
        # Path A: CUDA torch._int_mm with column-major weight.t() view and M<=16 zero-pad to 17.
        x_scale = x_2d.abs().max(dim=-1, keepdim=True).values.float().clamp_min(1e-30) / 127.0
        x_q = (x_2d.float() / x_scale).round().clamp(-128.0, 127.0).to(torch.int8)
        x_q_mm = F.pad(x_q, (0, 0, 0, 17 - m)) if m <= 16 else x_q
        w_col_major = weight.to(device=x_2d.device).contiguous().t()
        acc = torch._int_mm(x_q_mm, w_col_major)[:m]
        ws = weight_scale.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
        out_2d = acc.float() * x_scale * ws
        if bias is not None:
            out_2d = out_2d + bias.to(device=x_2d.device, dtype=torch.float32).reshape(1, -1)
        out = out_2d.to(target_out_dtype).reshape(*orig_shape[:-1], n)
    else:
        # Path B: general CPU / non-multiple-of-8 fallback with fallback dequantization.
        work_dt = torch.float32 if not _h3a._is_cuda_tensor(x_2d) else target_out_dtype
        ws = weight_scale.to(device=x_2d.device, dtype=torch.float32)
        if ws.ndim == 1 and ws.numel() == n:
            ws = ws.unsqueeze(1)
        w_f = (weight.to(device=x_2d.device, dtype=torch.float32) * ws).to(work_dt)
        b_f = bias.to(device=x_2d.device, dtype=work_dt) if bias is not None else None
        out = F.linear(x_2d.to(work_dt), w_f, b_f).to(target_out_dtype).reshape(*orig_shape[:-1], n)

    if residual is not None:
        res_t = residual.to(device=out.device, dtype=target_out_dtype)
        rscale_t = residual_scale.to(device=out.device, dtype=target_out_dtype)
        out = torch.addcmul(res_t, out, rscale_t)
    return out


class Int8ConvRotLinear(nn.Module):
    """INT8 linear layer locking weight=int8 and weight_scale=float32 across _apply/device casts."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        *,
        convrot=False,
        convrot_groupsize=256,
        dtype=torch.float16,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize) if self.convrot else 0
        with torch.inference_mode(False), torch.no_grad():
            self.register_buffer(
                "weight",
                torch.zeros((self.out_features, self.in_features), dtype=torch.int8),
            )
            self.register_buffer(
                "weight_scale",
                torch.ones((self.out_features, 1), dtype=torch.float32),
            )
            if bias:
                self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype), requires_grad=False)
            else:
                self.register_parameter("bias", None)

    def _apply(self, fn, recurse=True):
        with torch.inference_mode(False), torch.no_grad():
            probe_dev = self.weight.device if self.weight is not None else torch.device("cpu")
            target_device = fn(torch.empty(0, dtype=torch.float32, device=probe_dev)).device
            if self.weight is not None:
                self._buffers["weight"] = _as_non_inference(self.weight, device=target_device, dtype=torch.int8)
            if self.weight_scale is not None:
                self._buffers["weight_scale"] = _as_non_inference(
                    self.weight_scale, device=target_device, dtype=torch.float32
                )
            if self.bias is not None:
                if callable(getattr(self.bias, "is_inference", None)) and self.bias.is_inference():
                    self.register_parameter("bias", nn.Parameter(fn(self.bias.clone()), requires_grad=False))
                else:
                    self.bias.data = fn(self.bias.data)
                    if self.bias.grad is not None:
                        self.bias.grad.data = fn(self.bias.grad.data)
        return self

    def forward(
        self,
        x,
        *,
        input_act=None,
        input_act_weight=None,
        input_act_eps=0.0,
        residual=None,
        residual_scale=None,
        use_comfy_kitchen=True,
    ):
        return fused_int8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
            use_comfy_kitchen=use_comfy_kitchen,
        )


def _apply_split_half_rope_eager(x, freqs_cis, rot_dim):
    head_dim = x.shape[-1]
    rot = head_dim if not rot_dim else int(rot_dim)
    half = rot // 2
    x_rot = x[..., :rot].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    fc = freqs_cis.to(device=x.device, dtype=torch.float32)
    y0 = x0 * fc[..., 0, 0] + x1 * fc[..., 0, 1]
    y1 = x0 * fc[..., 1, 0] + x1 * fc[..., 1, 1]
    if rot < head_dim:
        return torch.cat([y0.to(x.dtype), y1.to(x.dtype), x[..., rot:]], dim=-1)
    return torch.cat([y0.to(x.dtype), y1.to(x.dtype)], dim=-1)


def fused_rms_rope_split_half(
    q,
    k,
    freqs_cis,
    qk_scale,
    *,
    eps=1e-5,
    rot_dim=0,
    inplace=True,
    use_comfy_kitchen=True,
):
    """Apply per-head rms_norm + partial split-half RoPE to packed Q and K [B, S, H, D]."""
    ck = _h3a._get_comfy_kitchen() if use_comfy_kitchen else None
    scale_d = qk_scale.to(device=q.device, dtype=q.dtype)
    if ck is not None:
        fn = (
            getattr(ck, "rms_rope_split_half_", None)
            if (inplace and not torch.is_grad_enabled())
            else getattr(ck, "rms_rope_split_half", None)
        )
        if callable(fn):
            return fn(q, k, freqs_cis, scale_d, epsilon=float(eps), rot_dim=int(rot_dim))

    q_norm = _h3a._apply_input_act(q, "rms_norm", scale_d, eps)
    k_norm = _h3a._apply_input_act(k, "rms_norm", scale_d, eps)
    q_out = _apply_split_half_rope_eager(q_norm, freqs_cis, rot_dim)
    k_out = _apply_split_half_rope_eager(k_norm, freqs_cis, rot_dim)
    if inplace and not torch.is_grad_enabled():
        q.copy_(q_out)
        k.copy_(k_out)
        return q, k
    return q_out, k_out


# -- Sol 3D shifted-window geometry & periodic 3D RoPE LUT --------------------

class SolAttnBucket:
    def __init__(self, query_length, key_length, q_idx, k_idx):
        self.query_length = int(query_length)
        self.key_length = int(key_length)
        self.sequences = int(q_idx.shape[0])
        self.q_idx = q_idx
        self.k_idx = k_idx


class SolWindowPlan:
    def __init__(self, t, h, w, globals_per_block, pixels, num_globals, rows, local_buckets, global_buckets):
        self.t = int(t)
        self.h = int(h)
        self.w = int(w)
        self.globals_per_block = int(globals_per_block)
        self.pixels = int(pixels)
        self.num_globals = int(num_globals)
        self.rows = int(rows)
        self.local = local_buckets
        self.global_buckets = global_buckets


def build_shifted_window_3d_plan(
    t,
    h,
    w,
    *,
    window_time=5,
    window_spatial=16,
    time_shift=2,
    globals_per_block=5,
):
    """Build exact lightweight video VAE 3D shifted-window local & global attention buckets (cached)."""
    t, h, w = int(t), int(h), int(w)
    window_time, window_spatial = int(window_time), int(window_spatial)
    time_shift, globals_per_block = int(time_shift), int(globals_per_block)
    if t <= 0 or h <= 0 or w <= 0 or globals_per_block <= 0:
        raise ValueError("QuantFuncH3VAE: T, H, W, and globals_per_block must be positive")

    key = (t, h, w, window_time, window_spatial, time_shift, globals_per_block)
    with _h3a._GEOM_CACHE_LOCK:
        hit = _h3a._GEOM_CACHE.get(key)
        if hit is not None:
            _h3a._GEOM_CACHE.move_to_end(key)
            return hit

    hw = h * w
    n_pixels = t * hw
    nb = (t + window_time - 1) // window_time
    n_globals = nb * globals_per_block
    rows = n_pixels + n_globals

    def _finish_buckets(bucket_map, sort_desc):
        items = []
        for (sq, sk), (q_list, k_list) in bucket_map.items():
            q_t = torch.tensor(q_list, dtype=torch.long)
            k_t = torch.tensor(k_list, dtype=torch.long)
            items.append(SolAttnBucket(sq, sk, q_t, k_t))
        if sort_desc:
            items.sort(key=lambda b: (b.query_length * b.key_length, b.query_length, b.key_length), reverse=True)
        return tuple(items)

    local_by_parity = []
    for parity in (0, 1):
        s = (window_spatial // 2) if parity else 0
        st = time_shift if parity else 0
        nt = (t + st + window_time - 1) // window_time
        nh = (h + s + window_spatial - 1) // window_spatial
        nw = (w + s + window_spatial - 1) // window_spatial
        bm = {}
        for tw in range(nt):
            t0 = max(0, tw * window_time - st)
            t1 = min(t, (tw + 1) * window_time - st)
            if t0 >= t1:
                continue
            b0 = t0 // window_time
            b1 = (t1 - 1) // window_time
            g_tail = [
                n_pixels + b * globals_per_block + j
                for b in range(b0, b1 + 1)
                for j in range(globals_per_block)
            ]
            for yw in range(nh):
                y0 = max(0, yw * window_spatial - s)
                y1 = min(h, (yw + 1) * window_spatial - s)
                if y0 >= y1:
                    continue
                for xw in range(nw):
                    x0 = max(0, xw * window_spatial - s)
                    x1 = min(w, (xw + 1) * window_spatial - s)
                    if x0 >= x1:
                        continue
                    q_seq = [
                        (tt * h + yy) * w + xx
                        for tt in range(t0, t1)
                        for yy in range(y0, y1)
                        for xx in range(x0, x1)
                    ]
                    k_seq = q_seq + g_tail
                    entry = bm.setdefault((len(q_seq), len(k_seq)), ([], []))
                    entry[0].append(q_seq)
                    entry[1].append(k_seq)
        local_by_parity.append(_finish_buckets(bm, sort_desc=True))

    gbm = {}
    for b in range(nb):
        q_seq = [n_pixels + b * globals_per_block + j for j in range(globals_per_block)]
        first = b * window_time * hw
        last = min((b + 1) * window_time, t) * hw
        k_seq = list(range(first, last)) + q_seq
        entry = gbm.setdefault((len(q_seq), len(k_seq)), ([], []))
        entry[0].append(q_seq)
        entry[1].append(k_seq)
    global_buckets = _finish_buckets(gbm, sort_desc=False)

    plan = SolWindowPlan(
        t, h, w, globals_per_block, n_pixels, n_globals, rows,
        tuple(local_by_parity), global_buckets,
    )
    with _h3a._GEOM_CACHE_LOCK:
        if len(_h3a._GEOM_CACHE) >= _h3a._GEOM_CACHE_MAX_ENTRIES:
            _h3a._GEOM_CACHE.popitem(last=False)
        _h3a._GEOM_CACHE[key] = plan
    return plan


def _get_periodic_3d_rope_base_lut(window_time, window_spatial, rot_dim, rope_theta, device, dtype):
    dev = torch.device(device)
    key = (int(window_time), int(window_spatial), int(rot_dim), float(rope_theta), str(dev), dtype)
    with _h3a._ROPE_LUT_CACHE_LOCK:
        hit = _h3a._ROPE_LUT_CACHE.get(key)
        if hit is not None:
            return hit

    freq_dim = rot_dim // 6
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(freq_dim, dtype=torch.float64) / float(freq_dim)))
    c_t = ((torch.arange(window_time, dtype=torch.float64) + 0.5) / float(window_time)) * 2.0 - 1.0
    c_y = ((torch.arange(window_spatial, dtype=torch.float64) + 0.5) / float(window_spatial)) * 2.0 - 1.0
    c_x = ((torch.arange(window_spatial, dtype=torch.float64) + 0.5) / float(window_spatial)) * 2.0 - 1.0
    grid = torch.stack(torch.meshgrid(c_t, c_y, c_x, indexing="ij"), dim=-1).reshape(-1, 3)
    angles = (2.0 * math.pi) * grid[:, :, None] * inv_freq[None, None, :]
    angles = angles.reshape(grid.shape[0], -1)
    c = torch.cos(angles).to(torch.float32)
    s = torch.sin(angles).to(torch.float32)
    lut = torch.stack([c, -s, s, c], dim=-1).reshape(grid.shape[0], 1, rot_dim // 2, 2, 2)
    lut = lut.to(device=dev, dtype=dtype)

    with _h3a._ROPE_LUT_CACHE_LOCK:
        if len(_h3a._ROPE_LUT_CACHE) >= _h3a._GEOM_CACHE_MAX_ENTRIES * 2:
            _h3a._ROPE_LUT_CACHE.pop(next(iter(_h3a._ROPE_LUT_CACHE)), None)
        _h3a._ROPE_LUT_CACHE[key] = lut
    return lut


def build_periodic_3d_rope_table(
    t,
    h,
    w,
    *,
    window_time=5,
    window_spatial=16,
    time_shift=2,
    rot_dim=48,
    rope_theta=100.0,
    parity=0,
    t_global_offset=0,
    num_globals=0,
    device=None,
    dtype=torch.float32,
):
    """Build [1, T*H*W + num_globals, 1, rot_dim//2, 2, 2] periodic 3D RoPE table with identity globals."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    base_lut = _get_periodic_3d_rope_base_lut(window_time, window_spatial, rot_dim, rope_theta, dev, dtype)
    s = (window_spatial // 2) if parity else 0
    st = time_shift if parity else 0
    tm = (torch.arange(t, device=dev, dtype=torch.long) + int(t_global_offset) + st) % window_time
    ym = (torch.arange(h, device=dev, dtype=torch.long) + s) % window_spatial
    xm = (torch.arange(w, device=dev, dtype=torch.long) + s) % window_spatial
    lut_idx = ((tm[:, None, None] * window_spatial + ym[None, :, None]) * window_spatial + xm[None, None, :]).reshape(-1)
    freqs_pix = base_lut.index_select(0, lut_idx)
    if num_globals > 0:
        eye = torch.eye(2, device=dev, dtype=dtype).view(1, 1, 1, 2, 2).expand(
            int(num_globals), 1, rot_dim // 2, 2, 2
        )
        freqs = torch.cat([freqs_pix, eye], dim=0)
    else:
        freqs = freqs_pix
    return freqs.unsqueeze(0)


# -- Memory-adaptive planners & strictly monotonic OOM backoff ----------------

def plan_ffn_chunk_rows(free_vram, rows, dim, ffn_dim, dtype, batch_size=1):
    """Choose row-chunk slice size keeping FFN temporary peak bounded while feeding Tensor Cores."""
    rows = max(1, int(rows))
    eb = _h3a._torch_dtype_size(dtype)
    bytes_per_row = max(1, int(batch_size) * (2 * int(ffn_dim) * eb + int(ffn_dim) + int(dim) * eb))
    if free_vram is None or free_vram <= 0:
        cap = min(_h3a._MAX_FFN_CHUNK_ROWS, max(_h3a._MIN_FFN_CHUNK_ROWS, 8192))
        return min(rows, cap)
    ffn_budget = min(512 * 1024 * 1024, max(bytes_per_row, int(free_vram * 0.25)))
    raw = int(ffn_budget // bytes_per_row)
    clamped = max(_h3a._MIN_FFN_CHUNK_ROWS, min(_h3a._MAX_FFN_CHUNK_ROWS, raw))
    aligned = (clamped // 256) * 256 if clamped >= 256 else clamped
    return max(1, min(rows, max(_h3a._MIN_FFN_CHUNK_ROWS, aligned)))


def plan_adaptive_temporal_chunk(
    free_vram,
    total_vram,
    batch_size,
    t_lat,
    h_lat,
    w_lat,
    dim,
    ffn_dim,
    dtype,
    *,
    time_block=5,
    globals_per_block=5,
):
    """Plan initial temporal chunk length chunk_t aligned to time_block when memory-bounded."""
    t_lat = max(1, int(t_lat))
    if free_vram is None:
        return t_lat
    eb = _h3a._torch_dtype_size(dtype)
    n_rows = max(1, int(t_lat) * int(h_lat) * int(w_lat))
    chunk_rows = plan_ffn_chunk_rows(free_vram, n_rows, dim, ffn_dim, dtype, batch_size=batch_size)
    m_ffn = int(batch_size) * chunk_rows * (2 * int(ffn_dim) * eb + int(ffn_dim) + int(dim) * eb)
    nb_full = (t_lat + time_block - 1) // time_block
    m_seq_full = int(
        int(batch_size) * (t_lat * int(h_lat) * int(w_lat) + nb_full * int(globals_per_block))
        * int(dim) * eb * 6.5
    )
    headroom = min(
        _h3a._VRAM_HEADROOM_MAX_BYTES,
        max(_h3a._VRAM_HEADROOM_MIN_BYTES, int((total_vram or 0) * 0.12)),
    )
    budget = int(max(0, int(free_vram) - headroom) * _h3a._VRAM_BUDGET_FRAC)
    if m_seq_full + m_ffn <= budget:
        return t_lat
    raw_t = int(t_lat * max(0, budget - m_ffn) // max(1, m_seq_full))
    if raw_t >= time_block:
        return min(t_lat, (raw_t // time_block) * time_block)
    return max(1, min(t_lat, raw_t))


def next_oom_temporal_chunk(cur, time_block=5):
    """Strictly monotonic OOM temporal backoff: cur > time_block -> aligned half >= time_block; <= time_block -> 1."""
    cur = int(cur)
    time_block = int(time_block)
    if cur <= 1:
        return 1
    if time_block <= 1:
        return max(1, cur // 2)
    if cur > time_block:
        aligned = ((cur // 2) // time_block) * time_block
        return max(time_block, aligned)
    return 1


def plan_adaptive_tile_batch(
    free_vram,
    total_vram,
    batch_size,
    seq_len_tile,
    dim,
    ffn_dim,
    dtype,
    *,
    max_tile_batch=_h3a._MAX_TILE_BATCH,
):
    """Plan L2-friendly adaptive tile batch size for standard video VAE 2D+T batch tile decode."""
    cap = max(1, int(max_tile_batch))
    # Cap multi-frame clips (seq_len_tile >= 1000, e.g. T_clip >= 5 at 16x16) to <= 8 tiles
    # so standard video VAE stays L2-warm and peak VRAM stays bounded on 480p/768p video.
    eff_cap = min(cap, 8) if int(seq_len_tile) >= 1000 else cap
    if free_vram is None:
        return min(eff_cap, 16)
    eb = _h3a._torch_dtype_size(dtype)
    bytes_per_tile = max(
        1,
        int(int(batch_size) * int(seq_len_tile) * (22 * int(dim) * eb + 1.5 * int(ffn_dim))),
    )
    headroom = min(
        _h3a._VRAM_HEADROOM_MAX_BYTES,
        max(_h3a._VRAM_HEADROOM_MIN_BYTES, int((total_vram or 0) * 0.12)),
    )
    budget = int(max(0, int(free_vram) - headroom) * _h3a._VRAM_BUDGET_FRAC)
    return max(1, min(eff_cap, int(budget // bytes_per_tile)))


def _split_axis_with_zero_overlap_guard(input_len, tile_size, overlap_min, unit=1):
    """Split axis of length input_len into unit-aligned tiles; overlap_min==0 yields exact non-overlapping slices."""
    unit = max(1, int(unit))
    input_len = int(input_len)
    if input_len <= 0 or (unit > 1 and input_len % unit != 0):
        raise ValueError(
            f"QuantFuncH3VAE: spatial dimension {input_len} must be a positive multiple of {unit}"
        )
    if unit > 1:
        tile_size = max(unit, (int(tile_size) // unit) * unit)
        ov_min = (max(0, int(overlap_min)) // unit) * unit
    else:
        tile_size = max(1, int(tile_size))
        ov_min = max(0, int(overlap_min))
    if tile_size >= input_len:
        return [0], [input_len], []
    ov_min = min(ov_min, tile_size - unit)
    if ov_min == 0:
        starts = list(range(0, input_len, tile_size))
        lens = [min(tile_size, input_len - s) for s in starts]
        return starts, lens, [0] * max(0, len(starts) - 1)
    n = math.ceil(input_len / tile_size)
    while True:
        overlaps = [ov_min] * (n - 1)
        remaining = tile_size * n - sum(overlaps) - input_len
        if remaining < 0:
            n += 1
        else:
            break
    rem_units = remaining // unit
    for i in range(rem_units):
        overlaps[i % (n - 1)] += unit
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile_size - overlaps[i])
    return starts, [tile_size] * n, overlaps


def _blend_tiles_linear(a, b, blend_extent, dim):
    blend_extent = min(a.shape[dim], b.shape[dim], int(blend_extent))
    if blend_extent <= 0:
        return b
    pos = torch.arange(blend_extent, device=b.device, dtype=torch.float32)
    wa = (1.0 - pos / float(blend_extent)).to(b.dtype)
    wb = (pos / float(blend_extent)).to(b.dtype)
    shape = [1] * a.ndim
    shape[dim] = blend_extent
    wa = wa.view(shape)
    wb = wb.view(shape)
    sa = [slice(None)] * a.ndim
    sa[dim] = slice(-blend_extent, None)
    sb = [slice(None)] * b.ndim
    sb[dim] = slice(0, blend_extent)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if blend_extent < b.shape[dim]:
        sb_rest = [slice(None)] * b.ndim
        sb_rest[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(sb_rest)]], dim=dim)
    return blended


def _stitch_2d_tile_grid(tiles_2d, y_idx, y_len, y_overlap, x_idx, x_len, x_overlap, height, width):
    """Stitch 2D grid of decoded/encoded tiles with explicit ov > 0 guards and full-canvas verification."""
    canvas = None
    strip = None
    out_y = 0
    ny = len(y_idx)
    nx = len(x_idx)
    for i in range(ny):
        new_strip = None
        left_tail = None
        out_x = 0
        tile_h = 0
        ov_up = y_overlap[i - 1] if i > 0 else 0
        ov_down = y_overlap[i] if i < ny - 1 else 0
        for j in range(nx):
            tile = tiles_2d[i][j]
            ov_left = x_overlap[j - 1] if j > 0 else 0
            ov_right = x_overlap[j] if j < nx - 1 else 0
            if i > 0 and ov_up > 0:
                tile = _blend_tiles_linear(
                    strip[..., :, x_idx[j] : x_idx[j] + x_len[j]], tile, ov_up, dim=-2
                )
            if j > 0 and ov_left > 0:
                tile = _blend_tiles_linear(left_tail, tile, ov_left, dim=-1)
            if j < nx - 1 and ov_right > 0:
                left_tail = tile[..., :, -ov_right:].clone()
                tile = tile[..., :, :-ov_right]
            else:
                left_tail = None
            if canvas is None:
                canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
            if i < ny - 1 and ov_down > 0:
                if new_strip is None:
                    new_strip = torch.empty(
                        *tile.shape[:-2], ov_down, width, dtype=tile.dtype, device=tile.device
                    )
                new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -ov_down:, :]
                tile = tile[..., :-ov_down, :]
            canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]].copy_(tile)
            tile_h = tile.shape[-2]
            out_x += tile.shape[-1]
            del tile
        if out_x != width:
            raise ValueError(
                f"QuantFuncH3VAE: stitched tile row width {out_x} != expected canvas width {width}"
            )
        strip = new_strip
        out_y += tile_h
    if out_y != height:
        raise ValueError(
            f"QuantFuncH3VAE: stitched tile height {out_y} != expected canvas height {height}"
        )
    return canvas


# -- Shared linear slot, decoder core, _apply guard, and encoder helpers ------

def _make_linear_slot(in_f, out_f, bias, qdesc, dtype):
    if qdesc is not None:
        return Int8ConvRotLinear(
            in_f,
            out_f,
            bias=bias,
            convrot=qdesc["convrot"],
            convrot_groupsize=qdesc["convrot_groupsize"],
            dtype=dtype,
        )
    return nn.Linear(in_f, out_f, bias=bias, dtype=dtype)


def _call_linear_slot(
    mod,
    x,
    *,
    input_act=None,
    input_act_weight=None,
    input_act_eps=0.0,
    residual=None,
    residual_scale=None,
):
    if isinstance(mod, Int8ConvRotLinear):
        return mod(
            x,
            input_act=input_act,
            input_act_weight=input_act_weight,
            input_act_eps=input_act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )
    x_in = _h3a._apply_input_act(x, input_act, input_act_weight, input_act_eps)
    out = F.linear(
        x_in,
        mod.weight.to(device=x_in.device, dtype=x_in.dtype),
        None if mod.bias is None else mod.bias.to(device=x_in.device, dtype=x_in.dtype),
    )
    if residual is not None:
        out = torch.addcmul(
            residual.to(device=out.device, dtype=out.dtype),
            out,
            residual_scale.to(device=out.device, dtype=out.dtype),
        )
    return out


class _H3DecoderBlock(nn.Module):
    """Unified H3 decoder block with Int8ConvRotLinear or dense nn.Linear slots."""

    def __init__(self, dim, ffn_dim, heads, dim_head, eps, block_qdescs, has_biases, dtype):
        super().__init__()
        self.dim = int(dim)
        self.ffn_dim = int(ffn_dim)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.eps = float(eps)
        self.is_int8 = any(q is not None for q in block_qdescs.values())

        with torch.inference_mode(False), torch.no_grad():
            self.norm1 = nn.Module()
            self.norm1.weight = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.norm2 = nn.Module()
            self.norm2.weight = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.scale1 = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)
            self.scale2 = nn.Parameter(torch.ones(self.dim, dtype=dtype), requires_grad=False)

            self.to_qkv = _make_linear_slot(
                self.dim, 3 * self.dim, has_biases["attn.to_qkv"], block_qdescs["attn.to_qkv"], dtype
            )
            self.to_out = _make_linear_slot(
                self.dim, self.dim, has_biases["attn.to_out"], block_qdescs["attn.to_out"], dtype
            )
            self.ff_w1 = _make_linear_slot(
                self.dim, 2 * self.ffn_dim, has_biases["ff.w1"], block_qdescs["ff.w1"], dtype
            )
            self.ff_w2 = _make_linear_slot(
                self.ffn_dim, self.dim, has_biases["ff.w2"], block_qdescs["ff.w2"], dtype
            )
            self.requires_grad_(False)


def _as_non_inference(t, *, dtype=None, device=None):
    with torch.inference_mode(False), torch.no_grad():
        if dtype is not None or device is not None:
            out = t.to(device=device, dtype=dtype).contiguous()
        else:
            out = t.contiguous()
        if callable(getattr(out, "is_inference", None)) and out.is_inference():
            out = out.clone()
        return out


def _ensure_non_inference_module(mod):
    with torch.inference_mode(False), torch.no_grad():
        for sub in mod.modules():
            for pname, p in list(sub._parameters.items()):  # noqa: SLF001
                if p is not None and callable(getattr(p, "is_inference", None)) and p.is_inference():
                    sub.register_parameter(pname, nn.Parameter(p.clone(), requires_grad=False))
            for bname, b in list(sub._buffers.items()):  # noqa: SLF001
                if b is not None and callable(getattr(b, "is_inference", None)) and b.is_inference():
                    sub._buffers[bname] = b.clone()  # noqa: SLF001


def _load_linear_slot_from_sd(mod, sd, layer_base, target_dtype):
    wk = f"{layer_base}.weight"
    bk = f"{layer_base}.bias"
    w = sd[wk]
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(mod, Int8ConvRotLinear):
            sk = f"{layer_base}.weight_scale"
            s = sd[sk].float()
            if not bool(torch.isfinite(s).all()) or not bool((s > 0).all()):
                raise ValueError(f"QuantFuncH3VAE: non-positive or non-finite weight_scale on {sk!r}")
            if s.ndim == 0 or s.numel() == 1:
                s = s.reshape(1, 1).expand(mod.out_features, 1).contiguous()
            elif s.ndim == 1 and s.numel() == mod.out_features:
                s = s.reshape(mod.out_features, 1).contiguous()
            elif s.shape == (mod.out_features, 1):
                s = s.contiguous()
            else:
                raise ValueError(f"QuantFuncH3VAE: invalid weight_scale shape {tuple(s.shape)} on {sk!r}")
            mod._buffers["weight"] = _as_non_inference(w, dtype=torch.int8)
            mod._buffers["weight_scale"] = _as_non_inference(s, dtype=torch.float32)
        else:
            mod.weight.data = _as_non_inference(w, dtype=target_dtype)
            mod.weight.requires_grad_(False)
        if bk in sd:
            b_val = _as_non_inference(sd[bk], dtype=target_dtype)
            if mod.bias is None:
                mod.bias = nn.Parameter(b_val, requires_grad=False)
            else:
                mod.bias.data = b_val
                mod.bias.requires_grad_(False)
        else:
            mod.register_parameter("bias", None)


def _load_conv3d_1x1_from_sd(conv, sd, prefix, name, target_dtype):
    with torch.inference_mode(False), torch.no_grad():
        w = sd[f"{prefix}{name}.weight"]
        if w.ndim == 2:
            w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        elif w.ndim == 4:
            w = w.unsqueeze(2)
        conv.weight.data = _as_non_inference(w, dtype=target_dtype)
        conv.weight.requires_grad_(False)
        bk = f"{prefix}{name}.bias"
        if bk in sd:
            b_val = _as_non_inference(sd[bk], dtype=target_dtype)
            if conv.bias is None:
                conv.bias = nn.Parameter(b_val, requires_grad=False)
            else:
                conv.bias.data = b_val
                conv.bias.requires_grad_(False)
        else:
            # Never retain uninitialized torch.empty bias when optional bias is omitted.
            conv.register_parameter("bias", None)


def _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype):
    if not bool(torch.isfinite(proj_w).all()):
        raise ValueError("QuantFuncH3VAE: proj_out.weight contains non-finite values")
    if proj_b is not None and not bool(torch.isfinite(proj_b).all()):
        raise ValueError("QuantFuncH3VAE: proj_out.bias contains non-finite values")
    if target_dtype != torch.float16:
        return False
    max_w = float(proj_w.float().abs().max().item()) if proj_w.numel() > 0 else 0.0
    max_b = float(proj_b.float().abs().max().item()) if (proj_b is not None and proj_b.numel() > 0) else 0.0
    return max(max_w, max_b) > 60000.0


def _build_and_load_decoder_core(spec, target_dtype, sd):
    """Shared decoder module builder & weight loader for both lightweight and standard video VAEs."""
    dim = int(spec.dim)
    ffn_dim = int(spec.ffn_dim)
    heads = int(spec.heads)
    dim_head = int(spec.dim_head)
    eps = float(spec.eps)
    dp = spec.decoder_prefix

    with torch.inference_mode(False), torch.no_grad():
        has_xe_b = f"{dp}x_embedder.bias" in sd
        x_embedder = nn.Linear(spec.latent_channels, dim, bias=has_xe_b, dtype=target_dtype)
        x_embedder.weight.data = _as_non_inference(sd[f"{dp}x_embedder.weight"], dtype=target_dtype)
        if has_xe_b:
            x_embedder.bias.data = _as_non_inference(sd[f"{dp}x_embedder.bias"], dtype=target_dtype)
        x_embedder.requires_grad_(False)

        reg_k = f"{dp}register_tokens"
        if spec.register_count > 0 and reg_k in sd:
            rt = _as_non_inference(sd[reg_k], dtype=target_dtype)
            if rt.ndim == 2:
                rt = rt.unsqueeze(0)
            register_tokens = nn.Parameter(rt, requires_grad=False)
        else:
            register_tokens = None

        blocks = []
        for idx in range(spec.num_layers):
            bp = f"{spec.block_prefix}{idx}."
            bq = {
                rel: spec.layer_quants[bp + rel]
                for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
            }
            hb = {
                rel: (f"{bp}{rel}.bias" in sd)
                for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2")
            }
            blk = _H3DecoderBlock(dim, ffn_dim, heads, dim_head, eps, bq, hb, target_dtype)
            blk.norm1.weight.data = _as_non_inference(sd[f"{bp}norm1.weight"], dtype=target_dtype)
            blk.norm2.weight.data = _as_non_inference(sd[f"{bp}norm2.weight"], dtype=target_dtype)
            blk.scale1.data = _as_non_inference(sd[f"{bp}scale1"], dtype=target_dtype)
            blk.scale2.data = _as_non_inference(sd[f"{bp}scale2"], dtype=target_dtype)
            _load_linear_slot_from_sd(blk.to_qkv, sd, f"{bp}attn.to_qkv", target_dtype)
            _load_linear_slot_from_sd(blk.to_out, sd, f"{bp}attn.to_out", target_dtype)
            _load_linear_slot_from_sd(blk.ff_w1, sd, f"{bp}ff.w1", target_dtype)
            _load_linear_slot_from_sd(blk.ff_w2, sd, f"{bp}ff.w2", target_dtype)
            blk.requires_grad_(False)
            blocks.append(blk)
        blocks_list = nn.ModuleList(blocks)

        has_no_b = f"{dp}norm_out.bias" in sd
        norm_out = nn.LayerNorm(dim, eps=eps, elementwise_affine=True, bias=has_no_b, dtype=target_dtype)
        norm_out.weight.data = _as_non_inference(sd[f"{dp}norm_out.weight"], dtype=target_dtype)
        if has_no_b and norm_out.bias is not None:
            norm_out.bias.data = _as_non_inference(sd[f"{dp}norm_out.bias"], dtype=target_dtype)
        norm_out.requires_grad_(False)

        proj_w = sd[f"{dp}proj_out.weight"]
        proj_b = sd.get(f"{dp}proj_out.bias")
        proj_out_fp32 = _check_proj_out_fp16_safety(proj_w, proj_b, target_dtype) or (
            spec.arch in ("vit2d", "ph3_vit")
        )
        proj_dt = torch.float32 if proj_out_fp32 else target_dtype
        out_proj_dim = int(spec.out_channels) * int(spec.vae_ratio_t) * int(spec.vae_ratio) * int(spec.vae_ratio)
        proj_out = nn.Linear(dim, out_proj_dim, bias=(proj_b is not None), dtype=proj_dt)
        proj_out.weight.data = _as_non_inference(proj_w, dtype=proj_dt)
        if proj_b is not None:
            proj_out.bias.data = _as_non_inference(proj_b, dtype=proj_dt)
        proj_out.requires_grad_(False)

    return x_embedder, register_tokens, blocks_list, norm_out, proj_out, proj_out_fp32


def _apply_with_fp32_guard(module, super_apply_fn, fn, recurse, proj_out_mod):
    """Shared _apply implementation protecting FP32 norm/stat buffers and FP32-locked proj_out."""
    with torch.inference_mode(False), torch.no_grad():
        _ensure_non_inference_module(module)
        protected = ("latents_mean", "latents_std", "pixel_mean", "pixel_std")
        saved = {k: module._buffers[k] for k in protected if module._buffers.get(k) is not None}
        probe_dev = next((b.device for b in saved.values()), torch.device("cpu"))
        target_device = fn(torch.empty(0, dtype=torch.float32, device=probe_dev)).device
        proj_saved = None
        if getattr(module, "_proj_out_fp32", False) and proj_out_mod is not None:
            proj_saved = (
                proj_out_mod.weight.data.clone(),
                None if proj_out_mod.bias is None else proj_out_mod.bias.data.clone(),
            )
        super_apply_fn(fn, recurse=recurse)
        for k, buf in saved.items():
            module._buffers[k] = _as_non_inference(buf, device=target_device, dtype=torch.float32)
        if proj_saved is not None:
            pw, pb = proj_saved
            proj_out_mod.weight.data = _as_non_inference(pw, device=target_device, dtype=torch.float32)
            if pb is not None and proj_out_mod.bias is not None:
                proj_out_mod.bias.data = _as_non_inference(pb, device=target_device, dtype=torch.float32)
    return module


def _build_upstream_encoder(encoder_cfg, target_dtype):
    from comfy.ldm.minimax.vae import EncoderFCN3D  # noqa: PLC0415
    with torch.inference_mode(False), torch.no_grad():
        enc = EncoderFCN3D(
            ch=int(encoder_cfg["ch"]),
            ch_mult=list(encoder_cfg["ch_mult"]),
            space_down=list(encoder_cfg["space_down"]),
            time_down=list(encoder_cfg["time_down"]),
            num_res_blocks=encoder_cfg["num_res_blocks"],
            in_channels=int(encoder_cfg["in_channels"]),
            z_channels=int(encoder_cfg["z_channels"]),
            double_z=True,
        )
        return enc.to(dtype=target_dtype).requires_grad_(False)


def _load_encoder_state(encoder, sd, target_dtype):
    with torch.inference_mode(False), torch.no_grad():
        enc_sd = {
            k[len("encoder."):]: _as_non_inference(v, dtype=target_dtype)
            for k, v in sd.items()
            if k.startswith("encoder.")
        }
        missing, unexpected = encoder.load_state_dict(enc_sd, strict=True)
        if missing or unexpected:
            raise ValueError(
                f"QuantFuncH3VAE: encoder state_dict mismatch missing={missing[:4]} unexpected={unexpected[:4]}"
            )
        encoder.requires_grad_(False)


def _load_selective_safetensors(path, key_predicate, *, required_keys=()):
    """Load only tensors matching key_predicate via safe_open on a validated regular file."""
    path_s, _st = _h3a._validate_regular_safetensors_path(path)
    from safetensors import safe_open  # noqa: PLC0415

    sd = {}
    with torch.inference_mode(False), torch.no_grad():
        with safe_open(path_s, framework="pt", device="cpu") as sf:
            available = list(sf.keys())
            avail_set = set(available)
            for req in required_keys:
                if req not in avail_set:
                    raise ValueError(f"QuantFuncH3VAE: missing required tensor {req!r} in {path_s!r}")
            for key in available:
                if key_predicate(key):
                    sd[key] = sf.get_tensor(key)
    return sd


def _decoder_tensor_keys(spec):
    """Exact decoder + post_quant_conv tensor allowlist (excludes encoder/quant_conv/comfy_quant/mask_token)."""
    dp = spec.decoder_prefix
    keys = {
        f"{dp}x_embedder.weight",
        f"{dp}x_embedder.bias",
        f"{dp}norm_out.weight",
        f"{dp}norm_out.bias",
        f"{dp}proj_out.weight",
        f"{dp}proj_out.bias",
    }
    if spec.register_count > 0:
        keys.add(f"{dp}register_tokens")
    if spec.post_quant_conv_prefix is not None:
        keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.weight")
        keys.add(f"{spec.post_quant_conv_prefix}post_quant_conv.bias")
    for idx in range(spec.num_layers):
        bp = f"{spec.block_prefix}{idx}."
        for vec_name in ("norm1.weight", "norm2.weight", "scale1", "scale2"):
            keys.add(bp + vec_name)
        for rel in ("attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"):
            base = bp + rel
            keys.add(f"{base}.weight")
            keys.add(f"{base}.bias")
            if spec.layer_quants.get(base) is not None:
                keys.add(f"{base}.weight_scale")
    return keys


def _load_decoder_tensors_selective(spec):
    allowed = _decoder_tensor_keys(spec)
    return _load_selective_safetensors(spec.path, allowed.__contains__)


def _load_encoder_tensors_selective(spec):
    qc_p = "" if spec.quant_conv_prefix is None else spec.quant_conv_prefix
    qc_w = f"{qc_p}quant_conv.weight"
    qc_b = f"{qc_p}quant_conv.bias"
    return _load_selective_safetensors(
        spec.path,
        lambda k: k.startswith("encoder.") or k == qc_w or k == qc_b,
        required_keys=(qc_w,),
    )


def _is_physical_cuda_device(device):
    if device is None or getattr(device, "type", None) != "cuda":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        idx = 0 if device.index is None else int(device.index)
        return 0 <= idx < int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return False


def _resolve_fallback_device(target_device, z_device):
    if _is_physical_cuda_device(target_device):
        return torch.device(target_device)
    if _is_physical_cuda_device(z_device):
        return torch.device(z_device)
    return torch.device("cpu")


def _module_weight_bytes(mod):
    if mod is None:
        return 0
    try:
        import comfy.model_management as mm  # noqa: PLC0415

        return int(mm.module_size(mod))
    except Exception:  # noqa: BLE001
        pass
    seen = set()
    total = 0
    for t in mod.state_dict().values():
        if t is None:
            continue
        ptr = int(t.data_ptr())
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.nbytes)
    return total


def _module_device(mod):
    for p in mod.parameters():
        if p is not None:
            return p.device
    for b in mod.buffers():
        if b is not None:
            return b.device
    return torch.device("cpu")


def _resolve_encode_target(module, x, device=None):
    dev = torch.device(x.device if device is None else device) if isinstance(x, torch.Tensor) else None
    dt = (
        torch.float32
        if (dev is not None and dev.type == "cpu" and module.compute_dtype == torch.float16)
        else module.compute_dtype
    )
    return dev, dt


def _ensure_h3_encoder(module, target_device=None):
    _require_5d_encoder_weights(module.spec)
    if not module.has_encoder:
        raise RuntimeError(
            "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
        )
    dev = None if target_device is None else torch.device(target_device)
    dt = (
        torch.float32
        if (dev is not None and dev.type == "cpu" and module.compute_dtype == torch.float16)
        else module.compute_dtype
    )
    with module._encoder_lock:
        created = False
        if module.encoder is None or module.quant_conv is None:
            sd = _load_encoder_tensors_selective(module.spec)
            try:
                enc, qc = _build_and_load_h3_encoder(module.spec, sd, dt)
            finally:
                del sd
            module.encoder = enc.eval()
            module.quant_conv = qc.eval()
            created = True
        if dev is not None:
            with torch.inference_mode(False), torch.no_grad():
                cur_p = next(module.encoder.parameters(), None)
                if cur_p is None or cur_p.device != dev or (dev.type == "cpu" and cur_p.dtype == torch.float16):
                    module.encoder.to(device=dev, dtype=dt)
                cur_q = module.quant_conv.weight
                if cur_q.device != dev or (dev.type == "cpu" and cur_q.dtype == torch.float16):
                    module.quant_conv.to(device=dev, dtype=dt)
        if created:
            for patcher in list(getattr(module, "_qf_patchers", ())):
                patcher.size = 0


def _attach_patcher_clone_tracker(patcher, model):
    """Track CoreModelPatcher clones on model._qf_patchers without subclassing CoreModelPatcher."""
    patchers = getattr(model, "_qf_patchers", None)
    if patchers is None:
        return patcher
    patchers.add(patcher)
    if getattr(patcher, "_qf_clone_tracker_attached", False):
        return patcher
    orig_clone = patcher.clone

    def _tracked_clone(self_p, *args, **kwargs):
        cloned = orig_clone(*args, **kwargs)
        _attach_patcher_clone_tracker(cloned, getattr(cloned, "model", model))
        return cloned

    patcher.clone = types.MethodType(_tracked_clone, patcher)
    patcher._qf_clone_tracker_attached = True
    return patcher


def _build_and_load_h3_encoder(spec, sd, target_dtype):
    """Construct upstream EncoderFCN3D + 1x1x1 quant_conv from checkpoint state_dict."""
    with torch.inference_mode(False), torch.no_grad():
        enc = _build_upstream_encoder(spec.encoder_config, target_dtype)
        _load_encoder_state(enc, sd, target_dtype)
        latent_ch = int(spec.latent_channels)
        has_qc_b = f"{spec.quant_conv_prefix}quant_conv.bias" in sd
        qc = nn.Conv3d(2 * latent_ch, 2 * latent_ch, 1, bias=has_qc_b, dtype=target_dtype)
        _load_conv3d_1x1_from_sd(qc, sd, spec.quant_conv_prefix, "quant_conv", target_dtype)
        return enc, qc


def _h3_decode_output_shape(
    input_shape, *, latent_channels, out_channels, time_block, vae_ratio_t, vae_ratio, layout_bthwc=False
):
    if int(vae_ratio_t) == 1:
        if len(input_shape) == 4:
            b, c, h, w = (int(v) for v in input_shape)
            if b <= 0 or c != latent_channels or h <= 0 or w <= 0:
                raise ValueError(
                    f"QuantFuncH3VAE: invalid 4D latent shape {tuple(input_shape)} "
                    f"(expected [B>0, {latent_channels}, H>0, W>0])"
                )
            if layout_bthwc:
                return (b, h * vae_ratio, w * vae_ratio, out_channels)
            return (b, out_channels, h * vae_ratio, w * vae_ratio)
        if len(input_shape) == 5:
            b, c, t, h, w = (int(v) for v in input_shape)
            if b <= 0 or c != latent_channels or t != 1 or h <= 0 or w <= 0:
                raise ValueError(
                    f"QuantFuncH3VAE: invalid 5D image latent shape {tuple(input_shape)} "
                    f"(expected [B>0, {latent_channels}, 1, H>0, W>0])"
                )
            if layout_bthwc:
                return (b, t, h * vae_ratio, w * vae_ratio, out_channels)
            return (b, out_channels, t, h * vae_ratio, w * vae_ratio)
        raise ValueError(f"QuantFuncH3VAE: expected 4D or 5D image latent shape, got {tuple(input_shape)}")
    if len(input_shape) != 5:
        raise ValueError(f"QuantFuncH3VAE: expected 5D latent shape, got {tuple(input_shape)}")
    b, c, t, h, w = (int(v) for v in input_shape)
    if b <= 0 or c != latent_channels or t <= 0 or h <= 0 or w <= 0:
        raise ValueError(
            f"QuantFuncH3VAE: invalid latent shape {tuple(input_shape)} "
            f"(expected [B>0, {latent_channels}, T>0, H>0, W>0])"
        )
    frames = _h3a.sol_output_frames(t, t_global_offset=0, time_block=time_block, patch_t=vae_ratio_t)
    if layout_bthwc:
        return (b, frames, h * vae_ratio, w * vae_ratio, out_channels)
    return (b, out_channels, frames, h * vae_ratio, w * vae_ratio)


def _validate_h3_latent_z(z, latent_channels, *, vae_ratio_t=4):
    _validate_finite_tensor(z, "latent z")
    if int(vae_ratio_t) == 1:
        if z.ndim == 4:
            b, c, h, w = (int(v) for v in z.shape)
            t = 1
        elif z.ndim == 5:
            b, c, t, h, w = (int(v) for v in z.shape)
        else:
            b = c = t = h = w = -1
        if b <= 0 or c != latent_channels or t != 1 or h <= 0 or w <= 0:
            raise ValueError(
                f"QuantFuncH3VAE: invalid image latent shape {tuple(z.shape)} "
                f"(expected [B>0, {latent_channels}, H>0, W>0] or [B>0, {latent_channels}, 1, H>0, W>0])"
            )
        return
    if (
        z.ndim != 5
        or int(z.shape[0]) <= 0
        or int(z.shape[1]) != latent_channels
        or int(z.shape[2]) <= 0
        or int(z.shape[3]) <= 0
        or int(z.shape[4]) <= 0
    ):
        raise ValueError(
            f"QuantFuncH3VAE: invalid latent shape {tuple(z.shape)} "
            f"(expected [B>0, {latent_channels}, T>0, H>0, W>0])"
        )


def _validate_finite_tensor(tensor, name):
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise ValueError(f"QuantFuncH3VAE: {name} must be a floating-point torch.Tensor")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"QuantFuncH3VAE: {name} contains NaN or Inf values")


def _cuda_lacks_native_bf16(device):
    """Return True on pre-Ampere CUDA GPUs (< SM80) that lack native BF16 Tensor Cores."""
    if device is None or getattr(device, "type", "cpu") != "cuda":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        idx = int(torch.cuda.current_device()) if device.index is None else int(device.index)
        major, minor = torch.cuda.get_device_capability(idx)
        return (major, minor) < (8, 0)
    except Exception:  # noqa: BLE001
        return False


def _encode_moments_safe(encoder, quant_conv, x):
    """Run EncoderFCN3D + quant_conv with lossless FP32 execution for CPU fp16/bf16 or pre-Ampere CUDA bf16."""
    use_fp32 = (
        x.device.type == "cpu"
        and (
            x.dtype in (torch.bfloat16, torch.float16)
            or quant_conv.weight.dtype in (torch.bfloat16, torch.float16)
        )
    ) or (
        (x.dtype == torch.bfloat16 or quant_conv.weight.dtype == torch.bfloat16)
        and _cuda_lacks_native_bf16(x.device)
    )
    if use_fp32:
        # PyTorch CPU backend rejects cudnn_convolution on fp16/bf16 inside CausalConv3d,
        # and pre-Ampere CUDA (e.g. SM75 T4) lacks native BF16 Tensor Cores and cuDNN 9
        # BF16 causal Conv3d engines under ComfyUI's NVIDIA_MEMORY_CONV_BUG_WORKAROUND.
        lock = getattr(encoder, "_qf_fp32_cast_lock", None)
        if lock is None:
            with _h3a._ENCODER_CAST_LOCK_GUARD:
                lock = getattr(encoder, "_qf_fp32_cast_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    encoder._qf_fp32_cast_lock = lock  # noqa: SLF001
        amp_mod = getattr(torch, "amp", None)
        autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
        if callable(autocast_fn) and x.device.type in ("cuda", "cpu"):
            ac_ctx = autocast_fn(device_type=x.device.type, enabled=False)
        else:
            ac_ctx = nullcontext()
        with lock:
            _ensure_non_inference_module(encoder)
            orig_params = [
                (sub, pname, p.dtype)
                for sub in encoder.modules()
                for pname, p in sub._parameters.items()  # noqa: SLF001
                if p is not None and p.is_floating_point()
            ]
            orig_bufs = [
                (sub, bname, b.dtype)
                for sub in encoder.modules()
                for bname, b in sub._buffers.items()  # noqa: SLF001
                if b is not None and b.is_floating_point()
            ]
            try:
                with torch.inference_mode(False), torch.no_grad():
                    encoder.float()
                with ac_ctx:
                    h = encoder(x.float())
                    qw = quant_conv.weight.to(device=h.device, dtype=torch.float32)
                    qb = None if quant_conv.bias is None else quant_conv.bias.to(device=h.device, dtype=torch.float32)
                    return F.conv3d(h, qw, qb)
            finally:
                with torch.inference_mode(False), torch.no_grad():
                    for sub, pname, dt in orig_params:
                        p = sub._parameters.get(pname)  # noqa: SLF001
                        if p is not None and p.dtype != dt:
                            p.data = _as_non_inference(p.data, dtype=dt)
                    for sub, bname, dt in orig_bufs:
                        b = sub._buffers.get(bname)  # noqa: SLF001
                        if b is not None and b.dtype != dt:
                            sub._buffers[bname] = _as_non_inference(b, dtype=dt)  # noqa: SLF001
    h = encoder(x)
    qw = quant_conv.weight.to(device=h.device, dtype=h.dtype)
    qb = None if quant_conv.bias is None else quant_conv.bias.to(device=h.device, dtype=h.dtype)
    return F.conv3d(h, qw, qb)


def _require_5d_encoder_weights(spec):
    enc_cfg = getattr(spec, "encoder_config", None) or {}
    if int(enc_cfg.get("conv_in_ndim", 5)) == 4:
        raise ValueError(
            "QuantFuncH3VAE: 4D 2D-conv encoder checkpoint is decode-only in ComfyUI (encode requires 5D weights)"
        )


def _encode_video_or_tiled(module, x, *, device=None, tile_x=None, tile_y=None, overlap=None):
    """Shared encoder path for lightweight and standard video VAEs (4D/5D, T=1/video, aligned tiled encode, CPU bf16)."""
    _require_5d_encoder_weights(getattr(module, "spec", None))
    if not module.has_encoder or module.encoder is None or module.quant_conv is None:
        raise RuntimeError(
            "QuantFuncH3VAE: loaded VAE checkpoint is decoder-only and does not include an encoder"
        )
    _validate_finite_tensor(x, "pixels x")
    if x.ndim == 4:
        x = x.unsqueeze(2)
    if x.ndim != 5:
        raise ValueError(f"QuantFuncH3VAE: expected 4D/5D pixels tensor, got {x.ndim}D")
    if int(getattr(module, "vae_ratio_t", 4)) == 1 and int(x.shape[2]) != 1:
        raise ValueError(f"QuantFuncH3VAE: image VAE encode expects T == 1, got {int(x.shape[2])}")
    h_px, w_px = int(x.shape[-2]), int(x.shape[-1])
    if h_px <= 0 or w_px <= 0 or h_px % module.vae_ratio != 0 or w_px % module.vae_ratio != 0:
        raise ValueError(
            f"QuantFuncH3VAE: encode spatial dims ({h_px}, {w_px}) must be positive multiples "
            f"of {module.vae_ratio}"
        )
    target_dev = x.device if device is None else device

    th = module.tile_size if tile_y is None else int(tile_y)
    tw = module.tile_size if tile_x is None else int(tile_x)
    ov = module.tile_overlap_min if overlap is None else max(0, int(overlap))

    def _norm_pixels(clip):
        return (
            clip.add(1.0)
            .mul_(0.5)
            .sub_(module.pixel_mean.to(device=clip.device, dtype=clip.dtype))
            .div_(module.pixel_std.to(device=clip.device, dtype=clip.dtype))
        )

    def _encode_clip(clip_x):
        norm_x = _norm_pixels(clip_x)
        yi, yl, yo = _split_axis_with_zero_overlap_guard(h_px, th, ov, unit=module.vae_ratio)
        xi, xl, xo = _split_axis_with_zero_overlap_guard(w_px, tw, ov, unit=module.vae_ratio)
        if len(yi) == 1 and len(xi) == 1:
            return _encode_moments_safe(module.encoder, module.quant_conv, norm_x)
        rows = [
            [
                _encode_moments_safe(
                    module.encoder, module.quant_conv, norm_x[..., yp : yp + ylen, xp : xp + xlen]
                )
                for xp, xlen in zip(xi, xl)
            ]
            for yp, ylen in zip(yi, yl)
        ]
        return _stitch_2d_tile_grid(
            rows,
            [p // module.vae_ratio for p in yi],
            [ln // module.vae_ratio for ln in yl],
            [o // module.vae_ratio for o in yo],
            [p // module.vae_ratio for p in xi],
            [ln // module.vae_ratio for ln in xl],
            [o // module.vae_ratio for o in xo],
            h_px // module.vae_ratio,
            w_px // module.vae_ratio,
        )

    if x.shape[2] == 1:
        moments = _encode_clip(x.to(target_dev))[:, :, -1:, :, :]
    else:
        z_list = []
        for i in range(math.ceil(x.shape[2] / module.clip_length)):
            clip_x = x[:, :, i * module.clip_length : (i + 1) * module.clip_length, :, :].to(target_dev)
            if clip_x.shape[2] < module.clip_length:
                pad_f = clip_x[:, :, -1:].repeat(1, 1, module.clip_length - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_f], dim=2)
            z_list.append(_encode_clip(clip_x))
        moments = torch.cat(z_list, dim=2)
        if module.token_drop > 0:
            moments = moments[:, :, : -module.token_drop]

    mean = torch.chunk(moments.float(), 2, dim=1)[0]
    lm = module.latents_mean.view(1, -1, 1, 1, 1).to(mean)
    ls = module.latents_std.view(1, -1, 1, 1, 1).to(mean)
    return (mean - lm) / ls


# -- Lightweight fused video/image VAE ----------------------------------------

@_console_safe_methods
class _QuantFuncSolVideoVAE(nn.Module):
    """Lightweight MiniMax-H3 video/image VAE with shifted-window fusion and monotonic OOM backoff."""

    comfy_has_chunked_io = True
    _qf_is_minimax_h3_video_vae = True

    def __init__(self, spec, target_dtype, attention_mode, sd, *, defer_encoder=False):
        super().__init__()
        defaults = _h3a._minimax_h3_defaults()
        self.arch = "sol"
        self.spec = spec
        self.attention_mode = attention_mode
        self.compute_dtype = target_dtype
        self.dim = int(spec.dim)
        self.ffn_dim = int(spec.ffn_dim)
        self.heads = int(spec.heads)
        self.dim_head = int(spec.dim_head)
        self.latent_channels = int(spec.latent_channels)
        self.out_channels = int(spec.out_channels)
        self.vae_ratio = int(spec.vae_ratio)
        self.vae_ratio_t = int(spec.vae_ratio_t)
        self.register_count = int(spec.register_count)
        self.globals_per_block = self.register_count + 1
        self.rope_theta = float(spec.rope_theta)
        self.rot_dim = int(round(self.dim_head * spec.rope_dim_ratio))
        self.eps = float(spec.eps)
        self.time_block = int(defaults["time_block"])
        self.time_shift = int(defaults["time_shift"])
        self.noncausal = True
        self.still_frame = None
        self.window_spatial = int(self.vae_ratio)
        self.clip_length = int(defaults["clip_length"])
        self.token_drop = int(defaults["token_drop"])
        self.tokens_chunk_size = self.time_block
        self.token_overlap = self.time_shift
        self.tile_size = int(defaults["tile_size"])
        self.tile_overlap_min = int(defaults["tile_overlap_min"])
        self.has_encoder = bool(spec.has_encoder)
        self._ffn_chunk_rows_override = None
        self._vram_override = None
        self._encoder_lock = threading.Lock()
        self._qf_patchers = weakref.WeakSet()

        self.register_buffer("latents_mean", torch.tensor(spec.latents_mean, dtype=torch.float32))
        self.register_buffer("latents_std", torch.tensor(spec.latents_std, dtype=torch.float32))
        self.register_buffer(
            "pixel_mean",
            torch.tensor(defaults["pixel_mean"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor(defaults["pixel_std"], dtype=torch.float32).view(1, 3, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "qk_norm_scale", torch.ones(self.dim_head, dtype=target_dtype), persistent=False
        )

        if spec.post_quant_conv_prefix is not None:
            has_pqc_b = f"{spec.post_quant_conv_prefix}post_quant_conv.bias" in sd
            self.post_quant_conv = nn.Conv3d(
                self.latent_channels, self.latent_channels, 1, bias=has_pqc_b, dtype=target_dtype
            )
            _load_conv3d_1x1_from_sd(
                self.post_quant_conv, sd, spec.post_quant_conv_prefix, "post_quant_conv", target_dtype
            )
        else:
            self.post_quant_conv = None

        if self.has_encoder and not defer_encoder:
            self.encoder, self.quant_conv = _build_and_load_h3_encoder(spec, sd, target_dtype)
        else:
            self.encoder = None
            self.quant_conv = None

        (
            self.x_embedder,
            reg_param,
            self.blocks,
            self.norm_out,
            self.proj_out,
            self._proj_out_fp32,
        ) = _build_and_load_decoder_core(spec, target_dtype, sd)
        if reg_param is not None:
            self.register_tokens = reg_param
        else:
            self.register_parameter("register_tokens", None)

    def _apply(self, fn, recurse=True):
        return _apply_with_fp32_guard(self, super()._apply, fn, recurse, self.proj_out)

    def decode_output_shape(self, input_shape, *, layout_bthwc=False):
        return _h3_decode_output_shape(
            input_shape,
            latent_channels=self.latent_channels,
            out_channels=self.out_channels,
            time_block=self.time_block,
            vae_ratio_t=self.vae_ratio_t,
            vae_ratio=self.vae_ratio,
            layout_bthwc=layout_bthwc,
        )

    def _finalize_pixels(self, raw):
        p = raw.float() * self.pixel_std.to(device=raw.device, dtype=torch.float32)
        return p.add_(self.pixel_mean.to(device=raw.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def _decode_sol_raw_chunk(self, z_denorm_sub, t_global_offset, *, first_frame_only=False):
        """Run full lightweight shifted-window decoder on a chunk -> raw ImageNet [B,3,F_sub,H*16,W*16]."""
        b, _c, t_sub, h, w = z_denorm_sub.shape
        device = z_denorm_sub.device
        dtype = z_denorm_sub.dtype

        if self.post_quant_conv is not None:
            z_in = F.conv3d(
                z_denorm_sub,
                self.post_quant_conv.weight.to(device=device, dtype=dtype),
                None if self.post_quant_conv.bias is None else self.post_quant_conv.bias.to(device=device, dtype=dtype),
            )
        else:
            z_in = z_denorm_sub

        h_pix = F.linear(
            z_in.flatten(2).transpose(1, 2),
            self.x_embedder.weight.to(device=device, dtype=dtype),
            None if self.x_embedder.bias is None else self.x_embedder.bias.to(device=device, dtype=dtype),
        )
        plan = build_shifted_window_3d_plan(
            t_sub,
            h,
            w,
            window_time=self.time_block,
            window_spatial=self.window_spatial,
            time_shift=self.time_shift,
            globals_per_block=self.globals_per_block,
        )
        nb = (t_sub + self.time_block - 1) // self.time_block
        zero_tok = torch.zeros((b, 1, self.dim), device=device, dtype=dtype)
        if self.register_tokens is not None and self.register_count > 0:
            one_block = torch.cat(
                [self.register_tokens.to(device=device, dtype=dtype).expand(b, -1, -1), zero_tok],
                dim=1,
            )
        else:
            one_block = zero_tok
        h_glob = one_block.repeat(1, nb, 1)
        x = torch.cat([h_pix, h_glob], dim=1)
        del h_pix, h_glob, z_in

        freqs_by_parity = (
            build_periodic_3d_rope_table(
                t_sub, h, w,
                window_time=self.time_block, window_spatial=self.window_spatial,
                time_shift=self.time_shift, rot_dim=self.rot_dim, rope_theta=self.rope_theta,
                parity=0, t_global_offset=t_global_offset, num_globals=plan.num_globals,
                device=device, dtype=dtype,
            ),
            build_periodic_3d_rope_table(
                t_sub, h, w,
                window_time=self.time_block, window_spatial=self.window_spatial,
                time_shift=self.time_shift, rot_dim=self.rot_dim, rope_theta=self.rope_theta,
                parity=1, t_global_offset=t_global_offset, num_globals=plan.num_globals,
                device=device, dtype=dtype,
            ),
        )

        dev_local = (
            [(bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device)) for bk in plan.local[0]],
            [(bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device)) for bk in plan.local[1]],
        )
        dev_global = [
            (bk.query_length, bk.key_length, bk.q_idx.to(device), bk.k_idx.to(device))
            for bk in plan.global_buckets
        ]

        ck = _h3a._get_comfy_kitchen()
        can_int8_attn = self.attention_mode == "auto" and _h3a._is_cuda_tensor(x) and _h3a._ck_int8_attention_available(device)
        free_vram, _total_vram = self._vram_override if self._vram_override is not None else _h3a._query_vram_stats(device)
        if self._ffn_chunk_rows_override is not None:
            chunk_rows = max(1, min(plan.rows, int(self._ffn_chunk_rows_override)))
        else:
            chunk_rows = plan_ffn_chunk_rows(free_vram, plan.rows, self.dim, self.ffn_dim, dtype, batch_size=b)

        qk_scale = self.qk_norm_scale.to(device=device, dtype=dtype)
        for layer_idx, blk in enumerate(self.blocks):
            parity = layer_idx & 1
            qkv = _call_linear_slot(
                blk.to_qkv,
                x,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.eps,
            )
            qkv = qkv.view(b, plan.rows, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q, k, freqs_by_parity[parity], qk_scale, eps=blk.eps, rot_dim=self.rot_dim, inplace=True
            )

            attn_out = torch.empty((b, plan.rows, self.dim), device=device, dtype=dtype)
            use_int8_local = can_int8_attn and blk.is_int8 and ck is not None

            for sq, sk, q_idx_d, k_idx_d in dev_local[parity]:
                n_seq = q_idx_d.shape[0]
                qb = q[:, q_idx_d].reshape(b * n_seq, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                if use_int8_local and sq >= 64:
                    ob = ck.int8_attention(qb, kb, vb)
                else:
                    ob = F.scaled_dot_product_attention(qb, kb, vb)
                ob = ob.transpose(1, 2).reshape(b, n_seq * sq, self.dim)
                attn_out.index_copy_(1, q_idx_d.reshape(-1), ob)
                del qb, kb, vb, ob

            # Global buckets always run exact FP16/BF16/FP32 SDPA (never quantized attention).
            for sq, sk, q_idx_d, k_idx_d in dev_global:
                n_seq = q_idx_d.shape[0]
                qb = q[:, q_idx_d].reshape(b * n_seq, sq, self.heads, self.dim_head).transpose(1, 2)
                kb = k[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                vb = v[:, k_idx_d].reshape(b * n_seq, sk, self.heads, self.dim_head).transpose(1, 2)
                ob = F.scaled_dot_product_attention(qb, kb, vb)
                ob = ob.transpose(1, 2).reshape(b, n_seq * sq, self.dim)
                attn_out.index_copy_(1, q_idx_d.reshape(-1), ob)
                del qb, kb, vb, ob

            del qkv, q, k, v

            s1 = blk.scale1.to(device=device, dtype=dtype)
            s2 = blk.scale2.to(device=device, dtype=dtype)
            for r0 in range(0, plan.rows, chunk_rows):
                r1 = min(plan.rows, r0 + chunk_rows)
                x_sub = x[:, r0:r1, :]
                a_sub = attn_out[:, r0:r1, :]
                x_sub = _call_linear_slot(blk.to_out, a_sub, residual=x_sub, residual_scale=s1)
                h_sub = _call_linear_slot(
                    blk.ff_w1,
                    x_sub,
                    input_act="rms_norm",
                    input_act_weight=blk.norm2.weight,
                    input_act_eps=blk.eps,
                )
                x_sub = _call_linear_slot(
                    blk.ff_w2, h_sub, input_act="swiglu", residual=x_sub, residual_scale=s2
                )
                x[:, r0:r1, :] = x_sub
                del x_sub, a_sub, h_sub
            del attn_out

        # Streaming tail: for first_frame_only (repeated T=1 still image), project only tt=0 keeping pt==3.
        x_pix = x[:, : plan.pixels, :].view(b, t_sub, h, w, self.dim)
        no_w = self.norm_out.weight.to(device=device, dtype=torch.float32)
        no_b = None if self.norm_out.bias is None else self.norm_out.bias.to(device=device, dtype=torch.float32)
        proj_dt = torch.float32 if self._proj_out_fp32 else dtype
        pw = self.proj_out.weight.to(device=device, dtype=proj_dt)
        pb = None if self.proj_out.bias is None else self.proj_out.bias.to(device=device, dtype=proj_dt)

        t_limit = 1 if first_frame_only else t_sub
        frame_parts = []
        for tt in range(t_limit):
            h_seg = x_pix[:, tt : tt + 1, :, :, :]
            h_norm = F.layer_norm(h_seg.float(), (self.dim,), weight=no_w, bias=no_b, eps=self.eps)
            out_seg = F.linear(h_norm.to(proj_dt), pw, pb)
            out_seg = out_seg.view(
                b, 1, h, w, self.out_channels, self.vae_ratio_t, self.vae_ratio, self.vae_ratio
            )
            out_seg = out_seg.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
            out_seg = out_seg.reshape(
                b, self.out_channels, self.vae_ratio_t, h * self.vae_ratio, w * self.vae_ratio
            )
            tg = int(t_global_offset) + tt
            if first_frame_only or (tg % self.time_block) == 0:
                out_seg = out_seg[:, :, self.vae_ratio_t - 1 : self.vae_ratio_t, :, :]
            frame_parts.append(out_seg)
        del x, x_pix
        return torch.cat(frame_parts, dim=2)

    def _decode_sol_spatial_tiled_chunk(
        self,
        z_denorm_sub,
        t_global_offset,
        tile_h_lat,
        tile_w_lat,
        ov_h_lat,
        ov_w_lat,
        *,
        first_frame_only=False,
    ):
        _b, _c, _t, h, w = z_denorm_sub.shape
        y_starts, y_lens, y_ovs = _split_axis_with_zero_overlap_guard(h, tile_h_lat, ov_h_lat, unit=1)
        x_starts, x_lens, x_ovs = _split_axis_with_zero_overlap_guard(w, tile_w_lat, ov_w_lat, unit=1)
        if len(y_starts) == 1 and len(x_starts) == 1:
            return self._decode_sol_raw_chunk(z_denorm_sub, t_global_offset, first_frame_only=first_frame_only)
        tiles_2d = []
        for y0, yl in zip(y_starts, y_lens):
            row = []
            for x0, xl in zip(x_starts, x_lens):
                tile_raw = self._decode_sol_raw_chunk(
                    z_denorm_sub[:, :, :, y0 : y0 + yl, x0 : x0 + xl],
                    t_global_offset,
                    first_frame_only=first_frame_only,
                )
                row.append(tile_raw)
            tiles_2d.append(row)
        y_idx_px = [s * self.vae_ratio for s in y_starts]
        y_len_px = [ln * self.vae_ratio for ln in y_lens]
        y_ov_px = [o * self.vae_ratio for o in y_ovs]
        x_idx_px = [s * self.vae_ratio for s in x_starts]
        x_len_px = [ln * self.vae_ratio for ln in x_lens]
        x_ov_px = [o * self.vae_ratio for o in x_ovs]
        return _stitch_2d_tile_grid(
            tiles_2d, y_idx_px, y_len_px, y_ov_px, x_idx_px, x_len_px, x_ov_px,
            h * self.vae_ratio, w * self.vae_ratio,
        )

    def _execute_sol_plan(
        self, z_denorm, output_buffer, cur_batch, chunk_t, spatial_tile, spatial_overlap, *, first_frame_only=False
    ):
        b, _c, t_lat, _h, _w = z_denorm.shape
        for b0 in range(0, b, cur_batch):
            b1 = min(b, b0 + cur_batch)
            write_pos = 0
            for t0 in range(0, t_lat, chunk_t):
                t1 = min(t_lat, t0 + chunk_t)
                z_sub = z_denorm[b0:b1, :, t0:t1, :, :]
                if spatial_tile is None:
                    raw = self._decode_sol_raw_chunk(z_sub, t0, first_frame_only=first_frame_only)
                else:
                    th, tw = spatial_tile
                    ov_h, ov_w = spatial_overlap
                    raw = self._decode_sol_spatial_tiled_chunk(
                        z_sub, t0, th, tw, ov_h, ov_w, first_frame_only=first_frame_only
                    )
                fin = self._finalize_pixels(raw)
                nf = fin.shape[2]
                output_buffer[b0:b1, :, write_pos : write_pos + nf, :, :].copy_(
                    fin.to(device=output_buffer.device, dtype=output_buffer.dtype)
                )
                write_pos += nf
                del raw, fin, z_sub
                if first_frame_only:
                    break
        return output_buffer

    def _decode_sol_with_backoff(
        self,
        z_denorm,
        output_buffer,
        *,
        initial_chunk_t=None,
        explicit_spatial_tile=None,
        explicit_spatial_overlap=None,
        first_frame_only=False,
    ):
        b, _c, t_lat, h, w = z_denorm.shape
        free_vram, total_vram = (
            self._vram_override if self._vram_override is not None else _h3a._query_vram_stats(z_denorm.device)
        )
        cur_batch = b
        if first_frame_only:
            # Keep the repeated 5-latent still-image block intact; OOM falls back to batch=1 then spatial tiling.
            chunk_t = t_lat
        elif initial_chunk_t is not None:
            chunk_t = max(1, min(t_lat, int(initial_chunk_t)))
        else:
            chunk_t = plan_adaptive_temporal_chunk(
                free_vram,
                total_vram,
                b,
                t_lat,
                h,
                w,
                self.dim,
                self.ffn_dim,
                z_denorm.dtype,
                time_block=self.time_block,
                globals_per_block=self.globals_per_block,
            )
        spatial_mode = explicit_spatial_tile is not None
        if spatial_mode:
            tile_h, tile_w = int(explicit_spatial_tile[0]), int(explicit_spatial_tile[1])
            ov_h, ov_w = (
                (int(explicit_spatial_overlap[0]), int(explicit_spatial_overlap[1]))
                if explicit_spatial_overlap is not None
                else (_h3a._SPATIAL_OVERLAP_LATENT_DEFAULT, _h3a._SPATIAL_OVERLAP_LATENT_DEFAULT)
            )
        else:
            tile_h, tile_w = h, w
            ov_h = ov_w = _h3a._SPATIAL_OVERLAP_LATENT_DEFAULT

        while True:
            oom_hit = False
            oom_cls = None
            oom_msg = ""
            try:
                eff_ov = (min(ov_h, max(0, tile_h - 1)), min(ov_w, max(0, tile_w - 1)))
                return self._execute_sol_plan(
                    z_denorm,
                    output_buffer,
                    cur_batch,
                    chunk_t,
                    (tile_h, tile_w) if spatial_mode else None,
                    eff_ov,
                    first_frame_only=first_frame_only,
                )
            except Exception as exc:  # noqa: BLE001
                if not _h3a._is_oom_error(exc):
                    raise
                oom_hit = True
                oom_cls = type(exc)
                oom_msg = str(exc)

            # Exited except block: traceback frame references are now released before cleanup.
            if oom_hit:
                gc.collect()
                _h3a._empty_device_cache(z_denorm.device)
                if cur_batch > 1:
                    cur_batch = 1
                elif not first_frame_only and chunk_t > self.time_block:
                    chunk_t = next_oom_temporal_chunk(chunk_t, self.time_block)
                elif not first_frame_only and chunk_t > 1:
                    chunk_t = 1
                elif not spatial_mode and (h > 1 or w > 1):
                    spatial_mode = True
                    tile_h = max(1, (h + 1) // 2) if h > 1 else 1
                    tile_w = max(1, (w + 1) // 2) if w > 1 else 1
                elif spatial_mode and (tile_h > 1 or tile_w > 1):
                    if tile_h >= tile_w and tile_h > 1:
                        nxt = max(1, (tile_h + 1) // 2)
                        tile_h = nxt if nxt < tile_h else tile_h - 1
                    else:
                        nxt = max(1, (tile_w + 1) // 2)
                        tile_w = nxt if nxt < tile_w else tile_w - 1
                else:
                    raise oom_cls(oom_msg)

    def decode(self, z, output_buffer=None):
        _validate_finite_tensor(z, "latent z")
        out_shape = self.decode_output_shape(z.shape)
        if output_buffer is None:
            output_buffer = torch.empty(out_shape, dtype=torch.float32, device=_h3a._intermediate_device())
        lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        z_denorm = (z.float() * ls + lm).to(dtype=z.dtype)
        # Repeat lone still latent T==1 to a full time_block (5) before decoding; emit only 1st valid frame.
        is_still = z_denorm.shape[2] == 1
        if is_still:
            z_denorm = z_denorm.repeat(1, 1, self.time_block, 1, 1)
        return self._decode_sol_with_backoff(z_denorm, output_buffer, first_frame_only=is_still)

    def decode_tiled(self, z, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
        _validate_finite_tensor(z, "latent z")
        out_shape = self.decode_output_shape(z.shape)
        output_buffer = torch.empty(out_shape, dtype=torch.float32, device=_h3a._intermediate_device())
        lm = self.latents_mean.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        ls = self.latents_std.view(1, -1, 1, 1, 1).to(device=z.device, dtype=torch.float32)
        z_denorm = (z.float() * ls + lm).to(dtype=z.dtype)

        is_still = z_denorm.shape[2] == 1
        if is_still:
            z_denorm = z_denorm.repeat(1, 1, self.time_block, 1, 1)

        _b, _c, t_lat, h, w = z_denorm.shape
        # ComfyUI VAEDecodeTiled passes tile_x, tile_y, overlap in latent-cell units.
        tx_lat = h if tile_y is None else max(1, int(tile_y))
        tw_lat = w if tile_x is None else max(1, int(tile_x))
        if overlap is None:
            ov_h = min(_h3a._SPATIAL_OVERLAP_LATENT_DEFAULT, max(0, tx_lat - 1))
            ov_w = min(_h3a._SPATIAL_OVERLAP_LATENT_DEFAULT, max(0, tw_lat - 1))
        else:
            ov_req = max(0, int(overlap))
            ov_h = min(ov_req, max(0, tx_lat - 1))
            ov_w = min(ov_req, max(0, tw_lat - 1))
        init_t = None
        if not is_still and tile_t is not None:
            t_req = max(1, int(tile_t))
            init_t = (t_req // self.time_block) * self.time_block if t_req >= self.time_block else t_req
            init_t = max(1, min(t_lat, init_t))

        spatial_tile = (tx_lat, tw_lat) if (tile_x is not None or tile_y is not None) else None
        return self._decode_sol_with_backoff(
            z_denorm,
            output_buffer,
            initial_chunk_t=init_t,
            explicit_spatial_tile=spatial_tile,
            explicit_spatial_overlap=(ov_h, ov_w),
            first_frame_only=is_still,
        )

    def _ensure_encoder(self, target_device=None):
        return _ensure_h3_encoder(self, target_device=target_device)

    def encode(self, x, device=None):
        dev, dt = _resolve_encode_target(self, x, device=device)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev)

    def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
        dev, dt = _resolve_encode_target(self, x, device=None)
        self._ensure_encoder(target_device=dev)
        x_in = x.to(dtype=dt) if (isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != dt) else x
        return _encode_video_or_tiled(self, x_in, device=dev, tile_x=tile_x, tile_y=tile_y, overlap=overlap)


# -- Standard video decoder helper & lazy ComfyUI subclasses ------------------

class _QuantFunc36LDecoder(nn.Module):
    """Standard video VAE decoder using Int8ConvRotLinear/dense slots, attention_mode, and FP32 norm_out."""

    def __init__(self, spec, target_dtype, attention_mode, sd):
        super().__init__()
        self.arch = spec.arch
        self.is_vit2d = (spec.arch == "vit2d")
        self.is_ph3_vit = (spec.arch == "ph3_vit")
        self.dim = int(spec.dim)
        self.ffn_dim = int(spec.ffn_dim)
        self.heads = int(spec.heads)
        self.dim_head = int(spec.dim_head)
        self.patch_size = int(spec.vae_ratio)
        self.patch_size_t = int(spec.vae_ratio_t)
        self.out_channels = int(spec.out_channels)
        self.register_count = int(spec.register_count)
        self.rope_theta = float(spec.rope_theta)
        self.rot_dim = int(round(self.dim_head * spec.rope_dim_ratio))
        self.eps = float(spec.eps)
        self.attention_mode = attention_mode

        rope_axes = 2 if self.is_vit2d else 3
        freq_dim = self.rot_dim // (2 * rope_axes)
        # Keep inv_freq as a non-buffer FP64 attribute so parent `.to(bf16)` cannot truncate frequencies.
        self._inv_freq_fp64 = 1.0 / (self.rope_theta ** (torch.arange(freq_dim, dtype=torch.float64) / float(freq_dim)))
        self.register_buffer("qk_norm_scale", torch.ones(self.dim_head, dtype=target_dtype), persistent=False)

        (
            self.x_embedder,
            reg_param,
            self.transformer_blocks,
            self.norm_out,
            self.proj_out,
            self._proj_out_fp32,
        ) = _build_and_load_decoder_core(spec, target_dtype, sd)
        if reg_param is not None:
            self.register_tokens = reg_param
        else:
            self.register_parameter("register_tokens", None)

    @property
    def inv_freq(self):
        return self._inv_freq_fp64

    def _build_rope(self, t, h, w, num_suffix, device, dtype):
        if self.is_vit2d:
            rope_axes = 2
            coords_list = [
                (torch.arange(0.5, dim_sz, dtype=torch.float32, device=device) / float(dim_sz)) * 2.0 - 1.0
                for dim_sz in (h, w)
            ]
        elif self.is_ph3_vit:
            rope_axes = 3
            c_t = torch.full((t,), 2.0 * (0.5 / 7.0) - 1.0, dtype=torch.float32, device=device)
            coords_list = [
                c_t,
                (torch.arange(0.5, h, dtype=torch.float32, device=device) / float(h)) * 2.0 - 1.0,
                (torch.arange(0.5, w, dtype=torch.float32, device=device) / float(w)) * 2.0 - 1.0,
            ]
        else:
            rope_axes = 3
            coords_list = [
                (torch.arange(0.5, dim_sz, dtype=torch.float32, device=device) / float(dim_sz)) * 2.0 - 1.0
                for dim_sz in (t, h, w)
            ]
        img_ids = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1).reshape(1, -1, rope_axes)
        suffix_ids = torch.zeros((1, num_suffix, rope_axes), device=device, dtype=torch.float32)
        all_ids = torch.cat([img_ids, suffix_ids], dim=1)
        angles = (2.0 * math.pi) * all_ids[:, :, :, None] * self._inv_freq_fp64.to(device=device, dtype=torch.float32)[None, None, None, :]
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(1, all_ids.shape[1], 1, angles.shape[-1], 2, 2)
        return table.to(dtype=dtype)

    def forward(self, x, *, first_token_only=False):
        b, _c, lt, lh, lw = x.shape
        device, dtype = x.device, x.dtype
        h = F.linear(
            x.flatten(2).transpose(1, 2),
            self.x_embedder.weight.to(device=device, dtype=dtype),
            None if self.x_embedder.bias is None else self.x_embedder.bias.to(device=device, dtype=dtype),
        )
        num_patches = h.shape[1]
        num_suffix = 1 + self.register_count
        zero_tok = torch.zeros((b, 1, self.dim), device=device, dtype=dtype)
        if self.register_tokens is not None and self.register_count > 0:
            h = torch.cat(
                [h, self.register_tokens.to(device=device, dtype=dtype).expand(b, -1, -1), zero_tok],
                dim=1,
            )
        else:
            h = torch.cat([h, zero_tok], dim=1)
        seq_len = h.shape[1]

        rotary = self._build_rope(lt, lh, lw, num_suffix, device, dtype)
        qk_scale = self.qk_norm_scale.to(device=device, dtype=dtype)
        ck = _h3a._get_comfy_kitchen()
        can_int8_attn = self.attention_mode == "auto" and _h3a._is_cuda_tensor(h) and _h3a._ck_int8_attention_available(device)

        for blk in self.transformer_blocks:
            qkv = _call_linear_slot(
                blk.to_qkv,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm1.weight,
                input_act_eps=blk.eps,
            )
            qkv = qkv.view(b, seq_len, self.heads, 3 * self.dim_head)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q, k = fused_rms_rope_split_half(
                q, k, rotary, qk_scale, eps=blk.eps, rot_dim=self.rot_dim, inplace=True
            )
            q, k, v = (t_i.transpose(1, 2) for t_i in (q, k, v))
            if can_int8_attn and blk.is_int8 and ck is not None:
                out = ck.int8_attention(q, k, v)
            else:
                out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(b, seq_len, self.dim)
            s1 = blk.scale1.to(device=device, dtype=dtype)
            s2 = blk.scale2.to(device=device, dtype=dtype)
            h = _call_linear_slot(blk.to_out, out, residual=h, residual_scale=s1)
            h_ff = _call_linear_slot(
                blk.ff_w1,
                h,
                input_act="rms_norm",
                input_act_weight=blk.norm2.weight,
                input_act_eps=blk.eps,
            )
            h = _call_linear_slot(blk.ff_w2, h_ff, input_act="swiglu", residual=h, residual_scale=s2)
            del qkv, q, k, v, out, h_ff

        out_lt = 1 if first_token_only else lt
        h_pix = h[:, : out_lt * lh * lw, :] if first_token_only else h[:, :num_patches, :]
        no_w = self.norm_out.weight.to(device=device, dtype=torch.float32)
        no_b = None if self.norm_out.bias is None else self.norm_out.bias.to(device=device, dtype=torch.float32)
        h_norm = F.layer_norm(h_pix.float(), (self.dim,), weight=no_w, bias=no_b, eps=self.eps)
        proj_dt = torch.float32 if self._proj_out_fp32 else dtype
        out = F.linear(
            h_norm.to(proj_dt),
            self.proj_out.weight.to(device=device, dtype=proj_dt),
            None if self.proj_out.bias is None else self.proj_out.bias.to(device=device, dtype=proj_dt),
        )
        out = out.view(
            b, out_lt, lh, lw, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size
        )
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(
            b, self.out_channels, out_lt * self.patch_size_t, lh * self.patch_size, lw * self.patch_size
        )
