"""L1 asynchronous PyTorch CUDA warmup, deep Python object byte estimator, and continuous proportional co-residency policy.

Strictly L1 (zero L2 imports):
- Deep resident Python heap estimator (`estimate_python_object_bytes`) for bounded <=10 MiB metadata LRUs.
- Continuous dimensionless proportional co-residency policy (`can_admit_co_residency`) with zero hardcoded GB
  cliffs, mandatory active+pending reservation deduction, WDDM DXGI dedicated availability alignment
  (`min(cuda_free, dxgi_dedicated_avail)`), and proportional host RAM headroom (`k_ram`/`rho_ram`).
- Single-trigger Vision-only async PyTorch cuDNN warmup (`schedule_async_torch_cuda_warmup`) with `#95`
  3-state static vision capability gating (`True`/`False`/`None`) and fail-closed safety guards.
- Pure coordination helpers for background DiT/Upscaler preloading and sealed safetensors fast header detection.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import hashlib
import os
import stat
import sys
import threading
from typing import Any

from . import cache_registry as _qf_cache_reg

_LARGE_VRAM_POLICY_MIB_SHIFT = 20
_CO_RES_ALPHA_LINUX = 0.88
_CO_RES_ALPHA_WDDM = 0.82
_CO_RES_ALPHA_UNK_LINUX = 0.50
_CO_RES_ALPHA_UNK_WDDM = 0.45
_CO_RES_BETA_UNK = 0.025
_CO_RES_K_RAM_LINUX = 1.25
_CO_RES_K_RAM_WDDM = 1.50
_CO_RES_RHO_RAM_LINUX = 0.10
_CO_RES_RHO_RAM_WDDM = 0.15
_BG_DIT_ENC_RESERVE_MULTIMODAL_RATIO = 0.25
_BG_DIT_ENC_RESERVE_DEFAULT_RATIO = 0.15
_BG_DIT_ENC_RESERVE_CLIP_FLOOR_RATIO = 0.06
_BG_DIT_FAST_STAT_MULT = 1.15
_STANDALONE_UPSCALER_DEFAULT_BYTES = 700 << 20
_TORCH_WARMUP_WORKSPACE_ESTIMATE_BYTES = 250 << 20
_TORCH_WARMUP_BETA_UNK = 0.02
_TORCH_WARMUP_DEFAULT_JOIN_TIMEOUT_SEC = 5.0
_BG_DIT_PRELOAD_DEFAULT_JOIN_TIMEOUT_SEC = 15.0
_TORCH_WARMUP_CONV3D_CH = 4
_TORCH_WARMUP_CONV3D_T = 2
_TORCH_WARMUP_CONV3D_HW = 4
_TORCH_WARMUP_CONV1D_CH = 16
_TORCH_WARMUP_CONV1D_LEN = 32
_TORCH_WARMUP_CONV1D_STD_KERNEL = 7
_TORCH_WARMUP_CONV1D_STD_PAD = 3
_TORCH_WARMUP_CONV1D_DIL_KERNEL = 3
_TORCH_WARMUP_CONV1D_DIL_PAD = 3
_TORCH_WARMUP_CONV1D_DILATION = 3
_TORCH_WARMUP_CONV1D_DW_KERNEL = 12
_TORCH_WARMUP_CONV1D_DW_STRIDE = 2
_TORCH_WARMUP_CONV1D_DW_PAD = 5
_TORCH_WARMUP_CONV_T1D_NP2_KERNEL = 9
_TORCH_WARMUP_CONV_T1D_NP2_STRIDE = 5
_TORCH_WARMUP_CONV_T1D_NP2_PAD = 2
_TORCH_WARMUP_CONV2D_HW = 8
_TORCH_WARMUP_CONV_KERNEL = 3
_TORCH_WARMUP_MATMUL_DIM = 16
_TORCH_WARMUP_SDPA_SEQ = 8
_TORCH_WARMUP_BF16_MIN_SM_MAJOR = 8
_ESTIMATE_OBJECT_BYTES_DEPTH_EXCEEDED_FLOOR = 10 << 20

_UNSET = object()
_TRUTHY_PRELOAD_ENV_VALUES = frozenset({"", "auto", "1", "true", "yes", "on"})
_FALSY_ENV_VALUES = frozenset({"0", "false", "no", "off"})

_TORCH_WARMUP_LOCK = threading.Lock()
_TORCH_WARMUP_CACHE: dict[int, dict[str, Any]] = {}


def estimate_python_object_bytes(
    obj: Any,
    *,
    max_depth: int = 32,
    max_bytes: int | None = None,
) -> int:
    """Estimate deep resident Python heap bytes via iterative ``sys.getsizeof`` with cycle guard.

    Fails closed when traversal depth hits ``max_depth`` on a non-primitive container/object by
    returning ``max(total, cap + 1)`` so deep nesting can never bypass bounded metadata cache caps.
    """
    cap = _ESTIMATE_OBJECT_BYTES_DEPTH_EXCEEDED_FLOOR if max_bytes is None else max(0, int(max_bytes))
    seen: set[int] = set()
    total = 0
    stack: list[tuple[Any, int]] = [(obj, int(max_depth))]
    while stack:
        val, depth = stack.pop()
        oid = id(val)
        if oid in seen:
            continue
        seen.add(oid)
        total += sys.getsizeof(val)
        if val is None or isinstance(val, (str, bytes, bytearray, int, float, bool)):
            continue
        if depth <= 0:
            return int(max(total, cap + 1))
        next_depth = depth - 1
        if isinstance(val, Mapping):
            for k, v in val.items():
                stack.append((k, next_depth))
                stack.append((v, next_depth))
            continue
        if isinstance(val, (list, tuple, set, frozenset)):
            for item in val:
                stack.append((item, next_depth))
            continue
        dct = getattr(val, "__dict__", None)
        if isinstance(dct, dict):
            stack.append((dct, next_depth))
        slots = getattr(type(val), "__slots__", None)
        if isinstance(slots, str):
            slots = (slots,)
        if isinstance(slots, (tuple, list)):
            for sname in slots:
                if isinstance(sname, str) and hasattr(val, sname):
                    stack.append((getattr(val, sname), next_depth))
    return int(total)


def mb_to_bytes(mb: int) -> int:
    """Convert non-negative MiB integer to bytes (L1 helper to avoid raw shift literals in L2)."""
    return max(0, int(mb or 0)) << _LARGE_VRAM_POLICY_MIB_SHIFT


def bytes_to_mb(nbytes: int) -> int:
    """Convert non-negative bytes integer to MiB (L1 helper to avoid raw shift literals in L2)."""
    b = max(0, int(nbytes or 0))
    return max(1, b >> _LARGE_VRAM_POLICY_MIB_SHIFT) if b > 0 else 0


def effective_vram_budget_bytes(node_budget_mb: int = 0) -> int:
    """Return the strictest positive budget in bytes across ``QF_VRAM_BUDGET_MB`` and ``node_budget_mb``."""
    pos: list[int] = []
    raw_env = (os.environ.get("QF_VRAM_BUDGET_MB") or "").strip()
    if raw_env:
        try:
            env_mb = int(raw_env)
            if env_mb > 0:
                pos.append(env_mb)
        except ValueError:
            pass
    if isinstance(node_budget_mb, int) and not isinstance(node_budget_mb, bool) and node_budget_mb > 0:
        pos.append(int(node_budget_mb))
    return (min(pos) << _LARGE_VRAM_POLICY_MIB_SHIFT) if pos else 0


def _is_wddm_mode() -> bool:
    wddm_sim = (os.environ.get("QF_WDDM_SIMULATE") or "").strip().lower() in ("1", "true", "yes", "on")
    return sys.platform == "win32" or wddm_sim


def _query_dxgi_dedicated_avail_bytes(dev_id: int) -> int | None:
    """Read-only DXGI dedicated VRAM availability from #97 telemetry when loaded (never loads DLL)."""
    try:
        from ..introspection import telemetry as _qf_tel  # noqa: PLC0415

        has_fn = getattr(_qf_tel, "has_vram_telemetry_capi", None)
        if not callable(has_fn) or not has_fn():
            return None
        payload = _qf_tel.get_vram_telemetry(int(dev_id))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, Mapping):
        return None
    devices = payload.get("devices")
    if not isinstance(devices, list):
        return None
    for entry in devices:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("device_id") != int(dev_id):
            continue
        raw_dxgi = entry.get("dxgi_dedicated_avail_bytes")
        if isinstance(raw_dxgi, int) and not isinstance(raw_dxgi, bool) and raw_dxgi >= 0:
            return int(raw_dxgi)
    return None


def query_effective_cuda_vram(
    dev_id: int,
    torch_mod: Any = None,
    *,
    vram_budget_mb: int = 0,
    extra_used_bytes: int = 0,
    dxgi_dedicated_avail_bytes: int | None = None,
) -> tuple[int, int] | None:
    """Return ``(eff_free_bytes, eff_total_bytes)`` respecting physical VRAM, WDDM DXGI cap, and logical budget."""
    tmod = torch_mod
    if tmod is None:
        tmod = sys.modules.get("torch")
    cuda_mod = getattr(tmod, "cuda", None) if tmod is not None else None
    if cuda_mod is None:
        return None
    is_avail = getattr(cuda_mod, "is_available", None)
    if callable(is_avail) and not is_avail():
        return None
    mem_fn = getattr(cuda_mod, "mem_get_info", None)
    if not callable(mem_fn):
        return None
    try:
        phys_free, phys_total = mem_fn(int(dev_id))
        phys_free_b = max(0, int(phys_free))
        phys_total_b = max(0, int(phys_total))
    except Exception:  # noqa: BLE001
        return None
    dxgi_cap: int | None = None
    if isinstance(dxgi_dedicated_avail_bytes, int) and not isinstance(dxgi_dedicated_avail_bytes, bool):
        if dxgi_dedicated_avail_bytes >= 0:
            dxgi_cap = int(dxgi_dedicated_avail_bytes)
    elif _is_wddm_mode():
        dxgi_cap = _query_dxgi_dedicated_avail_bytes(int(dev_id))
    if dxgi_cap is not None:
        phys_free_b = min(phys_free_b, dxgi_cap)
    extra_b = max(0, int(extra_used_bytes or 0))
    phys_free_adj = max(0, phys_free_b - extra_b)
    eff_budget_b = effective_vram_budget_bytes(vram_budget_mb)
    if eff_budget_b > 0:
        eff_total_b = min(phys_total_b, eff_budget_b)
        used_est = max(0, phys_total_b - phys_free_b) + extra_b
        eff_free_b = min(phys_free_adj, max(0, eff_budget_b - used_est))
    else:
        eff_total_b = phys_total_b
        eff_free_b = phys_free_adj
    return eff_free_b, eff_total_b


def check_host_ram_headroom(
    candidate_bytes: int,
    *,
    is_wddm: bool | None = None,
    min_ram_mult: float = 0.0,
    ram_info: Mapping[str, Any] | None = None,
) -> bool:
    """Continuous proportional host-RAM check (`eff_ram >= k_ram * cand` and `eff_ram - cand >= rho_ram * total_ram`)."""
    if isinstance(candidate_bytes, bool) or candidate_bytes is None:
        return False
    cand = int(candidate_bytes)
    if cand < 0:
        return False
    info = ram_info
    if info is None:
        try:
            from ..introspection import telemetry as _qf_tel  # noqa: PLC0415

            info = _qf_tel._read_host_ram_readonly()  # noqa: SLF001
        except Exception:  # noqa: BLE001
            return False
    if not isinstance(info, Mapping):
        return False
    eff_ram = info.get("effective_available_bytes")
    if eff_ram is None:
        eff_ram = info.get("available_bytes")
    total_ram = info.get("total_bytes")
    if (
        eff_ram is None
        or isinstance(eff_ram, bool)
        or not isinstance(eff_ram, int)
        or eff_ram < 0
        or total_ram is None
        or isinstance(total_ram, bool)
        or not isinstance(total_ram, int)
        or total_ram <= 0
    ):
        return False
    wddm = _is_wddm_mode() if is_wddm is None else bool(is_wddm)
    k_ram = max(float(min_ram_mult or 0.0), _CO_RES_K_RAM_WDDM if wddm else _CO_RES_K_RAM_LINUX)
    rho_ram = _CO_RES_RHO_RAM_WDDM if wddm else _CO_RES_RHO_RAM_LINUX
    return bool(eff_ram >= k_ram * cand and (eff_ram - cand) >= rho_ram * total_ram)


def can_admit_co_residency(
    dev_id: int,
    *,
    candidate_bytes: int | None,
    known_active_reserve_bytes: int = 0,
    pending_inflight_reserve_bytes: int = 0,
    next_stage_need_bytes: int | None = 0,
    unknown_next_stage: bool = False,
    candidate_already_resident: bool = False,
    vram_budget_mb: int = 0,
    vram_budget_bytes: int = 0,
    torch_mod: Any = None,
    dxgi_dedicated_avail_bytes: int | None = None,
    check_host_ram: bool | None = None,
    ram_info: Mapping[str, Any] | None = None,
    beta_unk_override: float | None = None,
) -> bool:
    """Dimensionless proportional VRAM & Host-RAM co-residency admission gate (0 hardcoded GB cliffs).

    Always deducts `known_active_reserve_bytes + pending_inflight_reserve_bytes` first, including when
    `unknown_next_stage=True`. Under WDDM, free VRAM is capped by `min(cuda_free, dxgi_dedicated_avail)`.
    """
    if candidate_bytes is None or isinstance(candidate_bytes, bool):
        return False
    cand = int(candidate_bytes)
    if cand <= 0:
        return False
    budget_mb_vals: list[int] = []
    if isinstance(vram_budget_mb, int) and not isinstance(vram_budget_mb, bool) and vram_budget_mb > 0:
        budget_mb_vals.append(int(vram_budget_mb))
    if isinstance(vram_budget_bytes, int) and not isinstance(vram_budget_bytes, bool) and vram_budget_bytes > 0:
        budget_mb_vals.append(max(1, int(vram_budget_bytes) >> _LARGE_VRAM_POLICY_MIB_SHIFT))
    node_mb = min(budget_mb_vals) if budget_mb_vals else 0

    qecv_kw: dict[str, Any] = {"vram_budget_mb": node_mb}
    if dxgi_dedicated_avail_bytes is not None:
        qecv_kw["dxgi_dedicated_avail_bytes"] = dxgi_dedicated_avail_bytes
    mem_pair = query_effective_cuda_vram(int(dev_id), torch_mod, **qecv_kw)
    if mem_pair is None:
        return False
    eff_free_b, eff_total_b = mem_pair
    if eff_total_b <= 0 or eff_free_b < 0:
        return False

    wddm = _is_wddm_mode()
    alpha = _CO_RES_ALPHA_WDDM if wddm else _CO_RES_ALPHA_LINUX
    alpha_unk = _CO_RES_ALPHA_UNK_WDDM if wddm else _CO_RES_ALPHA_UNK_LINUX
    beta_unk = _CO_RES_BETA_UNK if beta_unk_override is None else float(beta_unk_override)

    live_used = max(0, eff_total_b - eff_free_b)
    known_active = max(0, int(known_active_reserve_bytes or 0))
    pending_inflight = max(0, int(pending_inflight_reserve_bytes or 0))
    known_reserved = known_active + pending_inflight
    used_plus_known = live_used + known_reserved
    cand_delta = 0 if candidate_already_resident else cand

    if unknown_next_stage or next_stage_need_bytes is None:
        if cand > beta_unk * eff_total_b:
            return False
        if (used_plus_known + cand_delta) > alpha_unk * eff_total_b:
            return False
        if (known_reserved + cand_delta) > alpha_unk * eff_free_b:
            return False
    else:
        if isinstance(next_stage_need_bytes, bool):
            return False
        next_need = max(0, int(next_stage_need_bytes))
        if (used_plus_known + cand_delta + next_need) > alpha * eff_total_b:
            return False
        if (known_reserved + cand_delta + next_need) > alpha * eff_free_b:
            return False

    do_ram_check = check_host_ram if check_host_ram is not None else ((not candidate_already_resident) or wddm)
    if do_ram_check:
        if not check_host_ram_headroom(cand, is_wddm=wddm, ram_info=ram_info):
            return False
    return True


def default_bg_dit_enc_reserve_bytes(
    dev_id: int = 0,
    *,
    is_multimodal: bool = False,
    torch_mod: Any = None,
    vram_budget_mb: int = 0,
) -> int:
    """Estimate pending encode-stage VRAM reserve on ``dev_id`` proportionally (zero hardcoded GB cliffs)."""
    has_clip_on_dev = False
    pending_deficit = 0
    for prov in _qf_cache_reg.CACHE_REGISTRY.list_handle_providers():
        if prov.kind not in ("clip", "vae"):
            continue
        try:
            handles = prov.list_handles() or ()
        except Exception:  # noqa: BLE001
            continue
        for hld in handles:
            if hld is None or getattr(hld, "_closed", False):
                continue
            h_dev = getattr(hld, "device_id", 0)
            if isinstance(h_dev, int) and not isinstance(h_dev, bool) and int(h_dev) != int(dev_id):
                continue
            if prov.kind == "clip":
                has_clip_on_dev = True
            info = getattr(hld, "info", None)
            est_b = max(
                int(getattr(info, "estimated_weight_bytes", 0) or 0) if info is not None else 0,
                int(getattr(hld, "capacity_bytes", 0) or 0),
                int(getattr(hld, "host_weight_bytes", 0) or 0),
            )
            res_fn = getattr(hld, "resident_vram_bytes", None)
            res_b = 0
            if callable(res_fn):
                try:
                    res_b = max(0, int(res_fn(non_blocking=True) or 0))
                except TypeError:
                    try:
                        res_b = max(0, int(res_fn() or 0))
                    except Exception:  # noqa: BLE001
                        res_b = 0
                except Exception:  # noqa: BLE001
                    res_b = 0
            if est_b > res_b:
                pending_deficit += est_b - res_b
    mem_pair = query_effective_cuda_vram(int(dev_id), torch_mod, vram_budget_mb=vram_budget_mb)
    eff_total_b = int(mem_pair[1]) if mem_pair is not None else 0
    if has_clip_on_dev:
        clip_floor = int(round(_BG_DIT_ENC_RESERVE_CLIP_FLOOR_RATIO * eff_total_b)) if eff_total_b > 0 else 0
        return pending_deficit + clip_floor
    ratio = _BG_DIT_ENC_RESERVE_MULTIMODAL_RATIO if is_multimodal else _BG_DIT_ENC_RESERVE_DEFAULT_RATIO
    base_floor = int(round(ratio * eff_total_b)) if eff_total_b > 0 else 0
    return max(pending_deficit, base_floor)


def can_admit_bg_dit_preload(
    dev_id: int,
    *,
    vram_budget_bytes: int = 0,
    cold_bytes: int | None = 0,
    reserved_bytes: int = 0,
    enc_reserve_bytes: int = 0,
    torch_mod: Any = None,
    dxgi_dedicated_avail_bytes: int | None = None,
) -> bool:
    """Centralized L1 proportional VRAM & host-RAM admission check for background DiT preloading."""
    return can_admit_co_residency(
        int(dev_id),
        candidate_bytes=cold_bytes,
        known_active_reserve_bytes=0,
        pending_inflight_reserve_bytes=max(0, int(reserved_bytes or 0)),
        next_stage_need_bytes=max(0, int(enc_reserve_bytes or 0)),
        unknown_next_stage=False,
        candidate_already_resident=False,
        vram_budget_bytes=int(vram_budget_bytes or 0),
        torch_mod=torch_mod,
        dxgi_dedicated_avail_bytes=dxgi_dedicated_avail_bytes,
        check_host_ram=True,
    )


def should_keep_standalone_upscaler_resident(
    dev_id: int,
    *,
    vram_budget_mb: int = 0,
    candidate_bytes: int = _STANDALONE_UPSCALER_DEFAULT_BYTES,
    known_active_reserve_bytes: int = 0,
    pending_inflight_reserve_bytes: int = 0,
    candidate_already_resident: bool = True,
    torch_mod: Any = None,
    dxgi_dedicated_avail_bytes: int | None = None,
) -> bool:
    """Proportional admission (`beta_unk=0.025`, `alpha_unk=0.50/0.45`) when next-stage consumer is unknown."""
    raw_kill = (os.environ.get("QF_UPSCALER_KEEP_RESIDENT") or "").strip().lower()
    if raw_kill in _FALSY_ENV_VALUES:
        return False
    return can_admit_co_residency(
        int(dev_id),
        candidate_bytes=candidate_bytes,
        known_active_reserve_bytes=known_active_reserve_bytes,
        pending_inflight_reserve_bytes=pending_inflight_reserve_bytes,
        unknown_next_stage=True,
        candidate_already_resident=candidate_already_resident,
        vram_budget_mb=vram_budget_mb,
        torch_mod=torch_mod,
        dxgi_dedicated_avail_bytes=dxgi_dedicated_avail_bytes,
    )


def bg_preload_env_disabled(*, component: str = "dit") -> bool:
    """Return True if global `QF_ASYNC_PRELOAD` or component-specific bg preload env var disables preloading."""
    raw_global = (os.environ.get("QF_ASYNC_PRELOAD") or "").strip().lower()
    if raw_global not in _TRUTHY_PRELOAD_ENV_VALUES:
        return True
    env_name = "QF_BG_UPSCALER_PRELOAD" if str(component).strip().lower() == "upscaler" else "QF_BG_DIT_PRELOAD"
    raw_comp = (os.environ.get(env_name) or "").strip().lower()
    return raw_comp not in _TRUTHY_PRELOAD_ENV_VALUES


def fast_estimate_cold_bytes_from_weights_path(weights_path: Any) -> int | None:
    """Sub-millisecond main-thread cold VRAM estimate (`1.15 * stat.st_size`), fail-closed on invalid path."""
    if not isinstance(weights_path, (str, os.PathLike)):
        return None
    path_str = os.fspath(weights_path)
    if not isinstance(path_str, str) or not path_str.strip():
        return None
    try:
        st = os.stat(path_str)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        return None
    return int(round(st.st_size * _BG_DIT_FAST_STAT_MULT))


def api_key_isolation_hash(api_key: Any) -> str:
    """Return deterministic SHA-256 hex digest for explicit API keys, or empty string for unkeyed consumers."""
    if api_key is None:
        return ""
    text = str(api_key).strip()
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bg_preload_should_re_raise_error(
    flight: Mapping[str, Any],
    *,
    consumer_api_key: Any,
    current_session_epoch: int,
) -> bool:
    """Isolate background preload auth/runtime errors across distinct API key consumers and key epochs."""
    if flight.get("error") is None:
        return False
    if flight.get("error_epoch") != int(current_session_epoch):
        return False
    return str(flight.get("api_key_hash", "")) == api_key_isolation_hash(consumer_api_key)


def reconcile_bg_preload_reservation_locked(
    reserved_map: dict[int, int],
    flight: dict[str, Any],
    *,
    exact_cold_bytes: int | None,
    dev_id: int,
    vram_budget_bytes: int = 0,
    enc_reserve_bytes: int = 0,
    torch_mod: Any = None,
    dxgi_dedicated_avail_bytes: int | None = None,
) -> bool:
    """Atomically reconcile a flight's `fast_est -> exact_cold` reservation under `_BG_PRELOAD_COORD_LOCK`.

    Excludes the flight's own prior reservation before re-evaluating `can_admit_bg_dit_preload` so self-reservation
    is never double-counted. Caller holds `_BG_PRELOAD_COORD_LOCK`.
    """
    if exact_cold_bytes is None or isinstance(exact_cold_bytes, bool):
        return False
    exact_i = int(exact_cold_bytes)
    if exact_i <= 0:
        return False
    dev_k = int(dev_id)
    prior_res = max(0, int(flight.get("reserved_bytes", 0) or 0))
    cur_total = max(0, int(reserved_map.get(dev_k, 0) or 0))
    other_reserved = max(0, cur_total - prior_res)
    admitted = can_admit_bg_dit_preload(
        dev_k,
        vram_budget_bytes=vram_budget_bytes,
        cold_bytes=exact_i,
        reserved_bytes=other_reserved,
        enc_reserve_bytes=enc_reserve_bytes,
        torch_mod=torch_mod,
        dxgi_dedicated_avail_bytes=dxgi_dedicated_avail_bytes,
    )
    if not admitted:
        return False
    flight["reserved_bytes"] = exact_i
    reserved_map[dev_k] = other_reserved + exact_i
    return True


def is_sealed_safetensors_header_fast(weights_path: Any) -> bool:
    """Fast (<0.05 ms) sealed QuantFunc stub detector reusing L1 safetensors header cache (0 C-API/HTTP calls)."""
    if not isinstance(weights_path, (str, os.PathLike)):
        return False
    path_str = os.fspath(weights_path)
    if not isinstance(path_str, str) or not path_str.strip():
        return False
    try:
        from ..introspection import safetensors_header as _qfh  # noqa: PLC0415

        hdr, _data_start, _file_size = _qfh.read_safetensors_header_cached(path_str, strict=False)
        if not isinstance(hdr, Mapping):
            return False
        meta = hdr.get("__metadata__")
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        return bool(_qfh.is_sealed_quantfunc_stub(meta if isinstance(meta, Mapping) else None, tensors))
    except Exception:  # noqa: BLE001
        return False


def classify_torch_vision_warmup_action(
    vision_cap: Mapping[str, Any] | None,
    *,
    has_caller_deepstack_indexes: bool = False,
) -> str:
    """Classify `#95` static vision capability into `'skip'`, `'run'`, or `'defer'` (strict 3-state semantics).

    - `'skip'`: native C++ Vision Tower handles encode (`native is True` or `requires_config is True` + caller indexes).
    - `'run'`: native C++ Vision Tower explicitly unsupported (`native is False` and `requires_config is not True`),
      or disabled via `QF_NATIVE_VISION_TOWER=0`.
    - `'defer'`: `#95` key missing (`native is None`, e.g. older engine) or `requires_config is True` without caller
      indexes; never conflates missing `None` with explicit `False`.
    """
    raw_native_env = (os.environ.get("QF_NATIVE_VISION_TOWER") or "").strip().lower()
    if raw_native_env in _FALSY_ENV_VALUES:
        return "run"
    if not isinstance(vision_cap, Mapping):
        return "defer"
    native = vision_cap.get("vision_tower_native_supported", None)
    req_cfg = vision_cap.get("vision_tower_requires_config", None)
    if native is True or (req_cfg is True and bool(has_caller_deepstack_indexes)):
        return "skip"
    if native is False and req_cfg is not True:
        return "run"
    return "defer"


def _non_inference_ctx_l1(torch_mod: Any):
    stack = contextlib.ExitStack()
    inf_fn = getattr(torch_mod, "inference_mode", None)
    if callable(inf_fn):
        stack.enter_context(inf_fn(False))
    ng_fn = getattr(torch_mod, "no_grad", None)
    if callable(ng_fn):
        stack.enter_context(ng_fn())
    return stack


def _is_stream_capturing_safe(dev_id: int, cuda_mod: Any) -> bool:
    cap_fn = getattr(cuda_mod, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    dev_ctx = getattr(cuda_mod, "device", None)
    try:
        if callable(dev_ctx):
            with dev_ctx(int(dev_id)):
                return bool(cap_fn())
        return bool(cap_fn())
    except Exception:  # noqa: BLE001
        return True


def _resolve_inflight_preload_reserve_bytes(dev_id: int) -> int:
    """Read single-source in-flight DiT preload reservation for `dev_id` from lazy_engine if loaded."""
    pkg = __package__
    candidates: list[str] = []
    if pkg and "." in pkg:
        candidates.append(f"{pkg.rsplit('.', 1)[0]}.model_patchers.lazy_engine")
    if "qf_internal.model_patchers.lazy_engine" not in candidates:
        candidates.append("qf_internal.model_patchers.lazy_engine")
    for mod_name in candidates:
        le_mod = sys.modules.get(mod_name)
        if le_mod is None:
            continue
        fn = getattr(le_mod, "_get_inflight_preload_reserved_bytes", None)
        if callable(fn):
            try:
                return max(0, int(fn(int(dev_id)) or 0))
            except Exception:  # noqa: BLE001
                return 0
    return 0


def schedule_async_torch_cuda_warmup(
    dev_id: int,
    torch_mod: Any = None,
    *,
    vram_budget_mb: int = 0,
    vision_cap: Mapping[str, Any] | None | object = _UNSET,
    has_caller_deepstack_indexes: bool = False,
    candidate_bytes: int = _TORCH_WARMUP_WORKSPACE_ESTIMATE_BYTES,
    known_active_reserve_bytes: int = 0,
    pending_inflight_reserve_bytes: int | None = None,
    dxgi_dedicated_avail_bytes: int | None = None,
) -> bool:
    """Schedule a one-shot tiny (<2 MiB) background PyTorch cuDNN warmup with `#95` 3-state & proportional gating."""
    if sys is None or sys.is_finalizing():
        return False
    raw_env = (os.environ.get("QF_ASYNC_TORCH_WARMUP") or "").strip().lower()
    if raw_env in _FALSY_ENV_VALUES:
        return False
    if vision_cap is not _UNSET:
        action = classify_torch_vision_warmup_action(
            vision_cap if isinstance(vision_cap, Mapping) else None,
            has_caller_deepstack_indexes=has_caller_deepstack_indexes,
        )
        if action != "run":
            return False
    tmod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    cuda_mod = getattr(tmod, "cuda", None) if tmod is not None else None
    if cuda_mod is None:
        return False
    is_avail = getattr(cuda_mod, "is_available", None)
    if not callable(is_avail) or not is_avail():
        return False
    is_init = getattr(cuda_mod, "is_initialized", None)
    if callable(is_init) and not is_init():
        return False
    if _is_stream_capturing_safe(int(dev_id), cuda_mod):
        return False
    eff_pending_reserve = (
        _resolve_inflight_preload_reserve_bytes(int(dev_id))
        if pending_inflight_reserve_bytes is None
        else max(0, int(pending_inflight_reserve_bytes))
    )
    if not can_admit_co_residency(
        int(dev_id),
        candidate_bytes=candidate_bytes,
        known_active_reserve_bytes=known_active_reserve_bytes,
        pending_inflight_reserve_bytes=eff_pending_reserve,
        unknown_next_stage=True,
        candidate_already_resident=False,
        vram_budget_mb=vram_budget_mb,
        torch_mod=tmod,
        dxgi_dedicated_avail_bytes=dxgi_dedicated_avail_bytes,
        check_host_ram=False,
        beta_unk_override=_TORCH_WARMUP_BETA_UNK,
    ):
        return False

    dev_key = int(dev_id)
    with _TORCH_WARMUP_LOCK:
        st = _TORCH_WARMUP_CACHE.get(dev_key)
        if st is not None:
            if st.get("done"):
                return True
            th_existing = st.get("thread")
            if th_existing is not None and th_existing.is_alive():
                # Never overwrite a still-alive thread (even if previously cancelled/timed out).
                return not st["cancel_ev"].is_set()
            if st.get("starting"):
                return not st["cancel_ev"].is_set()
        gen = int(st["gen"]) + 1 if st is not None else 1
        cancel_ev = threading.Event()
        start_done = threading.Event()
        entry: dict[str, Any] = {
            "gen": gen,
            "cancel_ev": cancel_ev,
            "start_done": start_done,
            "starting": True,
            "finished": False,
            "clear_on_exit": False,
            "thread": None,
            "done": False,
        }
        _TORCH_WARMUP_CACHE[dev_key] = entry

    def _select_warmup_dtype() -> Any:
        bf16 = getattr(tmod, "bfloat16", None)
        fp16 = getattr(tmod, "float16", None)
        fp32 = getattr(tmod, "float32", None)
        if bf16 is not None:
            cap_fn = getattr(cuda_mod, "get_device_capability", None)
            if callable(cap_fn):
                try:
                    major, _minor = cap_fn(dev_key)
                    return bf16 if int(major) >= _TORCH_WARMUP_BF16_MIN_SM_MAJOR else (fp16 or fp32)
                except Exception:  # noqa: BLE001
                    pass
            bf16_ok = getattr(cuda_mod, "is_bf16_supported", None)
            if callable(bf16_ok):
                try:
                    return bf16 if bool(bf16_ok()) else (fp16 or fp32)
                except Exception:  # noqa: BLE001
                    pass
            return bf16
        return fp16 or fp32

    def _worker(my_gen: int, my_cancel: threading.Event) -> None:
        completed = False
        touched_cuda = False
        synced_cuda = False
        ws = None
        with _TORCH_WARMUP_LOCK:
            if _TORCH_WARMUP_CACHE.get(dev_key) is entry and not entry.get("finished"):
                entry["thread"] = threading.current_thread()
        try:
            if sys is None or sys.is_finalizing() or my_cancel.is_set():
                return
            if _is_stream_capturing_safe(dev_key, cuda_mod):
                return
            with _non_inference_ctx_l1(tmod):
                dev_ctx = getattr(cuda_mod, "device", None)
                with dev_ctx(dev_key) if callable(dev_ctx) else contextlib.nullcontext():
                    dev = tmod.device("cuda", dev_key)
                    nn_f = getattr(getattr(tmod, "nn", None), "functional", None)
                    dt = _select_warmup_dtype()
                    stream_cls = getattr(cuda_mod, "Stream", None)
                    stream_ctx_fn = getattr(cuda_mod, "stream", None)
                    if callable(stream_cls):
                        try:
                            ws = stream_cls(device=dev_key)
                        except TypeError:
                            ws = stream_cls()
                    s_ctx = (
                        stream_ctx_fn(ws)
                        if (ws is not None and callable(stream_ctx_fn))
                        else contextlib.nullcontext()
                    )
                    with s_ctx:
                        if my_cancel.is_set():
                            return
                        matmul_fn = getattr(tmod, "matmul", None)
                        if callable(matmul_fn):
                            touched_cuda = True
                            md = _TORCH_WARMUP_MATMUL_DIM
                            a = tmod.zeros((md, md), device=dev, dtype=dt)
                            b = tmod.zeros((md, md), device=dev, dtype=dt)
                            c = matmul_fn(a, b)
                            del a, b, c
                        if my_cancel.is_set():
                            return
                        if nn_f is not None and callable(getattr(nn_f, "conv3d", None)):
                            touched_cuda = True
                            ch = _TORCH_WARMUP_CONV3D_CH
                            x3 = tmod.zeros(
                                (1, ch, _TORCH_WARMUP_CONV3D_T, _TORCH_WARMUP_CONV3D_HW, _TORCH_WARMUP_CONV3D_HW),
                                device=dev,
                                dtype=dt,
                            )
                            w3 = tmod.zeros((ch, ch, 1, 1, 1), device=dev, dtype=dt)
                            y3 = nn_f.conv3d(x3, w3)
                            del x3, w3, y3
                        if my_cancel.is_set():
                            return
                        sdpa_fn = getattr(nn_f, "scaled_dot_product_attention", None) if nn_f is not None else None
                        if callable(sdpa_fn):
                            touched_cuda = True
                            q = tmod.zeros(
                                (1, 1, _TORCH_WARMUP_SDPA_SEQ, _TORCH_WARMUP_MATMUL_DIM),
                                device=dev,
                                dtype=dt,
                            )
                            o = sdpa_fn(q, q, q)
                            del q, o
                        fp32 = getattr(tmod, "float32", None)
                        conv_dtypes: list[Any] = []
                        if fp32 is not None:
                            conv_dtypes.append(fp32)
                        if dt is not None and dt != fp32:
                            conv_dtypes.append(dt)
                        if my_cancel.is_set():
                            return
                        pad_fn = getattr(nn_f, "pad", None) if nn_f is not None else None
                        conv1d_fn = getattr(nn_f, "conv1d", None) if nn_f is not None else None
                        if callable(conv1d_fn):
                            ch1 = _TORCH_WARMUP_CONV1D_CH
                            l1 = _TORCH_WARMUP_CONV1D_LEN
                            for cdt in conv_dtypes:
                                if my_cancel.is_set():
                                    return
                                touched_cuda = True
                                x1 = tmod.zeros((1, ch1, l1), device=dev, dtype=cdt)
                                # 1) Standard conv1d (k=7, pad=3)
                                w1_std = tmod.zeros((ch1, ch1, _TORCH_WARMUP_CONV1D_STD_KERNEL), device=dev, dtype=cdt)
                                y1_std = conv1d_fn(x1, w1_std, padding=_TORCH_WARMUP_CONV1D_STD_PAD)
                                del w1_std, y1_std
                                if my_cancel.is_set():
                                    del x1
                                    return
                                # 2) Dilated conv1d (k=3, pad=3, dilation=3)
                                w1_dil = tmod.zeros((ch1, ch1, _TORCH_WARMUP_CONV1D_DIL_KERNEL), device=dev, dtype=cdt)
                                y1_dil = conv1d_fn(
                                    x1,
                                    w1_dil,
                                    padding=_TORCH_WARMUP_CONV1D_DIL_PAD,
                                    dilation=_TORCH_WARMUP_CONV1D_DILATION,
                                )
                                del w1_dil, y1_dil
                                if my_cancel.is_set():
                                    del x1
                                    return
                                # 3) Depthwise conv1d (k=12, stride=2, groups=16) + replicate pad
                                x1_dw = (
                                    pad_fn(x1, (_TORCH_WARMUP_CONV1D_DW_PAD, _TORCH_WARMUP_CONV1D_DW_PAD), mode="replicate")
                                    if callable(pad_fn)
                                    else x1
                                )
                                w1_dw = tmod.zeros((ch1, 1, _TORCH_WARMUP_CONV1D_DW_KERNEL), device=dev, dtype=cdt)
                                y1_dw = conv1d_fn(
                                    x1_dw,
                                    w1_dw,
                                    stride=_TORCH_WARMUP_CONV1D_DW_STRIDE,
                                    groups=ch1,
                                )
                                del x1, x1_dw, w1_dw, y1_dw
                        if my_cancel.is_set():
                            return
                        conv_t1d_fn = getattr(nn_f, "conv_transpose1d", None) if nn_f is not None else None
                        if callable(conv_t1d_fn):
                            ch1 = _TORCH_WARMUP_CONV1D_CH
                            l1 = _TORCH_WARMUP_CONV1D_LEN
                            for cdt in conv_dtypes:
                                if my_cancel.is_set():
                                    return
                                touched_cuda = True
                                xt1 = tmod.zeros((1, ch1, l1), device=dev, dtype=cdt)
                                # 4) Non-power-of-2 conv_transpose1d (k=9, stride=5, pad=2)
                                wt1_np2 = tmod.zeros(
                                    (ch1, ch1, _TORCH_WARMUP_CONV_T1D_NP2_KERNEL), device=dev, dtype=cdt
                                )
                                yt1_np2 = conv_t1d_fn(
                                    xt1,
                                    wt1_np2,
                                    stride=_TORCH_WARMUP_CONV_T1D_NP2_STRIDE,
                                    padding=_TORCH_WARMUP_CONV_T1D_NP2_PAD,
                                )
                                del wt1_np2, yt1_np2
                                if my_cancel.is_set():
                                    del xt1
                                    return
                                # 5) Depthwise conv_transpose1d (k=12, stride=2, groups=16) + replicate pad
                                wt1_dw = tmod.zeros(
                                    (ch1, 1, _TORCH_WARMUP_CONV1D_DW_KERNEL), device=dev, dtype=cdt
                                )
                                yt1_dw = conv_t1d_fn(
                                    xt1,
                                    wt1_dw,
                                    stride=_TORCH_WARMUP_CONV1D_DW_STRIDE,
                                    groups=ch1,
                                )
                                if callable(pad_fn):
                                    yt1_pad = pad_fn(yt1_dw, (1, 1), mode="replicate")
                                    del yt1_pad
                                del xt1, wt1_dw, yt1_dw
                        if my_cancel.is_set():
                            return
                        sin_fn = getattr(tmod, "sin", None)
                        exp_fn = getattr(tmod, "exp", None)
                        if callable(sin_fn) or callable(exp_fn):
                            ch1 = _TORCH_WARMUP_CONV1D_CH
                            l1 = _TORCH_WARMUP_CONV1D_LEN
                            for cdt in conv_dtypes:
                                if my_cancel.is_set():
                                    return
                                touched_cuda = True
                                xe = tmod.zeros((1, ch1, l1), device=dev, dtype=cdt)
                                if callable(sin_fn):
                                    ys = sin_fn(xe)
                                    del ys
                                if callable(exp_fn):
                                    ye = exp_fn(xe)
                                    del ye
                                del xe
                        if my_cancel.is_set():
                            return
                        conv2d_fn = getattr(nn_f, "conv2d", None) if nn_f is not None else None
                        if callable(conv2d_fn):
                            ch = _TORCH_WARMUP_CONV3D_CH
                            k = _TORCH_WARMUP_CONV_KERNEL
                            hw2 = _TORCH_WARMUP_CONV2D_HW
                            for cdt in conv_dtypes:
                                if my_cancel.is_set():
                                    return
                                touched_cuda = True
                                x2 = tmod.zeros((1, ch, hw2, hw2), device=dev, dtype=cdt)
                                w2 = tmod.zeros((ch, ch, k, k), device=dev, dtype=cdt)
                                y2 = conv2d_fn(x2, w2)
                                del x2, w2, y2
                    if my_cancel.is_set():
                        return
                    if ws is not None and callable(getattr(ws, "synchronize", None)):
                        ws.synchronize()
                    else:
                        sync_fn = getattr(cuda_mod, "synchronize", None)
                        if callable(sync_fn):
                            sync_fn(dev_key)
                    synced_cuda = True
                    completed = True
        except Exception:  # noqa: BLE001
            completed = False
        finally:
            # Synchronize warmup stream (even on early cancel!) and flush caching-allocator blocks
            # BEFORE clearing cur["thread"] = None so cancel_torch_cuda_warmup(wait=True) guarantees
            # full GPU quiescence and never returns while kernels or empty_cache() are still running.
            if (
                touched_cuda
                and sys is not None
                and not sys.is_finalizing()
                and not _is_stream_capturing_safe(dev_key, cuda_mod)
            ):
                dev_ctx = getattr(cuda_mod, "device", None)
                with dev_ctx(dev_key) if callable(dev_ctx) else contextlib.nullcontext():
                    if not synced_cuda:
                        try:
                            if ws is not None and callable(getattr(ws, "synchronize", None)):
                                ws.synchronize()
                            else:
                                sync_fn = getattr(cuda_mod, "synchronize", None)
                                if callable(sync_fn):
                                    sync_fn(dev_key)
                        except Exception:  # noqa: BLE001
                            pass
                    empty_fn = getattr(cuda_mod, "empty_cache", None)
                    if callable(empty_fn):
                        try:
                            empty_fn()
                        except Exception:  # noqa: BLE001
                            pass
            with _TORCH_WARMUP_LOCK:
                cur = _TORCH_WARMUP_CACHE.get(dev_key)
                if cur is entry:
                    cur["finished"] = True
                    if cur.get("gen") == my_gen and completed and not my_cancel.is_set():
                        cur["done"] = True
                    cur["thread"] = None
                    if cur["cancel_ev"].is_set() and cur.get("clear_on_exit"):
                        _TORCH_WARMUP_CACHE.pop(dev_key, None)

    th = threading.Thread(
        target=_worker,
        args=(gen, cancel_ev),
        name=f"qf-torch-cuda-warmup-{dev_key}",
        daemon=True,
    )
    with _TORCH_WARMUP_LOCK:
        cur = _TORCH_WARMUP_CACHE.get(dev_key)
        if cur is not entry or cur["cancel_ev"].is_set():
            entry["starting"] = False
            entry["finished"] = True
            if cur is entry and cur.get("clear_on_exit"):
                _TORCH_WARMUP_CACHE.pop(dev_key, None)
            start_done.set()
            return False
    try:
        th.start()
    except BaseException:
        with _TORCH_WARMUP_LOCK:
            entry["starting"] = False
            entry["finished"] = True
            if _TORCH_WARMUP_CACHE.get(dev_key) is entry:
                _TORCH_WARMUP_CACHE.pop(dev_key, None)
        start_done.set()
        return False
    with _TORCH_WARMUP_LOCK:
        entry["starting"] = False
        if not entry.get("finished"):
            entry["thread"] = th
    start_done.set()
    return True


def cancel_torch_cuda_warmup(
    *,
    device_id: int | None = None,
    wait: bool = True,
    timeout_s: float = _TORCH_WARMUP_DEFAULT_JOIN_TIMEOUT_SEC,
    clear_done: bool = True,
) -> bool:
    """Cancel active PyTorch CUDA warmup thread(s) and optionally clear state."""
    targets: list[tuple[int, dict[str, Any], threading.Thread | None, threading.Event | None]] = []
    with _TORCH_WARMUP_LOCK:
        for k, entry in list(_TORCH_WARMUP_CACHE.items()):
            if device_id is not None and k != int(device_id):
                continue
            entry["cancel_ev"].set()
            entry["gen"] = int(entry["gen"]) + 1
            if clear_done:
                entry["clear_on_exit"] = True
            th = entry.get("thread")
            if th is not None or entry.get("starting"):
                targets.append((k, entry, th, entry.get("start_done")))
            elif clear_done:
                _TORCH_WARMUP_CACHE.pop(k, None)
    all_stopped = True
    cur_t = threading.current_thread()
    eff_to = max(0.0, float(timeout_s))
    for k, entry, th, s_done in targets:
        if th is None and s_done is not None:
            if wait:
                if not s_done.wait(timeout=eff_to):
                    all_stopped = False
                    continue
                with _TORCH_WARMUP_LOCK:
                    th = entry.get("thread")
            else:
                all_stopped = False
                continue
        if th is None:
            with _TORCH_WARMUP_LOCK:
                if _TORCH_WARMUP_CACHE.get(k) is entry and entry.get("finished"):
                    if clear_done:
                        _TORCH_WARMUP_CACHE.pop(k, None)
                    else:
                        entry["thread"] = None
            continue
        if wait and th is not cur_t:
            th.join(timeout=eff_to)
        alive = th.is_alive()
        if alive:
            all_stopped = False
        with _TORCH_WARMUP_LOCK:
            if not alive and _TORCH_WARMUP_CACHE.get(k) is entry:
                if clear_done:
                    _TORCH_WARMUP_CACHE.pop(k, None)
                else:
                    entry["thread"] = None
    return all_stopped


def _offload_torch_warmup_cache(ctx: Any) -> int:
    dev_id = getattr(ctx, "device_id", None) if ctx is not None else None
    cancel_torch_cuda_warmup(device_id=dev_id, wait=True, clear_done=False)
    return 0


def _release_torch_warmup_cache(ctx: Any) -> int:
    dev_id = getattr(ctx, "device_id", None) if ctx is not None else None
    cancel_torch_cuda_warmup(device_id=dev_id, wait=True, clear_done=True)
    return 0


_qf_cache_reg.CACHE_REGISTRY.register_cache(
    "qf_engine.torch_warmup",
    offload_vram=_offload_torch_warmup_cache,
    release_all=_release_torch_warmup_cache,
    holds_gpu_resources=True,
    symbols=("_TORCH_WARMUP_CACHE",),
)
