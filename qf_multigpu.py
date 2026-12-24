"""Multi-GPU configuration node, input normalization, and heterogeneous-SM guard.

Pure standard-library module (lazy optional torch probe only) providing the single
source of truth for ``QuantFuncMultiGPUConfig`` and create-time ``"parallel"``
payload construction across ComfyUI model loaders and VAEs.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

GPU_DEVICES_AUTO = "auto"

GPU_DEVICES_DIT_TOOLTIP = (
    "Select a GPU or homogeneous multi-GPU combination detected on this machine. "
    "Leave on auto for standard single-GPU execution, pick a single GPU to target "
    "a specific card, or pick a multi-GPU combination (such as 3x or 2x) to run "
    "parallel inference automatically. Ignored when parallel_config is connected."
)

GPU_DEVICES_VSR_TOOLTIP = (
    "Select a GPU or homogeneous multi-GPU combination detected on this machine. "
    "Leave on auto for standard single-GPU execution, pick a single GPU to target "
    "a specific card, or pick a multi-GPU combination to run parallel upscaling "
    "automatically. Ignored when parallel_config is connected."
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]", re.ASCII)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_NON_PRINTABLE_ASCII_RE = re.compile(r"[^\x20-\x7e]+")
_WHITESPACE_RE = re.compile(r"\s+", re.ASCII)
_LEADING_VENDOR_RE = re.compile(r"^(?:nvidia(?:\s+|$))?(?:geforce(?:\s+|$))?", re.IGNORECASE | re.ASCII)
_GPU_COMBO_RE = re.compile(
    r"([1-9][0-9]{0,2})x "
    r"([\x21-\x27\x2a-\x7e](?:[\x20-\x27\x2a-\x7e]{0,124}[\x21-\x27\x2a-\x7e])?) "
    r"\(((?:0|[1-9][0-9]{0,9})(?:,(?:0|[1-9][0-9]{0,9}))*)\)",
    re.ASCII,
)

DIT_STRATEGIES: tuple[str, ...] = (
    "auto",
    "ulysses_sp",
    "stage_split",
    "cfg_parallel",
    "hybrid_cfg_sp",
)
_DIT_STRATEGY_ALIASES: dict[str, str] = {
    "pipeline_split": "stage_split",
}

VAE_STRATEGIES: tuple[str, ...] = (
    "auto",
    "vae_spatial_tile",
    "vae_temporal",
    "vae_batch",
    "single",
)

TRANSPORTS: tuple[str, ...] = (
    "auto",
    "p2p",
    "host_staging",
    "nccl",
)

WIRE_DTYPES: tuple[str, ...] = (
    "auto",
    "native",
    "int8_g64",
)

BALANCE_MODES: tuple[str, ...] = (
    "auto",
    "static",
    "dynamic_ema",
)

_PARALLEL_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "devices",
        "primary_device",
        "strategy",
        "vae_strategy",
        "transport",
        "wire_dtype",
        "balance_mode",
        "timeout_ms",
        "prefix_guard",
        "vram_weights",
    }
)

_INT_TOKEN_RE = re.compile(r"[+-]?\d+")


class GpuInfo(NamedTuple):
    """Normalized physical GPU descriptor returned by zero-context probing."""

    index: int
    name: str
    sm: int
    total_vram_bytes: int


class GpuCombo(NamedTuple):
    """Canonical homogeneous GPU dropdown entry."""

    label: str
    devices: tuple[int, ...]
    sm: int
    display_name: str
    ref_vram_bytes: int


class _ParallelLimits(NamedTuple):
    max_devices: int
    int32_max: int
    min_timeout_ms: int
    max_timeout_ms: int
    default_timeout_ms: int
    min_engine_version: tuple[int, int, int]
    cu_attr_cc_major: int
    cu_attr_cc_minor: int
    cu_err_no_device: int
    cu_name_buf_bytes: int
    vram_cluster_rel_tol_pct: int
    bytes_per_gib: int
    bytes_per_mib: int
    win_load_system32: int
    max_combo_len: int
    max_name_len: int
    percent_scale: int
    sm_major_scale: int
    error_preview_len: int


def _parallel_limits() -> _ParallelLimits:
    return _ParallelLimits(
        max_devices=8,
        int32_max=(1 << 31) - 1,
        min_timeout_ms=1000,
        max_timeout_ms=86_400_000,
        default_timeout_ms=120_000,
        min_engine_version=(0, 0, 28),
        cu_attr_cc_major=75,
        cu_attr_cc_minor=76,
        cu_err_no_device=100,
        cu_name_buf_bytes=256,
        vram_cluster_rel_tol_pct=10,
        bytes_per_gib=1 << 30,
        bytes_per_mib=1 << 20,
        win_load_system32=0x00000800,
        max_combo_len=256,
        max_name_len=126,
        percent_scale=100,
        sm_major_scale=10,
        error_preview_len=80,
    )


def _sanitize_untrusted(raw: Any) -> str:
    limit = _parallel_limits().error_preview_len
    if isinstance(raw, str):
        return ascii(raw[:limit])
    return ascii(repr(raw)[:limit])


def _emit_warning(msg: str, log_fn: Callable[[str], None] | None) -> None:
    if log_fn is not None:
        log_fn(msg)
    else:
        logging.getLogger("quantfunc.multigpu").warning("%s", msg)


def normalize_gpu_display_name(raw_name: str, *, sm: int = 0) -> str:
    """Normalize a GPU name into a safe printable ASCII label matching engine normalization."""
    limits = _parallel_limits()
    if isinstance(raw_name, (bytes, bytearray)):
        text = bytes(raw_name).decode("utf-8", errors="replace")
    elif isinstance(raw_name, str):
        text = raw_name
    else:
        text = ""
    text = _ANSI_ESCAPE_RE.sub(" ", text)
    text = _CTRL_CHARS_RE.sub(" ", text)
    text = _NON_PRINTABLE_ASCII_RE.sub(" ", text)
    text = text.replace("(", " ").replace(")", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _LEADING_VENDOR_RE.sub("", text).strip()
    if len(text) > limits.max_name_len:
        text = text[: limits.max_name_len].rstrip()
    if not text:
        sm_val = int(sm) if isinstance(sm, int) and not isinstance(sm, bool) else 0
        return f"GPU SM{sm_val // 10}.{sm_val % 10}" if sm_val > 0 else "GPU"
    return text


def _probe_via_torch(cuda: Any) -> tuple[GpuInfo, ...]:
    try:
        count = int(cuda.device_count())
    except Exception:  # noqa: BLE001
        return ()
    if count <= 0:
        return ()
    items: list[GpuInfo] = []
    for idx in range(count):
        raw_name = ""
        sm = 0
        vram = 0
        try:
            props = cuda.get_device_properties(idx)
            raw_name = str(getattr(props, "name", "") or "")
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            if major is not None and minor is not None:
                sm = int(major) * 10 + int(minor)
            vram = int(getattr(props, "total_memory", 0) or 0)
        except Exception:  # noqa: BLE001
            try:
                major, minor = cuda.get_device_capability(idx)
                sm = int(major) * 10 + int(minor)
            except Exception:  # noqa: BLE001
                sm = 0
        items.append(
            GpuInfo(
                index=int(idx),
                name=raw_name,
                sm=max(0, int(sm)),
                total_vram_bytes=max(0, int(vram)),
            )
        )
    return tuple(items)


def _probe_via_cuda_driver() -> tuple[GpuInfo, ...] | None:
    """Query visible GPUs via ctypes CUDA Driver API without creating any CUDA context."""
    import ctypes
    import os

    limits = _parallel_limits()
    lib = None
    if os.name == "nt":
        try:
            lib = ctypes.WinDLL("nvcuda.dll", winmode=limits.win_load_system32)
        except OSError:
            return None
    else:
        for soname in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(soname)
                break
            except OSError:
                continue
        if lib is None:
            return None

    try:
        cu_init = lib.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int

        cu_get_count = lib.cuDeviceGetCount
        cu_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_get_count.restype = ctypes.c_int

        cu_dev_get = lib.cuDeviceGet
        cu_dev_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu_dev_get.restype = ctypes.c_int

        cu_dev_name = lib.cuDeviceGetName
        cu_dev_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu_dev_name.restype = ctypes.c_int

        cu_dev_attr = lib.cuDeviceGetAttribute
        cu_dev_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        cu_dev_attr.restype = ctypes.c_int

        cu_total_mem = getattr(lib, "cuDeviceTotalMem_v2", None)
        if cu_total_mem is None:
            cu_total_mem = getattr(lib, "cuDeviceTotalMem", None)
        if cu_total_mem is None:
            return None
        cu_total_mem.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
        cu_total_mem.restype = ctypes.c_int
    except AttributeError:
        return None

    init_rc = int(cu_init(0))
    if init_rc == limits.cu_err_no_device:
        return ()
    if init_rc != 0:
        return None

    count = ctypes.c_int(0)
    if int(cu_get_count(ctypes.byref(count))) != 0:
        return None
    if count.value <= 0:
        return ()

    items: list[GpuInfo] = []
    for idx in range(int(count.value)):
        dev = ctypes.c_int(0)
        if int(cu_dev_get(ctypes.byref(dev), idx)) != 0:
            continue
        name_buf = ctypes.create_string_buffer(limits.cu_name_buf_bytes)
        raw_name = ""
        if int(cu_dev_name(name_buf, limits.cu_name_buf_bytes, dev.value)) == 0:
            raw_name = name_buf.value.decode("utf-8", errors="replace")
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        sm = 0
        if (
            int(cu_dev_attr(ctypes.byref(major), limits.cu_attr_cc_major, dev.value)) == 0
            and int(cu_dev_attr(ctypes.byref(minor), limits.cu_attr_cc_minor, dev.value)) == 0
        ):
            sm = max(0, int(major.value) * 10 + int(minor.value))
        total_mem = ctypes.c_size_t(0)
        vram = 0
        if int(cu_total_mem(ctypes.byref(total_mem), dev.value)) == 0:
            vram = max(0, int(total_mem.value))
        items.append(GpuInfo(index=int(idx), name=raw_name, sm=sm, total_vram_bytes=vram))
    return tuple(items)


def _coerce_gpu_inventory(raw_items: Sequence[GpuInfo]) -> tuple[GpuInfo, ...]:
    limits = _parallel_limits()
    out: list[GpuInfo] = []
    seen: set[int] = set()
    for item in raw_items:
        idx = item.index
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx <= limits.int32_max):
            raise ValueError(
                f"qf_multigpu: GPU index must be an int in [0, {limits.int32_max}], got {_sanitize_untrusted(idx)}"
            )
        if idx in seen:
            raise ValueError(f"qf_multigpu: duplicate GPU index {idx} in inventory")
        seen.add(idx)
        name = (
            str(item.name)
            if not isinstance(item.name, (bytes, bytearray))
            else bytes(item.name).decode("utf-8", errors="replace")
        )
        sm = max(0, int(item.sm))
        vram = max(0, int(item.total_vram_bytes))
        out.append(GpuInfo(index=idx, name=name, sm=sm, total_vram_bytes=vram))
    out.sort(key=lambda g: g.index)
    return tuple(out)


def probe_gpu_inventory(
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
) -> tuple[GpuInfo, ...]:
    """Probe visible GPUs via 4-tier fallback without initializing a CUDA context."""
    import os
    import sys

    if gpu_probe is not None:
        return _coerce_gpu_inventory(gpu_probe())

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() == "":
        return ()

    torch_mod = sys.modules.get("torch")
    cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda is not None:
        try:
            is_init_fn = getattr(cuda, "is_initialized", None)
            if callable(is_init_fn) and is_init_fn() is True:
                return _probe_via_torch(cuda)
        except Exception:  # noqa: BLE001
            pass

    drv = _probe_via_cuda_driver()
    if drv is not None:
        return drv

    if cuda is not None:
        try:
            is_avail_fn = getattr(cuda, "is_available", None)
            if callable(is_avail_fn) and is_avail_fn() is True:
                return _probe_via_torch(cuda)
        except Exception:  # noqa: BLE001
            pass
    return ()


def _vram_range_compatible(min_vram: int, max_vram: int, cand_vram: int, tol_pct: int) -> bool:
    limits = _parallel_limits()
    if cand_vram == 0 or min_vram == 0 or max_vram == 0:
        return cand_vram == 0 and min_vram == 0 and max_vram == 0
    new_min = min(min_vram, cand_vram)
    new_max = max(max_vram, cand_vram)
    return (new_max - new_min) <= (new_max * tol_pct // limits.percent_scale)


def _label_with_suffix(base: str, suffix: str, max_len: int) -> str:
    keep = max(0, max_len - len(suffix))
    trimmed = base[:keep].strip()
    if trimmed:
        return f"{trimmed}{suffix}"
    return suffix.strip()[:max_len]


def _collision_groups(labels: list[str]) -> list[list[int]]:
    buckets: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        buckets.setdefault(lbl.casefold(), []).append(i)
    return [idxs for idxs in buckets.values() if len(idxs) > 1]


def _build_gpu_combinations(inventory: Sequence[GpuInfo]) -> tuple[GpuCombo, ...]:
    limits = _parallel_limits()
    if not inventory:
        return ()

    coerced = _coerce_gpu_inventory(inventory)
    ordered = sorted(coerced, key=lambda g: (-g.total_vram_bytes, g.index))
    groups: list[dict[str, Any]] = []
    for gpu in ordered:
        disp = normalize_gpu_display_name(gpu.name, sm=gpu.sm)
        matched = None
        for grp in groups:
            if (
                gpu.sm == grp["sm"]
                and disp.casefold() == grp["base_name"].casefold()
                and _vram_range_compatible(
                    grp["min_vram"],
                    grp["max_vram"],
                    gpu.total_vram_bytes,
                    limits.vram_cluster_rel_tol_pct,
                )
            ):
                matched = grp
                break
        if matched is None:
            groups.append(
                {
                    "devices": [gpu.index],
                    "sm": gpu.sm,
                    "base_name": disp,
                    "min_vram": gpu.total_vram_bytes,
                    "max_vram": gpu.total_vram_bytes,
                    "ref_vram_bytes": gpu.total_vram_bytes,
                }
            )
        else:
            matched["devices"].append(gpu.index)
            matched["min_vram"] = min(matched["min_vram"], gpu.total_vram_bytes)
            matched["max_vram"] = max(matched["max_vram"], gpu.total_vram_bytes)
            matched["ref_vram_bytes"] = matched["max_vram"]

    for grp in groups:
        grp["devices"].sort()
    groups.sort(key=lambda g: (-int(g["sm"]), -int(g["ref_vram_bytes"]), int(g["devices"][0])))

    labels = [str(grp["base_name"]) for grp in groups]

    # Pass 1: disambiguate distinct SM architectures sharing a display name.
    for idxs in _collision_groups(labels):
        if len({groups[i]["sm"] for i in idxs}) > 1:
            for i in idxs:
                sm_val = int(groups[i]["sm"])
                suffix = f" SM{sm_val // limits.sm_major_scale}.{sm_val % limits.sm_major_scale}"
                labels[i] = _label_with_suffix(labels[i], suffix, limits.max_name_len)

    # Pass 2: append rounded GB when colliding groups differ in VRAM.
    pass2_bases: dict[int, str] = {}
    for idxs in _collision_groups(labels):
        if len({groups[i]["ref_vram_bytes"] for i in idxs}) > 1:
            for i in idxs:
                pass2_bases[i] = labels[i]
                gb = round(groups[i]["ref_vram_bytes"] / limits.bytes_per_gib)
                labels[i] = _label_with_suffix(labels[i], f" {gb}GB", limits.max_name_len)

    # Pass 3a/3b: selectively refine ONLY remaining colliding groups (1-decimal GB, then MiB).
    for idxs in _collision_groups(labels):
        if len({groups[i]["ref_vram_bytes"] for i in idxs}) > 1:
            for i in idxs:
                base = pass2_bases.get(i, labels[i])
                gb_f = groups[i]["ref_vram_bytes"] / limits.bytes_per_gib
                labels[i] = _label_with_suffix(base, f" {gb_f:.1f}GB", limits.max_name_len)
    for idxs in _collision_groups(labels):
        if len({groups[i]["ref_vram_bytes"] for i in idxs}) > 1:
            for i in idxs:
                base = pass2_bases.get(i, labels[i])
                mib = groups[i]["ref_vram_bytes"] // limits.bytes_per_mib
                labels[i] = _label_with_suffix(base, f" {mib}MiB", limits.max_name_len)

    # Pass 4: deterministic unique anchor fallback.
    for idxs in _collision_groups(labels):
        for i in idxs:
            labels[i] = _label_with_suffix(
                labels[i],
                f" #{groups[i]['devices'][0]}",
                limits.max_name_len,
            )

    for grp, label_name in zip(groups, labels):
        grp["label_name"] = label_name

    combos: list[GpuCombo] = []
    # Multi-GPU prefix combinations first, descending by world size per homogeneous group.
    for grp in groups:
        devs: list[int] = grp["devices"]
        max_n = min(len(devs), limits.max_devices)
        for n in range(max_n, 1, -1):
            sub = tuple(devs[:n])
            idx_csv = ",".join(str(d) for d in sub)
            combos.append(
                GpuCombo(
                    label=f"{n}x {grp['label_name']} ({idx_csv})",
                    devices=sub,
                    sm=int(grp["sm"]),
                    display_name=str(grp["label_name"]),
                    ref_vram_bytes=int(grp["ref_vram_bytes"]),
                )
            )
    # Single-GPU targets after all multi-GPU options.
    for grp in groups:
        for dev in grp["devices"]:
            combos.append(
                GpuCombo(
                    label=f"1x {grp['label_name']} ({dev})",
                    devices=(int(dev),),
                    sm=int(grp["sm"]),
                    display_name=str(grp["label_name"]),
                    ref_vram_bytes=int(grp["ref_vram_bytes"]),
                )
            )
    return tuple(combos)


def list_gpu_combinations(
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
) -> tuple[GpuCombo, ...]:
    """Return ordered homogeneous multi-GPU and single-GPU combinations detected on this host."""
    return _build_gpu_combinations(probe_gpu_inventory(gpu_probe=gpu_probe))


def gpu_devices_choices(
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
) -> list[str]:
    """Return ComfyUI COMBO options starting with 'auto'."""
    return [GPU_DEVICES_AUTO, *(c.label for c in list_gpu_combinations(gpu_probe=gpu_probe))]


def gpu_devices_input(
    *,
    tooltip: str | None = None,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Build a ComfyUI optional COMBO input specification for ``gpu_devices``."""
    return (
        gpu_devices_choices(gpu_probe=gpu_probe),
        {
            "default": GPU_DEVICES_AUTO,
            "tooltip": GPU_DEVICES_DIT_TOOLTIP if tooltip is None else tooltip,
        },
    )


def parse_gpu_combo_syntax(raw: Any) -> tuple[int, ...]:
    """Strictly validate canonical ``'<N>x <name> (<i,j,...>)'`` syntax in linear time."""
    limits = _parallel_limits()
    if not isinstance(raw, str):
        raise ValueError(
            f"qf_multigpu: gpu_devices must be a string, got {type(raw).__name__}"
        )
    if len(raw) > limits.max_combo_len:
        raise ValueError(
            f"qf_multigpu: gpu_devices exceeds max length {limits.max_combo_len}: {_sanitize_untrusted(raw)}"
        )
    match = _GPU_COMBO_RE.fullmatch(raw)
    if match is None:
        raise ValueError(f"qf_multigpu: invalid gpu_devices value {_sanitize_untrusted(raw)}")
    count = int(match.group(1))
    if count > limits.max_devices:
        raise ValueError(
            f"qf_multigpu: gpu_devices supports at most {limits.max_devices} GPUs, got {count}"
        )
    idx_parts = match.group(3).split(",")
    if len(idx_parts) != count:
        raise ValueError(
            f"qf_multigpu: gpu_devices count ({count}) does not match index list length ({len(idx_parts)})"
        )
    indices: list[int] = []
    seen: set[int] = set()
    for part in idx_parts:
        idx = int(part)
        if idx < 0 or idx > limits.int32_max:
            raise ValueError(
                f"qf_multigpu: gpu_devices index out of int32 range [0, {limits.int32_max}]: {idx}"
            )
        if idx in seen:
            raise ValueError(f"qf_multigpu: duplicate device index {idx} in gpu_devices")
        seen.add(idx)
        indices.append(idx)
    return tuple(indices)


def validate_gpu_devices_input(raw: Any) -> str:
    """Validate a loader ``gpu_devices`` dropdown value (accepts 'auto' or valid combo syntax)."""
    if raw == GPU_DEVICES_AUTO:
        return GPU_DEVICES_AUTO
    parse_gpu_combo_syntax(raw)
    return raw


def _lookup_validated_gpu_combo(
    raw: str,
    live_inv: tuple[GpuInfo, ...],
    *,
    allow_foreign_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> GpuCombo | None:
    combos = _build_gpu_combinations(live_inv)
    by_label = {c.label: c for c in combos}
    if raw in by_label:
        return by_label[raw]
    if allow_foreign_fallback:
        avail = ", ".join(c.label for c in combos) or "none"
        _emit_warning(
            f"[QuantFunc] gpu_devices={_sanitize_untrusted(raw)} is not available on this host "
            f"(available: {avail}); falling back to auto (single GPU).",
            log_fn,
        )
        return None
    raise ValueError(
        f"qf_multigpu: gpu_devices={_sanitize_untrusted(raw)} is not available on this host"
    )


def resolve_gpu_combo(
    raw: Any,
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
    inventory: Sequence[GpuInfo] | None = None,
    allow_foreign_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> GpuCombo | None:
    """Resolve a canonical ``gpu_devices`` selection against live host GPU inventory."""
    if raw is None or raw == GPU_DEVICES_AUTO:
        return None
    validate_gpu_devices_input(raw)
    live_inv = _coerce_gpu_inventory(inventory) if inventory is not None else probe_gpu_inventory(gpu_probe=gpu_probe)
    return _lookup_validated_gpu_combo(
        raw,
        live_inv,
        allow_foreign_fallback=allow_foreign_fallback,
        log_fn=log_fn,
    )


def _resolve_combo_to_parallel_config(
    gpu_devices: str,
    inventory: tuple[GpuInfo, ...],
    *,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    allow_foreign_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[
    dict[str, Any] | None,
    Callable[[int], int | None] | None,
    Callable[[], int | None] | None,
]:
    inv_sm_map = {int(g.index): int(g.sm) for g in inventory}
    eff_count_probe = (
        device_count_probe
        if device_count_probe is not None
        else (lambda: (max(g.index for g in inventory) + 1) if inventory else 0)
    )
    eff_sm_probe = (
        sm_probe
        if sm_probe is not None
        else (lambda d: inv_sm_map.get(int(d)) if (inv_sm_map.get(int(d)) or 0) > 0 else None)
    )
    combo = _lookup_validated_gpu_combo(
        gpu_devices,
        inventory,
        allow_foreign_fallback=allow_foreign_fallback,
        log_fn=log_fn,
    )
    if combo is None:
        return None, eff_sm_probe, eff_count_probe
    eff_par = normalize_parallel_config(
        {"devices": list(combo.devices), "primary_device": int(combo.devices[0])},
        sm_probe=eff_sm_probe,
        device_count_probe=eff_count_probe,
    )
    return eff_par, eff_sm_probe, eff_count_probe


def resolve_loader_parallel_config(
    parallel_config: Mapping[str, Any] | None,
    gpu_devices: Any = GPU_DEVICES_AUTO,
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    allow_foreign_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Resolve effective loader parallel configuration with single-probe consistency.

    Precedence: wired ``parallel_config`` > non-'auto' ``gpu_devices`` > 'auto' (returns ``None``).
    """
    if parallel_config is not None:
        if not isinstance(parallel_config, Mapping):
            raise ValueError(
                f"qf_multigpu: parallel_config must be a mapping or None, got {type(parallel_config).__name__}"
            )
        if gpu_devices is not None and gpu_devices != GPU_DEVICES_AUTO:
            _emit_warning(
                f"[QuantFunc] Both parallel_config wire and gpu_devices={_sanitize_untrusted(gpu_devices)} "
                "are set; using explicit parallel_config.",
                log_fn,
            )
        return normalize_parallel_config(
            parallel_config,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
        )

    if gpu_devices is None or gpu_devices == GPU_DEVICES_AUTO:
        return None

    validate_gpu_devices_input(gpu_devices)
    inventory = probe_gpu_inventory(gpu_probe=gpu_probe)
    eff_par, _eff_sm, _eff_cnt = _resolve_combo_to_parallel_config(
        gpu_devices,
        inventory,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        allow_foreign_fallback=allow_foreign_fallback,
        log_fn=log_fn,
    )
    return eff_par


def resolve_vsr_loader_parallel_config(
    parallel_config: Mapping[str, Any] | None,
    gpu_devices: Any = GPU_DEVICES_AUTO,
    *,
    gpu_probe: Callable[[], Sequence[GpuInfo]] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    allow_foreign_fallback: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[
    dict[str, Any] | None,
    Callable[[int], int | None] | None,
    Callable[[], int | None] | None,
]:
    """Single-probe helper shared by all VSR loaders returning ``(eff_par, eff_sm_probe, eff_count_probe)``."""
    if parallel_config is not None or gpu_devices is None or gpu_devices == GPU_DEVICES_AUTO:
        eff_par = resolve_loader_parallel_config(
            parallel_config,
            gpu_devices,
            gpu_probe=gpu_probe,
            sm_probe=sm_probe,
            device_count_probe=device_count_probe,
            allow_foreign_fallback=allow_foreign_fallback,
            log_fn=log_fn,
        )
        return eff_par, sm_probe, device_count_probe

    validate_gpu_devices_input(gpu_devices)
    inventory = probe_gpu_inventory(gpu_probe=gpu_probe)
    return _resolve_combo_to_parallel_config(
        gpu_devices,
        inventory,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        allow_foreign_fallback=allow_foreign_fallback,
        log_fn=log_fn,
    )


def _default_device_count() -> int | None:
    try:
        return len(probe_gpu_inventory())
    except Exception:  # noqa: BLE001
        return None


def _default_device_sm(device_idx: int) -> int | None:
    try:
        target = int(device_idx)
        for gpu in probe_gpu_inventory():
            if gpu.index == target and gpu.sm > 0:
                return int(gpu.sm)
        return None
    except Exception:  # noqa: BLE001
        return None


def _probe_device_count(device_count_probe: Callable[[], int | None] | None) -> int | None:
    if device_count_probe is not None:
        return device_count_probe()
    return _default_device_count()


def _normalize_str_choice(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"qf_multigpu: {field_name} must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(f"qf_multigpu: {field_name} must be one of {list(allowed)}, got {value!r}")
    return norm


def parse_devices(
    raw: Any,
    *,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> tuple[list[int], bool]:
    """Parse and validate device specification into ``(devices, is_auto)``.

    Returns an empty list for single-GPU passthrough when ``"auto"`` detects
    <= 1 GPU (or no GPU probe is available).
    """
    limits = _parallel_limits()

    if raw is None:
        is_auto = True
        items: list[Any] = []
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return [], False
        if text.lower() == "auto":
            is_auto = True
            items = []
        elif text.startswith("["):
            is_auto = False
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"qf_multigpu: invalid devices JSON array: {exc}") from exc
            if not isinstance(parsed, list):
                raise ValueError(f"qf_multigpu: devices JSON must be a list, got {type(parsed).__name__}")
            items = parsed
        else:
            is_auto = False
            parts = [part.strip() for part in text.split(",")]
            if any(not part for part in parts):
                raise ValueError(f"qf_multigpu: devices list contains an empty entry: {raw!r}")
            items = []
            for part in parts:
                if not _INT_TOKEN_RE.fullmatch(part):
                    raise ValueError(f"qf_multigpu: device index must be a non-negative integer, got {part!r}")
                items.append(int(part))
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        is_auto = False
        items = list(raw)
    else:
        raise ValueError(f"qf_multigpu: devices must be a string or integer list, got {type(raw).__name__}")

    visible_count = _probe_device_count(device_count_probe)
    if is_auto:
        if visible_count is None or visible_count <= 1:
            return [], True
        return list(range(min(int(visible_count), limits.max_devices))), True

    if len(items) > limits.max_devices:
        raise ValueError(
            f"qf_multigpu: at most {limits.max_devices} devices are supported, got {len(items)}"
        )

    devices: list[int] = []
    seen: set[int] = set()
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"qf_multigpu: device index must be an integer (not bool), got {item!r}")
        if item < 0 or item > limits.int32_max:
            raise ValueError(f"qf_multigpu: device index out of int32 range [0, {limits.int32_max}], got {item}")
        if item in seen:
            raise ValueError(f"qf_multigpu: duplicate device index {item} in {items!r}")
        seen.add(item)
        devices.append(int(item))

    if check_bounds and visible_count is not None and visible_count > 0:
        for dev in devices:
            if dev >= visible_count:
                raise ValueError(
                    f"qf_multigpu: device index {dev} is out of range for {visible_count} visible GPU(s)"
                )

    return devices, False


def normalize_dit_strategy(strategy: Any, *, world_size: int | None = None) -> str:
    """Validate and normalize a transformer distribution strategy."""
    if not isinstance(strategy, str):
        raise ValueError(f"qf_multigpu: strategy must be a string, got {type(strategy).__name__}")
    raw = strategy.strip().lower()
    mapped = _DIT_STRATEGY_ALIASES.get(raw, raw)
    if mapped not in DIT_STRATEGIES:
        raise ValueError(
            f"qf_multigpu: strategy must be one of {list(DIT_STRATEGIES)}, got {strategy!r}"
        )
    if world_size is not None and world_size > 1:
        if mapped == "cfg_parallel" and world_size != 2:
            raise ValueError(
                f"qf_multigpu: strategy='cfg_parallel' requires exactly 2 devices, got {world_size}"
            )
        if mapped == "hybrid_cfg_sp" and (world_size < 4 or world_size % 2 != 0):
            raise ValueError(
                f"qf_multigpu: strategy='hybrid_cfg_sp' requires an even number >= 4 devices, got {world_size}"
            )
    return mapped


def normalize_vae_strategy(vae_strategy: Any) -> str:
    """Validate and normalize a VAE distribution strategy."""
    return _normalize_str_choice(vae_strategy, VAE_STRATEGIES, "vae_strategy")


def normalize_transport(transport: Any) -> str:
    """Validate and normalize an inter-GPU transport setting."""
    return _normalize_str_choice(transport, TRANSPORTS, "transport")


def normalize_wire_dtype(wire_dtype: Any) -> str:
    """Validate and normalize a cross-GPU wire dtype setting."""
    return _normalize_str_choice(wire_dtype, WIRE_DTYPES, "wire_dtype")


def normalize_balance_mode(balance_mode: Any) -> str:
    """Validate and normalize a sequence balance mode."""
    return _normalize_str_choice(balance_mode, BALANCE_MODES, "balance_mode")


def validate_timeout_ms(timeout_ms: Any) -> int:
    """Validate collective communication timeout in milliseconds."""
    limits = _parallel_limits()
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        raise ValueError(f"qf_multigpu: timeout_ms must be an integer (not bool), got {timeout_ms!r}")
    if timeout_ms < limits.min_timeout_ms or timeout_ms > limits.max_timeout_ms:
        raise ValueError(
            f"qf_multigpu: timeout_ms must be within [{limits.min_timeout_ms}, {limits.max_timeout_ms}], "
            f"got {timeout_ms}"
        )
    return int(timeout_ms)


def validate_prefix_guard(prefix_guard: Any) -> bool:
    """Validate strict boolean prefix_guard switch."""
    if not isinstance(prefix_guard, bool):
        raise ValueError(f"qf_multigpu: prefix_guard must be a bool, got {prefix_guard!r}")
    return prefix_guard


def parse_vram_weights(raw: Any, *, num_devices: int | None = None) -> list[float]:
    """Parse and validate optional positive finite VRAM weights using IEEE-754 double summation."""
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.lower() == "auto":
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"qf_multigpu: invalid vram_weights JSON array: {exc}") from exc
            if not isinstance(parsed, list):
                raise ValueError(
                    f"qf_multigpu: vram_weights JSON must be a list, got {type(parsed).__name__}"
                )
            items = parsed
        else:
            parts = [part.strip() for part in text.split(",")]
            if any(not part for part in parts):
                raise ValueError(f"qf_multigpu: vram_weights contains an empty entry: {raw!r}")
            items = []
            for part in parts:
                if part.lower() in ("true", "false"):
                    raise ValueError(f"qf_multigpu: vram_weights cannot contain booleans, got {part!r}")
                try:
                    items.append(float(part))
                except ValueError as exc:
                    raise ValueError(f"qf_multigpu: invalid vram_weights entry {part!r}") from exc
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items = list(raw)
    else:
        raise ValueError(
            f"qf_multigpu: vram_weights must be a string or numeric sequence, got {type(raw).__name__}"
        )

    if not items:
        return []

    weights: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(
                f"qf_multigpu: vram_weights entries must be finite positive numbers (not bool), got {item!r}"
            )
        val = float(item)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"qf_multigpu: vram_weights entries must be finite and > 0, got {item!r}")
        weights.append(val)

    try:
        total = math.fsum(weights)
    except OverflowError as exc:
        raise ValueError("qf_multigpu: sum of vram_weights overflows IEEE-754 double") from exc
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("qf_multigpu: sum of vram_weights overflows or is non-positive")

    if num_devices is not None and num_devices > 0 and len(weights) != num_devices:
        raise ValueError(
            f"qf_multigpu: vram_weights length ({len(weights)}) must match device count ({num_devices})"
        )
    return weights


def refuse_heterogeneous_devices(
    devices: Sequence[int] | None,
    *,
    sm_probe: Callable[[int], int | None] | None = None,
) -> None:
    """Refuse multi-GPU device lists spanning distinct GPU SM architectures.

    Homogeneous SM setups with differing VRAM capacities are allowed.
    """
    if not devices or len(devices) <= 1:
        return
    probe = sm_probe if sm_probe is not None else _default_device_sm
    probed_sms: dict[int, int] = {}
    for dev in devices:
        sm = probe(int(dev))
        if sm is not None:
            probed_sms[int(dev)] = int(sm)
    if len(set(probed_sms.values())) > 1:
        summary = ", ".join(f"GPU {dev}: SM {sm // 10}.{sm % 10}" for dev, sm in probed_sms.items())
        raise RuntimeError(
            f"qf_multigpu: heterogeneous GPU architectures are unsupported for multi-GPU execution "
            f"({summary}). Select GPUs with identical SM architecture."
        )


def assert_multigpu_engine_version(engine_version: Any) -> None:
    """Verify the loaded native engine meets the minimum version required for multi-GPU."""
    limits = _parallel_limits()
    min_ver = limits.min_engine_version
    ver_label = ".".join(str(part) for part in min_ver)
    if (
        not isinstance(engine_version, tuple)
        or len(engine_version) < 3
        or any(isinstance(v, bool) or not isinstance(v, int) for v in engine_version[:3])
    ):
        raise RuntimeError(
            f"qf_multigpu: multi-GPU execution requires QuantFunc Engine >= {ver_label}; "
            f"detected version is unavailable or invalid ({engine_version!r}). Please update the engine."
        )
    if tuple(engine_version[:3]) < min_ver:
        cur_label = ".".join(str(part) for part in engine_version[:3])
        raise RuntimeError(
            f"qf_multigpu: multi-GPU execution requires QuantFunc Engine >= {ver_label}, "
            f"found {cur_label}. Please update the QuantFunc Engine before running on multiple GPUs."
        )


def _validate_all_inputs(
    *,
    devices: Any = "auto",
    strategy: Any = "auto",
    vae_strategy: Any = "auto",
    transport: Any = "auto",
    wire_dtype: Any = "auto",
    balance_mode: Any = "auto",
    timeout_ms: Any = None,
    prefix_guard: Any = True,
    vram_weights: Any = "",
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> dict[str, Any]:
    limits = _parallel_limits()
    parsed_devices, is_auto = parse_devices(
        devices,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    world_hint = None if (is_auto and not parsed_devices) else len(parsed_devices)
    norm_strategy = normalize_dit_strategy(strategy, world_size=world_hint)
    norm_vae_strategy = normalize_vae_strategy(vae_strategy)
    norm_transport = normalize_transport(transport)
    norm_wire = normalize_wire_dtype(wire_dtype)
    norm_balance = normalize_balance_mode(balance_mode)
    eff_timeout = limits.default_timeout_ms if timeout_ms is None else timeout_ms
    norm_timeout = validate_timeout_ms(eff_timeout)
    norm_guard = validate_prefix_guard(prefix_guard)
    norm_weights = parse_vram_weights(vram_weights, num_devices=world_hint)
    primary = parsed_devices[0] if parsed_devices else 0
    return {
        "devices": parsed_devices,
        "primary_device": primary,
        "strategy": norm_strategy,
        "vae_strategy": norm_vae_strategy,
        "transport": norm_transport,
        "wire_dtype": norm_wire,
        "balance_mode": norm_balance,
        "timeout_ms": norm_timeout,
        "prefix_guard": norm_guard,
        "vram_weights": norm_weights,
    }


def normalize_parallel_config(
    parallel_config: Mapping[str, Any] | None,
    *,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> dict[str, Any]:
    """Validate and normalize a ``QF_PARALLEL_CONFIG`` mapping."""
    limits = _parallel_limits()
    if parallel_config is None:
        return {
            "devices": [],
            "primary_device": 0,
            "strategy": "auto",
            "vae_strategy": "auto",
            "transport": "auto",
            "wire_dtype": "auto",
            "balance_mode": "auto",
            "timeout_ms": limits.default_timeout_ms,
            "prefix_guard": True,
            "vram_weights": [],
        }
    if not isinstance(parallel_config, Mapping):
        raise ValueError(
            f"qf_multigpu: parallel_config must be a mapping or None, got {type(parallel_config).__name__}"
        )
    unknown = sorted(k for k in parallel_config if k not in _PARALLEL_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"qf_multigpu: unknown parallel_config key(s): {unknown!r}")

    if "timeout_ms" in parallel_config and parallel_config["timeout_ms"] is None:
        raise ValueError("qf_multigpu: timeout_ms must be an integer (not None)")

    cfg = _validate_all_inputs(
        devices=parallel_config.get("devices", "auto"),
        strategy=parallel_config.get("strategy", "auto"),
        vae_strategy=parallel_config.get("vae_strategy", "auto"),
        transport=parallel_config.get("transport", "auto"),
        wire_dtype=parallel_config.get("wire_dtype", "auto"),
        balance_mode=parallel_config.get("balance_mode", "auto"),
        timeout_ms=parallel_config.get("timeout_ms", limits.default_timeout_ms),
        prefix_guard=parallel_config.get("prefix_guard", True),
        vram_weights=parallel_config.get("vram_weights", ""),
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    if (
        not cfg["devices"]
        and "primary_device" in parallel_config
        and parallel_config["primary_device"] is not None
    ):
        prim = parallel_config["primary_device"]
        if isinstance(prim, bool) or not isinstance(prim, int) or prim < 0 or prim > limits.int32_max:
            raise ValueError(f"qf_multigpu: primary_device must be a non-negative int32, got {prim!r}")
        cfg["primary_device"] = int(prim)

    refuse_heterogeneous_devices(cfg["devices"], sm_probe=sm_probe)
    return cfg


def primary_device_id(parallel_config: Mapping[str, Any] | None, *, default: int = 0) -> int:
    """Return the primary device index for a parallel config (or ``default`` when absent)."""
    if parallel_config is None:
        return int(default)
    if not isinstance(parallel_config, Mapping):
        raise ValueError(
            f"qf_multigpu: parallel_config must be a mapping or None, got {type(parallel_config).__name__}"
        )
    devs = parallel_config.get("devices")
    if isinstance(devs, Sequence) and not isinstance(devs, (str, bytes, bytearray)) and len(devs) > 0:
        first = devs[0]
        if isinstance(first, bool) or not isinstance(first, int):
            raise ValueError(f"qf_multigpu: devices[0] must be an integer, got {first!r}")
        return int(first)
    if "devices" in parallel_config and isinstance(devs, str):
        parsed, _ = parse_devices(devs, check_bounds=False)
        if parsed:
            return int(parsed[0])
    prim = parallel_config.get("primary_device", default)
    if isinstance(prim, bool) or not isinstance(prim, int):
        raise ValueError(f"qf_multigpu: primary_device must be an integer, got {prim!r}")
    return int(prim)


def build_engine_parallel_payload(
    parallel_config: Mapping[str, Any] | None,
    *,
    role: str = "transformer",
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
) -> dict[str, Any] | None:
    """Build the native engine ``config_json['parallel']`` object for a transformer or VAE.

    Returns ``None`` for single-GPU passthrough or when ``role == 'vae'`` and
    ``vae_strategy == 'single'``.
    """
    if role not in ("transformer", "vae"):
        raise ValueError(f"qf_multigpu: role must be 'transformer' or 'vae', got {role!r}")
    if parallel_config is None:
        return None

    cfg = normalize_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    devices = cfg["devices"]
    if len(devices) <= 1:
        return None
    if role == "vae":
        if cfg["vae_strategy"] == "single":
            return None
        chosen_strategy = cfg["vae_strategy"]
    else:
        chosen_strategy = normalize_dit_strategy(cfg["strategy"], world_size=len(devices))

    return {
        "devices": list(devices),
        "strategy": chosen_strategy,
        "transport": cfg["transport"],
        "wire_dtype": cfg["wire_dtype"],
        "balance_mode": cfg["balance_mode"],
        "timeout_ms": cfg["timeout_ms"],
        "prefix_guard": cfg["prefix_guard"],
        "vram_weights": list(cfg["vram_weights"]),
    }


def inject_parallel_into_create_config(
    base_config: Mapping[str, Any] | None,
    parallel_config: Mapping[str, Any] | None,
    *,
    role: str = "transformer",
    engine_version: tuple[int, ...] | None = None,
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
    check_bounds: bool = True,
    default_device_id: int = 0,
) -> tuple[int, dict[str, Any]]:
    """Return ``(primary_device_id, create_config_copy)`` without mutating ``base_config``."""
    out = dict(base_config or {})
    if parallel_config is None:
        return int(default_device_id), out

    cfg = normalize_parallel_config(
        parallel_config,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    if cfg["devices"]:
        primary = int(cfg["devices"][0])
    elif "primary_device" in parallel_config and parallel_config["primary_device"] is not None:
        primary = int(cfg["primary_device"])
    else:
        primary = int(default_device_id)
    payload = build_engine_parallel_payload(
        cfg,
        role=role,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=check_bounds,
    )
    if payload is not None:
        if engine_version is not None:
            assert_multigpu_engine_version(engine_version)
        out["parallel"] = payload
    return primary, out


def parallel_cache_key_fragment(
    parallel_config: Mapping[str, Any] | None,
    *,
    role: str = "transformer",
    sm_probe: Callable[[int], int | None] | None = None,
    device_count_probe: Callable[[], int | None] | None = None,
) -> tuple[Any, ...] | None:
    """Return a deterministic hashable cache-key fragment distinguishing single vs multi-GPU."""
    if parallel_config is None:
        return None
    primary, cfg = inject_parallel_into_create_config(
        None,
        parallel_config,
        role=role,
        sm_probe=sm_probe,
        device_count_probe=device_count_probe,
        check_bounds=False,
    )
    payload = cfg.get("parallel")
    if payload is None:
        return ("single", primary) if primary != 0 else None
    return (
        tuple(payload["devices"]),
        payload["strategy"],
        payload["transport"],
        payload["wire_dtype"],
        payload["balance_mode"],
        payload["timeout_ms"],
        payload["prefix_guard"],
        tuple(payload["vram_weights"]),
    )


class QuantFuncMultiGPUConfig:
    """ComfyUI configuration node producing a shared QF_PARALLEL_CONFIG wire object."""

    RETURN_TYPES = ("QF_PARALLEL_CONFIG",)
    RETURN_NAMES = ("parallel_config",)
    OUTPUT_TOOLTIPS = (
        "Multi-GPU configuration object wired to QuantFunc loader and VAE parallel_config inputs.",
    )
    FUNCTION = "build_config"
    CATEGORY = "QuantFunc/Acceleration"
    DESCRIPTION = "Configures multi-GPU distribution settings for QuantFunc model loaders and VAEs."

    @classmethod
    def INPUT_TYPES(cls):
        limits = _parallel_limits()
        return {
            "required": {
                "devices": (
                    "STRING",
                    {
                        "default": "auto",
                        "multiline": False,
                        "tooltip": (
                            "Comma-separated CUDA device indices such as '0,1', or 'auto' to "
                            "select visible compatible GPUs."
                        ),
                    },
                ),
                "strategy": (
                    list(DIT_STRATEGIES),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Multi-GPU distribution strategy for model inference ('auto' picks a "
                            "compatible mode for the selected GPUs)."
                        ),
                    },
                ),
                "vae_strategy": (
                    list(VAE_STRATEGIES),
                    {
                        "default": "auto",
                        "tooltip": (
                            "Multi-GPU strategy for VAE nodes ('single' keeps VAE execution on "
                            "the primary GPU)."
                        ),
                    },
                ),
            },
            "optional": {
                "transport": (
                    list(TRANSPORTS),
                    {
                        "default": "auto",
                        "tooltip": "Inter-GPU transfer transport ('auto' selects the best available link).",
                    },
                ),
                "wire_dtype": (
                    list(WIRE_DTYPES),
                    {
                        "default": "auto",
                        "tooltip": "Cross-GPU wire data format ('auto' selects based on measured link bandwidth).",
                    },
                ),
                "balance_mode": (
                    list(BALANCE_MODES),
                    {
                        "default": "auto",
                        "tooltip": "Workload split policy across GPUs ('static' locks an even split).",
                    },
                ),
                "timeout_ms": (
                    "INT",
                    {
                        "default": limits.default_timeout_ms,
                        "min": limits.min_timeout_ms,
                        "max": limits.max_timeout_ms,
                        "step": limits.min_timeout_ms,
                        "tooltip": "Collective wait timeout in milliseconds before aborting.",
                    },
                ),
                "vram_weights": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "Optional comma-separated positive VRAM weights matching devices; "
                            "empty uses detected free memory."
                        ),
                    },
                ),
                "prefix_guard": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep leading conditioning prefix rows uncompressed across GPU transfers.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        devices="auto",
        strategy="auto",
        vae_strategy="auto",
        transport="auto",
        wire_dtype="auto",
        balance_mode="auto",
        timeout_ms=None,
        vram_weights="",
        prefix_guard=True,
    ):
        try:
            _validate_all_inputs(
                devices=devices,
                strategy=strategy,
                vae_strategy=vae_strategy,
                transport=transport,
                wire_dtype=wire_dtype,
                balance_mode=balance_mode,
                timeout_ms=timeout_ms,
                prefix_guard=prefix_guard,
                vram_weights=vram_weights,
            )
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        return True

    def build_config(
        self,
        devices="auto",
        strategy="auto",
        vae_strategy="auto",
        transport="auto",
        wire_dtype="auto",
        balance_mode="auto",
        timeout_ms=None,
        vram_weights="",
        prefix_guard=True,
    ):
        cfg = _validate_all_inputs(
            devices=devices,
            strategy=strategy,
            vae_strategy=vae_strategy,
            transport=transport,
            wire_dtype=wire_dtype,
            balance_mode=balance_mode,
            timeout_ms=timeout_ms,
            prefix_guard=prefix_guard,
            vram_weights=vram_weights,
        )
        refuse_heterogeneous_devices(cfg["devices"])
        return (cfg,)
