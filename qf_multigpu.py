"""Multi-GPU configuration node, input normalization, and heterogeneous-SM guard.

Pure standard-library module (lazy optional torch probe only) providing the single
source of truth for ``QuantFuncMultiGPUConfig`` and create-time ``"parallel"``
payload construction across ComfyUI model loaders and VAEs.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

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


class _ParallelLimits(NamedTuple):
    max_devices: int
    int32_max: int
    min_timeout_ms: int
    max_timeout_ms: int
    default_timeout_ms: int
    min_engine_version: tuple[int, int, int]


def _parallel_limits() -> _ParallelLimits:
    return _ParallelLimits(
        max_devices=8,
        int32_max=(1 << 31) - 1,
        min_timeout_ms=1000,
        max_timeout_ms=86_400_000,
        default_timeout_ms=120_000,
        min_engine_version=(0, 0, 28),
    )


def _default_device_count() -> int | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return None


def _default_device_sm(device_idx: int) -> int | None:
    try:
        import torch

        major, minor = torch.cuda.get_device_capability(int(device_idx))
        return int(major) * 10 + int(minor)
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
