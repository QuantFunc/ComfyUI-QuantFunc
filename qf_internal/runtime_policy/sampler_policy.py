"""Canonical ComfyUI sampler stochasticity policy and active-sampler ContextVar (L1, stdlib only)."""
from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
import functools
import math
import numbers
from typing import Any

# Exact built-in ComfyUI sampler sets (42 KSAMPLER_NAMES + ddim + uni_pc + uni_pc_bh2 = 45 total).
DETERMINISTIC_SAMPLERS: frozenset[str] = frozenset({
    "euler",
    "euler_cfg_pp",
    "heun",
    "heunpp2",
    "exp_heun_2_x0",
    "dpm_2",
    "lms",
    "dpm_fast",
    "dpm_adaptive",
    "dpmpp_2m",
    "dpmpp_2m_cfg_pp",
    "ipndm",
    "ipndm_v",
    "deis",
    "cfgpp_ud10_ab",
    "res_multistep",
    "res_multistep_cfg_pp",
    "gradient_estimation",
    "gradient_estimation_cfg_pp",
    "ddim",
    "uni_pc",
    "uni_pc_bh2",
})

STOCHASTIC_SAMPLERS: frozenset[str] = frozenset({
    "euler_ancestral",
    "euler_ancestral_cfg_pp",
    "exp_heun_2_x0_sde",
    "dpm_2_ancestral",
    "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp",
    "dpmpp_sde",
    "dpmpp_sde_gpu",
    "dpmpp_2m_sde",
    "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun",
    "dpmpp_2m_sde_heun_gpu",
    "dpmpp_3m_sde",
    "dpmpp_3m_sde_gpu",
    "ddpm",
    "lcm",
    "res_multistep_ancestral",
    "res_multistep_ancestral_cfg_pp",
    "er_sde",
    "seeds_2",
    "seeds_3",
    "sa_solver",
    "sa_solver_pece",
})

_SAMPLER_ALIASES: dict[str, str] = {
    "dpm_fast_function": "dpm_fast",
    "dpm_adaptive_function": "dpm_adaptive",
    "unipc": "uni_pc",
    "unipc_bh2": "uni_pc_bh2",
}

_MAX_UNWRAP_HOPS = 8


@dataclass(frozen=True)
class ActiveSamplerState:
    """Immutable snapshot of the active sampling run's sampler classification."""

    is_stochastic: bool
    reason: str
    sampler_name: str | None = None


_QF_ACTIVE_SAMPLER: ContextVar[ActiveSamplerState | None] = ContextVar(
    "quantfunc_active_sampler",
    default=None,
)


def _normalize_sampler_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    name = raw.strip().lower()
    if not name:
        return None
    if name.startswith("sample_"):
        name = name[len("sample_"):]
    if name.endswith("_rf"):
        name = name[: -len("_rf")]
    return _SAMPLER_ALIASES.get(name, name)


def _parse_extra_option_nonneg(extra_options: Mapping[str, Any], key: str) -> tuple[float | None, str | None]:
    try:
        if key not in extra_options:
            return None, None
        val = extra_options[key]
    except Exception:  # noqa: BLE001
        return None, f"invalid_extra_option:{key}"
    if val is None:
        return None, None
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None, f"invalid_extra_option:{key}"
    try:
        num = float(val)
    except (TypeError, ValueError, OverflowError):
        return None, f"invalid_extra_option:{key}"
    if not math.isfinite(num) or num < 0.0:
        return None, f"invalid_extra_option:{key}"
    return num, None


def _validate_sampling_options(opts: Any) -> tuple[bool, str | None, float | None]:
    """Validate `s_churn`/`eta` mapping; return `(is_stoch_or_bad, reason, parsed_eta)`."""
    if opts is None:
        return False, None, None
    try:
        if not isinstance(opts, Mapping):
            return True, "invalid_extra_option:type", None
    except Exception:  # noqa: BLE001
        return True, "invalid_extra_option:type", None
    s_churn, err = _parse_extra_option_nonneg(opts, "s_churn")
    if err is not None:
        return True, err, None
    eta, err = _parse_extra_option_nonneg(opts, "eta")
    if err is not None:
        return True, err, None
    if s_churn is not None and s_churn > 0.0:
        return True, "extra_options:s_churn>0", eta
    if eta is not None and eta > 0.0:
        return True, "extra_options:eta>0", eta
    return False, None, eta


def _collect_function_names(sampler_function: Any) -> tuple[list[str], bool, list[Any]]:
    """Traverse both `__wrapped__` and `functools.partial.func` up to `_MAX_UNWRAP_HOPS` hops."""
    names: list[str] = []
    partial_keywords: list[Any] = []
    seen: set[int] = set()
    worklist: list[tuple[Any, int]] = [(sampler_function, 0)]
    idx = 0
    while idx < len(worklist):
        cur, depth = worklist[idx]
        idx += 1
        if cur is None:
            continue
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)

        try:
            orig_name = getattr(cur, "_qf_orig_sampler_name", None)
        except Exception:  # noqa: BLE001
            return names, True, partial_keywords
        norm_orig = _normalize_sampler_name(orig_name)
        if norm_orig is not None:
            names.append(norm_orig)

        try:
            fn_name = getattr(cur, "__name__", None)
        except Exception:  # noqa: BLE001
            return names, True, partial_keywords
        norm_fn = _normalize_sampler_name(fn_name)
        if norm_fn is not None:
            names.append(norm_fn)

        next_targets: list[Any] = []
        try:
            wrapped = getattr(cur, "__wrapped__", None)
            if wrapped is not None:
                next_targets.append(wrapped)
            if isinstance(cur, functools.partial):
                if cur.keywords is not None:
                    partial_keywords.append(cur.keywords)
                if cur.func is not None:
                    next_targets.append(cur.func)
        except Exception:  # noqa: BLE001
            return names, True, partial_keywords

        for nxt in next_targets:
            if id(nxt) in seen:
                continue
            if depth >= _MAX_UNWRAP_HOPS:
                return names, True, partial_keywords
            worklist.append((nxt, depth + 1))
    return names, False, partial_keywords


def extract_sampler_spec(
    sampler_obj: Any,
    fallback_name: str | None = None,
) -> tuple[Any, Any, Any]:
    """Extract `(sampler_name, sampler_function, extra_options)` from a ComfyUI sampler object."""
    if sampler_obj is None:
        return fallback_name, None, None
    if isinstance(sampler_obj, str):
        return sampler_obj, None, None
    try:
        has_sf = hasattr(sampler_obj, "sampler_function")
        has_eo = hasattr(sampler_obj, "extra_options")
        if not has_sf and not has_eo and callable(sampler_obj):
            return fallback_name, sampler_obj, None
        fn = getattr(sampler_obj, "sampler_function", None) if has_sf else (
            sampler_obj if callable(sampler_obj) else None
        )
        extra = getattr(sampler_obj, "extra_options", None) if has_eo else None
        name = fallback_name
        if name is None:
            for attr in ("sampler_name", "name"):
                cand = getattr(sampler_obj, attr, None)
                if isinstance(cand, str) and cand.strip():
                    name = cand
                    break
        return name, fn, extra
    except Exception:  # noqa: BLE001
        return None, None, None


def classify_comfy_sampler(
    sampler_name: Any = None,
    sampler_function: Any = None,
    extra_options: Any = None,
) -> tuple[bool, str]:
    """Return `(is_stochastic, reason)` using fail-closed dual-source anti-spoof checks."""
    opt_bad, opt_reason, eta = _validate_sampling_options(extra_options)
    if opt_bad:
        return True, str(opt_reason)

    candidates: list[str] = []
    if sampler_name is not None:
        if not isinstance(sampler_name, str):
            return True, "unknown_sampler"
        norm_arg = _normalize_sampler_name(sampler_name)
        if norm_arg is not None:
            candidates.append(norm_arg)

    if sampler_function is not None:
        fn_names, bad_chain, partial_kws = _collect_function_names(sampler_function)
        if bad_chain:
            return True, "wrapper_chain_too_deep"
        for pkw in partial_kws:
            p_bad, p_reason, p_eta = _validate_sampling_options(pkw)
            if p_bad:
                return True, str(p_reason)
            if eta is None and p_eta is not None:
                eta = p_eta
        if not fn_names:
            return True, "unknown_sampler"
        candidates.extend(fn_names)

    if not candidates:
        return True, "unknown_sampler"

    stochastic_names = [n for n in candidates if n in STOCHASTIC_SAMPLERS]
    unknown_names = [n for n in candidates if n not in STOCHASTIC_SAMPLERS and n not in DETERMINISTIC_SAMPLERS]

    if stochastic_names:
        if not unknown_names and eta == 0.0 and all("ancestral" in n for n in stochastic_names):
            return False, f"deterministic:eta_zero:{stochastic_names[0]}"
        non_anc = next((n for n in stochastic_names if "ancestral" not in n), stochastic_names[0])
        return True, f"stochastic:{non_anc}"

    if unknown_names:
        return True, f"unknown_sampler:{unknown_names[0]}"

    return False, f"deterministic:{candidates[0]}"


def is_stochastic_sampler(
    sampler_name: Any = None,
    sampler_function: Any = None,
    extra_options: Any = None,
) -> bool:
    """Boolean convenience wrapper around `classify_comfy_sampler`."""
    return classify_comfy_sampler(
        sampler_name=sampler_name,
        sampler_function=sampler_function,
        extra_options=extra_options,
    )[0]


def get_active_sampler() -> ActiveSamplerState | None:
    """Return the active sampling run's sampler state, or None outside sampling hooks."""
    return _QF_ACTIVE_SAMPLER.get()


def enter_active_sampler(
    sampler_obj: Any = None,
    *,
    sampler_name: Any = None,
    sampler_function: Any = None,
    extra_options: Any = None,
) -> Token[ActiveSamplerState | None]:
    """Classify and bind `_QF_ACTIVE_SAMPLER`, returning a ContextVar reset token."""
    if sampler_obj is not None:
        resolved_name, resolved_fn, resolved_extra = extract_sampler_spec(
            sampler_obj,
            fallback_name=sampler_name,
        )
        if sampler_function is not None:
            resolved_fn = sampler_function
        if extra_options is not None:
            resolved_extra = extra_options
    else:
        resolved_name, resolved_fn, resolved_extra = sampler_name, sampler_function, extra_options
    if sampler_obj is not None and not isinstance(sampler_obj, str) and resolved_fn is None:
        opt_bad, opt_reason, _ = _validate_sampling_options(resolved_extra)
        is_stoch = True
        reason = str(opt_reason) if opt_bad else "unknown_sampler"
    else:
        is_stoch, reason = classify_comfy_sampler(
            sampler_name=resolved_name,
            sampler_function=resolved_fn,
            extra_options=resolved_extra,
        )
    norm_label = _normalize_sampler_name(resolved_name) if isinstance(resolved_name, str) else None
    if norm_label is None and resolved_fn is not None:
        fn_names, _, _ = _collect_function_names(resolved_fn)
        norm_label = fn_names[0] if fn_names else None
    return _QF_ACTIVE_SAMPLER.set(
        ActiveSamplerState(is_stochastic=is_stoch, reason=reason, sampler_name=norm_label)
    )


def reset_active_sampler(token: Token[ActiveSamplerState | None] | None) -> None:
    """Restore `_QF_ACTIVE_SAMPLER` from a token returned by `enter_active_sampler`."""
    if token is not None:
        _QF_ACTIVE_SAMPLER.reset(token)


class ActiveSamplerContext:
    """Scoped ContextVar guard binding `_QF_ACTIVE_SAMPLER` for one sampling run."""

    def __init__(
        self,
        sampler: Any = None,
        *,
        sampler_name: Any = None,
        sampler_function: Any = None,
        extra_options: Any = None,
    ) -> None:
        self._sampler = sampler
        self._sampler_name = sampler_name
        self._sampler_function = sampler_function
        self._extra_options = extra_options
        self._token: Token[ActiveSamplerState | None] | None = None

    def __enter__(self) -> ActiveSamplerState | None:
        self._token = enter_active_sampler(
            self._sampler,
            sampler_name=self._sampler_name,
            sampler_function=self._sampler_function,
            extra_options=self._extra_options,
        )
        return _QF_ACTIVE_SAMPLER.get()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        reset_active_sampler(self._token)
        self._token = None
