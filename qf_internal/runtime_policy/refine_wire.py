"""Native integer refine_steps wire serialization policy (L1, R1-allowed constants).

Implements Sec.4.1.3 of Track 3 v2.2:
  - Rejects simultaneous explicit `refine_steps` and `refine_step_pct` (ValueError).
  - On engine >= 0.0.30 (or mock/unversioned lib):
      * `eff_steps > 0`: emits single-key `{"refine_steps": int(eff_steps)}` (+ anchor if set),
        NEVER co-emitting `refine_step_pct` and NEVER dropping when `total_steps is None` or `0`.
      * `eff_steps == 0` (when `explicit_steps` is explicitly `0`): unconditionally emits
        `{"refine_steps": 0}` ONLY (never swallowed by introspection heuristics and never
        co-emitting `refine_step_pct: 0.0`).
  - On real legacy engine < 0.0.30: translates `refine_steps` to `refine_step_pct` using
    `total_steps` (falling back to `LEGACY_FALLBACK_TOTAL_STEPS = 20` if unknown).
"""
from __future__ import annotations

import os
from typing import Any, Callable

from .allowlists import normalize_refine_options

LEGACY_FALLBACK_TOTAL_STEPS = 20


def build_effective_refine_wire_opts(
    *,
    explicit_steps: Any,
    explicit_pct: Any,
    explicit_anc: Any,
    total_steps: int | None,
    num_steps_attr: Any,
    sample_sigmas: Any,
    engine_has_default_refine: bool,
    lib: Any,
    is_real_or_versioned_fn: Callable[[Any], bool],
    supports_v028_fn: Callable[[Any], bool],
    supports_v030_fn: Callable[[Any], bool],
    assert_v028_fn: Callable[[Any, str], None],
    assert_v030_fn: Callable[[Any, str], None],
    steps_to_pct_fn: Callable[[int, int], float],
) -> dict[str, Any]:
    """Resolve wire-ready refine session options dict for #21 qf_xfm_session_begin."""
    if explicit_steps is not None and explicit_pct is not None:
        raise ValueError(
            "CA_OPT_RCONFLICT: refine_steps and refine_step_pct are mutually exclusive; specify only one"
        )

    raw_env_pct = os.environ.get("QF_REFINE_STEP_PCT", "").strip()
    raw_env_anc = os.environ.get("QF_REFINE_STEP_ANCHOR", "").strip()
    anc = explicit_anc if explicit_anc is not None else (raw_env_anc or None)
    is_real_or_ver = bool(is_real_or_versioned_fn(lib))
    use_native_v030 = (not is_real_or_ver) or bool(supports_v030_fn(lib))

    if explicit_steps is not None:
        norm = normalize_refine_options({
            "refine_steps": explicit_steps,
            "refine_step_anchor": anc,
        })
        eff_steps = int(norm["refine_steps"])
        if eff_steps == 0:
            if use_native_v030:
                return {"refine_steps": 0}
            needs_zero_suppress = bool(engine_has_default_refine) or bool(raw_env_pct)
            if not needs_zero_suppress:
                return {}
            if not is_real_or_ver or supports_v028_fn(lib):
                return {"refine_step_pct": 0.0}
            return {}

        if is_real_or_ver:
            if norm.get("refine_step_anchor") == "ends":
                assert_v030_fn(lib, "refine_step_anchor='ends'")
            assert_v028_fn(lib, "step-level precision refinement")

        if use_native_v030:
            out: dict[str, Any] = {"refine_steps": eff_steps}
            if "refine_step_anchor" in norm:
                out["refine_step_anchor"] = norm["refine_step_anchor"]
            return out

        # Legacy < 0.0.30 engine fallback: translate integer steps to refine_step_pct
        ts = _resolve_legacy_total_steps(total_steps, num_steps_attr, sample_sigmas)
        out = {"refine_step_pct": steps_to_pct_fn(eff_steps, ts)}
        if "refine_step_anchor" in norm:
            out["refine_step_anchor"] = norm["refine_step_anchor"]
        return out

    pct = explicit_pct
    if pct is None and raw_env_pct:
        try:
            pct = float(raw_env_pct)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"CA_OPT_RPCT: invalid QF_REFINE_STEP_PCT={raw_env_pct!r}; expected finite number in [0, 100]"
            ) from exc
    if pct is None and anc is None:
        return {}
    norm = normalize_refine_options({
        "refine_step_pct": pct,
        "refine_step_anchor": anc,
    })
    eff_pct = norm.get("refine_step_pct")
    if eff_pct == 0.0:
        needs_zero_suppress = bool(engine_has_default_refine) or bool(raw_env_pct)
        if not needs_zero_suppress:
            return {}
        if use_native_v030:
            return {"refine_steps": 0}
        if not is_real_or_ver or supports_v028_fn(lib):
            return {"refine_step_pct": 0.0}
        return {}
    if is_real_or_ver:
        if norm.get("refine_step_anchor") == "ends":
            assert_v030_fn(lib, "refine_step_anchor='ends'")
        assert_v028_fn(lib, "step-level precision refinement")
    return norm


def _resolve_legacy_total_steps(total_steps: Any, num_steps_attr: Any, sample_sigmas: Any) -> int:
    if isinstance(total_steps, int) and not isinstance(total_steps, bool) and total_steps > 0:
        return int(total_steps)
    if isinstance(num_steps_attr, int) and not isinstance(num_steps_attr, bool) and num_steps_attr > 0:
        return int(num_steps_attr)
    if sample_sigmas is not None:
        try:
            n_sig = len(sample_sigmas)
            if n_sig > 1:
                return int(n_sig - 1)
        except TypeError:
            pass
    return LEGACY_FALLBACK_TOTAL_STEPS
