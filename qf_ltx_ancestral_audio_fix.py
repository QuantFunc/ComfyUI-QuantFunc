"""QuantFunc LTX-2.5 AV — force a NON-RE-NOISED (deterministic) trajectory under ANY re-noising sampler.

ROOT CAUSE (machine-confirmed): comfy's ancestral/SDE/consistency samplers RE-NOISE x every step. The
QuantFunc LTX-2.5 AV plugin drives a STATELESS flow-match ENGINE forward ("latents in / velocity out;
the sampler owns x") that is only valid on a NON-re-noised (deterministic) trajectory, so the per-step
re-noise collapses the low-dim AUDIO lane to silence (video tolerates it). Plain `euler` (no re-noise) is
audible.

FIX (user mandate "无论什么采样器都要输出正常语音"): for QF LTX-2.5 AV models ONLY, run every
USER-SELECTABLE re-noising sampler on a deterministic trajectory that keeps its AUDIO lane clean. The BAR
is clean audio for EVERY sampler (mandate); preserving each sampler's exact solver-order is a bonus we keep
only where MEASURED clean. Routing (checked in order):

  0. `_FORCE_EULER` — samplers whose body-preserving neutralization was MEASURED to break on the QF AV
     model → SUBSTITUTE sample_euler. EMPIRICAL ground truth, not a signature proxy. Two measured failure
     modes: (i) SILENT/DEGENERATE audio (e.g. dpm_2_ancestral at eta=0 → a 27 KB no-audio output: its
     2nd-order interior-sigma eval lands off-schedule and the engine's nearest-by-value step_index
     duplicates a step); (ii) a comfy cfg++ sampler-body view/reshape to a single-lane shape that is
     invalid for the 2x (video+audio) AV latent → a hard RuntimeError regardless of this fix (euler-sub
     runs plain euler instead, bypassing the broken body). Clean audio wins over solver order.
  1. has `noise_sampler` and NO `eta` (lcm, ddpm, er_sde, sa_solver, ...): the noise draw is
     (or, for the gated ones, may be) the integrator — zeroing it does not give a valid step; for the
     consistency/posterior ones (lcm/ddpm/er_sde) it DEGENERATES (measured). SUBSTITUTE sample_euler
     outright — the one proven-clean trajectory. (`sample_res_multistep` is handled separately by Rule 0.5,
     which runs a deterministic 2nd-order solver guarded by `min_step_ratio=0.35` in FP32.)
  2. has `eta` (euler_ancestral, dpmpp_*_sde, dpmpp_2s_ancestral, seeds_2, ...): set `eta=0` (+ `s_churn=0`
     if present). eta=0 recovers the sampler's OWN deterministic ODE by construction (the `if eta>0`
     re-noise block is skipped). Measured clean; keeps its solver (e.g. dpmpp 2nd-order).
  3. has `s_churn` only (euler, heun, dpm_2, heunpp2): s_churn=0 skips the ONLY noise source (the
     gamma-gated randn), KEEPING the sampler's genuine (2nd-order predictor-corrector) body. Do NOT
     substitute euler here — that would silently downgrade heun/dpm_2 to 1st-order euler.

Per-sampler dB validation (euler-reference A/B on the real QF LTX-2.5 AV int4 model): see the fix commit
message and regression tests. Non-QF-AV models are BYTE-UNCHANGED (the wrapper early-returns to the original).

We wrap only comfy.samplers.KSampler.SAMPLERS (the UI-exposed names), NOT the internal `*_RF` delegates —
euler_ancestral etc. delegate to their `_RF` sibling POSITIONALLY (sampling.py:218/342/718); wrapping BOTH
double-bound eta ("got multiple values for argument 'eta'"). The parent's forced eta=0 propagates into the
UNwrapped `_RF` on its own. Args are normalised via inspect.Signature.bind so forcing eta/s_churn never
collides with a positionally-passed value.

TRADEOFF (accepted): the VIDEO becomes deterministic (loses ancestral stochasticity) - the price for
clean audio + full generality + safety (decoupling the lanes is unsafe due to video-audio coupling).
"""
import contextlib
import functools
import inspect
import logging
import math
import sys

# The plugin makes this logger console-safe (qf_engine.logger) when it imports the module (#738).
_log = logging.getLogger(__name__)


_logged_samplers = set()
_ORIG_EULER = None   # the UNWRAPPED sample_euler, captured at install() before wrapping (substitution target)

_RES_MULTISTEP_MIN_STEP_RATIO = 0.35
_RES_MULTISTEP_DEGENERATE_H = 1e-8
_RES_MULTISTEP_SMALL_H = 1e-5

# EMPIRICAL: samplers whose body-preserving neutralization (eta=0 / s_churn=0) was MEASURED to produce
# silent/degenerate audio through the engine's stateless forward → force euler-substitution instead. Add a
# name here ONLY on a measured break; keep the measured evidence in the commit notes. The _gpu/_cfg_pp
# variants of a listed base inherit its eta=0 trajectory (the wrapper removes the extra noise), so they are
# listed alongside the base.
_FORCE_EULER = {
    # (i) eta=0 gives SILENT/DEGENERATE audio through the engine's stateless forward — 2nd-order/ancestral
    #     samplers whose interior-sigma eval lands off-schedule and the engine's nearest-by-value
    #     step_index duplicates a step:
    "sample_dpm_2_ancestral",              # eta=0 -> 27 KB no-audio output (measured)
    "sample_res_multistep_ancestral",      # eta=0 -> -13.6 dB clipping + over-saturated video, diverges
    # (ii) cfg++ samplers whose OWN body view/reshapes the latent to a SINGLE-lane shape that is invalid
    #      for the 2x (video+audio) AV latent → they RuntimeError ("shape [1,128,16,9,16] invalid for
    #      input of size 589824") regardless of this fix; euler-sub runs plain euler instead, bypassing
    #      the broken cfg++ body -> clean audio. (Measured on Linux; the comfy source LINE NUMBERS
    #      for these samplers vary by ComfyUI version, so we key on the sampler NAME, not a line.)
    "sample_euler_ancestral_cfg_pp",       # cfg++ view/reshape crash on the AV latent (measured)
    "sample_dpmpp_2s_ancestral_cfg_pp",    # cfg++ view/reshape crash on the AV latent (measured)
    "sample_res_multistep_ancestral_cfg_pp",  # ancestral AND cfg++ (both classes above)
}


def _is_qf_ltx_av_model(node, qf_ltx_av_cls=None):
    """Identify a QFLTXAVModel instance without triggering dynamic __getattr__ or matching class objects."""
    if node is None or isinstance(node, type):
        return False
    if inspect.getattr_static(node, "_QF_LTX_AV_MODEL", None) is True:
        return True
    if inspect.getattr_static(node, "_TAG", None) == "LTX-AV":
        return True
    if qf_ltx_av_cls is not None and isinstance(node, qf_ltx_av_cls):
        return True
    return False


def _resolve_qf_av(model):
    """Return the innermost QFLTXAVModel if `model` wraps one (depth <= 5, cycle/truncation fail-closed)."""
    if model is None or isinstance(model, type):
        return None
    qf_ltx_av_cls = None
    if __package__:
        try:
            from .qf_ltx_modelpatcher import QFLTXAVModel as qf_ltx_av_cls
        except Exception:
            qf_ltx_av_cls = None
    chain, seen, node = [], set(), model
    for _ in range(6):
        if node is None or isinstance(node, type):
            return None
        oid = id(node)
        if oid in seen:
            return None
        seen.add(oid)
        chain.append(node)
        try:
            nxt = getattr(node, "inner_model", None)
        except Exception:
            return None
        if nxt is None:
            break
        node = nxt
    else:
        return None
    for candidate in reversed(chain):
        if _is_qf_ltx_av_model(candidate, qf_ltx_av_cls):
            return candidate
    return None


def _sample_res_multistep_safe(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    s_noise=1.0,
    noise_sampler=None,
    *,
    min_step_ratio=_RES_MULTISTEP_MIN_STEP_RATIO,
):
    """Deterministic FP32-accumulated 2nd-order RES multistep solver with step-ratio Euler fallback."""
    del s_noise, noise_sampler
    extra_args = {} if extra_args is None else extra_args
    sigma_vals = [float(s.item() if hasattr(s, "item") else s) for s in sigmas]
    for sv in sigma_vals:
        if not math.isfinite(sv):
            raise ValueError(f"Non-finite sigma in res_multistep schedule: {sv!r}")
    n_steps = len(sigma_vals) - 1
    if n_steps <= 0:
        return x

    try:
        from tqdm.auto import trange
        step_iter = trange(n_steps, disable=disable)
    except Exception:
        step_iter = range(n_steps)

    torch_mod = sys.modules.get("torch")
    no_grad_fn = getattr(torch_mod, "no_grad", None)
    ctx = no_grad_fn() if callable(no_grad_fn) else contextlib.nullcontext()

    orig_dtype = getattr(x, "dtype", None)
    can_promote = orig_dtype is not None and callable(getattr(x, "float", None)) and callable(getattr(x, "to", None))
    c2_floor = max(float(min_step_ratio), _RES_MULTISTEP_DEGENERATE_H)
    old_denoised = None
    prev_sigma = None

    with ctx:
        for i in step_iter:
            sigma = sigma_vals[i]
            sigma_next = sigma_vals[i + 1]
            s_raw = sigmas[i]
            if callable(getattr(x, "new_ones", None)) and hasattr(x, "shape"):
                sigma_in = x.new_ones([x.shape[0]]) * sigma
            elif callable(getattr(s_raw, "new_ones", None)) and hasattr(x, "shape"):
                sigma_in = s_raw.new_ones([x.shape[0]]) * sigma
            else:
                sigma_in = sigma
            denoised = model(x, sigma_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": s_raw, "sigma_hat": s_raw, "denoised": denoised})

            x_work = x.float() if can_promote else x
            den_work = denoised.float() if (can_promote and callable(getattr(denoised, "float", None))) else denoised
            if sigma_next == 0.0 or sigma <= 0.0:
                x_next = den_work
            else:
                euler_step = x_work + ((x_work - den_work) / sigma) * (sigma_next - sigma)
                if sigma_next < 0.0 or old_denoised is None or prev_sigma is None or prev_sigma <= 0.0:
                    x_next = euler_step
                else:
                    t = -math.log(sigma)
                    t_next = -math.log(sigma_next)
                    t_prev = -math.log(prev_sigma)
                    h = t_next - t
                    h_prev = t - t_prev
                    if h <= _RES_MULTISTEP_DEGENERATE_H or h_prev <= 0.0:
                        x_next = euler_step
                    else:
                        c2 = (t_prev - t) / h
                        if abs(c2) < c2_floor:
                            x_next = euler_step
                        else:
                            neg_h = -h
                            if abs(neg_h) < _RES_MULTISTEP_SMALL_H:
                                u = neg_h
                                u2 = u * u
                                phi1 = 1.0 + u * 0.5 + u2 / 6.0 + (u2 * u) / 24.0
                                phi2 = 0.5 + u / 6.0 + u2 / 24.0 + (u2 * u) / 120.0
                            else:
                                expm1_nh = math.expm1(neg_h)
                                phi1 = expm1_nh / neg_h
                                phi2 = (phi1 - 1.0) / neg_h
                            raw_b1 = phi1 - phi2 / c2
                            raw_b2 = phi2 / c2
                            b1 = 0.0 if math.isnan(raw_b1) else raw_b1
                            b2 = 0.0 if math.isnan(raw_b2) else raw_b2
                            if not (math.isfinite(b1) and math.isfinite(b2)):
                                x_next = euler_step
                            else:
                                x_next = x_work * math.exp(-h) + (den_work * b1 + old_denoised * b2) * h
            x = x_next.to(dtype=orig_dtype) if can_promote else x_next
            if sigma_next == 0.0:
                old_denoised = None
                prev_sigma = None
            else:
                old_denoised = den_work
                prev_sigma = sigma
    return x


def _log_once(name, how):
    if name in _logged_samplers:
        return
    _logged_samplers.add(name)
    _log.warning("[qf_native] LTX-2.5 AV: sampler '%s' -> %s for the QF AV model - the engine's stateless "
                 "flow-match forward needs a non-re-noised (deterministic) trajectory or the audio lane is "
                 "silenced. Video is deterministic here (accepted tradeoff).", name, how)


def _wrap(orig, name, sig, params, guard=None, guard_box=None):
    """Wrap ONE re-noising sampler. sig/params/guard/guard_box are threaded from install()."""
    has_eta = "eta" in params
    has_ns = "noise_sampler" in params
    has_churn = "s_churn" in params
    gbox = guard_box if guard_box is not None else [guard]

    @functools.wraps(orig)
    def wrapped(model, x, sigmas, *args, **kwargs):
        m = _resolve_qf_av(model)
        if m is None:
            return orig(model, x, sigmas, *args, **kwargs)   # non-QF-AV: byte-unchanged
        try:
            ba = sig.bind(model, x, sigmas, *args, **kwargs)  # normalise positional+kw -> no collision
            forced = name in _FORCE_EULER                     # measured-broken body-preserving form
            if forced and _ORIG_EULER is not None:
                a = ba.arguments
                target = _ORIG_EULER
                call_args = (a["model"], a["x"], a["sigmas"])
                call_kwargs = {"extra_args": a.get("extra_args"),
                               "callback": a.get("callback"),
                               "disable": a.get("disable")}
                how = "euler-sub (its body-preserving form measured broken)"
            elif name == "sample_res_multistep":
                a = ba.arguments
                target = _sample_res_multistep_safe
                call_args = (a["model"], a["x"], a["sigmas"])
                call_kwargs = {"extra_args": a.get("extra_args"),
                               "callback": a.get("callback"),
                               "disable": a.get("disable")}
                how = "safe-res_multistep (deterministic 2nd-order, min_step_ratio=0.35)"
            elif has_ns and not has_eta and _ORIG_EULER is not None:
                # SUBSTITUTE the proven euler trajectory for no-eta noise-integrators (lcm/ddpm/er_sde/...).
                a = ba.arguments
                target = _ORIG_EULER
                call_args = (a["model"], a["x"], a["sigmas"])
                call_kwargs = {"extra_args": a.get("extra_args"),
                               "callback": a.get("callback"),
                               "disable": a.get("disable")}
                how = "euler-sub (no-eta, noise is the integrator)"
            elif has_eta:
                # eta=0 recovers the sampler's OWN deterministic ODE (the `if eta>0` re-noise is skipped).
                ba.arguments["eta"] = 0.0
                if has_churn:
                    ba.arguments["s_churn"] = 0.0
                target, call_args, call_kwargs = orig, ba.args, ba.kwargs
                how = "eta=0 (its deterministic ODE, body kept)"
            else:
                # churn-only (euler/heun/dpm_2/heunpp2): s_churn=0 skips the only noise source, KEEPING
                # the sampler's genuine (2nd-order) body. (Also the euler-unavailable fallback.)
                if has_churn:
                    ba.arguments["s_churn"] = 0.0
                target, call_args, call_kwargs = orig, ba.args, ba.kwargs
                how = "s_churn=0 (keeps its own deterministic body)"
            _log_once(name, how)
        except Exception as e:  # never break sampling - degrade to the original (unfixed) behavior
            _log.warning("[qf_native] LTX-2.5 AV euler-force setup failed for %s (%r); sampler unchanged.", name, e)
            return orig(model, x, sigmas, *args, **kwargs)
        # outside the try: a sampler-internal error propagates, through the plugin's boundary (install's guard)
        eff_guard = gbox[0]
        return (eff_guard(target) if eff_guard else target)(*call_args, **call_kwargs)

    wrapped._qf_orig_sampler_name = name
    wrapped._qf_av_guard_box = gbox
    return wrapped


def install(guard=None):
    """Wrap the USER-SELECTABLE re-noising samplers (comfy.samplers.KSampler.SAMPLERS with an
    eta/s_churn/noise_sampler param or sample_res_multistep). Idempotent across repeated and
    cross-module calls: already-wrapped samplers retain their unwrapped _ORIG_EULER and update
    their shared _qf_av_guard_box slot when a non-None guard is supplied."""
    global _ORIG_EULER
    try:
        import comfy.k_diffusion.sampling as S
    except Exception as e:
        _log.warning("[qf_native] LTX-2.5 AV audio-fix: comfy sampling import failed (%r); not installed.", e)
        return
    orig_euler = getattr(S, "sample_euler", None)
    if orig_euler is not None and not getattr(orig_euler, "_qf_av_wrapped", False):
        _ORIG_EULER = orig_euler   # capture BEFORE wrapping; never overwrite with a wrapped sampler
    try:
        import comfy.samplers
        names = list(comfy.samplers.KSampler.SAMPLERS)          # exactly the UI-exposed sampler names
    except Exception:
        # fallback: sample_* funcs but SKIP internal *_RF delegates (they collide on positional re-entry)
        names = [n[len("sample_"):] for n in dir(S)
                 if n.startswith("sample_") and not n.endswith("_RF")]
    gbox = [guard]
    wrapped_names, skipped_renoising = [], []
    for sname in names:
        fn_name = "sample_" + sname
        fn = getattr(S, fn_name, None)
        if not callable(fn):
            continue
        if getattr(fn, "_qf_av_wrapped", False):
            existing_box = getattr(fn, "_qf_av_guard_box", None)
            if guard is not None and isinstance(existing_box, list) and len(existing_box) == 1:
                existing_box[0] = guard
            continue
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
        except (TypeError, ValueError):
            continue
        if "eta" in params or "s_churn" in params or "noise_sampler" in params or fn_name == "sample_res_multistep":
            w = _wrap(fn, fn_name, sig, params, guard_box=gbox)
            w._qf_av_wrapped = True
            setattr(S, fn_name, w)
            wrapped_names.append(fn_name)
    # coverage-completeness: a UI sampler that re-noises but isn't a sample_<name> module attr would escape
    # silently (none today: ddim->sample_euler already wrapped; uni_pc is a deterministic solver). Surface it.
    for sname in names:
        fn = getattr(S, "sample_" + sname, None)
        if fn is None:
            skipped_renoising.append(sname)
    if wrapped_names:
        _log.debug("[qf_native] LTX-2.5 AV euler-force audio-fix installed (%d user-selectable re-noising "
                   "samplers wrapped: %s). QF-AV models run these on a deterministic trajectory so the "
                   "audio lane is not silenced; non-QF-AV models are unaffected.%s",
                   len(wrapped_names), ", ".join(sorted(wrapped_names)),
                   ("" if not skipped_renoising else
                    " NOTE: %d UI sampler(s) have no sample_<name> module attr (not wrapped, verified "
                    "deterministic/aliased today): %s" % (len(skipped_renoising), ", ".join(sorted(skipped_renoising)))))
