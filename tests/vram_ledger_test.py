#!/usr/bin/env python3
"""Behavioural test for the comfy VRAM-ledger interface (qf_modelpatcher.py):
  QFSessionModelMixin.memory_required(shape, cond_shapes)  — "how much MORE does one forward need"
  QFModelPatcher.model_size() / loaded_size()               — "how much do you hold"
Every branch, BOTH directions, against fake engine handles (no GPU, no comfy models):

  1. primary + engine knows its need        -> comfy-side bytes + engine need (engine asked with the LATENT shape)
  2. primary + engine UNKNOWN (0)           -> comfy-side only (never "needs nothing", never a broken sampler)
  3. shadow patcher's model                 -> same shared-engine demand as every logical output
  4. lazy proxy                             -> a CACHED handle answers (peek → materialize without create); an
                                               uncreated engine is NEVER created here (comfy evicts AFTER this call);
                                               COLD (no pipeline) → comfy's own estimate is the floor (#716), HOT never
  5. engine raises                          -> failure reaches host (not a zero estimate)
  6. logical ledger                         -> ordinary Torch model_size/loaded_size only;
                                               native residency stays on canonical dependencies
  7. ONE source of truth: no family class overrides the ledger methods; QFH3Model (packed AV) == base exactly

Run:  python tests/vram_ledger_test.py   (needs comfy importable — the ComfyUI env; SKIPs (77) without it)
"""
import ast
import copy
import inspect
import io
import os
import sys
import textwrap
import contextlib
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_PLUGIN = os.path.dirname(_HERE)
if os.environ.get("COMFY_ROOT"):
    sys.path.insert(0, os.environ["COMFY_ROOT"])


def _skip(reason):
    print(f"VRAM_LEDGER: SKIP — {reason}")
    sys.exit(77)


try:
    # Fake-engine test: run ComfyUI in its own --cpu mode (the contract tests' idiom), so a box with no visible GPU
    # (the CPU suite hides CUDA) imports comfy instead of skipping every arm. Must precede the first comfy import.
    sys.argv = [sys.argv[0], "--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management  # noqa: F401,E402
    import comfy.model_patcher  # noqa: F401,E402
except Exception as e:  # noqa: BLE001
    _skip(f"comfy not importable here ({e!r}); run inside the ComfyUI env")

_pkg = os.path.basename(_PLUGIN)
sys.path.insert(0, os.path.dirname(_PLUGIN))
try:
    qfmp = __import__(f"{_pkg}.qf_modelpatcher", fromlist=["QFSessionModelMixin", "QFModelPatcher"])
except Exception as e:  # noqa: BLE001
    _skip(f"plugin package not importable as {_pkg} ({e!r})")

Mixin, Patcher = qfmp.QFSessionModelMixin, qfmp.QFModelPatcher
torch = qfmp.torch
qfmp.qfe.set_log_level(2)   # the harness's level: the VRAM ledger is an info line (users run at warning, see none)
MB = 1 << 20
SHAPE = [2, 16, 31, 48, 50]          # comfy's [B*2, C, T, H, W] at estimate time
COND = {"c_crossattn": [(2, 616, 5120)]}

fails = 0
def check(cond, msg):
    global fails
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        fails += 1


FLOOR_MB = 50000                      # comfy's torch estimate stand-in: bigger than every hot answer below


class _TorchBase:
    """comfy's BaseModel.memory_required stand-in (the next class after the mixin in a real family's MRO)."""
    def __init__(self, model_config=None, model_type=None, device=None):
        self.device = device   # what BaseModel.__init__ does first

    def memory_required(self, input_shape, cond_shapes=None):
        _TorchBase.asked.append(list(input_shape))
        return getattr(self, "_floor_mb", FLOOR_MB) * MB
_TorchBase.asked = []


class _Model(Mixin, _TorchBase):
    pass


def _engine(need_mb=None, hold_mb=0, raise_need=False):
    def need(shape):
        if raise_need:
            raise RuntimeError("boom")
        need.asked.append(list(shape))
        return (need_mb or 0) * MB
    need.asked = []
    return SimpleNamespace(vram_need_bytes=need, resident_vram_bytes=lambda: hold_mb * MB, current_session=None)


def _quiet(fn, *a, **k):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = fn(*a, **k)
    return r, out.getvalue()


def _patcher(model):
    model.device = torch.device("cpu")
    return Patcher(model, model.device, model.device)


m = _Model(); m._qf = _engine(need_mb=12000)
side = m._qf_comfy_side_bytes(SHAPE, COND)
check(side > 64 * MB, "comfy-side bytes are geometry-proportional (> the 64 MB floor for this shape)")

# ---- arm 1: primary + engine knows ---------------------------------------------------------------------------
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side + 12000 * MB, "arm1: memory_required = comfy-side + engine need")
check(m._qf.vram_need_bytes.asked == [SHAPE], "arm1: the engine was asked with the LATENT shape as given")
check("engine need 12000 MB" in log, "arm1: ledger line names the engine need")
r2, log2 = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r2 == r and log2 == "", "arm1: same question again → same answer, no second log line (change-only)")
check(_TorchBase.asked == [], "arm1: a HOT engine never asks comfy's torch estimate (no floor, D3)")
qfmp.qfe.set_log_level(3)   # the production default: warning
r3, log3 = _quiet(m.memory_required, [2] + SHAPE[1:], cond_shapes=COND)
qfmp.qfe.set_log_level(2)
check(log3 == "" and r3 > 0, "arm1: at the production level (warning) the ledger is silent; the answer is unchanged")

# ---- arm 1b: a PACKED AV latent [B,1,N] (H3 / LTX-AV) is unpacked to the VIDEO stream's engine geometry ------------
PACKED = [2, 1, 24 * 31 * 48 * 50 + 32 * 2 * 207]          # comfy.utils.pack_latents(video, audio) → [B,1,N]
m = _Model(); m._qf = _engine(need_mb=12000); m.latent_shapes = [(1, 24, 31, 48, 50), (1, 32, 2, 207)]
_quiet(m.memory_required, PACKED, cond_shapes=COND)
check(m._qf.vram_need_bytes.asked == [[2, 24, 31, 48, 50]],
      "arm1b: packed [B,1,N] + comfy latent_shapes → engine asked with [B] + video stream dims")
m = _Model(); m._qf = _engine(need_mb=12000); m.latent_shapes = [(1, 24, 31, 48, 51), (1, 32, 2, 207)]  # stale/other geometry
try:
    _quiet(m.memory_required, PACKED, cond_shapes=COND)
except RuntimeError:
    check(m._qf.vram_need_bytes.asked == [], "arm1b: stale geometry refuses before native query")
else:
    check(False, "arm1b: stale packed geometry was accepted")
m = _Model(); m._qf = _engine(need_mb=12000)                                                  # first run: unset
try:
    _quiet(m.memory_required, PACKED, cond_shapes=COND)
except RuntimeError:
    check(m._qf.vram_need_bytes.asked == [], "arm1b: missing geometry refuses before native query")
else:
    check(False, "arm1b: missing packed geometry was accepted")

# ---- arm 2: engine UNKNOWN -----------------------------------------------------------------------------------
m = _Model(); m._qf = _engine(need_mb=0)
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side and "nothing measured yet" in log, "arm2: engine 0 → comfy-side only, logged as covered-or-unmeasured")

# ---- arm 4: lazy proxy — a CACHED handle is used; an uncreated engine is NEVER created here ---------------------
# (comfy calls memory_required BEFORE its own eviction pass, so a create here would run ahead of the
#  room being made. The proxy discovers cache hits through the canonical
#  prepare_resource/Prepared cache path.)
real = _engine(need_mb=9000)
proxy = SimpleNamespace(vram_need_bytes=lambda s: 0, ensure_if_cached=lambda: real, current_session=None)
m = _Model(); m._qf = proxy
r, _ = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side + 9000 * MB and real.vram_need_bytes.asked == [SHAPE], "arm4a: cache HIT → the REAL handle's need is used")
created = []
proxy = SimpleNamespace(vram_need_bytes=lambda s: 0, ensure_if_cached=lambda: None,
                        ensure=lambda: created.append(1), current_session=None,
                        cold_vram_need_bytes=lambda: qfmp.qfe.ColdNeed(None, None))   # an engine without the entry
m = _Model(); m._qf = proxy
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == FLOOR_MB * MB and created == [] and "cold: no pipeline yet" in log and f"{FLOOR_MB} MB is the floor" in log
      and _TorchBase.asked[-1:] == [SHAPE],
      "arm4b: cache MISS → comfy's own estimate is the floor (#716), ensure() NOT called (no create ahead of eviction)")
m = _Model(); m._qf = proxy; m._floor_mb = 1
r, _ = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side, "arm4b: a cold floor below the comfy-side bytes never lowers them (max)")
proxy.cold_vram_need_bytes = lambda: qfmp.qfe.ColdNeed(None, "unknown (engine status 5: resource busy)")
m = _Model(); m._qf = proxy
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == FLOOR_MB * MB and "the engine's need is unknown (engine status 5: resource busy)" in log
      and f"{FLOOR_MB} MB is the floor" in log,
      "arm4c: an engine that cannot say names WHY in the ledger line (plugin CR D-V2), the floor still applies")
# the real QFLazyEngine demand surface: cold native demand is zero (memory_required then takes comfy's floor,
# arm4b); a hot retained handle supplies native need without a create.
Lazy = qfmp.QFLazyEngine
calls = []
def _fac():
    calls.append(1)
    return SimpleNamespace(pipeline=1, step_count=0, sampler_step_count=0,
                           current_session=None, vram_need_bytes=lambda s: 7 * MB), "ckey"
lz = Lazy(_fac)
lz.ensure_if_cached = lambda: None
check(not lz.materialized and lz.vram_need_bytes(SHAPE) == 0 and calls == [],
      "arm4c: cold QFLazyEngine → native need 0, factory NOT called")
hot = _fac()[0]
lz.ensure_if_cached = lambda: hot
check(lz.vram_need_bytes(SHAPE) == 7 * MB and calls == [1],
      "arm4d: hot retained handle → native need is used without another create")

# ---- arm 5: engine raises → host sees failure, not a zero estimate ---------------------------------------------
m = _Model(); m._qf = _engine(raise_need=True)
try:
    _quiet(m.memory_required, SHAPE, cond_shapes=COND)
except RuntimeError as error:
    check(str(error) == "boom", "arm5: engine demand failure reaches host")
else:
    check(False, "arm5: engine demand failure was hidden")

# ---- arm 6: direct QFModelPatcher VRAM coexistence (PC Engine: loaded_size/model_size/partially_unload) --------
logical = torch.nn.Module()
logical.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
unloaded = []
eng6 = _engine(hold_mb=23000)
eng6.capacity_bytes = 23000 * MB
eng6.unload_vram = lambda n: (unloaded.append(int(n)), min(int(n), 23000 * MB))[1]
logical._qf = eng6
p = _patcher(logical)
check(p.model_size() == 16 + 23000 * MB and p.loaded_size() == 23000 * MB,
      "arm6a: QFModelPatcher reports Torch + native resident/capacity directly")
logical.model_loaded_weight_memory = 8
check(p.model_size() == 16 + 23000 * MB and p.loaded_size() == 8 + 23000 * MB,
      "arm6b: loaded_size combines Torch loaded weight memory + native resident VRAM")
freed6 = p.partially_unload(logical.device, 1024 * MB)
check(freed6 >= 1024 * MB and unloaded == [1024 * MB],
      "arm6c: partially_unload delegates directly to qf_xfm_unload_vram")

# ---- arm 7: ONE source of truth — no family overrides the ledger interface; H3 (packed AV) gets exactly base ---------
# (guard against a family class stacking a separate heuristic ON TOP of the base's real
#  engine need → double-count. A family that needs different accounting must change the base, not shadow it.)
_LEDGER_METHODS = ("memory_required", "model_size", "loaded_size")
_families = {}
for _mod in ("qf_h3_modelpatcher", "qf_krea2_modelpatcher", "qf_ltx_modelpatcher", "qf_qwenimage21_modelpatcher"):
    try:
        _families[_mod] = __import__(f"{_pkg}.{_mod}", fromlist=["*"])
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP arm7 import {_mod}: {e!r}")
_overriders = []
for _mod, _m in _families.items():
    for _name in dir(_m):
        _cls = getattr(_m, _name)
        if isinstance(_cls, type) and issubclass(_cls, Mixin) and _cls is not Mixin:
            for _meth in _LEDGER_METHODS:
                if _meth in vars(_cls):
                    _overriders.append(f"{_mod}.{_name}.{_meth}")
check(_families and not _overriders, "arm7: no family class overrides memory_required/model_size/loaded_size (%s)"
      % (_overriders or "clean"))
_h3 = _families.get("qf_h3_modelpatcher")
if _h3 is not None:
    H3 = _h3.QFH3Model
    h = H3.__new__(H3)                    # memory_required reads only mixin attrs — no comfy ctor needed
    h._qf = _engine(need_mb=12000); h.latent_shapes = [(1, 24, 31, 48, 50), (1, 32, 2, 207)]
    side_p = h._qf_comfy_side_bytes(PACKED, COND)
    r, _ = _quiet(h.memory_required, PACKED, cond_shapes=COND)
    check(r == side_p + 12000 * MB and h._qf.vram_need_bytes.asked == [[2, 24, 31, 48, 50]],
          "arm7: QFH3Model.memory_required == comfy-side + engine need, engine asked with the video stream dims (no double-count)")

# ---- T9: ColdNeed.effective_model_bytes across all VRAM tiers & vram_budget_bytes + estimate_vram rec_mode ----
GiB = 1 << 30
cn_off = qfmp.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 1)
check(cn_off.effective_model_bytes(None, 0) == 3 * GiB,
      "T9a ColdNeed(23G,3G,1G,rec=1) total=None,budget=0 -> 3G")
check(cn_off.effective_model_bytes(8 * GiB, 0) == (8 * GiB * 17) // 20 - 1 * GiB,
      "T9b ColdNeed(23G,3G,1G,rec=1) total=8G -> 5.8G")
check(cn_off.effective_model_bytes(12 * GiB, 0) == (12 * GiB * 17) // 20 - 1 * GiB,
      "T9c ColdNeed(23G,3G,1G,rec=1) total=12G -> 9.2G")
check(cn_off.effective_model_bytes(24 * GiB, 0) == (24 * GiB * 17) // 20 - 1 * GiB,
      "T9d ColdNeed(23G,3G,1G,rec=1) total=24G,budget=0 -> 19.4G")
check(cn_off.effective_model_bytes(24 * GiB, 8 * GiB) == (8 * GiB * 17) // 20 - 1 * GiB,
      "T9e ColdNeed(23G,3G,1G,rec=1) total=24G,budget=8G -> 5.8G (budget clips 24G!)")
check(cn_off.effective_model_bytes(48 * GiB, 8 * GiB) == (8 * GiB * 17) // 20 - 1 * GiB,
      "T9f ColdNeed(23G,3G,1G,rec=1) total=48G,budget=8G -> 5.8G")
check(cn_off.effective_model_bytes(48 * GiB, 0) == 3 * GiB,
      "T9g ColdNeed(23G,3G,1G,rec=1) total=48G,budget=0 -> 3G (fits_phys -> min_offload)")
cn_fit = qfmp.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 0)
check(cn_fit.effective_model_bytes(48 * GiB, 0) == 23 * GiB and cn_fit.effective_model_bytes(None, 0) == 23 * GiB,
      "T9h ColdNeed(23G,3G,1G,rec=0) total=48G & total=None -> 23G")
check(qfmp.qfe.ColdNeed(23 * GiB, None, 0, 1 * GiB, 1).effective_model_bytes(8 * GiB, 0) == 23 * GiB
      and qfmp.qfe.ColdNeed(None, "err").effective_model_bytes(24 * GiB, 8 * GiB) == 0
      and qfmp.qfe.ColdNeed(23 * GiB, None).effective_model_bytes(48 * GiB) == 23 * GiB
      and qfmp.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB).effective_model_bytes(48 * GiB) == 23 * GiB,
      "T9i min_off==0 or ColdNeed(None) boundary & legacy 2-arg/4-arg ColdNeed compat")
cn_off = qfmp.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 1)
check(cn_off.effective_model_bytes(None, 8 * GiB) == ((8 * GiB * 17) // 20 - 1 * GiB)
      and cn_off.effective_model_bytes(4 * GiB, 0) == 3 * GiB,
      "T9j ColdNeed budget-only (phys=None,budget=8G) & min_off clamp on 4G card")


def _fake_est(_p, est_ptr):
    est_ptr._obj.resident_weight_bytes = 23 * GiB
    est_ptr._obj.min_offload_bytes = 3 * GiB
    est_ptr._obj.working_set_floor_bytes = 1 * GiB
    est_ptr._obj.recommended_offload_mode = 1
    return qfmp.qfe.QF_OK


_est_got = qfmp.qfe.estimate_vram(SimpleNamespace(qf_xfm_estimate_vram=_fake_est), qfmp.qfe.QFXfmCreateParams())
check(_est_got == qfmp.qfe.ColdNeed(23 * GiB, None, 3 * GiB, 1 * GiB, 1),
      f"T9j estimate_vram forwards recommended_offload_mode as 5th ColdNeed field ({_est_got})")

# ---- T10: Cold packed AV [B,1,N] unpacks before super().memory_required fallback (and degrades safely) ----
_TorchBase.asked.clear()
cold_proxy = SimpleNamespace(
    vram_need_bytes=lambda s: 0, ensure_if_cached=lambda: None,
    cold_vram_need_bytes=lambda: qfmp.qfe.ColdNeed(None, None),
)
m_cold_av = _Model()
m_cold_av._qf = cold_proxy
m_cold_av.latent_shapes = [(1, 24, 31, 48, 50), (1, 32, 2, 207)]
_quiet(m_cold_av.memory_required, PACKED, cond_shapes=COND)
check(_TorchBase.asked[-1] == [2, 24, 31, 48, 50],
      f"T10a cold packed [2,1,N] with matching latent_shapes unpacks to [2,24,31,48,50] ({_TorchBase.asked[-1]})")
m_cold_av.latent_shapes = [(1, 24, 31, 48, 51), (1, 32, 2, 207)]
_quiet(m_cold_av.memory_required, PACKED, cond_shapes=COND)
check(_TorchBase.asked[-1] == PACKED,
      f"T10b cold packed [2,1,N] with stale latent_shapes falls back to [2,1,N] ({_TorchBase.asked[-1]})")
del m_cold_av.latent_shapes
_quiet(m_cold_av.memory_required, PACKED, cond_shapes=COND)
check(_TorchBase.asked[-1] == PACKED,
      f"T10c cold packed [2,1,N] without latent_shapes falls back to [2,1,N] ({_TorchBase.asked[-1]})")

# ---- P03+P04: wddm_safety_margin_delta_bytes & memory_required() all branches + 3 mutations ------------------
def test_w1_wddm_safety_margin_delta_all_branches():
    qfe = qfmp.qfe
    cmm = comfy.model_management
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    def _clean_env(**overrides):
        base = {k: v for k, v in os.environ.items()
                if k not in ("QF_WDDM_SIMULATE", "QF_SAFETY_MARGIN_MB", "QF_HOST_RESERVED_VRAM_MB")}
        base.update(overrides)
        return mock.patch.dict(os.environ, base, clear=True)

    # 1. Linux (non-WDDM) & CPU/None return 0
    with _clean_env(), mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 0, "P03a: Linux without QF_WDDM_SIMULATE -> delta 0")

    with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cpu) == 0 and qfe.wddm_safety_margin_delta_bytes(None) == 0,
              "P03b: CPU and None devices always return delta 0 under WDDM")

    # 2. Win 12G / 24G / 6G / <4G / <1G tiers
    with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False):
        with mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
            want_12g = ((12 * GiB * 12) // 100) - 600 * MB
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == want_12g,
                  f"P03c: Win 12G delta == 12% - 600M ({want_12g >> 20} MB)")
        with mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == (1536 - 700) * MB,
                  "P03d: Win 24G delta == 1536M cap - 700M == 836 MB")
        with mock.patch.object(cmm, "get_total_memory", return_value=6 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == (1024 - 600) * MB,
                  "P03e: Win 6G delta == 1024M floor - 600M == 424 MB")
        with mock.patch.object(cmm, "get_total_memory", return_value=2 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=200 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == (2 * GiB // 5) - 200 * MB,
                  "P03f: Win <4G (2G) uses total//5 - reserved")
        with mock.patch.object(cmm, "get_total_memory", return_value=512 * MB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=10 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == (512 * MB // 10) - 10 * MB,
                  "P03g: Win <1G (512M) uses total//10 - reserved")

    # 3. _IS_WINDOWS=True works without QF_WDDM_SIMULATE
    with _clean_env(), mock.patch.object(qfe, "_IS_WINDOWS", True), \
         mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 836 * MB,
              "P03h: _IS_WINDOWS=True activates WDDM margin without QF_WDDM_SIMULATE")

    # 4. QF_SAFETY_MARGIN_MB: "0", explicit, >half_total clamp, and invalid strings (no ValueError)
    with _clean_env(QF_WDDM_SIMULATE="1", QF_SAFETY_MARGIN_MB="0"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 0,
              "P03i: QF_SAFETY_MARGIN_MB='0' disables margin -> delta 0")

    with _clean_env(QF_WDDM_SIMULATE="1", QF_SAFETY_MARGIN_MB="10000"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 6 * GiB - 600 * MB,
              "P03j: QF_SAFETY_MARGIN_MB > half_total clamped to total//2")

    for bad_env in ("abc", "-5", " 512", "12.5", str((qfe.QF_UINT64_MAX >> 20) + 1)):
        with _clean_env(QF_WDDM_SIMULATE="1", QF_SAFETY_MARGIN_MB=bad_env), \
             mock.patch.object(qfe, "_IS_WINDOWS", False), \
             mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 836 * MB,
                  f"P03k: invalid QF_SAFETY_MARGIN_MB={bad_env!r} ignored safely without ValueError")

    # 5. QF_HOST_RESERVED_VRAM_MB & --reserve-vram (no double deduction)
    with _clean_env(QF_WDDM_SIMULATE="1", QF_HOST_RESERVED_VRAM_MB="2048"), \
         mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == (2048 - 600) * MB,
              "P03l: QF_HOST_RESERVED_VRAM_MB raises engine margin above base")

    with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
         mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
         mock.patch.object(cmm, "extra_reserved_memory", return_value=2048 * MB):
        check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 0,
              "P03m: --reserve-vram >= engine margin produces delta 0 (no double deduction)")

    # 5b. Low-VRAM <4G / <1G & half_avail 1:1 parity + vram_budget_bytes + pre-eviction non-collapse
    with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False):
        check(qfe._engine_wddm_safety_margin_bytes(1500 * MB, 12 * GiB) == 750 * MB,
              "P03o: _engine_wddm_safety_margin_bytes clamps >=4G base by half_avail (750M)")
        check(qfe._engine_wddm_safety_margin_bytes(2 * GiB, 3 * GiB) == (2 * GiB) // 5,
              "P03p: <4G tier uses avail//5 (not total//5)")
        check(qfe._engine_wddm_safety_margin_bytes(400 * MB, 512 * MB) == (400 * MB) // 10,
              "P03q: <1G tier uses avail//10 (not total//10)")
        with mock.patch.dict(os.environ, {"QF_SAFETY_MARGIN_MB": "1024"}):
            check(qfe._engine_wddm_safety_margin_bytes(1500 * MB, 12 * GiB) == 750 * MB,
                  "P03r: explicit QF_SAFETY_MARGIN_MB clamped by half_avail")
        with mock.patch.dict(os.environ, {"QF_HOST_RESERVED_VRAM_MB": "1024"}):
            check(qfe._engine_wddm_safety_margin_bytes(1500 * MB, 12 * GiB) == 750 * MB,
                  "P03s: QF_HOST_RESERVED_VRAM_MB clamped by half_avail")
        with mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=600 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0, avail_vram_bytes=1500 * MB) == 150 * MB,
                  "P03t: wddm_safety_margin_delta_bytes honors explicit avail_vram_bytes half_avail clamp")
        with mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=200 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0, vram_budget_bytes=2 * GiB) == (2 * GiB) // 5 - 200 * MB,
                  "P03u: wddm_safety_margin_delta_bytes clamps eff_total by vram_budget_bytes (<4G -> avail//5)")
        with mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
             mock.patch.object(cmm, "get_free_memory", return_value=1300 * MB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
            check(qfe.wddm_safety_margin_delta_bytes(cuda0) == 836 * MB,
                  "P03v: pre-eviction low free VRAM (TE+DiT loaded) must NOT collapse wddm_delta to 0")

    # 6. memory_required() integration: hot Engine, cold_known, PyTorch floor (no double deduction), sig refresh
    def _verify_memory_required(model_cls):
        with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
             mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
            # Hot Engine on CUDA adds 836 MB
            mh = model_cls(device=cuda0)
            mh._qf = _engine(need_mb=2000)
            s_h = mh._qf_comfy_side_bytes(SHAPE, COND)
            r_h, log_h = _quiet(mh.memory_required, SHAPE, cond_shapes=COND)
            if r_h != s_h + 2000 * MB + 836 * MB:
                raise AssertionError(f"hot memory_required={r_h} != {s_h + 2000 * MB + 836 * MB}")
            if not log_h:
                raise AssertionError("expected initial ledger log line")
            # Same call stays silent
            r_h2, log_h2 = _quiet(mh.memory_required, SHAPE, cond_shapes=COND)
            if r_h2 != r_h or log_h2 != "":
                raise AssertionError("duplicate call must not re-log")
            # Changing wddm_delta via QF_SAFETY_MARGIN_MB changes sig and refreshes log
            with mock.patch.dict(os.environ, {"QF_SAFETY_MARGIN_MB": "0"}):
                r_h3, log_h3 = _quiet(mh.memory_required, SHAPE, cond_shapes=COND)
                if r_h3 != s_h + 2000 * MB or not log_h3:
                    raise AssertionError(f"wddm_delta change must update total & log (r={r_h3}, log={log_h3!r})")

            # Cold known on CUDA adds 836 MB
            mc = model_cls(device=cuda0)
            mc._qf = SimpleNamespace(
                ensure_if_cached=lambda: None,
                cold_vram_need_bytes=lambda: qfe.ColdNeed(12 * GiB, None, 3 * GiB, 1000 * MB, 0),
            )
            r_c, _ = _quiet(mc.memory_required, SHAPE, cond_shapes=COND)
            if r_c != s_h + 1000 * MB + 836 * MB:
                raise AssertionError(f"cold_known memory_required={r_c} != {s_h + 1000 * MB + 836 * MB}")

            # PyTorch fallback floor (eng is None and not cold_known) MUST NOT add wddm_delta!
            mf = model_cls(device=cuda0)
            mf._qf = SimpleNamespace(
                ensure_if_cached=lambda: None,
                cold_vram_need_bytes=lambda: qfe.ColdNeed(None, None),
            )
            mf._floor_mb = 500
            r_f, _ = _quiet(mf.memory_required, SHAPE, cond_shapes=COND)
            if r_f != 500 * MB:
                raise AssertionError(f"PyTorch fallback floor must NOT add wddm_delta (got {r_f}, want {500 * MB})")

    _verify_memory_required(_Model)
    check(True, "P03n: memory_required adds wddm_delta on hot/cold_known, skips PyTorch floor, refreshes sig log")

    # P04 mutations (all 3 MUST fail _verify_memory_required!)
    mr_src = textwrap.dedent(inspect.getsource(Mixin.memory_required))
    for mut_label, old_s, new_s in (
        ("P04a: drop wddm_delta", "comfy_side + need + wddm_delta", "comfy_side + need"),
        ("P04b: add wddm_delta to floor path", "if (eng is not None or cold_known) else 0", "if True else 0"),
        ("P04c: drop wddm_delta from sig", "floor, wddm_delta, eng is None", "floor, eng is None"),
    ):
        assert old_s in mr_src, f"missing anchor for {mut_label}"
        mut_src = mr_src.replace(old_s, new_s, 1).replace(
            "super().memory_required(", "super(_OrigMixin, self).memory_required(", 1
        )
        if mut_label.startswith("P04b"):
            mut_src = mut_src.replace("max(floor, comfy_side + need + wddm_delta)",
                                      "max(floor + wddm_delta, comfy_side + need + wddm_delta)", 1)
        g_mr = dict(qfmp.__dict__, _OrigMixin=Mixin)
        ns = {}
        exec(compile(mut_src, f"<mut_{mut_label}>", "exec"), g_mr, ns)

        class _MutModel(Mixin, _TorchBase):
            memory_required = ns["memory_required"]

        killed = False
        try:
            _verify_memory_required(_MutModel)
        except AssertionError:
            killed = True
        check(killed, f"{mut_label} -> mutation killed RED")

    # 7. Pass 2 after cleanup() + detach(unpatch_all=True) where model.device == cpu & current_patcher is None
    class _Pass2Model(Mixin, torch.nn.Module):
        def __init__(self, eng_obj, dev):
            torch.nn.Module.__init__(self)
            self.device = dev
            self.current_patcher = None
            self.model_lowvram = False
            self.lowvram_patch_counter = 0
            self._qf = eng_obj

        def memory_required(self, input_shape, cond_shapes=None, **_kw):
            return Mixin.memory_required(self, input_shape, cond_shapes=cond_shapes, **_kw)

    def _verify_pass2_after_detach(model_cls):
        with _clean_env(QF_WDDM_SIMULATE="1"), mock.patch.object(qfe, "_IS_WINDOWS", False), \
             mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB), \
             mock.patch.object(cmm, "extra_reserved_memory", return_value=700 * MB):
            eng_p2 = _engine(need_mb=2000)
            eng_p2.unload_vram = lambda _n: 0
            m_cuda = model_cls(eng_p2, cuda0)
            p_cuda = Patcher(m_cuda, cuda0, cpu)
            p_cuda.cleanup()
            p_cuda.detach(unpatch_all=True)
            if getattr(m_cuda.device, "type", None) != "cpu" or m_cuda.current_patcher is not None:
                raise AssertionError(f"expected detached cpu model with current_patcher=None, got {m_cuda.device}/{m_cuda.current_patcher}")
            s_p2 = m_cuda._qf_comfy_side_bytes(SHAPE, COND)
            r_p2, _ = _quiet(m_cuda.memory_required, SHAPE, cond_shapes=COND)
            if r_p2 != s_p2 + 2000 * MB + 836 * MB:
                raise AssertionError(f"Pass 2 detached CUDA model lost wddm_delta: got {r_p2}, want {s_p2 + 2000 * MB + 836 * MB}")
            # Pure CPU patcher after detach stays 0 delta
            eng_cpu = _engine(need_mb=2000)
            eng_cpu.unload_vram = lambda _n: 0
            m_cpu = model_cls(eng_cpu, cpu)
            p_cpu = Patcher(m_cpu, cpu, cpu)
            p_cpu.cleanup()
            p_cpu.detach(unpatch_all=True)
            r_cpu, _ = _quiet(m_cpu.memory_required, SHAPE, cond_shapes=COND)
            if r_cpu != s_p2 + 2000 * MB:
                raise AssertionError(f"pure CPU patcher must keep 0 wddm_delta: got {r_cpu}")

    _verify_pass2_after_detach(_Pass2Model)
    check(True, "P03w: Pass 2 memory_required preserves wddm_delta after cleanup()+detach(True) sets device=cpu (CPU patcher stays 0)")

    # P04d mutation: reverting device check to `if dev is None:` loses wddm_delta after detach(True) -> MUST fail RED
    old_dev_check = 'if getattr(dev, "type", None) != "cuda":'
    assert old_dev_check in mr_src
    mut_p04d = mr_src.replace(old_dev_check, "if dev is None:", 1).replace(
        "super().memory_required(", "super(_OrigMixin, self).memory_required(", 1
    )
    ns_d = {}
    exec(compile(mut_p04d, "<mut_P04d_detach_cpu>", "exec"), dict(qfmp.__dict__, _OrigMixin=Mixin), ns_d)

    class _MutPass2Model(_Pass2Model):
        def memory_required(self, input_shape, cond_shapes=None, **_kw):
            return ns_d["memory_required"](self, input_shape, cond_shapes=cond_shapes, **_kw)

    killed_d = False
    try:
        _verify_pass2_after_detach(_MutPass2Model)
    except AssertionError:
        killed_d = True
    check(killed_d, "P04d: mutation dropping non-cuda load_device fallback after detach(True) killed RED")


test_w1_wddm_safety_margin_delta_all_branches()


# ---- P05: QFModelPatcher.model_size() 12GB eff_target floor + vram_budget_bytes + CPU + mutation -------------
def test_w2a_model_size_uses_effective_floor_on_12gb_and_budget():
    qfe = qfmp.qfe
    cmm = comfy.model_management
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")
    cn_13g = qfe.ColdNeed(13 * GiB, None, 3 * GiB, int(1.5 * GiB), 1)
    want_12g_eff = (12 * GiB * 17) // 20 - int(1.5 * GiB)  # 8.7 GiB
    want_8g_eff = (8 * GiB * 17) // 20 - int(1.5 * GiB)    # 5.3 GiB

    def _make_live_patcher(dev, resident_b, cap_b, budget_b=0, patcher_cls=Patcher):
        m_mod = torch.nn.Module()
        m_mod.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        m_mod.device = dev
        eng = SimpleNamespace(
            resident_vram_bytes=lambda: resident_b,
            capacity_bytes=cap_b,
            vram_budget_bytes=budget_b,
            cold_vram_need_bytes=lambda: cn_13g,
        )
        m_mod._qf = eng
        return patcher_cls(m_mod, dev, cpu), eng

    def _verify_p05(patcher_cls):
        p12, eng12 = _make_live_patcher(cuda0, int(7.5 * GiB), int(7.5 * GiB), 0, patcher_cls)
        with mock.patch.object(cmm, "get_total_memory", return_value=12 * GiB):
            sz12 = p12.model_size()
        if sz12 != 16 + want_12g_eff or sz12 < int(8.7 * GiB):
            raise AssertionError(f"12G CUDA model_size={sz12} != {16 + want_12g_eff}")
        if (sz12 - p12.loaded_size()) <= 0:
            raise AssertionError("12G CUDA model_offloaded_memory must be > 0")
        if eng12.capacity_bytes != int(7.5 * GiB):
            raise AssertionError("model_size must not mutate eng.capacity_bytes")

        # vram_budget_bytes constrains eff_target (24G card with 8G budget -> 5.3G, NOT 18.9G)
        p_bud, _ = _make_live_patcher(cuda0, 4 * GiB, 4 * GiB, 8 * GiB, patcher_cls)
        with mock.patch.object(cmm, "get_total_memory", return_value=24 * GiB):
            sz_bud = p_bud.model_size()
        if sz_bud != 16 + want_8g_eff:
            raise AssertionError(f"budget-capped model_size={sz_bud} != {16 + want_8g_eff}")

        # CPU device stays unchanged and never calls get_total_memory
        p_cpu, _ = _make_live_patcher(cpu, int(7.5 * GiB), int(7.5 * GiB), 0, patcher_cls)
        with mock.patch.object(cmm, "get_total_memory", side_effect=AssertionError("must not query GPU on CPU")):
            sz_cpu = p_cpu.model_size()
        if sz_cpu != 16 + int(7.5 * GiB):
            raise AssertionError(f"CPU model_size={sz_cpu} != {16 + int(7.5 * GiB)}")

    _verify_p05(Patcher)
    check(True, "P05a: model_size uses effective_model_bytes floor on 12G CUDA, respects budget, leaves CPU unchanged")

    # P05 mutation: drop eff_target from model_size -> 12G CUDA assertion MUST fail RED
    ms_src = textwrap.dedent(inspect.getsource(Patcher.model_size))
    self_anchor = "return base + max(resident, cap, eff_target)"
    assert self_anchor in ms_src
    mut_ms = ms_src.replace(self_anchor, "return base + max(resident, cap)", 1)
    ns_ms = {}
    exec(compile(mut_ms, "<mut_p05_model_size>", "exec"), qfmp.__dict__, ns_ms)

    class _MutPatcher(Patcher):
        model_size = ns_ms["model_size"]

    killed_p05 = False
    try:
        _verify_p05(_MutPatcher)
    except AssertionError:
        killed_p05 = True
    check(killed_p05, "P05b: mutation dropping eff_target in model_size() killed RED")


test_w2a_model_size_uses_effective_floor_on_12gb_and_budget()

print("VRAM_LEDGER: %s (%d failing checks)" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(0 if fails == 0 else 1)
