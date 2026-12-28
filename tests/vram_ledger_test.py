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


m = _Model()
m._qf = _engine(need_mb=12000)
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
m = _Model()
m._qf = _engine(need_mb=12000)
m.latent_shapes = [(1, 24, 31, 48, 50), (1, 32, 2, 207)]
_quiet(m.memory_required, PACKED, cond_shapes=COND)
check(m._qf.vram_need_bytes.asked == [[2, 24, 31, 48, 50]],
      "arm1b: packed [B,1,N] + comfy latent_shapes → engine asked with [B] + video stream dims")
m = _Model()
m._qf = _engine(need_mb=12000)
m.latent_shapes = [(1, 24, 31, 48, 51), (1, 32, 2, 207)]  # stale/other geometry
try:
    _quiet(m.memory_required, PACKED, cond_shapes=COND)
except RuntimeError:
    check(m._qf.vram_need_bytes.asked == [], "arm1b: stale geometry refuses before native query")
else:
    check(False, "arm1b: stale packed geometry was accepted")
m = _Model()
m._qf = _engine(need_mb=12000)                                                  # first run: unset
try:
    _quiet(m.memory_required, PACKED, cond_shapes=COND)
except RuntimeError:
    check(m._qf.vram_need_bytes.asked == [], "arm1b: missing geometry refuses before native query")
else:
    check(False, "arm1b: missing packed geometry was accepted")

# ---- arm 2: engine UNKNOWN -----------------------------------------------------------------------------------
m = _Model()
m._qf = _engine(need_mb=0)
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side and "nothing measured yet" in log, "arm2: engine 0 → comfy-side only, logged as covered-or-unmeasured")

# ---- arm 4: lazy proxy — a CACHED handle is used; an uncreated engine is NEVER created here ---------------------
# (comfy calls memory_required BEFORE its own eviction pass, so a create here would run ahead of the
#  room being made. The proxy discovers cache hits through the canonical
#  prepare_resource/Prepared cache path.)
real = _engine(need_mb=9000)
proxy = SimpleNamespace(vram_need_bytes=lambda s: 0, ensure_if_cached=lambda: real, current_session=None)
m = _Model()
m._qf = proxy
r, _ = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side + 9000 * MB and real.vram_need_bytes.asked == [SHAPE], "arm4a: cache HIT → the REAL handle's need is used")
created = []
proxy = SimpleNamespace(vram_need_bytes=lambda s: 0, ensure_if_cached=lambda: None,
                        ensure=lambda: created.append(1), current_session=None,
                        cold_vram_need_bytes=lambda: qfmp.qfe.ColdNeed(None, None))   # an engine without the entry
m = _Model()
m._qf = proxy
r, log = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == FLOOR_MB * MB and created == [] and "cold: no pipeline yet" in log and f"{FLOOR_MB} MB is the floor" in log
      and _TorchBase.asked[-1:] == [SHAPE],
      "arm4b: cache MISS → comfy's own estimate is the floor (#716), ensure() NOT called (no create ahead of eviction)")
m = _Model()
m._qf = proxy
m._floor_mb = 1
r, _ = _quiet(m.memory_required, SHAPE, cond_shapes=COND)
check(r == side, "arm4b: a cold floor below the comfy-side bytes never lowers them (max)")
proxy.cold_vram_need_bytes = lambda: qfmp.qfe.ColdNeed(None, "unknown (engine status 5: resource busy)")
m = _Model()
m._qf = proxy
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
m = _Model()
m._qf = _engine(raise_need=True)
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
    h._qf = _engine(need_mb=12000)
    h.latent_shapes = [(1, 24, 31, 48, 50), (1, 32, 2, 207)]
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


# ---- Pillar 1: Universal cross-stage VRAM eviction (48 GB co-residency, OOM trampoline, 6G/8G caps, mutations) ----
def test_pillar1_cross_stage_vram_eviction_and_mutations():
    import ctypes

    qfe = qfmp.qfe
    cmm = comfy.model_management
    cuda0 = torch.device("cuda", 0)
    cpu = torch.device("cpu")

    class _SimLoadedModel:
        def __init__(self, patcher, dev, size_bytes, *, currently_used=False, on_unload=None):
            self.model = patcher
            self.device = dev
            self._total = int(size_bytes)
            self._loaded = int(size_bytes)
            self.currently_used = currently_used
            self.full_unloads = 0
            self.partial_unloads = 0
            self._on_unload = on_unload

        def is_dead(self):
            return self.model is None

        def model_memory(self):
            return self._total

        def model_loaded_memory(self):
            return self._loaded

        def model_offloaded_memory(self):
            return max(0, self._total - self._loaded)

        def model_unload(self, memory_to_free=None, unpatch_weights=True):
            _ = unpatch_weights
            if memory_to_free is not None and memory_to_free < self._loaded:
                freed = min(self._loaded, int(memory_to_free))
                self._loaded -= freed
                self.partial_unloads += 1
                if callable(self._on_unload):
                    self._on_unload(freed, False)
                return False
            freed = self._loaded
            self._loaded = 0
            self.full_unloads += 1
            if callable(self._on_unload):
                self._on_unload(freed, True)
            return True

    def _run_48gb_dit_session_scenario(open_fn=None, reclaim_fn=None):
        total_vram = int(45.5 * GiB)
        dit_bytes = int(22.6 * GiB)
        clip_bytes = int(21.6 * GiB)
        state = {"phys_free": 1 * GiB, "torch_cache": 0, "soft_empty": 0, "free_mem_calls": 0, "free_at_begin": None}

        def _clip_unload_cb(freed_b, _is_full):
            state["torch_cache"] += freed_b

        class _BeginLib:
            def qf_xfm_session_begin(self, xfm, bpx_p, sess_p):
                state["free_at_begin"] = state["phys_free"]
                sess_p._obj.value = 0x9100
                return qfe.QF_OK

        dit_eng = SimpleNamespace(
            lib=_BeginLib(),
            xfm=ctypes.c_void_p(0x9001),
            current_session=None,
            device_id=0,
            capacity_bytes=dit_bytes,
            vram_budget_bytes=0,
            resident_vram_bytes=lambda: dit_bytes,
            vram_need_bytes=lambda _shape: 4 * GiB,
            cold_vram_need_bytes=lambda: qfe.ColdNeed(dit_bytes, None, 3 * GiB, 2 * GiB, 0),
            end_session_if_open=lambda: (False, True),
            unload_vram=lambda _n: 0,
        )

        class _DitModel(Mixin, torch.nn.Module):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.device = cuda0
                self._qf = dit_eng
                self._ctx_key_assigner = qfmp._CtxKeyAssigner()
                self._num_steps = 4
                self._max_ctx_seq = 0
                self._step_i = 0
                self._sess_denoise = 0
                self._qf_last_latent_dims = [1, 24, 21, 45, 80]

        dit_model = _DitModel()
        dit_patcher = Patcher(dit_model, cuda0, cpu)
        dit_model.current_patcher = dit_patcher

        clip_patcher = SimpleNamespace(
            model=SimpleNamespace(name="idle_clip"),
            load_device=cuda0,
            model_size=lambda: clip_bytes,
            loaded_size=lambda: clip_lm._loaded,
            is_clone=lambda _o: False,
        )
        dit_lm = _SimLoadedModel(dit_patcher, cuda0, dit_bytes, currently_used=True)
        clip_lm = _SimLoadedModel(clip_patcher, cuda0, clip_bytes, currently_used=False, on_unload=_clip_unload_cb)
        loaded_list = [dit_lm, clip_lm]

        def _buggy_comfy_free_memory(mem_req, dev, keep_loaded=()):
            # Simulate ComfyUI partial unload returning [] and skipping soft_empty_cache()
            state["free_mem_calls"] += 1
            for lm in list(loaded_list):
                if lm in keep_loaded:
                    continue
                partial_chunk = min(int(3.5 * GiB), max(0, int(mem_req) - state["phys_free"]))
                if partial_chunk > 0:
                    lm.model_unload(partial_chunk)
            return []

        def _sim_soft_empty():
            state["soft_empty"] += 1
            state["phys_free"] += state["torch_cache"]
            state["torch_cache"] = 0

        ctx_patches = [
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (state["phys_free"], total_vram)),
            mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: state["torch_cache"]),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(cmm, "get_total_memory", return_value=total_vram),
            mock.patch.object(cmm, "extra_reserved_memory", return_value=400 * MB),
            mock.patch.object(cmm, "current_loaded_models", loaded_list),
            mock.patch.object(cmm, "free_memory", side_effect=_buggy_comfy_free_memory),
            mock.patch.object(cmm, "soft_empty_cache", side_effect=_sim_soft_empty),
            mock.patch.object(qfmp, "_resolve_producer_stream_ptr", return_value=0),
        ]
        if reclaim_fn is not None:
            ctx_patches.append(mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", reclaim_fn))
        with contextlib.ExitStack() as stack:
            for p_ctx in ctx_patches:
                stack.enter_context(p_ctx)
            fn = open_fn if open_fn is not None else dit_model._open_native_session
            fn("H3", (1, 16, 8), 0, 1280, 720, {}, skip_end_if_open=True)
        return state, loaded_list, dit_lm, clip_lm

    # 1. Positive: 48 GB co-residency bug -> idle CLIP directly full-evicted (0 partial/free_memory) + soft_empty_cache runs, DiT kept intact
    st1, lms1, dit_lm1, clip_lm1 = _run_48gb_dit_session_scenario()
    check(
        clip_lm1._loaded == 0
        and clip_lm1.full_unloads == 1
        and clip_lm1.partial_unloads == 0
        and st1["free_mem_calls"] == 0
        and clip_lm1 not in lms1
        and dit_lm1 in lms1
        and dit_lm1.full_unloads == 0
        and dit_lm1.partial_unloads == 0
        and st1["soft_empty"] == 1
        and st1["free_at_begin"] == int(1 * GiB + int(21.6 * GiB)),
        f"P1-1: 48GB co-residency directly full-evicts idle CLIP (21.6 GiB, 0 partial) + 1 soft_empty before session_begin, keeps DiT intact "
        f"(free_at_begin={st1['free_at_begin'] >> 20} MB, soft_empty={st1['soft_empty']}, free_mem_calls={st1['free_mem_calls']})",
    )

    # 1b. Positive: Pass 1 cold QFModelPatcher.partially_load evicts idle CLIP before eng.ensure()
    total_48g = int(45.5 * GiB)
    clip_bytes_c = int(21.6 * GiB)
    cold_state = {"phys_free": total_48g - clip_bytes_c, "torch_cache": 0, "free_at_create": None}
    clip_p_c = SimpleNamespace(
        model=SimpleNamespace(name="idle_clip_cold"),
        load_device=cuda0,
        model_size=lambda: clip_bytes_c,
        loaded_size=lambda: clip_lm_c._loaded,
        is_clone=lambda _o: False,
    )
    clip_lm_c = _SimLoadedModel(
        clip_p_c,
        cuda0,
        clip_bytes_c,
        currently_used=False,
        on_unload=lambda fb, _full: cold_state.__setitem__("torch_cache", cold_state["torch_cache"] + fb),
    )
    cold_loaded = [clip_lm_c]

    def _cold_fac():
        cold_state["free_at_create"] = cold_state["phys_free"]
        return qfe.QFEngineHandle(
            SimpleNamespace(qf_xfm_resident_vram_bytes=lambda _x, _o: qfe.QF_OK),
            ctypes.c_void_p(0x9201),
            capacity_bytes=int(22.6 * GiB),
        ), ("ck_cold",)

    cold_lazy = qfmp.QFLazyEngine(
        _cold_fac,
        estimate_cold=lambda: qfe.ColdNeed(int(22.6 * GiB), None, 3 * GiB, 3 * GiB, 0),
    )
    cold_mod = torch.nn.Module()
    cold_mod.device = cuda0
    cold_mod._qf = cold_lazy
    cold_patcher = Patcher(cold_mod, cuda0, cpu)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (cold_state["phys_free"], total_48g)),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: cold_state["torch_cache"]),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(cmm, "get_total_memory", return_value=total_48g),
        mock.patch.object(cmm, "extra_reserved_memory", return_value=400 * MB),
        mock.patch.object(cmm, "current_loaded_models", cold_loaded),
        mock.patch.object(cmm, "free_memory", return_value=[]),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                cold_state.__setitem__("phys_free", cold_state["phys_free"] + cold_state["torch_cache"]),
                cold_state.__setitem__("torch_cache", 0),
            ),
        ),
        mock.patch.object(comfy.model_patcher.ModelPatcher, "partially_load", return_value=0),
    ):
        cold_patcher.partially_load(cuda0, 0)
    check(
        clip_lm_c._loaded == 0 and cold_state["free_at_create"] == total_48g,
        f"P1-1b: Pass 1 cold partially_load evicts idle CLIP before eng.ensure() (free_at_create={cold_state['free_at_create'] >> 20} MB)",
    )

    # 2. Negative: early-return no-op when phys_free >= needed_free_bytes (zero overhead, no eviction, no soft_empty)
    fp_calls = []
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(22 * GiB, 48 * GiB)),
        mock.patch.object(cmm, "free_memory", side_effect=lambda *a, **k: fp_calls.append("free")),
        mock.patch.object(cmm, "soft_empty_cache", side_effect=lambda: fp_calls.append("soft_empty")),
    ):
        got_fp = qfe.reclaim_comfy_vram_for_stage(5 * GiB, cuda0)
    check(got_fp == 22 * GiB and fp_calls == [], "P1-2: early-return no-op when phys_free >= needed_free")

    # 3. Negative: _host_oom_reclaim_trampoline protects active executing model, blocks recursion, skips soft_empty_cache
    oom_events = {"empty_cache": 0, "reentry_depth": 0, "max_depth": 0}
    active_p = SimpleNamespace(model=SimpleNamespace(name="active_dit"), load_device=cuda0, is_clone=lambda _o: False)
    active_lm = _SimLoadedModel(active_p, cuda0, 20 * GiB, currently_used=True)

    def _recursive_oom_cb(_freed, _full):
        oom_events["reentry_depth"] += 1
        oom_events["max_depth"] = max(oom_events["max_depth"], oom_events["reentry_depth"])
        # Re-enter both OOM trampoline and stage reclaim from inside model_unload -> guard MUST block recursion
        qfe._host_oom_reclaim_trampoline(None)
        qfe.reclaim_comfy_vram_for_stage(10 * GiB, cuda0)
        oom_events["reentry_depth"] -= 1

    idle_p = SimpleNamespace(model=SimpleNamespace(name="idle_te"), load_device=cuda0, is_clone=lambda _o: False)
    idle_lm = _SimLoadedModel(idle_p, cuda0, 18 * GiB, currently_used=False, on_unload=_recursive_oom_cb)
    oom_loaded = [active_lm, idle_lm]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(1 * GiB, 48 * GiB)),
        mock.patch.object(
            torch.cuda,
            "empty_cache",
            side_effect=lambda: oom_events.__setitem__("empty_cache", oom_events["empty_cache"] + 1),
        ),
        mock.patch.object(cmm, "current_loaded_models", oom_loaded),
        mock.patch.object(cmm, "soft_empty_cache", side_effect=AssertionError("OOM trampoline must not call soft_empty_cache")),
    ):
        with qfe.active_stage_patchers(active_p):
            qfe._host_oom_reclaim_trampoline(None)
    check(
        idle_lm.full_unloads == 1
        and idle_lm not in oom_loaded
        and active_lm in oom_loaded
        and active_lm.full_unloads == 0
        and oom_events["max_depth"] == 1
        and oom_events["empty_cache"] >= 1,
        "P1-3: _host_oom_reclaim_trampoline evicts idle model, protects active executing model, blocks recursion, skips soft_empty_cache",
    )

    # 4. Boundary: 6 GB and 8 GB GPU caps never request > 97% (DiT) or > 95% (VAE) and never raise OOM
    for tier_gb in (6, 8):
        tier_b = tier_gb * GiB
        capped_dit = qfe.compute_stage_vram_target_bytes(25 * GiB, tier_b, is_vae=False)
        capped_vae = qfe.compute_stage_vram_target_bytes(25 * GiB, tier_b, is_vae=True)
        check(
            capped_dit == (tier_b * 97) // 100 and capped_vae == (tier_b * 95) // 100,
            f"P1-4a: {tier_gb}GB GPU caps DiT at 97% ({capped_dit >> 20} MB) and VAE at 95% ({capped_vae >> 20} MB)",
        )
        # Reclaim with no remaining idle models and phys_free still below cap returns cleanly (0 OOM)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", return_value=(int((tier_gb - 1.2) * GiB), tier_b)),
            mock.patch.object(cmm, "current_loaded_models", []),
            mock.patch.object(cmm, "free_memory", return_value=[]),
            mock.patch.object(cmm, "soft_empty_cache", lambda: None),
        ):
            rem = qfe.reclaim_comfy_vram_for_stage(capped_dit, cuda0)
        check(rem == int((tier_gb - 1.2) * GiB), f"P1-4b: {tier_gb}GB reclaim never raises OOM when phys_free < cap")

    # 5. Mutations: removing reclaim from _open_native_session or skipping _flush_cache after free_memory MUST fail
    st_mut_a, _, _, clip_mut_a = _run_48gb_dit_session_scenario(reclaim_fn=lambda *a, **k: 0)
    check(
        clip_mut_a._loaded > 0 and st_mut_a["free_at_begin"] == 1 * GiB,
        "P1-M1: mutation dropping reclaim_comfy_vram_for_stage leaves idle CLIP resident (killed RED)",
    )

    rec_src = textwrap.dedent(inspect.getsource(qfe.reclaim_comfy_vram_for_stage))
    anchor_flush = "        _flush_cache()\n\n        updated, _ = _cuda_mem_get_info(torch, cuda_dev)"
    assert anchor_flush in rec_src
    mut_rec_src = rec_src.replace(anchor_flush, "        updated, _ = _cuda_mem_get_info(torch, cuda_dev)", 1)
    ns_rec = {}
    exec(compile(mut_rec_src, "<mut_drop_step1_flush>", "exec"), qfe.__dict__, ns_rec)
    mut_reclaim = ns_rec["reclaim_comfy_vram_for_stage"]
    # With force_full_evict_idle_non_kept=False, dropping Step 1 _flush_cache leaves phys_free stuck at 1 GiB
    s_m2 = {"phys_free": 1 * GiB, "torch_cache": 0}
    clip_m2 = _SimLoadedModel(
        SimpleNamespace(model=SimpleNamespace(name="c"), load_device=cuda0, is_clone=lambda _o: False),
        cuda0,
        20 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: s_m2.__setitem__("torch_cache", s_m2["torch_cache"] + fb),
    )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (s_m2["phys_free"], 48 * GiB)),
        mock.patch.object(cmm, "current_loaded_models", [clip_m2]),
        mock.patch.object(cmm, "free_memory", side_effect=lambda m, d, keep_loaded=(): (clip_m2.model_unload(4 * GiB), [])[1]),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (s_m2.__setitem__("phys_free", s_m2["phys_free"] + s_m2["torch_cache"]), s_m2.__setitem__("torch_cache", 0)),
        ),
    ):
        real_got = qfe.reclaim_comfy_vram_for_stage(5 * GiB, cuda0, force_full_evict_idle_non_kept=False)
    s_m2["phys_free"], s_m2["torch_cache"], clip_m2._loaded = 1 * GiB, 0, 20 * GiB
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (s_m2["phys_free"], 48 * GiB)),
        mock.patch.object(cmm, "current_loaded_models", [clip_m2]),
        mock.patch.object(cmm, "free_memory", side_effect=lambda m, d, keep_loaded=(): (clip_m2.model_unload(4 * GiB), [])[1]),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (s_m2.__setitem__("phys_free", s_m2["phys_free"] + s_m2["torch_cache"]), s_m2.__setitem__("torch_cache", 0)),
        ),
    ):
        mut_got = mut_reclaim(5 * GiB, cuda0, force_full_evict_idle_non_kept=False)
    check(
        real_got == 5 * GiB and mut_got == 1 * GiB,
        "P1-M2: mutation dropping soft_empty_cache() after free_memory fails to free physical VRAM (killed RED)",
    )

    # 6. Zombie eviction even when phys_free >= needed (positive, negative, kept, non-zombie, force=False, mutation)
    z_state = {"phys_free": 24 * GiB, "torch_cache": 0, "free_calls": 0, "soft_empty": 0}

    def _z_soft_empty():
        z_state["soft_empty"] += 1
        z_state["phys_free"] += z_state["torch_cache"]
        z_state["torch_cache"] = 0

    zombie_p = SimpleNamespace(model=SimpleNamespace(name="zombie_te"), load_device=cuda0, is_clone=lambda _o: False)
    zombie_lm = _SimLoadedModel(
        zombie_p,
        cuda0,
        28 * GiB,
        currently_used=True,
        on_unload=lambda fb, _f: z_state.__setitem__("torch_cache", z_state["torch_cache"] + fb),
    )
    # Simulate ComfyUI partially_unload leaving 18 GiB zombie on GPU
    zombie_lm._loaded = 18 * GiB

    kept_z_p = SimpleNamespace(model=SimpleNamespace(name="kept_zombie"), load_device=cuda0, is_clone=lambda _o: False)
    kept_z_lm = _SimLoadedModel(kept_z_p, cuda0, 12 * GiB, currently_used=True)
    kept_z_lm._loaded = 6 * GiB

    full_non_z_p = SimpleNamespace(model=SimpleNamespace(name="full_non_zombie"), load_device=cuda0, is_clone=lambda _o: False)
    full_non_z_lm = _SimLoadedModel(full_non_z_p, cuda0, 10 * GiB, currently_used=False)

    z_loaded = [kept_z_lm, full_non_z_lm, zombie_lm]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (z_state["phys_free"], 48 * GiB)),
        mock.patch.object(cmm, "current_loaded_models", z_loaded),
        mock.patch.object(cmm, "free_memory", side_effect=lambda *a, **k: (z_state.__setitem__("free_calls", z_state["free_calls"] + 1), [])[1]),
        mock.patch.object(cmm, "soft_empty_cache", side_effect=_z_soft_empty),
    ):
        # 6a. Negative: force_full_evict_idle_non_kept=False skips zombie check when phys_free >= needed
        got_no_force = qfe.reclaim_comfy_vram_for_stage(
            20 * GiB, cuda0, keep_patchers=(kept_z_p,), force_full_evict_idle_non_kept=False
        )
        check(
            got_no_force == 24 * GiB and zombie_lm._loaded == 18 * GiB and z_state["soft_empty"] == 0,
            "P1-6a: force_full_evict_idle_non_kept=False does not evict zombie when phys_free >= needed",
        )

        # 6b. Positive: non-kept zombie IS cleanly evicted even when phys_free (24 GiB) >= needed (20 GiB);
        #     kept zombie & fully-loaded non-zombie stay untouched, and slow free_memory() is skipped
        got_z = qfe.reclaim_comfy_vram_for_stage(20 * GiB, cuda0, keep_patchers=(kept_z_p,))
        check(
            got_z == 42 * GiB
            and zombie_lm._loaded == 0
            and zombie_lm.full_unloads == 1
            and zombie_lm not in z_loaded
            and kept_z_lm in z_loaded
            and kept_z_lm._loaded == 6 * GiB
            and kept_z_lm.full_unloads == 0
            and full_non_z_lm in z_loaded
            and full_non_z_lm._loaded == 10 * GiB
            and full_non_z_lm.full_unloads == 0
            and z_state["free_calls"] == 0
            and z_state["soft_empty"] == 1,
            f"P1-6b: zombie evicted when phys_free >= needed, kept & non-zombie untouched (got_z={got_z >> 20} MB)",
        )

        # 6c. Negative: second call with only kept zombie + fully-loaded non-zombie returns immediately (0 flush)
        got_clean = qfe.reclaim_comfy_vram_for_stage(20 * GiB, cuda0, keep_patchers=(kept_z_p,))
        check(
            got_clean == 42 * GiB and z_state["soft_empty"] == 1 and z_state["free_calls"] == 0,
            "P1-6c: zero-zombie check with phys_free >= needed returns immediately with zero CUDA flush",
        )

    # 6d. Mutation: reverting `if phys_free >= needed and not zombies:` to `if phys_free >= needed:` leaves zombie pinned
    anchor_zombie = "    if phys_free >= needed and not zombies:\n        return phys_free"
    assert anchor_zombie in rec_src
    mut_z_src = rec_src.replace(anchor_zombie, "    if phys_free >= needed:\n        return phys_free", 1)
    ns_z = {}
    exec(compile(mut_z_src, "<mut_zombie_shortcircuit>", "exec"), qfe.__dict__, ns_z)
    mut_z_reclaim = ns_z["reclaim_comfy_vram_for_stage"]
    zm_state = {"phys_free": 24 * GiB, "torch_cache": 0}
    zm_lm = _SimLoadedModel(
        SimpleNamespace(model=SimpleNamespace(name="zombie_mut"), load_device=cuda0, is_clone=lambda _o: False),
        cuda0,
        28 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: zm_state.__setitem__("torch_cache", zm_state["torch_cache"] + fb),
    )
    zm_lm._loaded = 18 * GiB
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (zm_state["phys_free"], 48 * GiB)),
        mock.patch.object(cmm, "current_loaded_models", [zm_lm]),
        mock.patch.object(cmm, "free_memory", return_value=[]),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (zm_state.__setitem__("phys_free", zm_state["phys_free"] + zm_state["torch_cache"]), zm_state.__setitem__("torch_cache", 0)),
        ),
    ):
        mut_z_got = mut_z_reclaim(20 * GiB, cuda0)
    check(
        mut_z_got == 24 * GiB and zm_lm._loaded == 18 * GiB,
        "P1-M3: mutation restoring early return before zombie check leaves 18 GiB zombie resident (killed RED)",
    )

    # 6e. QuantFunc INT4 false-zombie guard: conservative cold_bytes > actual_res MUST NOT evict
    #     a fully-resident QF model (_qf_evicted_since_last_session=False) when phys_free >= needed,
    #     while a genuinely partially-unloaded QF model (_qf_evicted_since_last_session=True) IS evicted.
    qf_int4_inner = SimpleNamespace(_qf=object(), _qf_evicted_since_last_session=False)
    qf_int4_p = SimpleNamespace(model=qf_int4_inner, load_device=cuda0, is_clone=lambda _o: False)
    qf_int4_lm = _SimLoadedModel(qf_int4_p, cuda0, 14 * GiB, currently_used=True)
    qf_int4_lm._loaded = 12 * GiB  # conservative cold_bytes (14G) > actual resident (12G)
    qf_evicted_inner = SimpleNamespace(_qf=object(), _qf_evicted_since_last_session=True)
    qf_evicted_p = SimpleNamespace(model=qf_evicted_inner, load_device=cuda0, is_clone=lambda _o: False)
    qf_evicted_lm = _SimLoadedModel(qf_evicted_p, cuda0, 14 * GiB, currently_used=True)
    qf_evicted_lm._loaded = 8 * GiB
    check(
        not qfe._is_partially_unloaded_model(qf_int4_lm) and qfe._is_partially_unloaded_model(qf_evicted_lm),
        "P1-6e: resident QF INT4 with cold_bytes > actual_res is NOT a zombie, whereas evicted QF IS a zombie",
    )
    qf_z_state = {"phys_free": 32 * GiB, "torch_cache": 0, "soft_empty": 0}
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (qf_z_state["phys_free"], 48 * GiB)),
        mock.patch.object(cmm, "current_loaded_models", [qf_int4_lm]),
        mock.patch.object(cmm, "free_memory", return_value=[]),
        mock.patch.object(cmm, "soft_empty_cache", side_effect=lambda: qf_z_state.__setitem__("soft_empty", qf_z_state["soft_empty"] + 1)),
    ):
        got_qf_keep = qfe.reclaim_comfy_vram_for_stage(4 * GiB, cuda0)
    check(
        got_qf_keep == 32 * GiB and qf_int4_lm._loaded == 12 * GiB and qf_int4_lm.full_unloads == 0 and qf_z_state["soft_empty"] == 0,
        "P1-6f: FastVAE reclaim with 32 GiB free keeps resident QF INT4 DiT untouched (0 eviction, 0 flush)",
    )

    # 6g. Mutation (P1-M3b): verify _qf_evicted_since_last_session guard in qf_engine._is_partially_unloaded_model
    #     both directions: removing it misclassifies healthy QF INT4 as zombie; always short-circuiting skips
    #     cleanup of a genuinely evicted QF model (_qf_evicted_since_last_session=True).
    pu_pred_src = textwrap.dedent(inspect.getsource(qfe._is_partially_unloaded_model))
    evict_anchor = 'if not bool(getattr(inner, "_qf_evicted_since_last_session", False)):'
    assert evict_anchor in pu_pred_src
    ns_no_guard = dict(qfe.__dict__)
    exec(compile(pu_pred_src.replace(evict_anchor, "if False:", 1), "<mut_drop_qf_evict_guard>", "exec"), ns_no_guard)
    ns_skip_all_qf = dict(qfe.__dict__)
    exec(compile(pu_pred_src.replace(evict_anchor, "if True:", 1), "<mut_skip_evicted_qf_cleanup>", "exec"), ns_skip_all_qf)
    check(
        ns_no_guard["_is_partially_unloaded_model"](qf_int4_lm) is True
        and ns_skip_all_qf["_is_partially_unloaded_model"](qf_evicted_lm) is False,
        "P1-M3b: mutating _qf_evicted_since_last_session guard breaks healthy-keep (if False) or evicted-cleanup (if True) (killed RED)",
    )

    # 7. QFModelPatcher.partially_unload full-evict escalation for large peer requests (positive, boundary, negative, mutation)
    def _mk_dit_patcher(resident_bytes, *, busy=False):
        calls = []
        state_d = {"held": int(resident_bytes), "scratch_cleared": 0}
        eng_d = SimpleNamespace(
            capacity_bytes=int(resident_bytes),
            resident_vram_bytes=lambda: state_d["held"],
            end_session_if_open=lambda: (True, False) if busy else (False, True),
            unload_vram=lambda n: (
                calls.append(int(n)),
                (
                    (_ for _ in ()).throw(RuntimeError("busy"))
                    if busy
                    else (
                        state_d.__setitem__(
                            "held",
                            0 if int(n) == qfe.QF_UINT64_MAX else max(0, state_d["held"] - int(n)),
                        ),
                        int(resident_bytes) if int(n) == qfe.QF_UINT64_MAX else min(int(n), int(resident_bytes)),
                    )[1]
                ),
            )[1],
        )
        m_d = torch.nn.Module()
        m_d.device = cpu
        m_d._qf = eng_d
        m_d._release_scratch_buffers = lambda: state_d.__setitem__("scratch_cleared", state_d["scratch_cleared"] + 1)
        return _patcher(m_d), calls, state_d

    # 7a. Positive: 20 GiB idle DiT with 16 GiB peer request (80% >= 75%) escalates cleanly to QF_UINT64_MAX
    p_big, c_big, st_big = _mk_dit_patcher(20 * GiB)
    freed_big = p_big.partially_unload(cpu, 16 * GiB)
    check(
        freed_big == 20 * GiB and c_big == [qfe.QF_UINT64_MAX] and st_big["held"] == 0 and st_big["scratch_cleared"] == 1,
        f"P1-7a: idle 20 GiB DiT with 16 GiB request escalates to full unload (calls={c_big}, held={st_big['held']})",
    )

    # 7b. Boundary: exact 75% (15 GiB of 20 GiB) escalates; 15 GiB - 1 (<75%) delegates partial
    p_eq, c_eq, st_eq = _mk_dit_patcher(20 * GiB)
    freed_eq = p_eq.partially_unload(cpu, 15 * GiB)
    p_lo, c_lo, st_lo = _mk_dit_patcher(20 * GiB)
    freed_lo = p_lo.partially_unload(cpu, 15 * GiB - 1)
    check(
        freed_eq == 20 * GiB and c_eq == [qfe.QF_UINT64_MAX] and st_eq["held"] == 0
        and freed_lo == 15 * GiB - 1 and c_lo == [15 * GiB - 1] and st_lo["held"] == 5 * GiB + 1 and st_lo["scratch_cleared"] == 0,
        "P1-7b: partially_unload boundary: >=75% full-unloads, <75% delegates partial delta",
    )

    # 7c. Negative: busy session, self-trim partially_load(-delta) / surgical_partial=True, and tiny models (<64 MiB) never escalate
    p_busy, c_busy, st_busy = _mk_dit_patcher(20 * GiB, busy=True)
    freed_b = p_busy.partially_unload(cpu, 16 * GiB)
    p_trim, c_trim, st_trim = _mk_dit_patcher(20 * GiB)
    p_trim.partially_load(cpu, -16 * GiB)
    p_surg, c_surg, st_surg = _mk_dit_patcher(20 * GiB)
    freed_s = p_surg.partially_unload(cpu, 16 * GiB, surgical_partial=True)
    p_tiny, c_tiny, st_tiny = _mk_dit_patcher(4096)
    freed_t = p_tiny.partially_unload(cpu, 2048)
    check(
        freed_b == 0 and c_busy == [16 * GiB] and st_busy["held"] == 20 * GiB
        and c_trim == [16 * GiB] and st_trim["held"] == 4 * GiB
        and freed_s == 16 * GiB and c_surg == [16 * GiB] and st_surg["held"] == 4 * GiB
        and freed_t == 2048 and c_tiny == [2048] and st_tiny["held"] == 2048,
        "P1-7c: busy session, self-trim partially_load(-delta), surgical_partial=True, and tiny models (<64 MiB) do not escalate partially_unload",
    )

    # 7d. Mutation: disabling should_escalate_partial_unload_to_full leaves 4 GiB DiT fragmented on GPU
    pu_src = textwrap.dedent(inspect.getsource(qfmp.QFModelPatcher.partially_unload))
    pu_anchor = "unload_target = qfe.QF_UINT64_MAX"
    assert pu_anchor in pu_src
    mut_pu_src = pu_src.replace(pu_anchor, "pass", 1).replace("super().partially_unload(", "super(_QFMPBase, self).partially_unload(")
    ns_pu = dict(qfmp.__dict__)
    ns_pu["_QFMPBase"] = qfmp.QFModelPatcher
    exec(compile(mut_pu_src, "<mut_no_full_evict_escalation>", "exec"), ns_pu)
    p_m7, c_m7, st_m7 = _mk_dit_patcher(20 * GiB)
    freed_m7 = ns_pu["partially_unload"](p_m7, cpu, 16 * GiB)
    check(
        freed_m7 == 16 * GiB and c_m7 == [16 * GiB] and st_m7["held"] == 4 * GiB,
        "P1-M4: mutation disabling partial-unload escalation leaves 4 GiB DiT fragmented on GPU (killed RED)",
    )

    # 8. Zero-thrashing eviction order in reclaim_comfy_vram_for_stage: direct full-evict BEFORE free_memory()
    class _PinTrackingLoadedModel(_SimLoadedModel):
        def __init__(self, patcher, dev, size_bytes, *, currently_used=False, on_unload=None, pin_count=16):
            super().__init__(patcher, dev, size_bytes, currently_used=currently_used, on_unload=on_unload)
            self._pin_count = pin_count
            self.pinned = 0
            self.pin_calls = 0
            self.unpin_calls = 0

        def model_unload(self, memory_to_free=None, unpatch_weights=True):
            if memory_to_free is not None and memory_to_free < self._loaded:
                # Simulates ComfyUI partially_unload -> pin_weight_to_device() host-registration churn
                self.pin_calls += self._pin_count
                self.pinned += self._pin_count
                return super().model_unload(memory_to_free, unpatch_weights=unpatch_weights)
            # Full detach unpins whatever was previously pinned (0 when never partially unloaded)
            if self.pinned > 0:
                self.unpin_calls += self.pinned
                self.pinned = 0
            return super().model_unload(None, unpatch_weights=unpatch_weights)

    def _run_pin_storm_reclaim(fn):
        st = {"phys_free": int(3.4 * GiB), "torch_cache": 0, "free_mem_calls": 0, "soft_empty": 0}
        dit_keep_p = SimpleNamespace(model=SimpleNamespace(name="keep_dit"), load_device=cuda0, is_clone=lambda _o: False)
        dit_keep_lm = _PinTrackingLoadedModel(dit_keep_p, cuda0, 12 * GiB, currently_used=True)
        clip_p = SimpleNamespace(model=SimpleNamespace(name="big_te"), load_device=cuda0, is_clone=lambda _o: False)
        clip_lm = _PinTrackingLoadedModel(
            clip_p,
            cuda0,
            28 * GiB,
            currently_used=True,
            on_unload=lambda fb, _full: st.__setitem__("torch_cache", st["torch_cache"] + fb),
        )
        lms = [dit_keep_lm, clip_lm]

        def _partial_free_memory(mem_req, dev, keep_loaded=()):
            st["free_mem_calls"] += 1
            for lm in list(lms):
                if lm in keep_loaded:
                    continue
                delta = min(int(10 * GiB), max(0, int(mem_req) - st["phys_free"]))
                if delta > 0:
                    lm.model_unload(delta)
            return []

        def _soft_empty():
            st["soft_empty"] += 1
            st["phys_free"] += st["torch_cache"]
            st["torch_cache"] = 0

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st["phys_free"], 48 * GiB)),
            mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: st["torch_cache"]),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(cmm, "current_loaded_models", lms),
            mock.patch.object(cmm, "free_memory", side_effect=_partial_free_memory),
            mock.patch.object(cmm, "soft_empty_cache", side_effect=_soft_empty),
        ):
            got_free = fn(28 * GiB, cuda0, keep_patchers=(dit_keep_p,), force_full_evict_idle_non_kept=True)
        return got_free, st, lms, dit_keep_lm, clip_lm

    # 8a. Positive: force_full_evict_idle_non_kept=True directly full-unloads idle TE with 0 pin/unpin & 0 free_memory
    got8a, st8a, lms8a, dit8a, clip8a = _run_pin_storm_reclaim(qfe.reclaim_comfy_vram_for_stage)
    check(
        got8a == int(3.4 * GiB) + 28 * GiB
        and clip8a.full_unloads == 1
        and clip8a.partial_unloads == 0
        and clip8a.pin_calls == 0
        and clip8a.unpin_calls == 0
        and st8a["free_mem_calls"] == 0
        and st8a["soft_empty"] == 1
        and clip8a not in lms8a
        and dit8a in lms8a
        and dit8a.full_unloads == 0
        and dit8a.partial_unloads == 0,
        f"P1-8a: direct full-evict skips free_memory/partial_unload (pin={clip8a.pin_calls}, unpin={clip8a.unpin_calls}, free_calls={st8a['free_mem_calls']})",
    )

    # 8b. Positive: cache-only flush satisfies needed without evicting a small co-resident model
    st8b = {"phys_free": 21 * GiB, "torch_cache": 20 * GiB, "free_mem_calls": 0, "soft_empty": 0}
    small_p = SimpleNamespace(model=SimpleNamespace(name="small_te"), load_device=cuda0, is_clone=lambda _o: False)
    small_lm = _PinTrackingLoadedModel(small_p, cuda0, 4 * GiB, currently_used=False)
    lms8b = [small_lm]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st8b["phys_free"], 48 * GiB)),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: 4 * GiB + st8b["torch_cache"]),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=4 * GiB),
        mock.patch.object(cmm, "current_loaded_models", lms8b),
        mock.patch.object(cmm, "free_memory", side_effect=lambda *a, **k: (st8b.__setitem__("free_mem_calls", st8b["free_mem_calls"] + 1), [])[1]),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                st8b.__setitem__("soft_empty", st8b["soft_empty"] + 1),
                st8b.__setitem__("phys_free", st8b["phys_free"] + st8b["torch_cache"]),
                st8b.__setitem__("torch_cache", 0),
            ),
        ),
    ):
        got8b = qfe.reclaim_comfy_vram_for_stage(25 * GiB, cuda0)
    check(
        got8b == 41 * GiB
        and small_lm in lms8b
        and small_lm.full_unloads == 0
        and small_lm.pin_calls == 0
        and st8b["free_mem_calls"] == 0
        and st8b["soft_empty"] == 1,
        "P1-8b: cache-only flush satisfies needed and preserves small co-resident model with 0 eviction",
    )

    # 8c. Positive: fallback to cmm.free_memory() triggers ONLY when direct full-evict still leaves phys_free < needed
    st8c = {"phys_free": 2 * GiB, "torch_cache": 0, "free_mem_calls": 0, "kept_passed": None}
    kept8c_p = SimpleNamespace(model=SimpleNamespace(name="kept_8c"), load_device=cuda0, is_clone=lambda _o: False)
    kept8c_lm = _PinTrackingLoadedModel(kept8c_p, cuda0, 20 * GiB, currently_used=True)
    idle8c_p = SimpleNamespace(model=SimpleNamespace(name="idle_8c"), load_device=cuda0, is_clone=lambda _o: False)
    idle8c_lm = _PinTrackingLoadedModel(
        idle8c_p,
        cuda0,
        8 * GiB,
        currently_used=False,
        on_unload=lambda fb, _full: st8c.__setitem__("torch_cache", st8c["torch_cache"] + fb),
    )
    lms8c = [kept8c_lm, idle8c_lm]

    def _fallback_free(mem_req, dev, keep_loaded=()):
        st8c["free_mem_calls"] += 1
        st8c["kept_passed"] = list(keep_loaded)
        return []

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st8c["phys_free"], 48 * GiB)),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: st8c["torch_cache"]),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(cmm, "current_loaded_models", lms8c),
        mock.patch.object(cmm, "free_memory", side_effect=_fallback_free),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                st8c.__setitem__("phys_free", st8c["phys_free"] + st8c["torch_cache"]),
                st8c.__setitem__("torch_cache", 0),
            ),
        ),
    ):
        got8c = qfe.reclaim_comfy_vram_for_stage(16 * GiB, cuda0, keep_patchers=(kept8c_p,))
    check(
        got8c == 10 * GiB
        and idle8c_lm.full_unloads == 1
        and idle8c_lm.partial_unloads == 0
        and st8c["free_mem_calls"] == 1
        and st8c["kept_passed"] == [kept8c_lm]
        and kept8c_lm in lms8c
        and kept8c_lm.full_unloads == 0,
        "P1-8c: fallback to free_memory() runs only when direct full-evict is still short, protecting kept models",
    )

    # 8d. Negative: force_full_evict_idle_non_kept=False bypasses direct full-evict and delegates to cmm.free_memory()
    st8d = {"phys_free": 2 * GiB, "torch_cache": 0, "free_mem_calls": 0}
    idle8d_p = SimpleNamespace(model=SimpleNamespace(name="idle_8d"), load_device=cuda0, is_clone=lambda _o: False)
    idle8d_lm = _PinTrackingLoadedModel(idle8d_p, cuda0, 20 * GiB, currently_used=False)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st8d["phys_free"], 48 * GiB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(cmm, "current_loaded_models", [idle8d_lm]),
        mock.patch.object(cmm, "free_memory", side_effect=lambda *a, **k: (st8d.__setitem__("free_mem_calls", st8d["free_mem_calls"] + 1), [])[1]),
        mock.patch.object(cmm, "soft_empty_cache", lambda: None),
    ):
        qfe.reclaim_comfy_vram_for_stage(10 * GiB, cuda0, force_full_evict_idle_non_kept=False)
    check(
        idle8d_lm.full_unloads == 0 and st8d["free_mem_calls"] == 1,
        "P1-8d: force_full_evict_idle_non_kept=False skips direct full-evict and calls cmm.free_memory()",
    )

    # 8e. Mutation (P1-M5): swapping Step 1 & Step 2 back (free_memory BEFORE direct full-evict) reproduces pin/unpin storm (killed RED)
    step1_hdr = "        # Step 1 (when force_full_evict_idle_non_kept):"
    step2_hdr = "        keep_lms = ("
    tail_ret = "        return phys_free"
    assert step1_hdr in rec_src and step2_hdr in rec_src
    idx_s1 = rec_src.index(step1_hdr)
    idx_s2 = rec_src.index(step2_hdr)
    idx_end = rec_src.rindex(tail_ret)
    assert idx_s1 < idx_s2 < idx_end
    step1_block = rec_src[idx_s1:idx_s2].replace("            if phys_free >= needed:\n                return phys_free\n", "")
    step2_block = rec_src[idx_s2:idx_end]
    mut_swap_src = rec_src[:idx_s1] + step2_block + step1_block + rec_src[idx_end:]
    ns_swap = {}
    exec(compile(mut_swap_src, "<mut_swap_free_before_full_evict>", "exec"), qfe.__dict__, ns_swap)
    _, st_m5, _, _, clip_m5 = _run_pin_storm_reclaim(ns_swap["reclaim_comfy_vram_for_stage"])
    check(
        st_m5["free_mem_calls"] == 1
        and clip_m5.partial_unloads == 1
        and clip_m5.pin_calls > 0
        and clip_m5.unpin_calls == clip_m5.pin_calls,
        f"P1-M5: mutation reverting free_memory() before full-evict triggers pin/unpin storm "
        f"(free_calls={st_m5['free_mem_calls']}, pin={clip_m5.pin_calls}, unpin={clip_m5.unpin_calls}) (killed RED)",
    )

    # 9. Official WrappersMP.PREPARE_SAMPLING preemptive eviction on QFModelPatcher (positive, clone, degrade, negative, mutation)
    import comfy.patcher_extension as pe
    import comfy.sampler_helpers as sh

    def _run_prepare_sampling_flow(*, strip_wrapper=False, hot=False):
        events = []
        st = {"phys_free": int(3.4 * GiB), "torch_cache": 0, "free_mem_calls": 0, "ensure_calls": 0}
        dit_bytes = int(22.6 * GiB)
        clip_bytes = 28 * GiB

        class _PrepModel(Mixin, torch.nn.Module):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.device = cuda0
                self.model_config = SimpleNamespace()

            def model_dtype(self):
                return torch.bfloat16

            def extra_conds_shapes(self, **kw):
                return {}

            def memory_required(self, input_shape, cond_shapes=None, **_kw):
                return 4 * GiB

        prep_m = _PrepModel()
        if hot:
            prep_m._qf = SimpleNamespace(
                capacity_bytes=dit_bytes,
                vram_budget_bytes=0,
                resident_vram_bytes=lambda: dit_bytes,
                vram_need_bytes=lambda _shape: 4 * GiB,
                cold_vram_need_bytes=lambda: qfe.ColdNeed(dit_bytes, None, 3 * GiB, 2 * GiB, 0),
                end_session_if_open=lambda: (False, True),
                unload_vram=lambda _n: 0,
            )
        else:
            def _cold_fac_p():
                st["ensure_calls"] += 1
                return SimpleNamespace(resident_vram_bytes=lambda: dit_bytes, capacity_bytes=dit_bytes), ("ck_p",)

            prep_m._qf = qfmp.QFLazyEngine(
                _cold_fac_p,
                estimate_cold=lambda: qfe.ColdNeed(dit_bytes, None, 3 * GiB, 3 * GiB, 0),
            )
        dit_p = Patcher(prep_m, cuda0, cpu)
        if strip_wrapper and hasattr(pe.WrappersMP, "PREPARE_SAMPLING"):
            dit_p.remove_wrappers_with_key(pe.WrappersMP.PREPARE_SAMPLING, qfmp._PREPARE_SAMPLING_WRAPPER_KEY)

        cnet_m = torch.nn.Module()
        cnet_m.device = cuda0
        cnet_p = comfy.model_patcher.ModelPatcher(cnet_m, cuda0, cpu)
        cnet_lm = _PinTrackingLoadedModel(cnet_p, cuda0, 2 * GiB, currently_used=True)

        clip_p = SimpleNamespace(model=SimpleNamespace(name="idle_clip_prep"), load_device=cuda0, is_clone=lambda _o: False)

        def _on_clip_unload(fb, is_full):
            events.append("clip_full_unload" if is_full else "clip_partial_unload")
            st["torch_cache"] += fb

        clip_lm = _PinTrackingLoadedModel(clip_p, cuda0, clip_bytes, currently_used=True, on_unload=_on_clip_unload)
        lms = [cnet_lm, clip_lm]

        def _sim_soft_empty():
            st["phys_free"] += st["torch_cache"]
            st["torch_cache"] = 0

        def _sim_load_models_gpu(models, memory_required=0, minimum_memory_required=None, force_full_load=False):
            events.append(("load_models_gpu", st["phys_free"]))
            # Mirrors comfy.model_management.load_models_gpu calling free_memory() when phys_free < needed
            needed_total = sum(
                max(0, m.model_size() - (m.loaded_size() if m.current_loaded_device() == cuda0 else 0))
                for m in models
                if getattr(m, "load_device", None) == cuda0
            )
            target = int(needed_total * 1.1) + int(memory_required)
            if st["phys_free"] < target:
                st["free_mem_calls"] += 1
                for lm in list(lms):
                    if any(lm.model is m for m in models):
                        continue
                    delta = min(int(10 * GiB), target - st["phys_free"])
                    if delta > 0:
                        lm.model_unload(delta)

        model_options = {"transformer_options": {}}
        conds = {"positive": []}
        sh.prepare_model_patcher(dit_p, conds, model_options)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st["phys_free"], 48 * GiB)),
            mock.patch.object(torch.cuda, "memory_reserved", side_effect=lambda _d=None: st["torch_cache"]),
            mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
            mock.patch.object(cmm, "get_total_memory", return_value=48 * GiB),
            mock.patch.object(cmm, "minimum_inference_memory", return_value=1 * GiB),
            mock.patch.object(cmm, "extra_reserved_memory", return_value=400 * MB),
            mock.patch.object(cmm, "vram_state", cmm.VRAMState.NORMAL_VRAM),
            mock.patch.object(cmm, "current_loaded_models", lms),
            mock.patch.object(cmm, "soft_empty_cache", side_effect=_sim_soft_empty),
            mock.patch.object(cmm, "load_models_gpu", side_effect=_sim_load_models_gpu),
            mock.patch.object(sh, "get_additional_models", return_value=([cnet_p], 0)),
        ):
            real_m, _, add_ms = sh.prepare_sampling(
                dit_p, [1, 16, 4, 32, 32], conds, model_options=model_options
            )
        return events, st, lms, clip_lm, cnet_lm, real_m, prep_m, add_ms

    # 9a. Positive: cold & hot QFModelPatcher PREPARE_SAMPLING wrapper full-evicts CLIP BEFORE load_models_gpu, keeps additional models, never creates lazy engine
    for label_p9, is_hot in (("cold", False), ("hot", True)):
        ev9, st9, lms9, clip9, cnet9, real9, prep9, add9 = _run_prepare_sampling_flow(hot=is_hot)
        load_idx = next(i for i, e in enumerate(ev9) if isinstance(e, tuple) and e[0] == "load_models_gpu")
        evict_idx = ev9.index("clip_full_unload")
        check(
            evict_idx < load_idx
            and clip9.full_unloads == 1
            and clip9.partial_unloads == 0
            and clip9.pin_calls == 0
            and st9["free_mem_calls"] == 0
            and st9["ensure_calls"] == 0
            and clip9 not in lms9
            and cnet9 in lms9
            and cnet9.full_unloads == 0
            and real9 is prep9
            and add9 == [cnet9.model],
            f"P1-9a ({label_p9}): WrappersMP.PREPARE_SAMPLING full-evicts CLIP before load_models_gpu with 0 pin/unpin, keeps additional models, 0 lazy create",
        )

    # 9b. Positive: clone() preserves PREPARE_SAMPLING wrapper with exact count=1 (no duplicate stacking, normalizes dup/missing)
    m9b = torch.nn.Module()
    m9b.device = cuda0
    p9_0 = Patcher(m9b, cuda0, cpu)
    p9_1 = p9_0.clone()
    p9_2 = p9_1.clone()
    wkey = pe.WrappersMP.PREPARE_SAMPLING
    # Force duplicate on p9_2 -> clone must normalize back to 1
    p9_2.add_wrapper_with_key(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY, Patcher._prepare_sampling_evict)
    p9_3 = p9_2.clone()
    p9_3_after_dedup = len(p9_3.get_wrappers(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY))
    # Remove on p9_3 -> clone must restore to 1
    p9_3.remove_wrappers_with_key(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY)
    p9_4 = p9_3.clone()
    # Running prepare_sampling on a cloned patcher invokes _reclaim_before_prepare_sampling exactly once
    clone_opts = {"transformer_options": {}}
    sh.prepare_model_patcher(p9_1, {}, clone_opts)
    clone_reclaim_spy = mock.MagicMock(return_value=0)
    with (
        mock.patch.object(p9_1, "_reclaim_before_prepare_sampling", clone_reclaim_spy),
        mock.patch.object(sh, "_prepare_sampling", return_value=(m9b, {}, [])),
    ):
        sh.prepare_sampling(p9_1, [1, 4, 8, 8], {}, model_options=clone_opts)
    check(
        len(p9_0.get_wrappers(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY)) == 1
        and len(p9_1.get_wrappers(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY)) == 1
        and p9_3_after_dedup == 1
        and len(p9_4.get_wrappers(wkey, qfmp._PREPARE_SAMPLING_WRAPPER_KEY)) == 1
        and clone_reclaim_spy.call_count == 1,
        "P1-9b: QFModelPatcher.clone() preserves exactly one PREPARE_SAMPLING wrapper (no stacking, normalizes dup/missing, fires once)",
    )

    # 9c. Negative: older ComfyUI without WrappersMP.PREPARE_SAMPLING degrades gracefully on init and clone
    old_wrappers_mp = SimpleNamespace(OUTER_SAMPLE=pe.WrappersMP.OUTER_SAMPLE)
    with mock.patch.object(pe, "WrappersMP", old_wrappers_mp):
        m9c = torch.nn.Module()
        m9c.device = cuda0
        p9c = Patcher(m9c, cuda0, cpu)
        p9c_clone = p9c.clone()
    check(
        isinstance(p9c_clone, Patcher) and "prepare_sampling" not in p9c.wrappers and "prepare_sampling" not in p9c_clone.wrappers,
        "P1-9c: graceful degradation when WrappersMP.PREPARE_SAMPLING is absent",
    )

    # 9d. Negative: CPU patcher, VRAMState.DISABLED, and non-QF ModelPatcher never invoke stage reclaim
    reclaim_spy = mock.MagicMock(return_value=0)
    with mock.patch.object(qfe, "reclaim_comfy_vram_for_stage", reclaim_spy):
        m_cpu = torch.nn.Module()
        m_cpu.device = cpu
        p_cpu = Patcher(m_cpu, cpu, cpu)
        p_cpu._reclaim_before_prepare_sampling()
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(cmm, "vram_state", cmm.VRAMState.DISABLED),
        ):
            p9_0._reclaim_before_prepare_sampling()
        plain_mp = comfy.model_patcher.ModelPatcher(m_cpu, cuda0, cpu)
        fwd_res = Patcher._prepare_sampling_evict(lambda *a, **k: ("ok", a, k), plain_mp, [1, 4, 8, 8], {})
    check(
        reclaim_spy.call_count == 0 and fwd_res[0] == "ok",
        "P1-9d: CPU patcher, VRAMState.DISABLED, and non-QF ModelPatcher are strict no-ops in PREPARE_SAMPLING wrapper",
    )

    # 9e. Mutation (P1-M6): stripping PREPARE_SAMPLING wrapper lets load_models_gpu hit partial_unload pin storm (killed RED)
    ev_m6, st_m6, _, clip_m6, _, _, _, _ = _run_prepare_sampling_flow(strip_wrapper=True, hot=False)
    check(
        st_m6["free_mem_calls"] == 1
        and clip_m6.partial_unloads == 1
        and clip_m6.pin_calls > 0
        and "clip_partial_unload" in ev_m6,
        f"P1-M6: mutation removing PREPARE_SAMPLING wrapper lets load_models_gpu trigger partial_unload pin storm "
        f"(free_calls={st_m6['free_mem_calls']}, pin={clip_m6.pin_calls}) (killed RED)",
    )

    # 10. AIMDO dynamic / QuantFunc fast direct-evict vs legacy non-AIMDO third-party ModelPatcher protection
    import comfy.memory_management as cmem  # noqa: PLC0415

    # 10a. Positive: AIMDO dynamic patcher (vbar, is_dynamic(), dynamic_vbars, aimdo_enabled+ModelPatcherDynamic)
    #      and QuantFunc patcher (_qf_is_quantfunc / _qf_release_vram) both classify as instant direct-evict.
    aimdo_vbar_p = SimpleNamespace(
        model=SimpleNamespace(name="clip_vbar", vbar=object()), load_device=cuda0, is_clone=lambda _o: False
    )
    aimdo_dyn_p = SimpleNamespace(
        model=SimpleNamespace(name="clip_dyn"),
        load_device=cuda0,
        is_dynamic=lambda: True,
        is_clone=lambda _o: False,
    )
    aimdo_vbars_p = SimpleNamespace(
        model=SimpleNamespace(name="clip_vbars", dynamic_vbars={cuda0: object()}),
        load_device=cuda0,
        is_clone=lambda _o: False,
    )

    class _FakeModelPatcherDynamic:
        def __init__(self, inner_model, dev):
            self.model = inner_model
            self.load_device = dev

        def is_clone(self, _other):
            return False

    aimdo_cls_p = _FakeModelPatcherDynamic(SimpleNamespace(name="clip_cls_dyn"), cuda0)
    qf_flag_p = SimpleNamespace(
        model=SimpleNamespace(name="qf_flag"),
        _qf_is_quantfunc=True,
        load_device=cuda0,
        is_clone=lambda _o: False,
    )
    qf_hook_p = SimpleNamespace(
        model=SimpleNamespace(name="qf_hook", _qf_release_vram=lambda: None),
        load_device=cuda0,
        is_clone=lambda _o: False,
    )
    legacy_clip_p = SimpleNamespace(
        model=SimpleNamespace(name="legacy_clip"), load_device=cuda0, is_clone=lambda _o: False
    )

    with mock.patch.object(comfy.model_patcher, "ModelPatcherDynamic", _FakeModelPatcherDynamic, create=True):
        with mock.patch.object(cmem, "aimdo_enabled", False, create=True):
            cls_off = qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=aimdo_cls_p))
        with mock.patch.object(cmem, "aimdo_enabled", True, create=True):
            cls_on = qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=aimdo_cls_p))

    check(
        qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=aimdo_vbar_p)) == "aimdo_dynamic"
        and qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=aimdo_dyn_p)) == "aimdo_dynamic"
        and qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=aimdo_vbars_p)) == "aimdo_dynamic"
        and cls_off == "legacy"
        and cls_on == "aimdo_dynamic"
        and qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=qf_flag_p)) == "quantfunc"
        and qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=qf_hook_p)) == "quantfunc"
        and qfe._classify_loaded_model_evict_kind(SimpleNamespace(model=legacy_clip_p)) == "legacy",
        "P1-10a: evict-kind classifier distinguishes AIMDO dynamic, QuantFunc, and legacy non-AIMDO patchers",
    )

    # 10b. Negative: Legacy non-AIMDO third-party ModelPatcher skips gratuitous pageable DtoH when needed==0
    #      or when free VRAM is ample (mem_get_info or cmm.get_free_memory >= needed), even if aimdo_enabled is missing
    st10b = {"phys_free": 12 * GiB, "torch_cache": 0, "free_mem_calls": 0}
    leg_10b_lm = _PinTrackingLoadedModel(
        legacy_clip_p,
        cuda0,
        27 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: st10b.__setitem__("torch_cache", st10b["torch_cache"] + fb),
    )
    lms10b = [leg_10b_lm]
    no_aimdo_cmem = SimpleNamespace()
    with (
        mock.patch.dict(sys.modules, {"comfy.memory_management": no_aimdo_cmem}),
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st10b["phys_free"], 48 * GiB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(cmm, "current_loaded_models", lms10b),
        mock.patch.object(cmm, "get_free_memory", return_value=24 * GiB, create=True),
        mock.patch.object(
            cmm,
            "free_memory",
            side_effect=lambda *a, **k: (st10b.__setitem__("free_mem_calls", st10b["free_mem_calls"] + 1), [])[1],
        ),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                st10b.__setitem__("phys_free", st10b["phys_free"] + st10b["torch_cache"]),
                st10b.__setitem__("torch_cache", 0),
            ),
        ),
    ):
        got_zero = qfe.reclaim_comfy_vram_for_stage(0, cuda0)
        got_cmm_ample = qfe.reclaim_comfy_vram_for_stage(20 * GiB, cuda0)
    check(
        got_zero == 0
        and got_cmm_ample == 24 * GiB
        and leg_10b_lm.full_unloads == 0
        and leg_10b_lm in lms10b
        and st10b["free_mem_calls"] == 0,
        "P1-10b: legacy non-AIMDO patcher skips pageable DtoH when needed==0 or cmm.get_free_memory >= needed (even without aimdo_enabled)",
    )

    # 10c. Positive: Co-resident [older AIMDO dynamic, older QuantFunc, newer legacy clip] evicts fast AIMDO/QF
    #      BEFORE newer legacy patcher (even though -pos alone would pick newer legacy first), sparing legacy 27 GiB DtoH
    st10c = {"phys_free": 4 * GiB, "torch_cache": 0, "free_mem_calls": 0}
    leg_first_lm = _PinTrackingLoadedModel(
        legacy_clip_p,
        cuda0,
        27 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: st10c.__setitem__("torch_cache", st10c["torch_cache"] + fb),
    )
    aimdo_newer_lm = _PinTrackingLoadedModel(
        aimdo_vbar_p,
        cuda0,
        8 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: st10c.__setitem__("torch_cache", st10c["torch_cache"] + fb),
    )
    qf_newer_lm = _PinTrackingLoadedModel(
        qf_hook_p,
        cuda0,
        6 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: st10c.__setitem__("torch_cache", st10c["torch_cache"] + fb),
    )
    lms10c = [aimdo_newer_lm, qf_newer_lm, leg_first_lm]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=lambda _d=None: (st10c["phys_free"], 48 * GiB)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0),
        mock.patch.object(torch.cuda, "memory_allocated", return_value=0),
        mock.patch.object(cmm, "current_loaded_models", lms10c),
        mock.patch.object(cmm, "get_free_memory", side_effect=lambda _d=None: st10c["phys_free"], create=True),
        mock.patch.object(
            cmm,
            "free_memory",
            side_effect=lambda *a, **k: (st10c.__setitem__("free_mem_calls", st10c["free_mem_calls"] + 1), [])[1],
        ),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                st10c.__setitem__("phys_free", st10c["phys_free"] + st10c["torch_cache"]),
                st10c.__setitem__("torch_cache", 0),
            ),
        ),
    ):
        got10c = qfe.reclaim_comfy_vram_for_stage(16 * GiB, cuda0)
    check(
        got10c == 18 * GiB
        and aimdo_newer_lm.full_unloads == 1
        and qf_newer_lm.full_unloads == 1
        and leg_first_lm.full_unloads == 0
        and leg_first_lm in lms10c
        and st10c["free_mem_calls"] == 0,
        "P1-10c: AIMDO dynamic & QuantFunc idle models direct full-evict BEFORE newer legacy patcher, sparing legacy 27 GiB DtoH",
    )

    # 10d. Positive: legacy non-AIMDO patcher IS full-evicted when VRAM is genuinely insufficient (and handles missing mem_get_info)
    st10d = {"phys_free": 4 * GiB, "torch_cache": 0, "free_mem_calls": 0}
    leg_10d_lm = _PinTrackingLoadedModel(
        legacy_clip_p,
        cuda0,
        27 * GiB,
        currently_used=False,
        on_unload=lambda fb, _f: st10d.__setitem__("torch_cache", st10d["torch_cache"] + fb),
    )
    lms10d = [leg_10d_lm]
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError("no mem_get_info")),
        mock.patch.object(torch.cuda, "memory_reserved", side_effect=RuntimeError("no reserved")),
        mock.patch.object(torch.cuda, "memory_allocated", side_effect=RuntimeError("no allocated")),
        mock.patch.object(cmm, "current_loaded_models", lms10d),
        mock.patch.object(cmm, "get_free_memory", side_effect=lambda _d=None: st10d["phys_free"], create=True),
        mock.patch.object(
            cmm,
            "free_memory",
            side_effect=lambda *a, **k: (st10d.__setitem__("free_mem_calls", st10d["free_mem_calls"] + 1), [])[1],
        ),
        mock.patch.object(
            cmm,
            "soft_empty_cache",
            side_effect=lambda: (
                st10d.__setitem__("phys_free", st10d["phys_free"] + st10d["torch_cache"]),
                st10d.__setitem__("torch_cache", 0),
            ),
        ),
    ):
        got10d = qfe.reclaim_comfy_vram_for_stage(24 * GiB, cuda0)
    check(
        got10d == 31 * GiB and leg_10d_lm.full_unloads == 1 and leg_10d_lm not in lms10d and st10d["free_mem_calls"] == 0,
        "P1-10d: legacy non-AIMDO patcher full-evicts cleanly when VRAM < needed (even with cmm.get_free_memory fallback)",
    )

    # 10e. Mutation (P1-M7): reverting legacy priority rank in _idle_eviction_candidates evicts 27 GiB legacy BEFORE AIMDO
    cand_src = textwrap.dedent(inspect.getsource(qfe._idle_eviction_candidates))
    anchor_rank = 'legacy_rank = 1 if _classify_loaded_model_evict_kind(lm, cmm) == "legacy" else 0'
    assert anchor_rank in cand_src
    mut_cand_src = cand_src.replace(anchor_rank, "legacy_rank = 0", 1)
    ns_cand = {}
    exec(compile(mut_cand_src, "<mut_drop_legacy_rank>", "exec"), qfe.__dict__, ns_cand)
    m7_leg = _PinTrackingLoadedModel(legacy_clip_p, cuda0, 27 * GiB, currently_used=False)
    m7_aimdo = _PinTrackingLoadedModel(aimdo_vbar_p, cuda0, 8 * GiB, currently_used=False)
    real_ordered = qfe._idle_eviction_candidates([m7_aimdo, m7_leg], cuda0, ())
    mut_ordered = ns_cand["_idle_eviction_candidates"]([m7_aimdo, m7_leg], cuda0, ())
    check(
        real_ordered[0] is m7_aimdo and mut_ordered[0] is m7_leg,
        "P1-M7: mutation dropping legacy priority rank puts slow 27 GiB legacy patcher ahead of AIMDO dynamic (killed RED)",
    )


test_pillar1_cross_stage_vram_eviction_and_mutations()

print("VRAM_LEDGER: %s (%d failing checks)" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(0 if fails == 0 else 1)
