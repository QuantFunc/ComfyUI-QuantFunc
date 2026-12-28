"""L1 internal facade assembling all L0/L1 `qf_engine` owners with zero upward imports."""
from __future__ import annotations

from .. import _facade as _qf_fac
from ..capi import bindings as _cb
from ..capi import constants as _capi_const
from ..capi import runtime_state as _rs
from ..capi import structs as _cs
from ..capi import version_probe as _vp
from ..installer import atomic_store as _as
from ..installer import dll_loader as _dl
from ..installer import manifest_updater as _mu
from ..installer import pe_elf_verify as _pe
from ..introspection import engine_query as _eq
from ..introspection import telemetry as _vt
from . import allowlists as _al
from . import auth_ui as _au
from . import handle as _hd
from . import cuda_warmup as _cw
from . import refine_wire as _rw

_ENGINE_OWNERS = (
    _capi_const,
    _rs,
    _cs,
    _vp,
    _cb,
    _as,
    _pe,
    _mu,
    _dl,
    _eq,
    _al,
    _rw,
    _au,
    _hd,
    _cw,
)

_EXPLICIT_ROUTES = {
    "_LIB": _rs,
    "_LIB_PATH": _rs,
    "_LIB_LOCK": _rs,
    "_ENGINE_DEVICE": _rs,
    "_LOG_LEVEL": _rs,
    "_FINGERPRINT_PENDING": _rs,
    "has_introspection_capi": _hd,
    "probe_checkpoint_capabilities_json": _hd,
    "query_model_runtime_policy_json": _hd,
    "bind_optional_vram_telemetry": _vt,
    "has_vram_telemetry_capi": _vt,
    "call_vram_telemetry_json": _vt,
    "get_vram_telemetry": _vt,
    "format_vram_telemetry_summary": _vt,
    "register_telemetry_route": _vt,
    "record_last_unload_telemetry": _vt,
    "get_last_unload_telemetry": _vt,
    "live_xfm_handles_readonly": _hd,
    "live_vae_handles_readonly": _hd,
    "pe_pair_id": _pe,
    "_pe_imports": _pe,
    "_discover_windows_kernel_dlls": _pe,
    "_register_windows_dll_dirs": _pe,
    "_install_lock": _mu,
    "ctypes": _dl,
    "os": _hd,
    "sys": _hd,
    "threading": _hd,
}

_qf_fac.install_facade(
    __name__,
    _ENGINE_OWNERS,
    module_globals=globals(),
    explicit_routes=_EXPLICIT_ROUTES,
    default_owner=_hd,
    preserve_local_keys=frozenset({"_ENGINE_OWNERS", "_EXPLICIT_ROUTES"}),
)
