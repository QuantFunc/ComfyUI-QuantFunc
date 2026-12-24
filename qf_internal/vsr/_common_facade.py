"""L2 internal facade assembling `qf_vsr_common` submodules."""
from __future__ import annotations

from .. import _facade as _qf_fac
from . import capi_abi as _vabi
from . import ckpt_convert as _vck
from . import color_fix as _vcf
from . import execute_step as _vex
from . import tile_stream_planner as _vtp

_VSR_COMMON_OWNERS = (_vabi, _vck, _vtp, _vcf, _vex)

_qf_fac.install_facade(
    __name__,
    _VSR_COMMON_OWNERS,
    module_globals=globals(),
    default_owner=_vex,
    preserve_local_keys=frozenset({"_VSR_COMMON_OWNERS"}),
)
