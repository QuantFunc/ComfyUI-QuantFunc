"""L1 internal facade combining all L1 `cond_select` submodules (zero L2/L4 imports)."""
from __future__ import annotations

from .. import _facade as _qf_fac
from . import config as _cfg
from . import motion_mb as _mb
from . import provenance as _prov
from . import spatial_anchor as _anc
from . import ycbcra_dct as _dct

_COND_SELECT_L1_OWNERS = (_dct, _anc, _cfg, _mb, _prov)

_qf_fac.install_facade(
    __name__,
    _COND_SELECT_L1_OWNERS,
    module_globals=globals(),
    default_owner=_prov,
    preserve_local_keys=frozenset({"_COND_SELECT_L1_OWNERS"}),
)
