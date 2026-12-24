"""L2 internal facade assembling `qf_modelpatcher` submodules."""
from __future__ import annotations

from .. import _facade as _qf_fac
from . import batch_algebra as _ba
from . import cfg_parallel as _cp
from . import lazy_engine as _le
from . import session_mixin as _sm

_MP_OWNERS = (_ba, _cp, _le, _sm)

_qf_fac.install_facade(
    __name__,
    _MP_OWNERS,
    module_globals=globals(),
    default_owner=_sm,
    preserve_local_keys=frozenset({"_MP_OWNERS"}),
)
