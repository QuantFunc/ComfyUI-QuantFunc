"""L3 internal facade assembling `qf_face_detect` submodules."""
from __future__ import annotations

from .. import _facade as _qf_fac
from . import detector as _det
from . import tracker_kpts as _trk

_FD_OWNERS = (_det, _trk)

_qf_fac.install_facade(
    __name__,
    _FD_OWNERS,
    module_globals=globals(),
    default_owner=_det,
    preserve_local_keys=frozenset({"_FD_OWNERS"}),
)
