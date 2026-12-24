"""Backward-compatible root facade for `qf_engine` (PC Engine C-API, installer, runtime handles)."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.runtime_policy import _engine_facade as _qf_ef
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.runtime_policy import _engine_facade as _qf_ef

_qf_fac.install_facade(
    __name__,
    _qf_ef._ENGINE_OWNERS,
    module_globals=globals(),
    explicit_routes=_qf_ef._EXPLICIT_ROUTES,
    default_owner=_qf_ef._ENGINE_OWNERS[-1],
)
