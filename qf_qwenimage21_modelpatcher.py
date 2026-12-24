"""Backward-compatible root facade for `qf_internal.model_patchers.families.qwenimage21`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.model_patchers.families import qwenimage21 as _qf_owner
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.model_patchers.families import qwenimage21 as _qf_owner

_qf_fac.install_facade(__name__, (_qf_owner,), module_globals=globals())
