"""Backward-compatible root facade for `qf_fast_clip`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.clip import comfy_adapter as _ca
    from .qf_internal.clip import holder as _hl
    from .qf_internal.clip import node as _nd
    from .qf_internal.clip import probe_config as _pc
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.clip import comfy_adapter as _ca
    from qf_internal.clip import holder as _hl
    from qf_internal.clip import node as _nd
    from qf_internal.clip import probe_config as _pc

_qf_fac.install_facade(__name__, (_pc, _hl, _ca, _nd), module_globals=globals(), default_owner=_pc)
