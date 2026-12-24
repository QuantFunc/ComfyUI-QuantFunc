"""Backward-compatible root facade for `qf_cond_select`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.cond_select import _facade_ns as _qf_cs_l1
    from .qf_internal.nodes import cond_select_node as _qf_cs_node
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.cond_select import _facade_ns as _qf_cs_l1
    from qf_internal.nodes import cond_select_node as _qf_cs_node

_qf_fac.install_facade(
    __name__,
    (*_qf_cs_l1._COND_SELECT_L1_OWNERS, _qf_cs_node),
    module_globals=globals(),
    default_owner=_qf_cs_l1._COND_SELECT_L1_OWNERS[-1],
)
