"""Backward-compatible root facade for `qf_region_refine`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.enhance import crop_stitch as _crp
    from .qf_internal.enhance import region_refine_node as _rrn
    from .qf_internal.enhance import vlm_conditioning as _vlm
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.enhance import crop_stitch as _crp
    from qf_internal.enhance import region_refine_node as _rrn
    from qf_internal.enhance import vlm_conditioning as _vlm

_qf_fac.install_facade(__name__, (_vlm, _crp, _rrn), module_globals=globals(), default_owner=_rrn)
