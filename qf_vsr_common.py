"""Backward-compatible root facade for `qf_vsr_common`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.vsr import _common_facade as _qf_vcf
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.vsr import _common_facade as _qf_vcf

_qf_fac.install_facade(
    __name__,
    _qf_vcf._VSR_COMMON_OWNERS,
    module_globals=globals(),
    default_owner=_qf_vcf._VSR_COMMON_OWNERS[-1],
)
