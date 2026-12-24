"""Backward-compatible root facade for `qf_fast_vae`."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.vae import fast_vae_comfy as _fvcm
    from .qf_internal.vae import fast_vae_core as _fvc
    from .qf_internal.vae import nodes as _qf_vnodes
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.vae import fast_vae_comfy as _fvcm
    from qf_internal.vae import fast_vae_core as _fvc
    from qf_internal.vae import nodes as _qf_vnodes

_qf_fac.install_facade(
    __name__,
    (_fvc, _fvcm),
    explicit_routes={"QuantFuncFastVAE": _qf_vnodes},
    module_globals=globals(),
    default_owner=_fvc,
)
