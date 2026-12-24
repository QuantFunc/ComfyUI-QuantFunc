"""L2 internal facade assembling H3 VAE implementation submodules."""
from __future__ import annotations

from .. import _facade as _qf_fac
from . import h3_audio_vae as _h3a
from . import h3_image_vae as _h3i
from . import h3_video_vae as _h3v

_H3_VAE_CORE_OWNERS = (_h3a, _h3v, _h3i)

_qf_fac.install_facade(
    __name__,
    _H3_VAE_CORE_OWNERS,
    module_globals=globals(),
    default_owner=_h3i,
    preserve_local_keys=frozenset({"_H3_VAE_CORE_OWNERS"}),
)
