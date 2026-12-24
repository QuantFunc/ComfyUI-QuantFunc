"""QuantFunc PC Engine ComfyUI Plugin (thin backward-compatible root package facade)."""
from __future__ import annotations

import os
import sys

if __package__:
    from .qf_internal import _facade as _qf_fac
    from .qf_internal.nodes import loaders as _qf_loaders
    from .qf_internal.nodes import lora_nodes as _qf_lora_nodes
    from .qf_internal.nodes import registry as _qf_registry
    from .qf_internal.nodes import utility_nodes as _qf_util_nodes
else:
    _qf_plug_dir = os.path.dirname(os.path.abspath(__file__))
    if _qf_plug_dir not in sys.path:
        sys.path.insert(0, _qf_plug_dir)
    from qf_internal import _facade as _qf_fac
    from qf_internal.nodes import loaders as _qf_loaders
    from qf_internal.nodes import lora_nodes as _qf_lora_nodes
    from qf_internal.nodes import registry as _qf_registry
    from qf_internal.nodes import utility_nodes as _qf_util_nodes

_qf_fac.install_facade(
    __name__,
    (_qf_util_nodes, _qf_loaders, _qf_lora_nodes, _qf_registry),
    explicit_routes={
        "NODE_CLASS_MAPPINGS": _qf_registry,
        "NODE_DISPLAY_NAME_MAPPINGS": _qf_registry,
        "WEB_DIRECTORY": _qf_registry,
    },
    module_globals=globals(),
    default_owner=_qf_util_nodes,
)
