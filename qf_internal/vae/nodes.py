"""L2 ComfyUI VAE node classes (`QuantFuncH3VAE` and `QuantFuncFastVAE`)."""


from .. import _facade as _qf_fac_vae
from ..runtime_policy import _engine_facade as qfe
_log = qfe.logger(__name__)
_console_safe_methods = qfe.console_safe_methods
try:
    import folder_paths as _folder_paths
except Exception:  # noqa: BLE001
    _folder_paths = None
try:
    _qfmg = _qf_fac_vae.import_root_module("qf_multigpu", __name__)
except Exception:  # noqa: BLE001
    _qfmg = None
from . import tile_algebra as _qf_tile_alg
from . import _h3_facade as qfh3
try:
    from ..cond_select import _facade_ns as qfcs
except Exception:  # noqa: BLE001
    qfcs = None

from . import h3_audio_vae as _h3a
from . import h3_video_vae as _h3v
from . import h3_image_vae as _h3i
from . import fast_vae_core as _fvc
from . import fast_vae_comfy as _fvcm

# -- ComfyUI node (local, zero API-key, zero log_level) -----------------------

class QuantFuncH3VAE:
    """Loads MiniMax-H3 video and image VAEs from ComfyUI/models/vae/."""

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("VAE",)
    OUTPUT_TOOLTIPS = (
        "Loaded MiniMax-H3 VAE compatible with VAEDecode, VAEDecodeTiled, VAEEncode, "
        "and MiniMax-H3 conditioning nodes.",
    )
    FUNCTION = "load_vae"
    CATEGORY = "model/loaders"
    DESCRIPTION = (
        "Loads MiniMax-H3 video and image VAEs from models/vae/ with automatic format detection, "
        "native acceleration, and memory-adaptive decoding."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae_name": (
                    _h3a.vae_choices(_folder_paths),
                    {
                        "tooltip": (
                            "MiniMax-H3 VAE checkpoint in ComfyUI/models/vae/ "
                            "(supports video and image VAEs)."
                        )
                    },
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": "Optional Multi-GPU configuration wired from QuantFunc Multi-GPU Config.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls, vae_name=None, dtype="auto", attention_mode="auto", parallel_config=None, sparse_attention="auto"
    ):
        try:
            _h3a.validate_dtype_choice(dtype)
            _h3a.validate_attention_mode(attention_mode)
            _h3a.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
            if vae_name is not None:
                _h3a.resolve_vae_path(vae_name, _folder_paths)
        except (FileNotFoundError, ValueError) as exc:
            return str(exc)
        return True

    def load_vae(
        self, vae_name, dtype="auto", attention_mode="auto", parallel_config=None, sparse_attention="auto"
    ):
        # Unconditionally enforce trust-boundary path and parameter checks inside load_vae().
        _h3a.validate_dtype_choice(dtype)
        _h3a.validate_attention_mode(attention_mode)
        norm_sparse = _h3a.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
        path = _h3a.resolve_vae_path(vae_name, _folder_paths)
        return (
            _h3i.load_h3_comfy_vae(
                path,
                dtype=dtype,
                attention_mode=attention_mode,
                sparse_attention=norm_sparse,
                parallel_config=parallel_config,
            ),
        )


# -- ComfyUI Node (no 'Loader' suffix -> local, zero API-key) -----------------

@qfe.console_safe_methods
class QuantFuncFastVAE:
    """Universal Fast VAE node loading 2D/3D/LTX-2.5 VAEs from ComfyUI/models/vae/."""

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("VAE",)
    OUTPUT_TOOLTIPS = (
        "Loaded VAE compatible with VAEDecode, VAEDecodeTiled, VAEEncode, and VAEEncodeTiled.",
    )
    FUNCTION = "load_vae"
    CATEGORY = "loaders"
    DESCRIPTION = (
        "Loads standard 2D, 3D, and audio VAEs from models/vae/ with automatic format detection, "
        "built-in default native acceleration, and transparent fallback."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae_name": (
                    qfh3.vae_choices(_folder_paths),
                    {
                        "tooltip": "VAE checkpoint file in ComfyUI/models/vae/.",
                    },
                ),
            },
            "optional": {
                "parallel_config": (
                    "QF_PARALLEL_CONFIG",
                    {
                        "tooltip": "Optional Multi-GPU configuration wired from QuantFunc Multi-GPU Config.",
                    },
                ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        vae_name=None,
        backend="auto",
        precision="auto",
        attention_mode="auto",
        parallel_config=None,
        sparse_attention="auto",
    ):
        try:
            _fvc.validate_backend_choice(backend)
            _fvc.validate_precision_choice(precision)
            _fvc.validate_attention_mode(attention_mode)
            _fvc.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
            if vae_name is not None:
                qfh3.resolve_vae_path(vae_name, _folder_paths)
        except (FileNotFoundError, ValueError) as exc:
            return str(exc)
        return True

    def load_vae(
        self,
        vae_name,
        backend="auto",
        precision="auto",
        attention_mode="auto",
        parallel_config=None,
        sparse_attention="auto",
    ):
        _fvc.validate_backend_choice(backend)
        _fvc.validate_precision_choice(precision)
        _fvc.validate_attention_mode(attention_mode)
        norm_sparse = _fvc.validate_sparse_attention(sparse_attention, attention_mode=attention_mode)
        path = qfh3.resolve_vae_path(vae_name, _folder_paths, preserve_safetensors_symlink=True)
        return (
            _fvcm.load_fast_comfy_vae(
                path,
                backend=backend,
                precision=precision,
                attention_mode=attention_mode,
                sparse_attention=norm_sparse,
                parallel_config=parallel_config,
            ),
        )


if callable(getattr(qfe, "register_vae_shutdown_hook", None)):
    qfe.register_vae_shutdown_hook(qfh3._drain_vae_cache_for_shutdown)
