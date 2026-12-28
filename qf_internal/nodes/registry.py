"""L4 ComfyUI NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, and startup lifecycle hooks."""
import os
import sys
import threading

from .. import _facade as _qf_fac_n
from . import loaders as _ldr
from . import lora_nodes as _lra
from . import utility_nodes as _util

NODE_CLASS_MAPPINGS = _util.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = _util.NODE_DISPLAY_NAME_MAPPINGS
WEB_DIRECTORY = _util.WEB_DIRECTORY

if _util._IMPORT_OK:
    import comfy.model_management
    QuantFuncH3FlexScheduler = _qf_fac_n.import_root_module('qf_h3_flex_scheduler', __name__).QuantFuncH3FlexScheduler
    QuantFuncH3ProgressiveSampler = _qf_fac_n.import_root_module('qf_h3_progressive_sampler', __name__).QuantFuncH3ProgressiveSampler
    from ..enhance.tracker_kpts import QuantFuncFaceDetect
    from ..enhance.region_refine_node import QuantFuncRegionRefine
    from ..vae.nodes import QuantFuncH3VAE
    from ..vae.nodes import QuantFuncFastVAE
    from ..model_patchers.families.ideogram46 import QuantFuncIdeogram46Scheduler
    QuantFuncVideoResolution = _qf_fac_n.import_root_module('qf_video_resolution', __name__).QuantFuncVideoResolution
    from .cond_select_node import QuantFuncConditionSelect
    QuantFuncMultiGPUConfig = _qf_fac_n.import_root_module('qf_multigpu', __name__).QuantFuncMultiGPUConfig
    from ..vsr.pssr import QuantFuncPSSRLoader, QuantFuncPSSRUpscale
    from ..vsr.openh3_regen import QuantFuncOpenH3Regenerate
    from ..vsr.seedvr2 import QuantFuncSeedVR2Loader, QuantFuncSeedVR2Upscale
    from ..vsr.relayvsr import QuantFuncRelayVSRLoader, QuantFuncRelayVSRUpscale
    from ..vsr.flashvsr import QuantFuncFlashVSRLoader, QuantFuncFlashVSRUpscale
    from ..vsr.kandinsky_sr import (
        QuantFuncKandinskyImageSRLoader,
        QuantFuncKandinskyImageSRUpscale,
        QuantFuncKandinskyVideoSRLoader,
        QuantFuncKandinskyVideoSRUpscale,
    )
    from ..clip.node import QuantFuncFastCLIP
    from .save_video_node import QuantFuncSaveVideo
    from .unload_node import QuantFuncUnloadVRAM

    _util.NODE_CLASS_MAPPINGS.update({
        "QuantFuncLTXLoader": _ldr.QuantFuncLTXLoader,
        "QuantFuncH3Loader": _ldr.QuantFuncH3Loader,
        "QuantFuncH3ImageLoader": _ldr.QuantFuncH3ImageLoader,
        "QuantFuncMOSSImageLoader": _ldr.QuantFuncMOSSImageLoader,
        "QuantFuncKrea2Loader": _ldr.QuantFuncKrea2Loader,
        "QuantFuncQwenImage21Loader": _ldr.QuantFuncQwenImage21Loader,
        "QuantFuncFlux2Loader": _ldr.QuantFuncFlux2Loader,
        "QuantFuncFlux3Loader": _ldr.QuantFuncFlux3Loader,
        "QuantFuncQwenImageLoader": _ldr.QuantFuncQwenImageLoader,
        "QuantFuncWan22Loader": _ldr.QuantFuncWan22Loader,
        "QuantFuncScail2Loader": _ldr.QuantFuncScail2Loader,
        "QuantFuncIdeogram46Loader": _ldr.QuantFuncIdeogram46Loader,
        "QuantFuncZImageLoader": _ldr.QuantFuncZImageLoader,
        "QuantFuncFibo2Loader": _ldr.QuantFuncFibo2Loader,
        "QuantFuncNativeLoRA": _lra.QuantFuncNativeLoRA,
        "QuantFuncConditionSelect": QuantFuncConditionSelect,
        "QuantFuncMultiGPUConfig": QuantFuncMultiGPUConfig,
        "QuantFuncH3LatentUpscale": _util.QuantFuncH3LatentUpscale,
        "QuantFuncH3FlexScheduler": QuantFuncH3FlexScheduler,
        "QuantFuncH3ProgressiveSampler": QuantFuncH3ProgressiveSampler,
        "QuantFuncFaceDetect": QuantFuncFaceDetect,
        "QuantFuncRegionRefine": QuantFuncRegionRefine,
        "QuantFuncIdeogram46Scheduler": QuantFuncIdeogram46Scheduler,
        "QuantFuncH3VAE": QuantFuncH3VAE,
        "QuantFuncFastVAE": QuantFuncFastVAE,
        "QuantFuncVideoResolution": QuantFuncVideoResolution,
        "QuantFuncPSSRLoader": QuantFuncPSSRLoader,
        "QuantFuncPSSRUpscale": QuantFuncPSSRUpscale,
        "QuantFuncOpenH3Regenerate": QuantFuncOpenH3Regenerate,
        "QuantFuncSeedVR2Loader": QuantFuncSeedVR2Loader,
        "QuantFuncSeedVR2Upscale": QuantFuncSeedVR2Upscale,
        "QuantFuncRelayVSRLoader": QuantFuncRelayVSRLoader,
        "QuantFuncRelayVSRUpscale": QuantFuncRelayVSRUpscale,
        "QuantFuncFlashVSRLoader": QuantFuncFlashVSRLoader,
        "QuantFuncFlashVSRUpscale": QuantFuncFlashVSRUpscale,
        "QuantFuncKandinskyImageSRLoader": QuantFuncKandinskyImageSRLoader,
        "QuantFuncKandinskyImageSRUpscale": QuantFuncKandinskyImageSRUpscale,
        "QuantFuncKandinskyVideoSRLoader": QuantFuncKandinskyVideoSRLoader,
        "QuantFuncKandinskyVideoSRUpscale": QuantFuncKandinskyVideoSRUpscale,
        "QuantFuncFastCLIP": QuantFuncFastCLIP,
        "QuantFuncSaveVideo": QuantFuncSaveVideo,
        "QuantFuncUnloadVRAM": QuantFuncUnloadVRAM,
    })
    _util.NODE_DISPLAY_NAME_MAPPINGS.update({
        "QuantFuncLTXLoader": "QuantFunc LTX-2 Loader",
        "QuantFuncH3Loader": "QuantFunc MiniMax-H3 Loader",
        "QuantFuncH3ImageLoader": "QuantFunc MiniMax-H3-Image Loader",
        "QuantFuncMOSSImageLoader": "QuantFunc MOSS-Image Loader",
        "QuantFuncKrea2Loader": "QuantFunc Krea-2 Loader",
        "QuantFuncQwenImage21Loader": "QuantFunc Qwen-Image-2.1 Loader",
        "QuantFuncFlux2Loader": "QuantFunc FLUX.2 Loader",
        "QuantFuncFlux3Loader": "QuantFunc FLUX.3 Loader",
        "QuantFuncQwenImageLoader": "QuantFunc Qwen-Image Loader",
        "QuantFuncWan22Loader": "QuantFunc Wan 2.2 Loader",
        "QuantFuncScail2Loader": "QuantFunc SCAIL-2 Loader",
        "QuantFuncIdeogram46Loader": "QuantFunc Ideogram 4.6 Loader",
        "QuantFuncZImageLoader": "QuantFunc Z-Image Loader",
        "QuantFuncFibo2Loader": "QuantFunc FIBO-2.0 Loader",
        "QuantFuncNativeLoRA": _util.qfmp.NATIVE_LORA_NODE,
        "QuantFuncConditionSelect": "QuantFunc Condition Select",
        "QuantFuncMultiGPUConfig": "QuantFunc Multi-GPU Config",
        "QuantFuncH3LatentUpscale": "QuantFunc MiniMax-H3 Latent Upscale",
        "QuantFuncH3FlexScheduler": "QuantFunc MiniMax-H3 Flex Scheduler",
        "QuantFuncH3ProgressiveSampler": "QuantFunc MiniMax-H3 Progressive Sampler",
        "QuantFuncFaceDetect": "QuantFunc Face Detect (Region Track)",
        "QuantFuncRegionRefine": "QuantFunc Region Refine (Face / Region)",
        "QuantFuncIdeogram46Scheduler": "QuantFunc Ideogram 4.6 Scheduler",
        "QuantFuncH3VAE": "QuantFunc Fast VAE",
        "QuantFuncFastVAE": "QuantFunc Universal Fast VAE",
        "QuantFuncVideoResolution": "QuantFunc Video Resolution",
        "QuantFuncPSSRLoader": "QuantFunc PSSR Loader",
        "QuantFuncPSSRUpscale": "QuantFunc PSSR Video Upscale",
        "QuantFuncOpenH3Regenerate": "QuantFunc Open-H3 Regenerate (2K / 4K)",
        "QuantFuncSeedVR2Loader": "QuantFunc SeedVR2 Loader",
        "QuantFuncSeedVR2Upscale": "QuantFunc SeedVR2 Upscale",
        "QuantFuncRelayVSRLoader": "QuantFunc RelayVSR Loader",
        "QuantFuncRelayVSRUpscale": "QuantFunc RelayVSR Upscale",
        "QuantFuncFlashVSRLoader": "QuantFunc FlashVSR Loader",
        "QuantFuncFlashVSRUpscale": "QuantFunc FlashVSR Upscale",
        "QuantFuncKandinskyImageSRLoader": "QuantFunc Kandinsky ImageSR 2.0 Loader",
        "QuantFuncKandinskyImageSRUpscale": "QuantFunc Kandinsky ImageSR 2.0 Upscale",
        "QuantFuncKandinskyVideoSRLoader": "QuantFunc Kandinsky 6.0 Video SR Loader",
        "QuantFuncKandinskyVideoSRUpscale": "QuantFunc Kandinsky 6.0 Video SR Upscale",
        "QuantFuncFastCLIP": "QuantFunc Fast CLIP",
        "QuantFuncSaveVideo": "QuantFunc Save Video",
        "QuantFuncUnloadVRAM": "QuantFunc Unload VRAM",
    })

    try:
        _qfh3c = _qf_fac_n.import_root_module('qf_h3_conditioning', __name__); QuantFuncH3ImageToVideoStage2 = _qfh3c.QuantFuncH3ImageToVideoStage2; QuantFuncH3ReferenceToVideoStage2 = _qfh3c.QuantFuncH3ReferenceToVideoStage2
        _util.NODE_CLASS_MAPPINGS.update({
            "QuantFuncH3ImageToVideoStage2": QuantFuncH3ImageToVideoStage2,
            "QuantFuncH3ReferenceToVideoStage2": QuantFuncH3ReferenceToVideoStage2,
        })
    except ImportError as _h3_cond_exc:
        _util._log.warning("[qf_native] H3 Stage 2 conditioning unavailable: %s", ascii(_h3_cond_exc))

    try:
        import importlib.util as _ilu
        _rc_path = os.path.join(_qf_fac_n.PLUGIN_ROOT, "tests", "reject_list_completeness.py")
        _spec = _ilu.spec_from_file_location("qf_native_reject_list_completeness", _rc_path)
        _rc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_rc)
        _rc.warn_if_stale(comfy_root=os.path.dirname(os.path.dirname(comfy.model_management.__file__)))
    except Exception as _rc_exc:  # noqa: BLE001
        _util._log.debug("[qf_native] reject-list self-check skipped: %s", ascii(_rc_exc))

    def _serve_api_key_route():
        srv = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
        if srv is not None:
            _util.qf_api_key.register_route(
                srv.routes,
                _util._resolve_keyfile,
                device_id_getter=getattr(_util.qfe, "probe_machine_gpu_uuid", None),
            )

    try:
        _serve_api_key_route()
    except Exception as _qf_route_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] API key route not added: %s", ascii(_qf_route_exc))

    def _serve_telemetry_route():
        srv = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
        if srv is not None:
            from ..introspection import telemetry as _qf_tel
            _qf_tel.register_telemetry_route(srv.routes)

    try:
        _serve_telemetry_route()
    except Exception as _qf_tel_route_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] telemetry route not added: %s", ascii(_qf_tel_route_exc))

    def _announce_device_id_bg():
        if sys is None or sys.is_finalizing():
            return
        try:
            _util.qfe.announce_device_id()
        except Exception as _qf_dev_exc:  # noqa: BLE001
            _util._log.debug("[qf_native] device ID announcement skipped: %s", ascii(_qf_dev_exc))

    try:
        if not sys.is_finalizing():
            threading.Thread(
                target=_announce_device_id_bg,
                name="qf-device-id-probe",
                daemon=True,
            ).start()
    except Exception as _qf_dev_exc:  # noqa: BLE001
        _util._log.debug("[qf_native] device ID announcement skipped: %s", ascii(_qf_dev_exc))


if _util._IMPORT_OK:
    try:
        _util._install_host_ram_release()
    except Exception as _qf_hr_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] host-RAM release hook not installed: %s", ascii(_qf_hr_exc))
    try:
        _util._install_vram_lifecycle_hooks()
    except Exception as _qf_vl_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] VRAM lifecycle hooks not installed: %s", ascii(_qf_vl_exc))
    try:
        _qf_image_cas = _qf_fac_n.import_root_module('qf_image_cas', __name__)
        _util.qfe.logger(_qf_image_cas.__name__)
        _qf_image_cas.install()
    except Exception as _qf_cas_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] MiniMax-H3 post-decode CAS not installed: %s", ascii(_qf_cas_exc))
    try:
        from ..cond_select import _facade_ns as _qf_cond_select
        from ..cond_select import audio as _qf_cond_select_audio
        _util.qfe.logger(_qf_cond_select.__name__)
        _util.qfe.logger(_qf_cond_select_audio.__name__)
        _qf_cond_select.install_vae_provenance_hook()
    except Exception as _qf_cs_hook_exc:  # noqa: BLE001
        _util._log.warning("[qf_native] VAE provenance hook not installed: %s", ascii(_qf_cs_hook_exc))

try:
    _qf_ltx_afix = _qf_fac_n.import_root_module('qf_ltx_ancestral_audio_fix', __name__)
    _util.qfe.logger(_qf_ltx_afix.__name__)
    _qf_ltx_afix.install(guard=_util.qfe.console_safe_errors)
except Exception as _qf_ltx_afix_exc:  # noqa: BLE001
    _util._log.warning("[qf_native] LTX-2.5 AV audio fix not installed: %s", ascii(_qf_ltx_afix_exc))

try:
    from ..runtime_policy import _engine_facade as _qf_ll_engine
    _qf_add_log_level = _qf_fac_n.import_root_module('qf_log_level', __name__).add_log_level_input
    for _qf_name, _qf_cls in list(_util.NODE_CLASS_MAPPINGS.items()):
        if _qf_name.startswith("QuantFunc") and _qf_name.endswith("Loader"):
            _util.qf_api_key.add_api_key_input(_qf_cls, _util.qfmp.LOADER_API_KEY)
            _qf_add_log_level(_qf_cls, _qf_ll_engine.set_log_level)
except Exception as _qf_ll_exc:  # noqa: BLE001
    _util._log.warning("[qf_native] hidden loader inputs (api_key, log_level) not attached: %s", ascii(_qf_ll_exc))

if _util.qfe is not None:
    _util.qfe.console_safe_nodes(_util.NODE_CLASS_MAPPINGS)


