#!/usr/bin/env python3
"""Pure-CPU unit and mutation tests for Loader refs_speedup auto-binding, VAE provenance,
strict 4-tier override precedence, H3 step/stage schedule, and legacy engine gating.

Covers design Rev 2 matrix U02..U13, U17..U18 and mutation kills M01..M06, M09..M10.

Run:
  CUDA_VISIBLE_DEVICES="" COMFY_ROOT=/path/to/ComfyUI python3 -B tests/refs_speedup_auto_bind_test.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
from _source_map import LEGACY_TO_SUBMODULES, read_logical_source  # noqa: E402


def _find_comfy_root() -> Path:
    env = os.environ.get("COMFY_ROOT")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    cand = ROOT.parents[1] / "ComfyUI"
    if cand.is_dir():
        return cand
    raise RuntimeError("COMFY_ROOT is required for pure-CPU modelpatcher tests")


def _find_sdk_root() -> Path | None:
    cand = ROOT.parent / "qf-python-sdk-t16-codecopsd"
    return cand if (cand / "quantfunc" / "core" / "cond_select.py").is_file() else None


def _load_plugin_pkg(alias: str = "qfn_refs_speedup_test_pkg"):
    comfy_root = _find_comfy_root()
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    if "comfy.cli_args" not in sys.modules:
        saved_argv = sys.argv[:]
        try:
            sys.argv = [saved_argv[0], "--cpu"]
            import comfy.cli_args  # noqa: PLC0415
        finally:
            sys.argv = saved_argv
    else:
        import comfy.cli_args  # noqa: PLC0415
    comfy.cli_args.args.cpu = True
    import comfy.conds  # noqa: F401, PLC0415
    import comfy.model_base  # noqa: F401, PLC0415
    import comfy.sd  # noqa: F401, PLC0415
    import comfy.supported_models  # noqa: F401, PLC0415

    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(
        alias,
        str(ROOT / "__init__.py"),
        submodule_search_locations=[str(ROOT)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[alias] = pkg
    spec.loader.exec_module(pkg)
    return pkg


def _make_textured_rgb(
    t: int, h: int, w: int, seed: int = 17, *, channels: int = 3, quadrant: str = "tl"
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    img = torch.zeros((t, h, w, channels), dtype=torch.float32)
    # Mix flat background + high-frequency texture region in chosen quadrant so masks are distinct.
    img[:, :, :, :3] = 0.2
    hy = max(1, h // 2)
    wx = max(1, w // 2)
    patch = torch.rand((t, hy, wx, 3), generator=g, dtype=torch.float32)
    if quadrant == "br":
        img[:, h - hy :, w - wx :, :3] = patch
    elif quadrant == "tr":
        img[:, :hy, w - wx :, :3] = patch
    elif quadrant == "bl":
        img[:, h - hy :, :wx, :3] = patch
    else:
        img[:, :hy, :wx, :3] = patch
    if channels == 4:
        img[:, :, :, 3] = 0.75
    return img


def _exec_mutated_module(src_path: Path, old: str, new: str, *, pkg_name: str, mod_name: str):
    rel_name = src_path.name
    candidates = [src_path] + [ROOT / sub for sub in LEGACY_TO_SUBMODULES.get(rel_name, ())]
    chosen = None
    src = ""
    for cand in candidates:
        if not cand.is_file():
            continue
        txt = cand.read_text(encoding="utf-8")
        if old in txt:
            chosen = cand
            src = txt
            break
    if chosen is None:
        raise AssertionError(f"Mutation anchor not found in {rel_name}: {old!r}")
    mutated = src.replace(old, new, 1)
    rel_parts = chosen.relative_to(ROOT).with_suffix("").parts
    eff_pkg = ".".join(rel_parts[:-1]) if len(rel_parts) > 1 else pkg_name
    mod = types.ModuleType(mod_name)
    mod.__file__ = str(chosen)
    mod.__package__ = eff_pkg
    sys.modules[mod_name] = mod
    try:
        exec(compile(mutated, str(chosen), "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod_name, None)
    if rel_name == "qf_cond_select.py":
        from qf_internal.cond_select import config as _cs_cfg  # noqa: PLC0415

        if not hasattr(mod, "CondSelectAttachment"):
            mod.CondSelectAttachment = _cs_cfg.CondSelectAttachment
        if not hasattr(mod, "ConditionSelectConfig"):
            mod.ConditionSelectConfig = _cs_cfg.ConditionSelectConfig
    return mod


class _RecordingLib:
    """Minimal pure-Python C-API library double recording session_begin options."""

    def __init__(self, version: bytes = b"0.0.26"):
        self._version = version
        self.begin_opts: list[dict] = []

    def qf_version(self) -> bytes:
        return self._version

    def qf_last_error(self) -> bytes:
        return b""

    def qf_xfm_step_refs(self, *_args, **_kwargs) -> int:
        return 0

    def qf_xfm_session_begin(self, _xfm, bpx_ptr, session_ptr) -> int:
        raw = bpx_ptr._obj.options_json
        self.begin_opts.append(json.loads(raw.decode("utf-8")) if raw else {})
        session_ptr._obj.value = 0x1000 + len(self.begin_opts)
        return 0

    def qf_xfm_session_end(self, _xfm, _session) -> int:
        return 0


class _DummyEngine:
    def __init__(self, version: bytes = b"0.0.26"):
        self.lib = _RecordingLib(version=version)
        self.xfm = ctypes.c_void_p(0xBEEF)
        self.current_session = None
        self.device_id = -1

    def end_session_if_open(self):
        was = self.current_session is not None
        self.current_session = None
        return was, True

    def ensure(self):
        return self


class _FakeImageVAE:
    """Minimal 2-D VAE double matching ComfyUI comfy.sd.VAE surface."""

    latent_dim = 2
    not_video = False
    crop_input = True
    downscale_ratio = 8
    handles_tiling = False
    latent_channels = 16

    def vae_encode_crop_pixels(self, pixels):
        if not self.crop_input:
            return pixels
        dims = pixels.shape[1:-1]
        h = (int(dims[0]) // self.downscale_ratio) * self.downscale_ratio
        w = (int(dims[1]) // self.downscale_ratio) * self.downscale_ratio
        return pixels[:, :h, :w, :]

    def encode(self, pixel_samples):
        c = self.vae_encode_crop_pixels(pixel_samples)
        b, h, w = int(c.shape[0]), int(c.shape[1]), int(c.shape[2])
        return torch.randn((b, self.latent_channels, max(1, h // 8), max(1, w // 8)), dtype=torch.float32)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        return self.encode(pixel_samples)


class _FakeVideoVAE:
    """Minimal 3-D video VAE double matching comfy.sd.VAE temporal tiling semantics."""

    latent_dim = 3
    not_video = False
    crop_input = True
    handles_tiling = False
    downscale_ratio = (lambda self, a: max(1, (a - 1) // 4 + 1), 16, 16)
    upscale_ratio = (lambda self, a: (a - 1) * 4 + 1, 16, 16)

    def __init__(self, *, handles_tiling: bool = False, crop_input: bool = True):
        self.handles_tiling = handles_tiling
        self.crop_input = crop_input
        self.downscale_ratio = (lambda a: max(1, (a - 1) // 4 + 1), 16, 16)
        self.upscale_ratio = (lambda a: (a - 1) * 4 + 1, 16, 16)

    def vae_encode_crop_pixels(self, pixels):
        if not self.crop_input:
            return pixels
        h = (int(pixels.shape[1]) // 16) * 16
        w = (int(pixels.shape[2]) // 16) * 16
        return pixels[:, :h, :w, :]

    def encode(self, pixel_samples):
        c = self.vae_encode_crop_pixels(pixel_samples)
        t, h, w = int(c.shape[0]), int(c.shape[1]), int(c.shape[2])
        lt = max(1, (t - 1) // 4 + 1)
        return torch.randn((1, 24, lt, max(2, h // 16), max(2, w // 16)), dtype=torch.float32)

    def encode_tiled(self, pixel_samples, *args, **kwargs):
        c = self.vae_encode_crop_pixels(pixel_samples)
        t = int(c.shape[0])
        if not self.handles_tiling:
            t = int(self.upscale_ratio[0](self.downscale_ratio[0](t)))
        lt = max(1, (t - 1) // 4 + 1)
        h, w = int(c.shape[1]), int(c.shape[2])
        return torch.randn((1, 24, lt, max(2, h // 16), max(2, w // 16)), dtype=torch.float32)


class _DummyPatcher:
    """Minimal ComfyUI ModelPatcher double supporting rebuildable and non-rebuildable clones."""

    def __init__(self, model, *, rebuildable: bool = True, factory=None, qfmp=None):
        self.model = model
        self.model_options: dict = {}
        self._factory = factory
        self._qfmp = qfmp
        if rebuildable and qfmp is not None:
            setattr(model, qfmp.QF_LORA_REBUILD_ATTR, self._do_rebuild)
            setattr(model, qfmp.QF_LORA_STACK_ATTR, [])

    def _do_rebuild(self, loras):
        new_model = self._factory()
        new_model.adopt_session_dials_from(self.model)
        rebuilt = _DummyPatcher(new_model, rebuildable=True, factory=self._factory, qfmp=self._qfmp)
        setattr(new_model, self._qfmp.QF_LORA_STACK_ATTR, list(loras))
        return rebuilt

    def adopt_comfy_state_from(self, src):
        self.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in (getattr(src, "model_options", {}) or {}).items()
        }
        return self

    def clone(self):
        c = _DummyPatcher(self.model, rebuildable=False, factory=self._factory, qfmp=self._qfmp)
        c.model_options = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in (self.model_options or {}).items()
        }
        return c


class _CapturingHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class RefsSpeedupAutoBindTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkg = _load_plugin_pkg()
        cls.qfcs = cls.pkg.qf_cond_select
        cls.qfmp = cls.pkg.qf_modelpatcher
        cls.qfe = cls.pkg.qf_engine
        cls.qh3 = cls.pkg.qf_h3_modelpatcher
        cls.qh3i = cls.pkg.qf_h3_image_modelpatcher
        cls.qq21 = cls.pkg.qf_qwenimage21_modelpatcher
        cls.qmoss = cls.pkg.qf_moss_modelpatcher

    def setUp(self):
        self.qfcs._clear_latent_provenance()

    def tearDown(self):
        self.qfcs._clear_latent_provenance()

    def _init_dials(self, m):
        m.set_attn_backend("i4xi8")
        m.set_sol_options(self.pkg.qf_sol.from_loader(sparse_attn="off"))
        m.set_video_enhance(False)
        return m

    def _make_h3_model(self, *, engine=None):
        import comfy.supported_models  # noqa: PLC0415

        eng = engine or _DummyEngine()
        cfg = self.qfmp.ensure_model_config_attrs(
            comfy.supported_models.MiniMaxH3({"image_model": "minimax_h3", "disable_unet_model_creation": True})
        )
        m = self._init_dials(self.qh3.QFH3Model(cfg, eng, device=torch.device("cpu")))
        return m, eng

    def _make_h3_image_model(self, *, engine=None):
        import comfy.supported_models  # noqa: PLC0415

        eng = engine or _DummyEngine()
        cfg = self.qfmp.ensure_model_config_attrs(
            comfy.supported_models.MiniMaxH3({
                "image_model": "minimax_h3",
                "disable_unet_model_creation": True,
                "pdd_sigmas": [1.0, 0.5, 0.0],
            })
        )
        m = self._init_dials(self.qh3i.QFH3ImageModel(cfg, eng, device=torch.device("cpu")))
        return m, eng

    def _make_qi21_model(self, *, engine=None):
        import comfy.supported_models  # noqa: PLC0415

        eng = engine or _DummyEngine()
        cfg = self.qfmp.ensure_model_config_attrs(
            comfy.supported_models.QwenImage21({"image_model": "qwen_image21", "disable_unet_model_creation": True})
        )
        m = self._init_dials(self.qq21.QFQwenImage21Model(cfg, eng, device=torch.device("cpu")))
        return m, eng

    def _make_moss_model(self, *, engine=None, in_channels: int = 64, latent_channels: int = 32):
        eng = engine or _DummyEngine()
        m = self.qmoss.QFMossImageModel.__new__(self.qmoss.QFMossImageModel)
        torch.nn.Module.__init__(m)
        m._init_session_state(eng)
        self._init_dials(m)
        m._in_channels = in_channels
        m._latent_channels = latent_channels
        m.latent_format = types.SimpleNamespace(
            spacial_downscale_ratio=16,
            process_in=lambda x: x * 0.5,
        )
        m.process_latent_in = lambda x: x * 0.5
        return m, eng

    # ── U02: _apply_common_loader_dials compatibility & coercion ──────────────────────────────────
    def test_loader_refs_speedup_dial_coercion(self):
        # 13-positional-arg backward compatibility with mm=None
        res_none = self.pkg._apply_common_loader_dials(
            types.SimpleNamespace(model=None),
            "auto", False, None, None, None, None, None, None, None, None, None, None,
        )
        self.assertIsNone(res_none)

        class _DialModel:
            def __init__(self):
                self.refs = None

            def set_attn_backend(self, v):
                self.attn = v

            def set_sol_options(self, v):
                self.sol = v

            def set_video_enhance(self, v):
                self.enh = v

            def set_refs_speedup(self, v):
                self.refs = v

        dm = _DialModel()
        patcher = types.SimpleNamespace(model=dm)
        # Default keyword-only refs_speedup=False
        self.pkg._apply_common_loader_dials(
            patcher, "auto", False, None, None, None, None, None, None, None, None, None, None
        )
        self.assertIs(dm.refs, False)

        # Explicit True
        self.pkg._apply_common_loader_dials(
            patcher, "auto", False, None, None, None, None, None, None, None, None, None, None,
            refs_speedup=True,
        )
        self.assertIs(dm.refs, True)

        # Non-bool abnormal values normalized cleanly via _coerce_bool_switch
        for bad in ("not-a-bool", 42, None):
            self.pkg._apply_common_loader_dials(
                patcher, "auto", False, None, None, None, None, None, None, None, None, None, None,
                refs_speedup=bad,
            )
            self.assertIs(dm.refs, False)

        self.assertIn("_loader_refs_speedup", self.qfmp.QFSessionModelMixin._SESSION_DIALS)
        self.assertIn("_loader_refs_speedup", self.qh3.QFH3Model._SESSION_DIALS)

    # ── U03: VAE hook idempotency, crop alignment, RGBA strip & compact uint8 luma ────────────────
    def test_vae_hook_luma_capture_crop_rgba_and_idempotency(self):
        import comfy.sd as csd  # noqa: PLC0415

        # Startup hook already installed on real comfy.sd.VAE
        self.assertTrue(csd.VAE.__dict__.get("_qf_provenance_wrapped", False))
        self.assertFalse(self.qfcs.install_vae_provenance_hook(csd.VAE))

        class _LocalImgVAE(_FakeImageVAE):
            pass

        class _LocalVidVAE(_FakeVideoVAE):
            pass

        self.assertTrue(self.qfcs.install_vae_provenance_hook(_LocalImgVAE))
        self.assertFalse(self.qfcs.install_vae_provenance_hook(_LocalImgVAE))
        self.assertTrue(self.qfcs.install_vae_provenance_hook(_LocalVidVAE))
        try:
            ivae = _LocalImgVAE()
            # Non-multiple of 8 spatial dims -> cropped to (32, 48)
            rgb = _make_textured_rgb(1, 37, 53, seed=3, channels=3)
            rgba = torch.cat([rgb, torch.full((1, 37, 53, 1), 0.25)], dim=-1)
            rgb_snap = rgb.clone()
            lat_rgb = ivae.encode(rgb)
            lat_rgba = ivae.encode(rgba)
            self.assertTrue(torch.equal(rgb, rgb_snap), "caller pixels must not be mutated")

            l_rgb = self.qfcs.lookup_latent_provenance(lat_rgb)
            l_rgba = self.qfcs.lookup_latent_provenance(lat_rgba)
            self.assertIsNotNone(l_rgb)
            self.assertEqual(l_rgb.dtype, torch.uint8)
            self.assertEqual(l_rgb.device.type, "cpu")
            # v0.0.25 4-ch YCbCrA provenance: T=1 preserves full RGB (3-ch) / RGBA (4-ch) uint8
            self.assertEqual(tuple(l_rgb.shape), (1, 32, 48, 3))
            self.assertTrue(l_rgb.is_contiguous())
            self.assertEqual(tuple(l_rgba.shape), (1, 32, 48, 4))
            max_diff = int((l_rgb.to(torch.int16) - l_rgba[..., :3].to(torch.int16)).abs().max().item())
            self.assertLessEqual(max_diff, 1)

            # Neg1..Pos1, uint8 [0,255], grayscale 1-ch, and encode_tiled
            neg1 = rgb * 2.0 - 1.0
            lat_neg1 = ivae.encode_tiled(neg1)
            l_neg1 = self.qfcs.lookup_latent_provenance(lat_neg1)
            self.assertEqual(tuple(l_neg1.shape), (1, 32, 48, 3))
            self.assertLessEqual(int((l_rgb.to(torch.int16) - l_neg1.to(torch.int16)).abs().max().item()), 1)

            gray_u8 = l_rgb[..., :1].clone()
            lat_gray = ivae.encode(gray_u8)
            l_gray = self.qfcs.lookup_latent_provenance(lat_gray)
            self.assertEqual(tuple(l_gray.shape), (1, 32, 48, 1))
            self.assertTrue(torch.equal(l_gray, gray_u8))
            # Mutating input gray_u8 afterwards must NOT mutate cached provenance
            gray_u8.zero_()
            self.assertFalse(torch.equal(self.qfcs.lookup_latent_provenance(lat_gray), gray_u8))

            # Video VAE capture (T=5, RGB & RGBA) uses compact 4:2:0 1.5 B/px tuple
            vvae = _LocalVidVAE()
            vid = _make_textured_rgb(5, 36, 52, seed=5, channels=4)
            lat_v = vvae.encode(vid)
            l_v = self.qfcs.lookup_latent_provenance(lat_v)
            self.assertTrue(self.qfcs._qf_ycbcra.is_ycbcr420_provenance(l_v))
            self.assertEqual(tuple(l_v[1].shape), (5, 32, 48, 1))
            self.assertEqual(tuple(l_v[2].shape), (5, 16, 24, 2))
            self.assertEqual(l_v[1].dtype, torch.uint8)
        finally:
            self.assertTrue(self.qfcs.uninstall_vae_provenance_hook(_LocalImgVAE))
            self.assertFalse(self.qfcs.uninstall_vae_provenance_hook(_LocalImgVAE))
            self.assertTrue(self.qfcs.uninstall_vae_provenance_hook(_LocalVidVAE))

    # ── U04: [T, H, W, 1] uint8 parity + O(1) OOM pre-check + 2D row slicing ──────────────────────
    def test_u8_luma_provider_parity_oom_precheck_and_row_slicing(self):
        cfg = self.qfcs.ConditionSelectConfig(enabled=True, mode="threshold", tau_r=1.5, image_tau_r=1.5)
        prov = self.qfcs.NativeMacroblockProvider()

        # T=1, T=5, and narrow W=3 (verifying zero channel/spatial layout ambiguity)
        for t, h, w, orig_grid, tgrid in [
            (1, 64, 64, (1, 4, 4), self.qfcs.IMAGE_TEMPORAL_GRID),
            (5, 64, 64, (2, 4, 4), self.qfcs.MINIMAX_H3_TEMPORAL_GRID),
            (1, 32, 3, (1, 2, 1), self.qfcs.IMAGE_TEMPORAL_GRID),
        ]:
            rgb = _make_textured_rgb(t, h, w, seed=10 + t + w)
            luma_u8 = self.qfcs._extract_compact_luma_u8(rgb)
            self.assertEqual(tuple(luma_u8.shape), (t, h, w, 1))
            self.assertEqual(self.qfcs._prescan_torch_scale_mode(luma_u8), "uint8")
            self.assertIs(self.qfcs._strip_alpha_if_rgba(luma_u8), luma_u8)
            self.assertEqual(self.qfcs._peek_frame_count(luma_u8), t)

            m_u8, _ = prov.compute_keep_mask(luma_u8, orig_grid, cfg, temporal_grid=tgrid)
            m_f32, _ = prov.compute_keep_mask(luma_u8.to(torch.float32), orig_grid, cfg, temporal_grid=tgrid)
            self.assertTrue(torch.equal(m_u8, m_f32), f"uint8 vs float32 luma mismatch for {(t, h, w)}")

            # Verify SDK parity when sibling SDK checkout exists
            sdk_root = _find_sdk_root()
            if sdk_root is not None:
                if str(sdk_root) not in sys.path:
                    sys.path.insert(0, str(sdk_root))
                from quantfunc.core import cond_select as sdk_cs  # noqa: PLC0415
                from quantfunc.core import cond_select_providers as sdk_prov  # noqa: PLC0415

                sdk_cfg = sdk_cs.ConditionSelectConfig(
                    enabled=True, mode="threshold", tau_r=1.5, image_tau_r=1.5
                )
                entry = sdk_prov.NativeMacroblockProvider().compute_entry(
                    luma_u8, cond_index=0, orig_grid=orig_grid, config=sdk_cfg,
                    is_video=(t > 1), temporal_grid=tgrid,
                )
                sdk_mask = torch.tensor(entry.keep_mask, dtype=torch.bool).reshape(orig_grid)
                self.assertTrue(torch.equal(m_u8, sdk_mask), f"local vs SDK mismatch for {(t, h, w)}")

        # O(1) OOM pre-check: ZERO torch.empty and ZERO _frames_slice_to_luma_torch calls
        orig_cap = self.qfcs._PROVENANCE_MAX_ENTRY_BYTES
        orig_luma_fn = self.qfcs._frames_slice_to_luma_torch
        orig_empty = torch.empty
        empty_calls = 0
        luma_calls = 0

        def _counting_empty(*args, **kwargs):
            nonlocal empty_calls
            empty_calls += 1
            return orig_empty(*args, **kwargs)

        def _counting_luma(*args, **kwargs):
            nonlocal luma_calls
            luma_calls += 1
            return orig_luma_fn(*args, **kwargs)

        handler = _CapturingHandler()
        self.qfcs._log.addHandler(handler)
        try:
            big_px = torch.zeros((2, 64, 64, 3), dtype=torch.float32)  # 8192 bytes luma
            lat = torch.zeros((1, 4, 4, 4))
            self.qfcs._PROVENANCE_MAX_ENTRY_BYTES = 1024
            self.qfcs._frames_slice_to_luma_torch = _counting_luma
            torch.empty = _counting_empty
            ok = self.qfcs.register_latent_provenance(lat, big_px)
            self.assertFalse(ok)
            self.assertIsNone(self.qfcs.lookup_latent_provenance(lat))
            self.assertEqual(empty_calls, 0, "O(1) pre-check must reject BEFORE torch.empty")
            self.assertEqual(luma_calls, 0, "O(1) pre-check must reject BEFORE luma computation")
            self.assertTrue(any("exceeds" in m for m in handler.messages))
        finally:
            torch.empty = orig_empty
            self.qfcs._frames_slice_to_luma_torch = orig_luma_fn
            self.qfcs._PROVENANCE_MAX_ENTRY_BYTES = orig_cap
            self.qfcs._log.removeHandler(handler)

        # Single-frame high-res 2D height row-slicing: bit-exact vs full-frame & each slice <= budget
        hi_px = _make_textured_rgb(1, 32, 24, seed=21, channels=3)  # 32*24*3*4 = 9216 bytes f32
        ref_full = self.qfcs._extract_compact_luma_u8(hi_px)
        orig_budget = self.qfcs._SLICE_BUDGET_BYTES
        slice_f32_sizes: list[int] = []

        def _recording_luma(chunk, scale_mode, device):
            slice_f32_sizes.append(int(chunk.numel()) * 4)
            return orig_luma_fn(chunk, scale_mode, device)

        try:
            self.qfcs._SLICE_BUDGET_BYTES = 1024
            self.qfcs._frames_slice_to_luma_torch = _recording_luma
            row_sliced = self.qfcs._extract_compact_luma_u8(hi_px)
            self.assertGreater(len(slice_f32_sizes), 1, "must slice along height H")
            self.assertLessEqual(max(slice_f32_sizes), 1024)
            self.assertTrue(torch.equal(row_sliced, ref_full), "row-sliced luma must be bit-exact")
        finally:
            self.qfcs._SLICE_BUDGET_BYTES = orig_budget
            self.qfcs._frames_slice_to_luma_torch = orig_luma_fn

    # ── U05: Re-entrancy guard, 1-D audio skip, 2-D B>1 skip & fault isolation ───────────────────
    def test_vae_hook_reentrancy_audio_skip_batch2d_and_fault_isolation(self):
        class _ReEntrantVAE(_FakeImageVAE):
            def encode(self, pixel_samples):
                return self.encode_tiled(pixel_samples)

            def encode_tiled(self, pixel_samples, *args, **kwargs):
                return _FakeImageVAE.encode(self, pixel_samples)

        class _Audio1DVAE(_FakeImageVAE):
            latent_dim = 1

        class _Extra1DVAE(_FakeImageVAE):
            latent_dim = 2
            extra_1d_channel = 8

        for cls in (_ReEntrantVAE, _Audio1DVAE, _Extra1DVAE):
            self.qfcs.install_vae_provenance_hook(cls)
        orig_extract = self.qfcs._qf_ycbcra.extract_compact_provenance_cpu
        orig_register = self.qfcs.register_latent_provenance
        extract_calls = 0

        def _counting_extract(px, *args, **kwargs):
            nonlocal extract_calls
            extract_calls += 1
            return orig_extract(px, *args, **kwargs)

        try:
            self.qfcs._qf_ycbcra.extract_compact_provenance_cpu = _counting_extract
            re_vae = _ReEntrantVAE()
            px1 = _make_textured_rgb(1, 32, 32, seed=31)
            lat1 = re_vae.encode(px1)
            self.assertEqual(extract_calls, 1, "nested encode -> encode_tiled must extract provenance only once")
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(lat1))

            # 1-D audio VAE & extra_1d_channel skipped
            lat_a1 = _Audio1DVAE().encode(px1)
            lat_a2 = _Extra1DVAE().encode(px1)
            self.assertIsNone(self.qfcs.lookup_latent_provenance(lat_a1))
            self.assertIsNone(self.qfcs.lookup_latent_provenance(lat_a2))

            # 2-D B>1 skipped
            px_b2 = _make_textured_rgb(2, 32, 32, seed=32)
            lat_b2 = re_vae.encode(px_b2)
            self.assertIsNone(self.qfcs.lookup_latent_provenance(lat_b2))

            # Fault isolation: exception in provenance capture must NEVER break vae.encode
            def _boom(*args, **kwargs):
                raise RuntimeError("injected provenance failure")

            self.qfcs.register_latent_provenance = _boom
            lat_ok = re_vae.encode(px1)
            self.assertIsInstance(lat_ok, torch.Tensor)
            self.assertEqual(tuple(lat_ok.shape), (1, 16, 4, 4))
        finally:
            self.qfcs._qf_ycbcra.extract_compact_provenance_cpu = orig_extract
            self.qfcs.register_latent_provenance = orig_register
            for cls in (_ReEntrantVAE, _Audio1DVAE, _Extra1DVAE):
                self.qfcs.uninstall_vae_provenance_hook(cls)

    # ── U06 + M06: LRU, dedup byte accounting, self-prop idempotency, GC, ABA & threads ──────────
    def test_provenance_registry_lru_dedup_self_prop_gc_aba_and_threads(self):
        import comfy.conds  # noqa: PLC0415

        # 1) Alias deduplication: 4 aliases -> 1 payload, 1x byte count (32x32x3 RGB = 3072 B)
        px = _make_textured_rgb(1, 32, 32, seed=41)
        lat0 = torch.zeros((1, 16, 4, 4))
        lat1 = torch.zeros((1, 16, 4, 4))
        lat2 = torch.zeros((1, 16, 4, 4))
        lat3 = torch.zeros((1, 16, 4, 4))
        self.assertTrue(self.qfcs.register_latent_provenance(lat0, px))
        self.qfcs.propagate_latent_provenance(lat0, lat1)
        self.qfcs.propagate_latent_provenance(lat1, lat2)
        self.qfcs.propagate_latent_provenance(lat2, lat3)
        st = self.qfcs._provenance_registry_stats()
        self.assertEqual(st["entries"], 4)
        self.assertEqual(st["payloads"], 1)
        self.assertEqual(st["total_bytes"], 3072)

        # 2) src is dst idempotent self-propagation (direct + CONDList batch=1 + concat CFG=1.0)
        luma_before = self.qfcs.lookup_latent_provenance(lat0)
        self.qfcs.propagate_latent_provenance(lat0, lat0)
        self.assertIs(self.qfcs.lookup_latent_provenance(lat0), luma_before)
        wrapped = self.qfcs.wrap_provenance_cond_list(comfy.conds.CONDList([lat0]))
        proc_b1 = wrapped.process_cond(batch_size=1)
        self.assertIs(proc_b1.cond[0], lat0)
        self.assertIs(self.qfcs.lookup_latent_provenance(proc_b1.cond[0]), luma_before)
        cat_cfg1 = proc_b1.concat([])
        self.assertIs(cat_cfg1[0], lat0)
        self.assertIs(self.qfcs.lookup_latent_provenance(cat_cfg1[0]), luma_before)

        # 3) GC auto-reclamation via weakref.finalize
        del lat0, lat1, lat2, lat3, wrapped, proc_b1, cat_cfg1
        gc.collect()
        st_after_gc = self.qfcs._provenance_registry_stats()
        self.assertEqual(st_after_gc["entries"], 0)
        self.assertEqual(st_after_gc["total_bytes"], 0)

        # 4) Entry-count LRU eviction (>128) & total-byte LRU eviction
        keep_lats = []
        for i in range(135):
            lt = torch.full((1, 4, 2, 2), float(i))
            keep_lats.append(lt)
            self.qfcs.register_latent_provenance(lt, _make_textured_rgb(1, 16, 16, seed=100 + i))
        self.assertLessEqual(self.qfcs._provenance_registry_stats()["entries"], 128)
        self.assertIsNone(self.qfcs.lookup_latent_provenance(keep_lats[0]), "oldest entry must be evicted")
        self.assertIsNotNone(self.qfcs.lookup_latent_provenance(keep_lats[-1]), "newest entry must survive")
        self.qfcs._clear_latent_provenance()
        keep_lats.clear()

        orig_tot = self.qfcs._PROVENANCE_MAX_TOTAL_BYTES
        try:
            self.qfcs._PROVENANCE_MAX_TOTAL_BYTES = 6144  # fits 2 entries of 32x32x3=3072 B
            t_a, t_b, t_c = torch.zeros(1), torch.zeros(1), torch.zeros(1)
            self.qfcs.register_latent_provenance(t_a, px)
            self.qfcs.register_latent_provenance(t_b, px)
            # Touch t_a so t_b becomes LRU
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(t_a))
            self.qfcs.register_latent_provenance(t_c, px)
            self.assertLessEqual(self.qfcs._provenance_registry_stats()["total_bytes"], 6144)
            self.assertIsNone(self.qfcs.lookup_latent_provenance(t_b))
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(t_a))
            self.assertIsNotNone(self.qfcs.lookup_latent_provenance(t_c))
        finally:
            self.qfcs._PROVENANCE_MAX_TOTAL_BYTES = orig_tot
            self.qfcs._clear_latent_provenance()

        # 5) id() reuse ABA guard: stale entry pointing to a different tensor at same tid
        target = torch.zeros((1, 4, 2, 2))
        other = torch.ones((1, 4, 2, 2))
        stale_payload = self.qfcs._ProvenancePayload(torch.zeros((1, 16, 16, 1), dtype=torch.uint8), 256)
        stale_payload.ref_keys.add(id(target))
        import weakref  # noqa: PLC0415

        fin = weakref.finalize(other, lambda: None)
        fin.atexit = False
        reg = self.qfcs._PROVENANCE_REGISTRY
        with reg._lock:
            reg._entries[id(target)] = self.qfcs._ProvenanceEntry(
                id(target), 999999, weakref.ref(other), stale_payload, fin
            )
            reg._total_bytes += 256
        self.assertIsNone(self.qfcs.lookup_latent_provenance(target), "ABA guard must reject stale id match")
        self.assertEqual(self.qfcs._provenance_registry_stats()["entries"], 0)
        self.assertEqual(self.qfcs._provenance_registry_stats()["total_bytes"], 0)

        # 6) 8-thread concurrent stress
        errors: list[Exception] = []

        def _worker(wid: int):
            try:
                local_px = _make_textured_rgb(1, 16, 16, seed=300 + wid)
                for step in range(25):
                    a = torch.zeros((1, 4, 2, 2))
                    b = torch.zeros((1, 4, 2, 2))
                    self.qfcs.register_latent_provenance(a, local_px)
                    self.qfcs.propagate_latent_provenance(a, a)
                    self.qfcs.propagate_latent_provenance(a, b)
                    _ = self.qfcs.lookup_latent_provenance(b)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_worker, range(8)))
        self.assertEqual(errors, [])
        gc.collect()
        self.assertGreaterEqual(self.qfcs._provenance_registry_stats()["total_bytes"], 0)

        # 7) M06 real mutation kills: drop ABA ref check & drop src is dst guard
        m_aba = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "                    if ent.ref() is tensor:\n"
            "                        self._entries.move_to_end(tid)\n"
            "                        return ent.payload\n"
            "                    self._remove_entry_locked(tid, detach_finalizer=True)",
            "                    if True:\n"
            "                        self._entries.move_to_end(tid)\n"
            "                        return ent.payload",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m06_aba",
        )
        t_new = torch.zeros((1, 4, 2, 2))
        t_old = torch.ones((1, 4, 2, 2))
        sp = m_aba._ProvenancePayload(torch.full((1, 16, 16, 1), 7, dtype=torch.uint8), 256)
        sp.ref_keys.add(id(t_new))
        f2 = weakref.finalize(t_old, lambda: None)
        f2.atexit = False
        m_aba._PROVENANCE_REGISTRY._entries[id(t_new)] = m_aba._ProvenanceEntry(
            id(t_new), 1, weakref.ref(t_old), sp, f2
        )
        self.assertIsNotNone(m_aba.lookup_latent_provenance(t_new), "M06 ABA mutant must falsely hit stale id")

        m_self = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "    def propagate(self, src: Any, dst: Any) -> None:\n"
            "        if src is dst:\n"
            "            return\n"
            "        if src is None or dst is None:\n"
            "            return\n"
            "        with self._lock:\n"
            "            payload = self.lookup_payload(src)\n"
            "            if payload is None:\n"
            "                return\n"
            "            self.bind_payload(dst, payload)",
            "    def propagate(self, src: Any, dst: Any) -> None:\n"
            "        if src is None or dst is None:\n"
            "            return\n"
            "        with self._lock:\n"
            "            self._remove_entry_locked(id(dst), detach_finalizer=True)\n"
            "            payload = self.lookup_payload(src)\n"
            "            if payload is None:\n"
            "                return\n"
            "            self.bind_payload(dst, payload)",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m06_self",
        )
        m_self_src = read_logical_source(ROOT, "qf_cond_select.py")
        self.assertIn("if src is dst:\n        return", m_self_src)
        x_t = torch.zeros((1, 4, 2, 2))
        m_self.register_latent_provenance(x_t, px)
        m_self._PROVENANCE_REGISTRY.propagate(x_t, x_t)
        self.assertIsNone(m_self.lookup_latent_provenance(x_t), "M06 self-prop mutant must self-evict x_t")

    # ── U07 + M03: H3 & H3-Image exact wiring order + pre-.to()/.contiguous() capture ────────────
    def test_h3_and_h3_image_auto_bind_exact_wiring_order(self):
        class _VidVAE(_FakeVideoVAE):
            pass

        self.qfcs.install_vae_provenance_hook(_VidVAE)
        try:
            vae = _VidVAE()
            # Use 320x320 (> 256x256 small-ref pixel exemption; 20x20 latent -> 10x10=100 > 64 tokens)
            px_kf0 = _make_textured_rgb(1, 320, 320, seed=51, quadrant="tl")
            px_kf1 = _make_textured_rgb(1, 320, 320, seed=52, quadrant="tr")
            px_imgA = _make_textured_rgb(1, 320, 320, seed=53, quadrant="tl")
            px_imgB = _make_textured_rgb(1, 320, 320, seed=54, quadrant="br")
            px_vid = _make_textured_rgb(5, 320, 320, seed=55, quadrant="bl")

            # Force non-contiguous latents via transpose so .contiguous() allocates a NEW tensor inside _begin()!
            def _make_noncontig(lat):
                nc = lat.permute(0, 1, 2, 4, 3).contiguous().permute(0, 1, 2, 4, 3)
                self.assertFalse(nc.is_contiguous())
                self.qfcs.propagate_latent_provenance(lat, nc)
                return nc

            kf0 = _make_noncontig(vae.encode(px_kf0))
            kf1 = _make_noncontig(vae.encode(px_kf1))
            imgA = _make_noncontig(vae.encode(px_imgA))
            imgB = _make_noncontig(vae.encode(px_imgB))
            vid0 = _make_noncontig(vae.encode(px_vid))
            audio_lat = torch.randn((1, 32, 2, 16))

            def _run_h3(order_refs):
                m, eng = self._make_h3_model()
                m.set_refs_speedup(True)
                m._stage_schedule({"sample_sigmas": [1.0, 0.7, 0.4, 0.2, 0.0]}, "H3")
                m._capture_cond_select_options({})
                av_payload = {
                    "keyframes": [
                        {"latent": kf0, "resolved_frame_index": 0},
                        {"latent": kf1, "resolved_frame_index": -1},
                    ],
                    "refs": order_refs,
                }
                x_v = torch.zeros((1, 24, 2, 4, 4), dtype=torch.bfloat16)
                x_a = torch.zeros((1, 32, 2, 16), dtype=torch.bfloat16)
                vemb = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
                m._begin(x_v, x_a, vemb, av_payload)
                return eng.lib.begin_opts[-1]

            opts_ab = _run_h3([
                {"kind": "image", "latent": imgA},
                {"kind": "audio", "audio_latent": audio_lat},
                {"kind": "image", "latent": imgB},
                {"kind": "video", "latent": vid0},
            ])
            opts_ba = _run_h3([
                {"kind": "image", "latent": imgB},
                {"kind": "audio", "audio_latent": audio_lat},
                {"kind": "image", "latent": imgA},
                {"kind": "video", "latent": vid0},
            ])

            conds_ab = opts_ab["av_conds"]
            conds_ba = opts_ba["av_conds"]
            # Indices: 0=kf0, 1=kf1, 2=img0, 3=audio(no mask!), 4=img1, 5=vid0
            self.assertIn("keep_mask_b64", conds_ab[0])
            self.assertIn("keep_mask_b64", conds_ab[1])
            self.assertIn("keep_mask_b64", conds_ab[2])
            self.assertNotIn("keep_mask_b64", conds_ab[3], "audio-only ref must have no keep_mask_b64")
            self.assertIn("keep_mask_b64", conds_ab[4])
            self.assertIn("keep_mask_b64", conds_ab[5])
            # Swapping [imgA, imgB] <-> [imgB, imgA] swaps conds[2] and conds[4] bit-for-bit!
            self.assertNotEqual(conds_ab[2]["keep_mask_b64"], conds_ab[4]["keep_mask_b64"])
            self.assertEqual(conds_ab[2]["keep_mask_b64"], conds_ba[4]["keep_mask_b64"])
            self.assertEqual(conds_ab[4]["keep_mask_b64"], conds_ba[2]["keep_mask_b64"])

            # Bit-identical to explicit manual wiring using the same uint8 luma order
            manual_att = self.qfcs.CondSelectAttachment(
                config=self.qfcs.build_loader_default_attachment(
                    is_video_model=True, num_steps=4, last_sigma=0.0
                ).config,
                reference_pixels=[
                    self.qfcs.lookup_latent_provenance(kf0),
                    self.qfcs.lookup_latent_provenance(kf1),
                    self.qfcs.lookup_latent_provenance(imgA),
                    self.qfcs.lookup_latent_provenance(imgB),
                    self.qfcs.lookup_latent_provenance(vid0),
                ],
                auto_bind=False,
            )
            manual_conds = [{k: v for k, v in c.items() if k != "keep_mask_b64"} for c in conds_ab]
            self.qfcs.build_av_cond_select_plan(manual_att, manual_conds, patch_hw=(2, 2))
            for idx in (0, 1, 2, 4, 5):
                self.assertEqual(conds_ab[idx]["keep_mask_b64"], manual_conds[idx]["keep_mask_b64"])

            # H3-Image with 3 image refs (320x320 above small-ref exemption)
            px_h3i = [_make_textured_rgb(1, 320, 320, seed=60 + i) for i in range(3)]
            lats_h3i = [_make_noncontig(vae.encode(p)) for p in px_h3i]
            mi, eng_i = self._make_h3_image_model()
            mi.set_refs_speedup(True)
            mi._sample_sigmas = [1.0, 0.5, 0.0]
            mi._num_steps = 2
            mi._bound_payload = {"refs": [{"kind": "image", "latent": lt} for lt in lats_h3i]}
            mi._capture_cond_select_options({})
            mi._begin(torch.zeros((1, 24, 1, 20, 20), dtype=torch.bfloat16), torch.zeros((1, 8, 16), dtype=torch.bfloat16))
            h3i_conds = eng_i.lib.begin_opts[-1]["av_conds"]
            self.assertEqual(len(h3i_conds), 3)
            for idx in range(3):
                self.assertIn("keep_mask_b64", h3i_conds[idx])
            self.assertNotIn("cond_select_schedule", eng_i.lib.begin_opts[-1])

            # M03 real mutation kill: move visual_orig_latents.append AFTER .contiguous() -> provenance missed!
            m_h3_mut = _exec_mutated_module(
                ROOT / "qf_h3_modelpatcher.py",
                "            for e in (pl.get(\"keyframes\") or []):\n"
                "                lat = e[\"latent\"]\n"
                "                visual_orig_latents.append(lat)\n"
                "                if not lat.is_cuda:\n"
                "                    lat = lat.to(x_video.device)\n"
                "                lat = lat.contiguous()",
                "            for e in (pl.get(\"keyframes\") or []):\n"
                "                lat = e[\"latent\"]\n"
                "                if not lat.is_cuda:\n"
                "                    lat = lat.to(x_video.device)\n"
                "                lat = lat.contiguous()\n"
                "                visual_orig_latents.append(lat)",
                pkg_name=self.pkg.__name__,
                mod_name="qf_h3_modelpatcher_m03",
            )
            import comfy.supported_models  # noqa: PLC0415

            eng_mut = _DummyEngine()
            cfg = self.qfmp.ensure_model_config_attrs(
                comfy.supported_models.MiniMaxH3({"image_model": "minimax_h3", "disable_unet_model_creation": True})
            )
            import qf_sol as _root_qf_sol  # noqa: PLC0415

            mm_mut = m_h3_mut.QFH3Model(cfg, eng_mut, device=torch.device("cpu"))
            mm_mut.set_attn_backend("i4xi8")
            mm_mut.set_sol_options(_root_qf_sol.from_loader(sparse_attn="off"))
            mm_mut.set_video_enhance(False)
            mm_mut.set_refs_speedup(True)
            mm_mut._stage_schedule({"sample_sigmas": [1.0, 0.5, 0.0]}, "H3")
            mm_mut._capture_cond_select_options({})
            mm_mut._begin(
                torch.zeros((1, 24, 2, 4, 4), dtype=torch.bfloat16),
                torch.zeros((1, 32, 2, 16), dtype=torch.bfloat16),
                torch.zeros((1, 8, 16), dtype=torch.bfloat16),
                {"keyframes": [{"latent": kf0, "resolved_frame_index": 0}], "refs": []},
            )
            self.assertNotIn(
                "keep_mask_b64",
                eng_mut.lib.begin_opts[-1]["av_conds"][0],
                "M03 mutant capturing post-.contiguous() tensor must lose provenance",
            )
        finally:
            self.qfcs.uninstall_vae_provenance_hook(_VidVAE)

    # ── U08: QI-2.1 & MOSS across process_latent_in / F.pad / process_cond / CFG concat ──────────
    def test_qi21_and_moss_provenance_across_pad_batch_and_cfg_concat(self):
        class _ImgVAE(_FakeImageVAE):
            latent_channels = 64

        self.qfcs.install_vae_provenance_hook(_ImgVAE)
        try:
            vae = _ImgVAE()
            pxA = _make_textured_rgb(1, 320, 320, seed=71, quadrant="tl")
            pxB = _make_textured_rgb(1, 320, 320, seed=72, quadrant="br")
            rawA = vae.encode(pxA)
            rawB = vae.encode(pxB)

            # QI-2.1 multi-ref + batch=1 / batch=2 / CFG=1.0 / CFG>1 shared refs
            qi, qi_eng = self._make_qi21_model()
            orig_load_lib = self.qfe.load_lib
            self.qfe.load_lib = lambda device_id=None: qi_eng.lib
            try:
                cross = torch.zeros((1, 8, 16))
                pos_out = qi.extra_conds(cross_attn=cross, reference_latents=[rawA, rawB])
                neg_out = qi.extra_conds(cross_attn=cross, reference_latents=[rawA, rawB])
                self.assertEqual(type(pos_out["ref_latents"]), type(neg_out["ref_latents"]))

                # CFG=1.0, batch=1
                p_b1 = pos_out["ref_latents"].process_cond(batch_size=1)
                refs_cfg1 = p_b1.concat([])
                # batch=2
                p_b2 = pos_out["ref_latents"].process_cond(batch_size=2)
                # CFG>1 concat
                refs_cfg_gt1 = pos_out["ref_latents"].concat([neg_out["ref_latents"]])

                att = self.qfcs.build_loader_default_attachment(is_video_model=False)
                for label, refs in [("cfg1", refs_cfg1), ("batch2", p_b2.cond), ("cfg_gt1", refs_cfg_gt1)]:
                    opts = self.qfcs.build_step_ref_session_opts(att, refs)
                    self.assertIn("step_ref_keep_masks", opts, label)
                    self.assertEqual(len(opts["step_ref_keep_masks"]), 2, label)
                    self.assertNotEqual(
                        opts["step_ref_keep_masks"][0]["keep_mask_b64"],
                        opts["step_ref_keep_masks"][1]["keep_mask_b64"],
                        label,
                    )

                # ReferenceLatent swapped order [rawB, rawA] swaps masks bit-for-bit
                swap_out = qi.extra_conds(cross_attn=cross, reference_latents=[rawB, rawA])
                opts_ab = self.qfcs.build_step_ref_session_opts(att, refs_cfg1)
                opts_ba = self.qfcs.build_step_ref_session_opts(att, swap_out["ref_latents"].concat([]))
                self.assertEqual(
                    opts_ab["step_ref_keep_masks"][0]["keep_mask_b64"],
                    opts_ba["step_ref_keep_masks"][1]["keep_mask_b64"],
                )
                self.assertEqual(
                    opts_ab["step_ref_keep_masks"][1]["keep_mask_b64"],
                    opts_ba["step_ref_keep_masks"][0]["keep_mask_b64"],
                )
            finally:
                self.qfe.load_lib = orig_load_lib

            # MOSS-Image: process_latent_in + F.pad (32->64 ch) + dual TextEncodeMOSSImageEdit same-image CFG>1
            moss, moss_eng = self._make_moss_model(in_channels=64, latent_channels=32)

            class _MossVAE(_FakeImageVAE):
                def encode(self, pixel_samples):
                    c = self.vae_encode_crop_pixels(pixel_samples)
                    return torch.randn((1, 32, int(c.shape[1]) // 8, int(c.shape[2]) // 8))

            self.qfcs.install_vae_provenance_hook(_MossVAE)
            try:
                mvae = _MossVAE()
                # Two independent encode calls on the SAME pixel image (distinct payloads, identical luma_u8!)
                pos_raw = mvae.encode(pxA)
                neg_raw = mvae.encode(pxA)
                self.assertIsNot(pos_raw, neg_raw)
                p_pos = self.qfcs._PROVENANCE_REGISTRY.lookup_payload(pos_raw)
                p_neg = self.qfcs._PROVENANCE_REGISTRY.lookup_payload(neg_raw)
                self.assertIsNot(p_pos, p_neg)

                # Run QFMossImageModel.extra_conds body (stubbing super().extra_conds and load_lib)
                orig_super = self.qfmp.QFImageSessionModel.extra_conds
                orig_load_lib_moss = self.qfe.load_lib
                self.qfmp.QFImageSessionModel.extra_conds = lambda _self, **kw: {}
                self.qfe.load_lib = lambda device_id=None: moss_eng.lib
                try:
                    m_pos = moss.extra_conds(cross_attn=cross, reference_latents=[pos_raw])
                    m_neg = moss.extra_conds(cross_attn=cross, reference_latents=[neg_raw])
                finally:
                    self.qfmp.QFImageSessionModel.extra_conds = orig_super
                    self.qfe.load_lib = orig_load_lib_moss

                self.assertEqual(int(m_pos["ref_latents"].cond[0].shape[1]), 64, "F.pad widened to 64ch")
                cat_moss = m_pos["ref_latents"].concat([m_neg["ref_latents"]])
                self.assertIsNotNone(self.qfcs.lookup_latent_provenance(cat_moss[0]))
                m_opts = self.qfcs.build_step_ref_session_opts(att, cat_moss)
                self.assertEqual(len(m_opts["step_ref_keep_masks"]), 1)
                opts_a_single = self.qfcs.build_step_ref_session_opts(att, [refs_cfg1[0]])
                self.assertEqual(
                    m_opts["step_ref_keep_masks"][0]["keep_mask_b64"],
                    opts_a_single["step_ref_keep_masks"][0]["keep_mask_b64"],
                )
            finally:
                self.qfcs.uninstall_vae_provenance_hook(_MossVAE)
        finally:
            self.qfcs.uninstall_vae_provenance_hook(_ImgVAE)

    # ── U09 + M04: CFG concat conflict/missing + _stage_schedule stale sigma reset ───────────────
    def test_cfg_concat_conflict_and_stage_schedule_stale_sigma_reset(self):
        import comfy.conds  # noqa: PLC0415

        pxA = _make_textured_rgb(1, 64, 64, seed=81)
        pxB = _make_textured_rgb(1, 64, 64, seed=82)
        latA = torch.randn((1, 16, 8, 8))
        latB = torch.randn((1, 16, 8, 8))
        lat_missing = torch.randn((1, 16, 8, 8))
        self.qfcs.register_latent_provenance(latA, pxA)
        self.qfcs.register_latent_provenance(latB, pxB)

        handler = _CapturingHandler()
        self.qfcs._log.addHandler(handler)
        try:
            # 1) Pos != Neg different images -> warning + fail-open (no provenance on concat output)
            c_pos = self.qfcs.wrap_provenance_cond_list(comfy.conds.CONDList([latA]))
            c_neg = self.qfcs.wrap_provenance_cond_list(comfy.conds.CONDList([latB]))
            cat_diff = c_pos.concat([c_neg])
            self.assertIsNone(self.qfcs.lookup_latent_provenance(cat_diff[0]))
            self.assertTrue(any("differs across branches" in m for m in handler.messages))

            # 2) One branch missing provenance -> warning + fail-open
            handler.messages.clear()
            c_miss = self.qfcs.wrap_provenance_cond_list(comfy.conds.CONDList([lat_missing]))
            cat_miss = c_pos.concat([c_miss])
            self.assertIsNone(self.qfcs.lookup_latent_provenance(cat_miss[0]))
            self.assertTrue(any("missing on one or more branches" in m for m in handler.messages))

            att = self.qfcs.build_loader_default_attachment(is_video_model=False)
            self.assertEqual(self.qfcs.build_step_ref_select_plan(att, cat_diff), (None, None))
            self.assertEqual(self.qfcs.build_step_ref_select_plan(att, cat_miss), (None, None))
        finally:
            self.qfcs._log.removeHandler(handler)

        # 3) _stage_schedule exception path MUST reset stale non-zero _stage_last_sigma to None
        m, _ = self._make_h3_model()
        m.set_refs_speedup(True)
        m._stage_schedule({"sample_sigmas": [1.0, 0.7, 0.42]}, "H3")
        self.assertAlmostEqual(m._stage_last_sigma, 0.42, places=5)
        # Non-numeric sigmas of len 5 (num_steps=4) hit except and return None
        ret = m._stage_schedule({"sample_sigmas": ["x0", "x1", "x2", "x3", "x4"]}, "H3")
        self.assertIsNone(ret)
        self.assertIsNone(m._stage_last_sigma, "stale non-zero _stage_last_sigma must reset to None on except")
        resolved = m._resolve_cond_select_options({})
        self.assertEqual(resolved.config.schedule_mode, "prefix_sparse_tail_full")
        self.assertEqual(resolved.config.dense_tail_steps, 1)

        # 4) M04 real mutation kill: remove multi-branch consensus check in _QFProvenanceCONDList.concat
        m_cfg_mut = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "                    if any(p is None for p in payloads):",
            "                    if False:\n"
            "                        pass\n"
            "                    _PROVENANCE_REGISTRY.bind_payload(dst, payloads[0])\n"
            "                    continue\n"
            "                    if any(p is None for p in payloads):",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m04",
        )
        m_cfg_mut.register_latent_provenance(latA, pxA)
        m_cfg_mut.register_latent_provenance(latB, pxB)
        mp = m_cfg_mut.wrap_provenance_cond_list(comfy.conds.CONDList([latA]))
        mn = m_cfg_mut.wrap_provenance_cond_list(comfy.conds.CONDList([latB]))
        self.assertIsNotNone(
            m_cfg_mut.lookup_latent_provenance(mp.concat([mn])[0]),
            "M04 mutant must falsely propagate provenance on conflicting CFG branches",
        )

    # ── U10: 0-ref T2I/T2V, pure LoadLatent, and mixed provenance ────────────────────────────────
    def test_auto_bind_zero_ref_loadlatent_and_mixed_provenance(self):
        att_v = self.qfcs.build_loader_default_attachment(is_video_model=True, num_steps=4, last_sigma=0.0)
        att_i = self.qfcs.build_loader_default_attachment(is_video_model=False)

        # 0 visual refs (T2V / audio-only / T2I)
        self.assertEqual(self.qfcs.build_av_cond_select_plan(att_v, [], patch_hw=(2, 2)), (None, None))
        audio_only = [{"kind": "audio", "audio_latent_dims": [1, 32, 2, 16]}]
        self.assertEqual(self.qfcs.build_av_cond_select_plan(att_v, audio_only, patch_hw=(2, 2)), (None, None))
        self.assertEqual(self.qfcs.build_step_ref_select_plan(att_i, []), (None, None))

        # Pure LoadLatent (no provenance) -> fail-open (None, None)
        unreg0 = torch.randn((1, 24, 1, 4, 4))
        unreg1 = torch.randn((1, 16, 8, 8))
        conds_unreg = [{"kind": "image", "latent_dims": [1, 24, 1, 4, 4]}]
        self.assertEqual(
            self.qfcs.build_av_cond_select_plan(att_v, conds_unreg, patch_hw=(2, 2), visual_orig_latents=[unreg0]),
            (None, None),
        )
        self.assertNotIn("keep_mask_b64", conds_unreg[0])
        self.assertEqual(self.qfcs.build_step_ref_select_plan(att_i, [unreg1]), (None, None))

        # Mixed provenance: ref0 has VAE provenance, ref1 is LoadLatent (320x320 above small-ref exemption)
        px0 = _make_textured_rgb(1, 320, 320, seed=91)
        reg_v = torch.randn((1, 24, 1, 20, 20))
        reg_i = torch.randn((1, 16, 20, 20))
        self.qfcs.register_latent_provenance(reg_v, px0)
        self.qfcs.register_latent_provenance(reg_i, px0)

        handler = _CapturingHandler()
        self.qfcs._log.addHandler(handler)
        try:
            conds_mix = [
                {"kind": "image", "latent_dims": [1, 24, 1, 20, 20]},
                {"kind": "image", "latent_dims": [1, 24, 1, 20, 20]},
            ]
            _, sched = self.qfcs.build_av_cond_select_plan(
                att_v, conds_mix, patch_hw=(2, 2), visual_orig_latents=[reg_v, unreg0]
            )
            self.assertIn("keep_mask_b64", conds_mix[0])
            self.assertNotIn("keep_mask_b64", conds_mix[1])
            self.assertEqual(sched, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})

            masks_mix, sched_i = self.qfcs.build_step_ref_select_plan(att_i, [reg_i, unreg1])
            self.assertIsNone(sched_i)
            self.assertEqual(len(masks_mix), 2)
            self.assertIsInstance(masks_mix[0], dict)
            self.assertIn("keep_mask_b64", masks_mix[0])
            self.assertIsNone(masks_mix[1])
            self.assertGreaterEqual(len(handler.messages), 2)
        finally:
            self.qfcs._log.removeHandler(handler)

    # ── U11 + M05: H3 step/stage adaptive schedule matrix + live _begin ──────────────────────────
    def test_loader_recipe_and_h3_step_stage_schedule_matrix(self):
        cases = [
            (4, 0.0, ("prefix_sparse_tail_full", 1)),
            (6, 0.0, ("prefix_sparse_tail_full", 2)),
            (7, 0.0, ("prefix_sparse_tail_full", 2)),
            (10, 0.0, ("prefix_sparse_tail_full", 2)),
            (1, 0.55, ("static", 0)),
            (3, 0.0, ("prefix_sparse_tail_full", 1)),
            (3, 0.42, ("static", 0)),
            (1, 0.0, ("static", 0)),
            (2, 0.0, ("prefix_sparse_tail_full", 1)),
            (5, 0.0, ("prefix_sparse_tail_full", 1)),
            (4, None, ("prefix_sparse_tail_full", 1)),
            (6, None, ("prefix_sparse_tail_full", 2)),
            (0, 0.0, ("static", 0)),
        ]
        for steps, last_sig, want in cases:
            self.assertEqual(
                self.qfcs.resolve_loader_h3_schedule(steps, last_sig),
                want,
                f"mismatch for steps={steps}, last_sigma={last_sig}",
            )
        # Image family: Qwen-Image-2.1 (has_exact_prefix_cache=True) ALWAYS static/0;
        # non-prefix-cache image models use prefix_sparse_tail_full/1 for terminal steps >= 4.
        for steps, last_sig, want_img in [
            (4, 0.0, ("prefix_sparse_tail_full", 1)),
            (6, 0.0, ("prefix_sparse_tail_full", 1)),
            (20, 0.0, ("prefix_sparse_tail_full", 1)),
            (3, 0.4, ("static", 0)),
        ]:
            att_img = self.qfcs.build_loader_default_attachment(
                is_video_model=False, num_steps=steps, last_sigma=last_sig
            )
            self.assertEqual((att_img.config.schedule_mode, att_img.config.dense_tail_steps), want_img)
            self.assertTrue(att_img.auto_bind)
            self.assertEqual(att_img.config.tau_m, self.qfcs.DEFAULT_TAU_M)
            self.assertEqual(att_img.config.image_tau_r, self.qfcs.DEFAULT_IMAGE_TAU_R)
            att_qi21 = self.qfcs.build_loader_default_attachment(
                is_video_model=False, num_steps=steps, last_sigma=last_sig, has_exact_prefix_cache=True
            )
            self.assertEqual((att_qi21.config.schedule_mode, att_qi21.config.dense_tail_steps), ("static", 0))

        # Live QFH3Model._begin check across 4-step, 6-step, 1+3 Stage 1 & Stage 2 (above small-ref exemption)
        px = _make_textured_rgb(1, 320, 320, seed=101)
        kf = torch.randn((1, 24, 1, 20, 20))
        self.qfcs.register_latent_provenance(kf, px)

        def _begin_with_sigmas(sigmas):
            m, eng = self._make_h3_model()
            m.set_refs_speedup(True)
            m._stage_schedule({"sample_sigmas": sigmas}, "H3")
            m._capture_cond_select_options({})
            m._begin(
                torch.zeros((1, 24, 2, 20, 20), dtype=torch.bfloat16),
                torch.zeros((1, 32, 2, 16), dtype=torch.bfloat16),
                torch.zeros((1, 8, 16), dtype=torch.bfloat16),
                {"keyframes": [{"latent": kf, "resolved_frame_index": 0}], "refs": []},
            )
            return eng.lib.begin_opts[-1]

        o_4 = _begin_with_sigmas([1.0, 0.75, 0.5, 0.25, 0.0])
        self.assertEqual(o_4["cond_select_schedule"], {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})
        o_6 = _begin_with_sigmas([1.0, 0.85, 0.7, 0.5, 0.3, 0.15, 0.0])
        self.assertEqual(o_6["cond_select_schedule"], {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})
        o_8 = _begin_with_sigmas([1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0])
        self.assertEqual(o_8["cond_select_schedule"], {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2})
        o_s1 = _begin_with_sigmas([1.0, 0.55])
        self.assertNotIn("cond_select_schedule", o_s1)
        self.assertIn("keep_mask_b64", o_s1["av_conds"][0])
        o_s2 = _begin_with_sigmas([0.55, 0.35, 0.15, 0.0])
        self.assertNotIn("cond_select_schedule", o_s2)
        o_s2_4 = _begin_with_sigmas([0.55, 0.4, 0.25, 0.1, 0.0])
        self.assertEqual(o_s2_4["cond_select_schedule"], {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})

        # M05 real mutation kills:
        m_sched = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "    if last_sigma is not None and float(last_sigma) > _cfg._TERMINAL_SIGMA_EPS:\n"
            "        return (\"static\", 0)",
            "    if False:\n        return (\"static\", 0)",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m05_stage1",
        )
        self.assertNotEqual(
            m_sched.resolve_loader_h3_schedule(3, 0.42),
            ("static", 0),
            "M05 Stage-1 mutant must fail non-terminal static/0 check",
        )
        m_mp = _exec_mutated_module(
            ROOT / "qf_modelpatcher.py",
            "        self._num_steps = len(sigmas) - 1\n"
            "        self._stage_last_sigma = None",
            "        self._num_steps = len(sigmas) - 1",
            pkg_name=self.pkg.__name__,
            mod_name="qf_modelpatcher_m05_stale",
        )
        stub = m_mp.QFSessionModelMixin()
        stub._stage_schedule({"sample_sigmas": [1.0, 0.42]}, "H3")
        stub._stage_schedule({"sample_sigmas": ["bad", "bad"]}, "H3")
        self.assertIsNotNone(stub._stage_last_sigma, "M05 stale-sigma mutant must leak 0.42")

    # ── U12 + M01 + M02: 12-row strict precedence, LoRA & branch isolation ───────────────────────
    def test_strict_override_precedence_lora_and_branch_isolation(self):
        cs_node = self.qfcs.QuantFuncConditionSelect()
        px_explicit = _make_textured_rgb(1, 64, 64, seed=111)
        px_vae = _make_textured_rgb(1, 64, 64, seed=112)
        lat_vae = torch.randn((1, 16, 8, 8))
        self.qfcs.register_latent_provenance(lat_vae, px_vae)

        def _make_loader_patcher(refs_on: bool, *, rebuildable: bool = True):
            m, _ = self._make_qi21_model()
            m.set_refs_speedup(refs_on)
            return _DummyPatcher(
                m, rebuildable=rebuildable, factory=lambda: self._make_qi21_model()[0], qfmp=self.qfmp
            )

        def _apply_lora(p: _DummyPatcher):
            # Mimics QuantFuncNativeLoRA rebuild inheriting _SESSION_DIALS + comfy model_options
            rebuild = self.qfmp.rebuild_of(p)
            rebuilt = rebuild(list(self.qfmp.lora_stack_of(p)) + [("lora.safetensors", 1.0)])
            return rebuilt.adopt_comfy_state_from(p)

        def _resolve(p: _DummyPatcher):
            to = (p.model_options or {}).get("transformer_options")
            return p.model._resolve_cond_select_options(to)

        # Row 1: Loader(F) -> None
        self.assertIsNone(_resolve(_make_loader_patcher(False)))

        # Row 2: Loader(T) -> auto_bind=True
        p2 = _make_loader_patcher(True)
        r2 = _resolve(p2)
        self.assertTrue(r2.config.enabled and r2.auto_bind)

        # Row 3: Loader(T) -> LoRA -> auto_bind=True inherited via _SESSION_DIALS
        p3 = _apply_lora(_make_loader_patcher(True))
        r3 = _resolve(p3)
        self.assertTrue(r3.config.enabled and r3.auto_bind)

        # Row 4: Loader(T) -> CS(enabled=F) -> completely OFF
        p4 = cs_node.apply(_make_loader_patcher(True), enabled=False)[0]
        r4 = _resolve(p4)
        self.assertFalse(r4.config.enabled)
        self.assertFalse(r4.auto_bind)
        # Even without transformer_options (Tier 2 only), _cond_select_options overrides _loader_refs_speedup!
        self.assertFalse(p4.model._resolve_cond_select_options(None).config.enabled)

        # Row 5: Loader(T) -> CS(enabled=F) -> LoRA -> completely OFF
        p5 = _apply_lora(p4)
        self.assertFalse(_resolve(p5).config.enabled)
        self.assertFalse(p5.model._resolve_cond_select_options(None).config.enabled)

        # Row 6: Loader(T) -> LoRA -> CS(enabled=F) -> completely OFF
        p6 = cs_node.apply(_apply_lora(_make_loader_patcher(True)), enabled=False)[0]
        self.assertFalse(_resolve(p6).config.enabled)

        # Row 7: Loader(T) -> CS(enabled=T, custom) -> exact node config, zero merge
        p7 = cs_node.apply(_make_loader_patcher(True), enabled=True, residual_threshold=4.25, reference_pixels=px_explicit)[0]
        r7 = _resolve(p7)
        self.assertTrue(r7.config.enabled)
        self.assertFalse(r7.auto_bind)
        self.assertAlmostEqual(r7.config.image_tau_r, 4.25)

        # Row 8: Loader(T) -> CS(enabled=T, no pixels) -> MUST raise ValueError (fail-closed, ZERO fallback to VAE!)
        p8 = cs_node.apply(_make_loader_patcher(True), enabled=True)[0]
        r8 = _resolve(p8)
        self.assertFalse(r8.auto_bind)
        with self.assertRaisesRegex(ValueError, "latent fallback is forbidden"):
            self.qfcs.build_step_ref_select_plan(r8, [lat_vae])
        with self.assertRaisesRegex(ValueError, "latent fallback is forbidden"):
            self.qfcs.build_av_cond_select_plan(
                r8,
                [{"kind": "image", "latent_dims": [1, 24, 1, 4, 4]}],
                patch_hw=(2, 2),
                visual_orig_latents=[lat_vae],
            )

        # Row 9: Loader(T) -> CS(enabled=T) -> LoRA -> keeps explicit node config
        p9 = _apply_lora(p7)
        r9 = _resolve(p9)
        self.assertFalse(r9.auto_bind)
        self.assertAlmostEqual(r9.config.image_tau_r, 4.25)

        # Row 10: Loader(F) -> CS(enabled=T) -> explicit node active
        p10 = cs_node.apply(_make_loader_patcher(False), enabled=True, reference_pixels=px_explicit)[0]
        r10 = _resolve(p10)
        self.assertTrue(r10.config.enabled and not r10.auto_bind)

        # Row 11: Branched rebuildable m0 = Loader(T) -> A(m0), B(CS F), C(CS T tau=4.0)
        m0 = _make_loader_patcher(True, rebuildable=True)
        br_b = cs_node.apply(m0, enabled=False)[0]
        br_c = cs_node.apply(m0, enabled=True, residual_threshold=4.0, reference_pixels=px_explicit)[0]
        self.assertTrue(_resolve(m0).auto_bind)
        self.assertIsNone(m0.model._cond_select_options)
        self.assertFalse(_resolve(br_b).config.enabled)
        self.assertAlmostEqual(_resolve(br_c).config.image_tau_r, 4.0)
        self.assertFalse(_resolve(br_c).auto_bind)

        # Row 12: Non-rebuildable stub (rebuild_of(m0) is None) branch isolation
        m0_nr = _make_loader_patcher(True, rebuildable=False)
        br_nr_b = cs_node.apply(m0_nr, enabled=False)[0]
        self.assertTrue(_resolve(m0_nr).auto_bind, "Branch A must still use Loader default")
        self.assertFalse(_resolve(br_nr_b).config.enabled, "Branch B must be OFF via Tier 1")

        # Explicit transformer_options={"qf_cond_select": None} overrides Loader(T)
        self.assertIsNone(m0.model._resolve_cond_select_options({"qf_cond_select": None}))

        # M01 real mutation kill: weakening Tier 2 check to `explicit.config.enabled` lets Loader(T) override CS(F)!
        m_mp_m01 = _exec_mutated_module(
            ROOT / "qf_modelpatcher.py",
            "        explicit = getattr(self, \"_cond_select_options\", None)\n"
            "        if explicit is not None:\n"
            "            return explicit",
            "        explicit = getattr(self, \"_cond_select_options\", None)\n"
            "        if explicit is not None and explicit.config.enabled:\n"
            "            return explicit",
            pkg_name=self.pkg.__name__,
            mod_name="qf_modelpatcher_m01",
        )
        mm01 = m_mp_m01.QFSessionModelMixin()
        mm01._SUPPORTS_COND_SELECT = True
        mm01.set_refs_speedup(True)
        mm01._cond_select_options = p4.model._cond_select_options
        self.assertTrue(
            mm01._resolve_cond_select_options(None).config.enabled,
            "M01 mutant must fail to respect CS(enabled=False)",
        )

        # M02 real mutation kill: removing `if attachment.auto_bind:` makes CS(T, no pixels) silently fall back!
        m_cs_m02 = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "    if attachment.auto_bind:\n"
            "        px_sources = [lookup_latent_provenance(ref) for ref in refs]",
            "    if True:\n"
            "        px_sources = [lookup_latent_provenance(ref) for ref in refs]",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m02",
        )
        m_cs_m02.register_latent_provenance(lat_vae, px_vae)
        r8_mut = m_cs_m02.CondSelectAttachment(
            config=m_cs_m02.ConditionSelectConfig(enabled=True),
            reference_pixels=None,
            auto_bind=False,
        )
        masks_m02, _ = m_cs_m02.build_step_ref_select_plan(r8_mut, [lat_vae])
        self.assertIsNotNone(masks_m02, "M02 mutant must silently fall back instead of raising ValueError")

    # ── U13: ComfyUI execution cache simulation (refs_speedup False -> True) ─────────────────────
    def test_cached_conditioning_toggle_false_to_true(self):
        class _CacheVAE(_FakeImageVAE):
            latent_channels = 64

        self.qfcs.install_vae_provenance_hook(_CacheVAE)
        try:
            vae = _CacheVAE()
            px = _make_textured_rgb(1, 320, 320, seed=131)
            # First run: encode once while refs_speedup=False
            cached_lat = vae.encode(px)
            m, eng = self._make_qi21_model()
            orig_load_lib = self.qfe.load_lib
            self.qfe.load_lib = lambda device_id=None: eng.lib
            try:
                m.set_refs_speedup(False)
                cross = torch.zeros((1, 8, 16), dtype=torch.bfloat16)
                out_cond = m.extra_conds(cross_attn=cross, reference_latents=[cached_lat])
                cached_ref_cond = out_cond["ref_latents"]
                m._begin_ref_latents = cached_ref_cond.concat([])
                m._num_steps = 4
                m._capture_cond_select_options({})
                m._begin(torch.zeros((1, 16, 8, 8), dtype=torch.bfloat16), cross)
                self.assertNotIn("step_ref_keep_masks", eng.lib.begin_opts[-1])

                # Second run: switch refs_speedup=True WITHOUT re-calling vae.encode()
                m.set_refs_speedup(True)
                m._begin_ref_latents = cached_ref_cond.concat([])
                m._capture_cond_select_options({})
                m._begin(torch.zeros((1, 16, 8, 8), dtype=torch.bfloat16), cross)
                self.assertIn("step_ref_keep_masks", eng.lib.begin_opts[-1])
                self.assertEqual(len(eng.lib.begin_opts[-1]["step_ref_keep_masks"]), 1)
            finally:
                self.qfe.load_lib = orig_load_lib
        finally:
            self.qfcs.uninstall_vae_provenance_hook(_CacheVAE)

    # ── U17 + M09: encode_tiled temporal crop alignment & skip guards ────────────────────────────
    def test_encode_tiled_temporal_crop_and_skip_guards(self):
        class _TiledVidVAE(_FakeVideoVAE):
            pass

        self.qfcs.install_vae_provenance_hook(_TiledVidVAE)
        try:
            px11 = _make_textured_rgb(11, 32, 32, seed=171)  # downscale->3, upscale->9

            # handles_tiling=False -> truncated to maximum=9 (4:2:0 compact tuple)
            v_stock = _TiledVidVAE(handles_tiling=False, crop_input=True)
            lat_stock = v_stock.encode_tiled(px11)
            l_stock = self.qfcs.lookup_latent_provenance(lat_stock)
            self.assertIsNotNone(l_stock)
            self.assertTrue(self.qfcs._qf_ycbcra.is_ycbcr420_provenance(l_stock))
            self.assertEqual(int(l_stock[1].shape[0]), 9)

            # handles_tiling=True (_QuantFuncH3ComfyVAE semantics) -> full T=11 preserved
            v_owned = _TiledVidVAE(handles_tiling=True, crop_input=True)
            lat_owned = v_owned.encode_tiled(px11)
            l_owned = self.qfcs.lookup_latent_provenance(lat_owned)
            self.assertIsNotNone(l_owned)
            self.assertTrue(self.qfcs._qf_ycbcra.is_ycbcr420_provenance(l_owned))
            self.assertEqual(int(l_owned[1].shape[0]), 11)

            # crop_input=False preserves odd spatial dims (37x53, 3-ch RGB)
            px_odd = _make_textured_rgb(1, 37, 53, seed=172)
            v_nocrop = _TiledVidVAE(handles_tiling=True, crop_input=False)
            lat_nocrop = v_nocrop.encode(px_odd)
            l_nocrop = self.qfcs.lookup_latent_provenance(lat_nocrop)
            self.assertEqual(tuple(l_nocrop.shape), (1, 37, 53, 3))

            # Non-4-D input (3-D / 5-D) and non-4-D/5-D output (3-D) safely skipped
            class _OddShapeVAE:
                latent_dim = 2

                def encode(self, pixel_samples):
                    return torch.zeros((1, 16, 4))  # 3-D output

            self.qfcs.install_vae_provenance_hook(_OddShapeVAE)
            try:
                ov = _OddShapeVAE()
                self.assertIsNone(self.qfcs.lookup_latent_provenance(ov.encode(torch.zeros((32, 32, 3)))))
                self.assertIsNone(self.qfcs.lookup_latent_provenance(ov.encode(torch.zeros((1, 1, 32, 32, 3)))))
                self.assertIsNone(self.qfcs.lookup_latent_provenance(ov.encode(torch.zeros((1, 32, 32, 3)))))
            finally:
                self.qfcs.uninstall_vae_provenance_hook(_OddShapeVAE)

            # M09 real mutation kills:
            # Mutant A: drop temporal crop -> handles_tiling=False wrongly keeps T=11
            m_no_crop = _exec_mutated_module(
                ROOT / "qf_cond_select.py",
                "                    if maximum < int(cropped.shape[0]):\n"
                "                        cropped = cropped[:maximum]",
                "                    pass",
                pkg_name=self.pkg.__name__,
                mod_name="qf_cond_select_m09_a",
            )
            class _VA(_FakeVideoVAE):
                pass
            m_no_crop.install_vae_provenance_hook(_VA)
            lat_ma = _VA(handles_tiling=False).encode_tiled(px11)
            self.assertEqual(int(m_no_crop.lookup_latent_provenance(lat_ma)[1].shape[0]), 11)

            # Mutant B: drop handles_tiling check -> handles_tiling=True wrongly truncates to T=9
            m_over_crop = _exec_mutated_module(
                ROOT / "qf_cond_select.py",
                "        if tiled and is_video_vae and not bool(getattr(vae, \"handles_tiling\", False)):",
                "        if tiled and is_video_vae:",
                pkg_name=self.pkg.__name__,
                mod_name="qf_cond_select_m09_b",
            )
            class _VB(_FakeVideoVAE):
                pass
            m_over_crop.install_vae_provenance_hook(_VB)
            lat_mb = _VB(handles_tiling=True).encode_tiled(px11)
            self.assertEqual(int(m_over_crop.lookup_latent_provenance(lat_mb)[1].shape[0]), 9)

            # v0.0.27 Track D7: truncates_unaligned_video_frames=True truncates untiled video encode too,
            # while handles_tiling=True without truncates_unaligned_video_frames still keeps full T=11.
            class _FastTruncVidVAE(_FakeVideoVAE):
                truncates_unaligned_video_frames = True

            self.qfcs.install_vae_provenance_hook(_FastTruncVidVAE)
            try:
                lat_ft_untiled = _FastTruncVidVAE(handles_tiling=True).encode(px11)
                self.assertEqual(int(self.qfcs.lookup_latent_provenance(lat_ft_untiled)[1].shape[0]), 9)
                lat_ft_tiled = _FastTruncVidVAE(handles_tiling=True).encode_tiled(px11)
                self.assertEqual(int(self.qfcs.lookup_latent_provenance(lat_ft_tiled)[1].shape[0]), 9)
            finally:
                self.qfcs.uninstall_vae_provenance_hook(_FastTruncVidVAE)

            # v0.0.27: ref_patch_size=2 halves spatial token grid (20x20 latent -> 10x10 = 100 tokens > 64 exemption)
            px_img = _make_textured_rgb(1, 320, 320, seed=277)
            ref_lat = torch.randn((1, 16, 20, 20))
            self.qfcs.register_latent_provenance(ref_lat, px_img)
            att_p2 = self.qfcs.CondSelectAttachment(
                config=self.qfcs.ConditionSelectConfig(
                    enabled=True, provider="native_mb", mode="priority", target_drop_ratio=0.5
                ),
                auto_bind=True,
            )
            plan_p2 = self.qfcs.build_step_ref_session_opts(
                att_p2,
                [ref_lat],
                ref_patch_size=2,
            )
            self.assertIn("step_ref_keep_masks", plan_p2)
            self.assertEqual(plan_p2["step_ref_keep_masks"][0]["orig_tokens"], 100)
        finally:
            self.qfcs.uninstall_vae_provenance_hook(_TiledVidVAE)

    # ── U18 + M10: Legacy engine < 0.0.26 capability gate ────────────────────────────────────────
    def test_legacy_engine_cond_select_capability_gate(self):
        orig_assert = self.qfe.assert_engine_supports_cond_select

        def _legacy_gate(lib, feature="condition selection"):
            ver = lib.qf_version().decode("utf-8")
            if ver < "0.0.26":
                raise RuntimeError(f"qf_native: {feature} requires engine >= 0.0.26 (got {ver})")

        self.qfe.assert_engine_supports_cond_select = _legacy_gate
        try:
            # 1) 0-ref T2I (QI-2.1) & 0-ref T2V (H3) with refs_speedup=True pass cleanly on legacy engine 0.0.25
            qi, eng_qi = self._make_qi21_model(engine=_DummyEngine(version=b"0.0.25"))
            qi.set_refs_speedup(True)
            qi._num_steps = 4
            qi._begin_ref_latents = None
            qi._capture_cond_select_options({})
            qi._begin(torch.zeros((1, 16, 8, 8), dtype=torch.bfloat16), torch.zeros((1, 8, 16), dtype=torch.bfloat16))
            self.assertFalse(self.qfe.options_use_cond_select(eng_qi.lib.begin_opts[-1]))

            h3, eng_h3 = self._make_h3_model(engine=_DummyEngine(version=b"0.0.25"))
            h3.set_refs_speedup(True)
            h3._stage_schedule({"sample_sigmas": [1.0, 0.7, 0.4, 0.2, 0.0]}, "H3")
            h3._capture_cond_select_options({})
            h3._begin(
                torch.zeros((1, 24, 2, 4, 4), dtype=torch.bfloat16),
                torch.zeros((1, 32, 2, 16), dtype=torch.bfloat16),
                torch.zeros((1, 8, 16), dtype=torch.bfloat16),
                {"keyframes": [], "refs": []},
            )
            self.assertFalse(self.qfe.options_use_cond_select(eng_h3.lib.begin_opts[-1]))

            # 2) >= 1 visual ref with provenance (above small-ref exemption) on legacy engine 0.0.25 MUST fail-closed
            px = _make_textured_rgb(1, 320, 320, seed=181)
            ref_i = torch.randn((1, 16, 20, 20))
            ref_v = torch.randn((1, 24, 1, 20, 20))
            self.qfcs.register_latent_provenance(ref_i, px)
            self.qfcs.register_latent_provenance(ref_v, px)

            qi._begin_ref_latents = [ref_i]
            with self.assertRaisesRegex(RuntimeError, "0.0.26"):
                qi._begin(torch.zeros((1, 16, 8, 8), dtype=torch.bfloat16), torch.zeros((1, 8, 16), dtype=torch.bfloat16))

            with self.assertRaisesRegex(RuntimeError, "0.0.26"):
                h3._begin(
                    torch.zeros((1, 24, 2, 4, 4), dtype=torch.bfloat16),
                    torch.zeros((1, 32, 2, 16), dtype=torch.bfloat16),
                    torch.zeros((1, 8, 16), dtype=torch.bfloat16),
                    {"keyframes": [{"latent": ref_v, "resolved_frame_index": 0}], "refs": []},
                )

            # 3) M10 real mutation kills:
            # Mutant A: emitting cond_select_schedule on 0-ref breaks legacy T2V
            m_cs_m10 = _exec_mutated_module(
                ROOT / "qf_cond_select.py",
                "    if not any_visual_masked and not any_audio_masked and text_plan is None:\n"
                "        return None, None",
                "    if False:\n"
                "        return None, None",
                pkg_name=self.pkg.__name__,
                mod_name="qf_cond_select_m10_a",
            )
            att_m10 = m_cs_m10.build_loader_default_attachment(is_video_model=True, num_steps=4, last_sigma=0.0)
            _, sched_0ref = m_cs_m10.build_av_cond_select_plan(att_m10, [], patch_hw=(2, 2))
            self.assertIsNotNone(sched_0ref, "M10-A mutant must erroneously emit cond_select_schedule on 0-ref")
            self.assertTrue(self.qfe.options_use_cond_select({"cond_select_schedule": sched_0ref}))

            # Mutant B: bypassing options_use_cond_select in _open_native_session lets legacy engine slip through
            m_mp_m10 = _exec_mutated_module(
                ROOT / "qf_modelpatcher.py",
                "        has_cond_cs = bool(qfe.options_use_cond_select(opts))",
                "        has_cond_cs = False",
                pkg_name=self.pkg.__name__,
                mod_name="qf_modelpatcher_m10_b",
            )
            m_mp_m10.qfe.assert_engine_supports_cond_select = _legacy_gate
            mm10 = m_mp_m10.QFSessionModelMixin()
            mm10._SUPPORTS_COND_SELECT = True
            mm10._init_session_state(_DummyEngine(version=b"0.0.25"))
            mm10._num_steps = 4
            # Does NOT raise RuntimeError even though cond_select_schedule is present!
            mm10._open_native_session(
                "H3", (1, 8, 16), 1, 64, 64,
                {"cond_select_schedule": {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1}},
            )
        finally:
            self.qfe.assert_engine_supports_cond_select = orig_assert

    # ── U19 + M11: Low-ROI / all-kept auto_bind refs_speedup bypass ──────────────────────────────
    def test_auto_bind_low_roi_and_all_kept_bypass_with_mutation(self):
        att_auto = self.qfcs.build_loader_default_attachment(is_video_model=True, num_steps=4, last_sigma=0.0)
        self.assertTrue(att_auto.auto_bind)
        self.assertEqual(
            self.qfcs.build_cond_select_schedule_dict(att_auto.config),
            {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1},
        )

        # 1) Positive (all_kept): 0% dropped across all refs strips keep_mask_b64 & suppresses active schedule
        lat_all = torch.randn((1, 24, 1, 20, 20))
        self.qfcs.register_latent_provenance(lat_all, torch.rand((1, 320, 320, 3)))
        conds_all = [{"kind": "image", "latent_dims": [1, 24, 1, 20, 20]}]
        with mock.patch.object(
            self.qfcs._mb,
            "_compute_entry_mask",
            return_value=(torch.ones((1, 10, 10), dtype=torch.bool), None),
        ):
            tp_all, sched_all = self.qfcs.build_av_cond_select_plan(
                att_auto, conds_all, patch_hw=(2, 2), visual_orig_latents=[lat_all]
            )
        self.assertIsNone(tp_all)
        self.assertIsNone(sched_all)
        self.assertNotIn("keep_mask_b64", conds_all[0])
        self.assertFalse(self.qfe.options_use_cond_select({"av_conds": conds_all}))

        # 2) Positive (low-ROI < 10% dropped): 5 of 100 tokens (5%) strips low-ROI keep_mask_b64 & suppresses schedule
        lat_low = torch.randn((1, 24, 1, 20, 20))
        self.qfcs.register_latent_provenance(lat_low, torch.rand((1, 320, 320, 3)))
        conds_low = [{"kind": "image", "latent_dims": [1, 24, 1, 20, 20]}]
        low_mask = torch.ones((1, 10, 10), dtype=torch.bool)
        low_mask[0, 0, :5] = False  # 5/100 = 5% < 10%
        with mock.patch.object(self.qfcs._mb, "_compute_entry_mask", return_value=(low_mask, None)):
            tp_low, sched_low = self.qfcs.build_av_cond_select_plan(
                att_auto, conds_low, patch_hw=(2, 2), visual_orig_latents=[lat_low]
            )
        self.assertIsNone(tp_low)
        self.assertIsNone(sched_low)
        self.assertNotIn("keep_mask_b64", conds_low[0])
        self.assertFalse(self.qfe.options_use_cond_select({"av_conds": conds_low}))

        # 3) Boundary (exact 10% dropped): 10 of 100 tokens (10%) keeps mask and active schedule
        conds_ok = [{"kind": "image", "latent_dims": [1, 24, 1, 20, 20]}]
        ok_mask = torch.ones((1, 10, 10), dtype=torch.bool)
        ok_mask[0, 0, :] = False  # 10/100 = 10% >= 10%
        with mock.patch.object(self.qfcs._mb, "_compute_entry_mask", return_value=(ok_mask, None)):
            _, sched_ok = self.qfcs.build_av_cond_select_plan(
                att_auto, conds_ok, patch_hw=(2, 2), visual_orig_latents=[lat_low]
            )
        self.assertIn("keep_mask_b64", conds_ok[0])
        self.assertEqual(sched_ok, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})

        # 4) Negative: explicit QuantFuncConditionSelect (auto_bind=False) is NEVER auto-bypassed even on 0% or 5% drop
        att_explicit = self.qfcs.CondSelectAttachment(
            config=att_auto.config,
            reference_pixels=torch.rand((1, 320, 320, 3)),
            auto_bind=False,
        )
        for test_mask in (torch.ones((1, 10, 10), dtype=torch.bool), low_mask):
            conds_exp = [{"kind": "image", "latent_dims": [1, 24, 1, 20, 20]}]
            with mock.patch.object(self.qfcs._mb, "_compute_entry_mask", return_value=(test_mask, None)):
                _, sched_exp = self.qfcs.build_av_cond_select_plan(att_explicit, conds_exp, patch_hw=(2, 2))
            self.assertIn("keep_mask_b64", conds_exp[0])
            self.assertEqual(sched_exp, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})

        # 5) M11 mutation kill: disabling auto_bind low-ROI bypass erroneously emits cond_select_schedule on all_kept & 5% drop
        m_cs_m11 = _exec_mutated_module(
            ROOT / "qf_cond_select.py",
            "    if attachment.auto_bind and text_plan is None and total_ref_tokens > 0:",
            "    if False:",
            pkg_name=self.pkg.__name__,
            mod_name="qf_cond_select_m11",
        )
        att_m11 = m_cs_m11.build_loader_default_attachment(is_video_model=True, num_steps=4, last_sigma=0.0)
        lat_m11 = torch.randn((1, 24, 1, 20, 20))
        m_cs_m11.register_latent_provenance(lat_m11, torch.rand((1, 320, 320, 3)))
        conds_m11 = [{"kind": "image", "latent_dims": [1, 24, 1, 20, 20]}]
        with mock.patch.object(m_cs_m11._mb, "_compute_entry_mask", return_value=(torch.ones((1, 10, 10), dtype=torch.bool), None)):
            _, sched_m11 = m_cs_m11.build_av_cond_select_plan(
                att_m11, conds_m11, patch_hw=(2, 2), visual_orig_latents=[lat_m11]
            )
        self.assertEqual(sched_m11, {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 1})

    # ── C7: LTX-2.5 Inplace I2V / V2V frozen prefix fingerprint + soft-strength / T2V 0-op ───────
    def test_ltx25_inplace_i2v_v2v_and_t2v_noop(self):
        import gc  # noqa: PLC0415

        self.qfcs._clear_latent_provenance()
        f_ref, h_tok, w_tok = 2, 8, 8
        # Build 9-frame (LTX-2.5 temporal stride 8 -> 2 latent frames) video pixels with bright center + flat dark border
        vid_px = torch.zeros((9, 256, 256, 3), dtype=torch.float32)
        vid_px[:, 96:160, 96:160, :] = torch.rand((9, 64, 64, 3), dtype=torch.float32)
        lat_ref = torch.randn((1, 128, f_ref, h_tok, w_tok), dtype=torch.float32)

        class _FakeVideoVAE:
            latent_dim = 3
            not_video = False
            extra_1d_channel = None

        # Register via _record_vae_encode_provenance (stores video content_fp)
        self.qfcs._record_vae_encode_provenance(_FakeVideoVAE(), vid_px, lat_ref, tiled=False)

        # Mirror LTXVImgToVideoInplace: copy encoded prefix into full noisy video latent, then GC lat_ref
        samples = torch.randn((1, 128, 4, h_tok, w_tok), dtype=torch.bfloat16)
        samples[:, :, :f_ref].copy_(lat_ref.to(torch.bfloat16))
        del lat_ref
        gc.collect()

        att_auto = self.qfcs.build_loader_default_attachment(is_video_model=True, num_steps=8, last_sigma=0.0)

        # 1) Positive (strength=1.0 -> frame_t_scales=[0.0, 0.0, 1.0, 1.0]): emits step_ref_keep_masks[0] + schedule
        opts_pos = {}
        self.qfcs.apply_ltx25_cond_select(
            opts_pos,
            attachment=att_auto,
            frame_t_scales=[0.0, 0.0, 1.0, 1.0],
            frozen_video_latent=samples[:, :, :f_ref],
            engine_supports_v030=True,
        )
        self.assertIn("step_ref_keep_masks", opts_pos)
        self.assertEqual(len(opts_pos["step_ref_keep_masks"]), 1)
        self.assertEqual(opts_pos["step_ref_keep_masks"][0]["orig_tokens"], f_ref * h_tok * w_tok)
        self.assertIn("keep_mask_b64", opts_pos["step_ref_keep_masks"][0])
        self.assertEqual(
            opts_pos.get("cond_select_schedule"),
            {"mode": "prefix_sparse_tail_full", "dense_tail_steps": 2},
        )

        # 2) Negative (strength=0.8 soft prefix -> [0.2, 0.2, 1.0, 1.0]): strictly 0-op
        opts_soft = {}
        self.qfcs.apply_ltx25_cond_select(
            opts_soft,
            attachment=att_auto,
            frame_t_scales=[0.2, 0.2, 1.0, 1.0],
            frozen_video_latent=samples[:, :, :f_ref],
            engine_supports_v030=True,
        )
        self.assertNotIn("step_ref_keep_masks", opts_soft)
        self.assertNotIn("cond_select_schedule", opts_soft)

        # 3) Negative (pure T2V -> frame_t_scales=None): strictly 0-op
        opts_t2v = {}
        self.qfcs.apply_ltx25_cond_select(
            opts_t2v,
            attachment=att_auto,
            frame_t_scales=None,
            frozen_video_latent=None,
            engine_supports_v030=True,
        )
        self.assertNotIn("step_ref_keep_masks", opts_t2v)
        self.assertNotIn("cond_select_schedule", opts_t2v)


if __name__ == "__main__":
    result = unittest.main(argv=[__file__], exit=False, verbosity=2).result
    print(f"REFS_SPEEDUP_AUTO_BIND: {'PASS' if result.wasSuccessful() else 'FAIL'} ({result.testsRun} arms)")
    raise SystemExit(0 if result.wasSuccessful() else 1)
