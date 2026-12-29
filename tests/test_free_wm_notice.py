#!/usr/bin/env python3
"""Unit & mutation tests for Track 1 Perpetual Free (Watermarked) ComfyUI notice (U19)."""
from __future__ import annotations

import ctypes
import io
import os
from pathlib import Path
import sys
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

import _banned_terms as bt  # noqa: E402
from qf_internal.capi import structs as cs  # noqa: E402
from qf_internal.runtime_policy import auth_ui as au  # noqa: E402
from qf_internal.runtime_policy import handle as hd  # noqa: E402


class _FakeTrustLib:
    def __init__(self, *, valid=True, tier="free_wm", feature_mask=0x10, rc=0, err=b""):
        self.valid = valid
        self.tier = tier
        self.feature_mask = feature_mask
        self.rc = rc
        self.err = err
        self.calls = 0

    def qf_query_hardware_ids(self, _dev, _out_ptr):
        return cs.QF_OK

    def qf_get_license_tier_info(self, _dev, _lp, out_ptr):
        self.calls += 1
        if self.rc != cs.QF_OK:
            return self.rc
        obj = ctypes.cast(out_ptr, ctypes.POINTER(cs.QFLicenseTierInfo)).contents
        obj.valid = int(bool(self.valid))
        obj.tier = self.tier.encode("utf-8")
        obj.feature_mask = int(self.feature_mask)
        obj.status_code = b"OK" if self.valid else b"EXPIRED"
        return cs.QF_OK

    def qf_last_error(self):
        return self.err


def test_is_free_wm_license_info_positive_and_negative():
    assert au.is_free_wm_license_info({"valid": True, "tier": "free_wm", "feature_mask": 0}) is True
    assert au.is_free_wm_license_info({"valid": True, "tier": "FREE_WM", "feature_mask": 0}) is True
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": 0x10}) is True
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": 0x1F}) is True

    # Negative: valid=False or non-free_wm tiers without bit 4 must never match
    assert au.is_free_wm_license_info({"valid": False, "tier": "free_wm", "feature_mask": 0x10}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "vip", "feature_mask": 0x0F}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": 0}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "studio", "feature_mask": 0x01}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": "bad"}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": object()}) is False
    assert au.is_free_wm_license_info({"valid": True, "tier": "trial", "feature_mask": None}) is False
    assert au.is_free_wm_license_info(None) is False
    assert au.is_free_wm_license_info("free_wm") is False


def test_maybe_log_free_wm_notice_once_clean_and_nonblocking():
    au.reset_free_wm_notice_state()
    messages = []

    def _capture(msg, **_kw):
        messages.append(msg)

    lib_free = _FakeTrustLib(valid=True, tier="free_wm", feature_mask=0x10)
    with mock.patch.object(au._cb, "say", side_effect=_capture):
        assert au.maybe_log_free_wm_notice(lib_free, device_id=0) is True
        assert au.maybe_log_free_wm_notice(lib_free, device_id=0) is False
    assert len(messages) == 1
    assert lib_free.calls == 1
    msg = messages[0]
    assert "Perpetual Free (Watermarked)" in msg
    assert "translucent" in msg
    assert "upgrade" not in msg.lower()
    assert "pricing" not in msg.lower()
    assert "http" not in msg.lower()
    assert bt.term_hits(msg) == []
    assert bt.desc_hits(msg) == []

    # Feature-mask-only path also triggers once after reset
    au.reset_free_wm_notice_state()
    messages.clear()
    lib_mask = _FakeTrustLib(valid=True, tier="trial", feature_mask=0x10)
    with mock.patch.object(au._cb, "say", side_effect=_capture):
        assert au.maybe_log_free_wm_notice(lib_mask, device_id=0) is True
    assert len(messages) == 1

    # Negative: valid=False emits zero notice and does not consume one-shot flag
    au.reset_free_wm_notice_state()
    messages.clear()
    lib_inv = _FakeTrustLib(valid=False, tier="free_wm", feature_mask=0x10)
    with mock.patch.object(au._cb, "say", side_effect=_capture):
        assert au.maybe_log_free_wm_notice(lib_inv, device_id=0) is False
        assert au.maybe_log_free_wm_notice(lib_free, device_id=0) is True
    assert len(messages) == 1

    # Non-blocking when trust API missing or returning error
    au.reset_free_wm_notice_state()
    messages.clear()
    lib_err = _FakeTrustLib(rc=cs.QF_ERR_INTERNAL, err=b"boom")
    with mock.patch.object(au._cb, "say", side_effect=_capture):
        assert au.maybe_log_free_wm_notice(object(), device_id=0) is False
        assert au.maybe_log_free_wm_notice(lib_err, device_id=0) is False
    assert messages == []


def test_create_transformer_triggers_free_wm_notice_after_success():
    au.reset_free_wm_notice_state()
    messages = []
    seen_license_paths = []

    class _FakeXfmLib(_FakeTrustLib):
        def __init__(self, *, create_rc=cs.QF_OK, **kw):
            super().__init__(**kw)
            self.create_rc = create_rc

        def qf_auth_configure(self, _cfg):
            return cs.QF_OK

        def qf_xfm_create(self, _params, out_handle):
            if self.create_rc != cs.QF_OK:
                return self.create_rc
            ctypes.cast(out_handle, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x1234
            return cs.QF_OK

        def qf_get_license_tier_info(self, _dev, lp, out_ptr):
            seen_license_paths.append(lp.decode("utf-8") if lp else None)
            return super().qf_get_license_tier_info(_dev, lp, out_ptr)

    # qf_xfm_create failure must emit zero notice and leave one-shot flag untouched
    lib_fail = _FakeXfmLib(create_rc=cs.QF_ERR_INTERNAL, valid=True, tier="free_wm", feature_mask=0x10)
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: messages.append(m)),
        mock.patch.object(hd._cb, "_sync_host_reserved_vram_env", return_value=None),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", "/tmp")),
        pytest.raises(RuntimeError),
    ):
        hd.create_transformer(lib_fail, weights_path="/tmp/m.safetensors", device_id=0, config_json={"model_arch": "flux2"})
    assert messages == []
    assert seen_license_paths == []

    # Success forwards license_path from config_json and emits one-time notice
    lib = _FakeXfmLib(valid=True, tier="free_wm", feature_mask=0x10)
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: messages.append(m)),
        mock.patch.object(hd._cb, "_sync_host_reserved_vram_env", return_value=None),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", "/tmp")),
    ):
        h = hd.create_transformer(
            lib,
            weights_path="/tmp/m.safetensors",
            device_id=0,
            config_json={"model_arch": "flux2", "license_path": "/tmp/custom.qf_license"},
        )
    assert int(h.value) == 0x1234
    assert seen_license_paths == ["/tmp/custom.qf_license"]
    assert len(messages) == 1
    assert "Perpetual Free (Watermarked)" in messages[0]

    # Mutation check: dropping valid=True guard would wrongly treat invalid free_wm as active
    assert au._FEATURE_WATERMARKED_FREE == 0x10
    assert au.is_free_wm_license_info({"valid": False, "tier": "free_wm", "feature_mask": 0x10}) is False
    au.reset_free_wm_notice_state()


def _write_synthetic_safetensors(path: Path, metadata: dict[str, str], tensors: dict[str, dict], payload: bytes) -> None:
    import json
    import struct

    hdr = {"__metadata__": metadata, **tensors}
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)


def test_inspect_clip_checkpoint_sealed_stub_returns_path_and_real_path(tmp_path: Path):
    """Regression test for KeyError: 'real_path' at qf_internal/clip/node.py:281."""
    from qf_internal.clip import probe_config as pc

    stub_meta = {
        "quantfunc_metadata_kv": "1",
        "quantfunc_model_id": "dev_wm_fastclip_v1",
        "qf_sealed": "v2",
    }

    # 1. Opaque-slab sealed stub + symlink resolution
    real_slab = tmp_path / "sealed_slab_clip.safetensors"
    _write_synthetic_safetensors(
        real_slab,
        stub_meta,
        {"__qf_opaque_slab__": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}},
        b"\x01\x02\x03\x04",
    )
    link_slab = tmp_path / "sealed_slab_link.safetensors"
    link_slab.symlink_to(real_slab)

    info_slab = pc.inspect_clip_checkpoint(str(link_slab), type_name="moss_image")
    expected_slab = os.path.realpath(str(real_slab))
    assert info_slab["is_sealed_stub"] is True
    assert info_slab["resolved_type"] == "moss_image"
    assert info_slab["quant_formats"] == ["sealed"]
    assert info_slab["path"] == expected_slab
    assert info_slab["real_path"] == expected_slab

    # 2. Packed low-bit tensor sealed stub (matches showcase FastCLIP wrapper shape)
    real_packed = tmp_path / "sealed_packed_clip.safetensors"
    _write_synthetic_safetensors(
        real_packed,
        stub_meta,
        {"model.layers.0.self_attn.q_proj.qweight": {"dtype": "I32", "shape": [2], "data_offsets": [0, 8]}},
        b"\x00" * 8,
    )
    info_packed = pc.inspect_clip_checkpoint(str(real_packed), type_name="auto")
    expected_packed = os.path.realpath(str(real_packed))
    assert info_packed["is_sealed_stub"] is True
    assert info_packed["path"] == expected_packed
    assert info_packed["real_path"] == expected_packed

    # Real call-site regression check: QuantFuncFastCLIP.load_clip reads hdr_info["real_path"] (node.py:281)
    from qf_internal.clip import node as clip_node

    class _FakeFolderPaths:
        def get_full_path_or_raise(self, _cat, _name):
            return str(link_slab)

        def get_folder_paths(self, _cat):
            return []

    with pytest.raises(RuntimeError, match="requires GPU execution"):
        clip_node.QuantFuncFastCLIP().load_clip(
            clip_name="sealed_slab_link.safetensors",
            type="moss_image",
            device="cpu",
            _folder_paths=_FakeFolderPaths(),
        )

    # Mutation check: removing "real_path" from inspect_clip_checkpoint output fails node.py:281 with KeyError
    missing_real_path = {k: v for k, v in info_slab.items() if k != "real_path"}
    with (
        mock.patch.object(clip_node._pc, "inspect_clip_checkpoint", return_value=missing_real_path),
        pytest.raises(KeyError, match="real_path"),
    ):
        clip_node.QuantFuncFastCLIP().load_clip(
            clip_name="sealed_slab_link.safetensors",
            type="moss_image",
            device="cpu",
            _folder_paths=_FakeFolderPaths(),
        )


def test_vae_audio_vae_and_fast_clip_trigger_one_time_free_wm_notice(tmp_path: Path):
    """Standalone FastVAE, AudioVAE, and FastCLIP paths emit the objective free_wm notice once process-wide."""
    from qf_internal.clip import node as clip_node

    class _FakeStandaloneLib(_FakeTrustLib):
        def __init__(self, *, vae_rc=cs.QF_OK, audio_rc=cs.QF_OK, clip_rc=cs.QF_OK, **kw):
            super().__init__(**kw)
            self.vae_rc = vae_rc
            self.audio_rc = audio_rc
            self.clip_rc = clip_rc

        def qf_auth_configure(self, _cfg):
            return cs.QF_OK

        def qf_vae_estimate_vram(self, _p, est_ptr):
            est = ctypes.cast(est_ptr, ctypes.POINTER(cs.QFVramEstimate)).contents
            est.resident_weight_bytes = 1024
            est.working_set_floor_bytes = 2048
            return cs.QF_OK

        def qf_vae_create(self, _p, out_h):
            if self.vae_rc != cs.QF_OK:
                return self.vae_rc
            ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x4100
            return cs.QF_OK

        def qf_vae_destroy(self, _h):
            pass

        def qf_vae_resident_vram_bytes(self, _h, out_ptr):
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint64)).contents.value = 1024
            return cs.QF_OK

        def qf_audio_vae_estimate_vram(self, _p, est_ptr):
            return self.qf_vae_estimate_vram(_p, est_ptr)

        def qf_audio_vae_create(self, _p, out_h):
            if self.audio_rc != cs.QF_OK:
                return self.audio_rc
            ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x4200
            return cs.QF_OK

        def qf_audio_vae_destroy(self, _h):
            pass

        def qf_audio_vae_resident_vram_bytes(self, _h, out_ptr):
            return self.qf_vae_resident_vram_bytes(_h, out_ptr)

        def qf_clip_probe(self, _p, _cfg, info_ptr):
            info = ctypes.cast(info_ptr, ctypes.POINTER(cs.QFClipInfo)).contents
            info.supports_current_sm = 1
            info.estimated_weight_bytes = 1024
            return cs.QF_OK

        def qf_clip_create(self, _p, _cfg, out_h):
            if self.clip_rc != cs.QF_OK:
                return self.clip_rc
            ctypes.cast(out_h, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x4300
            return cs.QF_OK

        def qf_clip_destroy(self, _h):
            pass

    # 1. QFVaeEngineHandle.create emits once on success, zero on failure
    au.reset_free_wm_notice_state()
    msgs = []
    lib_fail = _FakeStandaloneLib(vae_rc=cs.QF_ERR_INTERNAL, valid=True, tier="free_wm", feature_mask=0x10)
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: msgs.append(m)),
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(tmp_path))),
        pytest.raises(RuntimeError),
    ):
        hd.QFVaeEngineHandle.create(lib_fail, weights_path=str(tmp_path / "v.safetensors"), device_id=0)
    assert msgs == []

    lib_ok = _FakeStandaloneLib(valid=True, tier="free_wm", feature_mask=0x10)
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: msgs.append(m)),
        mock.patch.object(hd._dl, "has_native_vae_api", return_value=True),
        mock.patch.object(hd._dl, "has_native_audio_api", return_value=True),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(tmp_path))),
    ):
        vh = hd.QFVaeEngineHandle.create(lib_ok, weights_path=str(tmp_path / "v.safetensors"), device_id=0)
        ah = hd.QFAudioVaeEngineHandle.create(lib_ok, weights_path=str(tmp_path / "a.safetensors"), device_id=0)
        try:
            # Shared one-shot: AudioVAE after VideoVAE must NOT emit a second notice
            assert len(msgs) == 1
            assert "Perpetual Free (Watermarked)" in msgs[0]
            assert "upgrade" not in msgs[0].lower() and "pricing" not in msgs[0].lower()
        finally:
            vh.destroy()
            ah.destroy()

    # 2. Standalone QFAudioVaeEngineHandle.create emits once after reset
    au.reset_free_wm_notice_state()
    msgs.clear()
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: msgs.append(m)),
        mock.patch.object(hd._dl, "has_native_audio_api", return_value=True),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(tmp_path))),
    ):
        ah2 = hd.QFAudioVaeEngineHandle.create(lib_ok, weights_path=str(tmp_path / "a2.safetensors"), device_id=0)
        try:
            assert len(msgs) == 1
            assert "Perpetual Free (Watermarked)" in msgs[0]
        finally:
            ah2.destroy()

    # 3. Standalone QuantFuncFastCLIP lazy open emits zero notice on load_clip/probe and on create failure,
    #    and emits exactly once on first successful qf_clip_create()
    clip_file = tmp_path / "umt5_clip.safetensors"
    _write_synthetic_safetensors(
        clip_file,
        {},
        {"encoder.block.0.layer.0.SelfAttention.q.weight": {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]}},
        b"\x00" * 32,
    )

    class _FakeFP:
        def get_full_path_or_raise(self, _cat, _name):
            return str(clip_file)

        def get_folder_paths(self, _cat):
            return []

    hdr_stub = {
        "path": str(clip_file),
        "real_path": str(clip_file),
        "resolved_type": "wan",
        "is_standard_fp_or_fp8": True,
        "quant_formats": [],
        "tensors": {"encoder.block.0.layer.0.SelfAttention.q.weight": {"dtype": "F16", "shape": [4, 4]}},
    }
    au.reset_free_wm_notice_state()
    msgs.clear()
    lib_clip_fail = _FakeStandaloneLib(clip_rc=cs.QF_ERR_INTERNAL, valid=True, tier="free_wm", feature_mask=0x10)
    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: msgs.append(m)),
        mock.patch.object(clip_node._qfe, "has_native_clip_api", return_value=True),
        mock.patch.object(clip_node._pc, "inspect_clip_checkpoint", return_value=hdr_stub),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(tmp_path))),
    ):
        (fail_holder,) = clip_node.QuantFuncFastCLIP().load_clip(
            clip_name="umt5_clip.safetensors",
            type="wan",
            _folder_paths=_FakeFP(),
            _lib=lib_clip_fail,
            _native_builder=lambda **kw: kw["holder"],
        )
        assert fail_holder.clip_handle is None
        assert not any("Perpetual Free" in m for m in msgs)
        with pytest.raises(RuntimeError):
            fail_holder._ensure_handle_open()
        fail_holder.close()
    assert not any("Perpetual Free" in m for m in msgs)

    with (
        mock.patch.object(au._cb, "say", side_effect=lambda m, **_kw: msgs.append(m)),
        mock.patch.object(clip_node._qfe, "has_native_clip_api", return_value=True),
        mock.patch.object(clip_node._pc, "inspect_clip_checkpoint", return_value=hdr_stub),
        mock.patch.object(au, "_read_auth_config_defaults", return_value=("", "https://service.quantfunc.com", str(tmp_path))),
    ):
        (holder,) = clip_node.QuantFuncFastCLIP().load_clip(
            clip_name="umt5_clip.safetensors",
            type="wan",
            _folder_paths=_FakeFP(),
            _lib=lib_ok,
            _native_builder=lambda **kw: kw["holder"],
        )
        assert holder.clip_handle is None
        assert not any("Perpetual Free" in m for m in msgs), "probe success must NOT emit notice before first create"
        holder._ensure_handle_open()
        holder._ensure_handle_open()
        holder.close()
    wm_msgs = [m for m in msgs if "Perpetual Free (Watermarked)" in m]
    assert len(wm_msgs) == 1
    assert "upgrade" not in wm_msgs[0].lower() and "pricing" not in wm_msgs[0].lower()
    au.reset_free_wm_notice_state()


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-p", "no:cacheprovider", __file__]))
