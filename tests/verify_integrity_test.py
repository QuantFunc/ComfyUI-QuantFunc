#!/usr/bin/env python3
"""Unit and mutation tests for scripts/verify_integrity.py (manifest, Sigstore, ELF, native WinVerifyTrust)."""

from __future__ import annotations

import ast
import base64
import contextlib
import copy
import ctypes
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

_TESTS_DIR = Path(__file__).resolve().parent
_PLUGIN_ROOT = _TESTS_DIR.parent
_SCRIPT_PATH = _PLUGIN_ROOT / "scripts" / "verify_integrity.py"
_MANIFEST_PATH = _PLUGIN_ROOT / "configs" / "engine_manifest.json"
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))


def _load_mod(path: Path = _SCRIPT_PATH, name: str = "qf_verify_integrity_uut"):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_minimal_elf64(dt_needed: list[str]) -> bytes:
    """Construct a valid minimal little-endian ELF64 image with .dynstr and .dynamic DT_NEEDED entries."""
    shstrtab = b"\x00.shstrtab\x00.dynstr\x00.dynamic\x00"
    dynstr = bytearray(b"\x00")
    offsets: list[int] = []
    for lib in dt_needed:
        offsets.append(len(dynstr))
        dynstr.extend(lib.encode("ascii") + b"\x00")

    dynamic = bytearray()
    for off in offsets:
        dynamic.extend(struct.pack("<qQ", 1, off))  # DT_NEEDED
    dynamic.extend(struct.pack("<qQ", 0, 0))  # DT_NULL

    ehdr_size = 64
    sh_num = 4
    sh_ent_size = 64
    shstr_off = ehdr_size
    dynstr_off = shstr_off + len(shstrtab)
    dynamic_off = dynstr_off + len(dynstr)
    shoff = dynamic_off + len(dynamic)

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,       # ET_DYN
        62,      # EM_X86_64
        1,       # EV_CURRENT
        0,
        0,
        shoff,
        0,
        ehdr_size,
        0,
        0,
        sh_ent_size,
        sh_num,
        1,       # shstrndx
    )

    def _shdr(name_off: int, sh_type: int, off: int, size: int, link: int = 0) -> bytes:
        return struct.pack("<IIQQQQIIQQ", name_off, sh_type, 0, 0, off, size, link, 0, 1, 0)

    shdrs = (
        _shdr(0, 0, 0, 0, 0)
        + _shdr(1, 3, shstr_off, len(shstrtab), 0)
        + _shdr(11, 3, dynstr_off, len(dynstr), 0)
        + _shdr(19, 6, dynamic_off, len(dynamic), 2)
    )
    return ehdr + shstrtab + bytes(dynstr) + bytes(dynamic) + shdrs


def _make_mock_windll(
    *,
    trust_rc: int = 0,
    org_name: str = "MYNDEER LLC",
    common_name: str = "MYNDEER LLC",
    timestamp_oid: bytes | None = b"1.3.6.1.4.1.311.3.3.1",
):
    """Build pure-Python mock ctypes wintrust/crypt32 providers for cross-OS verification."""
    mod = _load_mod()
    calls: list[tuple[str, Any]] = []
    attr_storage = (mod._CRYPT_ATTRIBUTE * 1)()
    if timestamp_oid is not None:
        attr_storage[0].pszObjId = timestamp_oid
        attr_storage[0].cValue = 1
        attr_storage[0].rgValue = None

    signer_buf = ctypes.create_string_buffer(ctypes.sizeof(mod._CMSG_SIGNER_INFO))
    signer_ptr = ctypes.cast(signer_buf, ctypes.POINTER(mod._CMSG_SIGNER_INFO))
    signer_ptr.contents.dwVersion = 1
    if timestamp_oid is not None:
        signer_ptr.contents.UnauthAttrs.cAttr = 1
        signer_ptr.contents.UnauthAttrs.rgAttr = attr_storage

    class _WinTrust:
        def WinVerifyTrust(self, _hwnd, _guid_ptr, wt_data_ptr):
            wt = ctypes.cast(wt_data_ptr, ctypes.POINTER(mod._WINTRUST_DATA)).contents
            calls.append(("WinVerifyTrust", wt.dwStateAction, wt.pFile.contents.pcwszFilePath))
            if wt.dwStateAction == mod._WTD_STATEACTION_VERIFY:
                wt.hWVTStateData = 0x1234
                return trust_rc
            return 0

    class _Crypt32:
        def CryptQueryObject(self, _obj_type, pv_obj, _c, _f, _flags, _enc, _ct, _ft, ph_store, ph_msg, _pp):
            calls.append(("CryptQueryObject", pv_obj.value))
            ctypes.cast(ph_store, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x2001
            ctypes.cast(ph_msg, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0x2002
            return 1

        def CryptMsgGetParam(self, _hmsg, _param, _idx, pv_data, pcb_data):
            cb = ctypes.cast(pcb_data, ctypes.POINTER(ctypes.c_uint32)).contents
            if not pv_data:
                cb.value = ctypes.sizeof(mod._CMSG_SIGNER_INFO)
                return 1
            ctypes.memmove(pv_data, signer_buf, ctypes.sizeof(mod._CMSG_SIGNER_INFO))
            cb.value = ctypes.sizeof(mod._CMSG_SIGNER_INFO)
            return 1

        def CertFindCertificateInStore(self, *_args):
            return 0x3001

        def CertGetNameStringW(self, _ctx, _type, _flags, type_para, psz_name, cch_name):
            oid_bytes = ctypes.cast(type_para, ctypes.c_char_p).value
            val = org_name if oid_bytes == mod._OID_ORG_NAME else common_name
            out_buf = ctypes.cast(psz_name, ctypes.POINTER(ctypes.c_wchar * cch_name.value if hasattr(cch_name, "value") else ctypes.c_wchar * cch_name))
            text = val[:500]
            for i, ch in enumerate(text):
                out_buf.contents[i] = ch
            out_buf.contents[len(text)] = "\x00"
            return len(text) + 1

        def CertFreeCertificateContext(self, ctx):
            calls.append(("CertFreeCertificateContext", ctx))
            return 1

        def CertCloseStore(self, store, _flags):
            calls.append(("CertCloseStore", store))
            return 1

        def CryptMsgClose(self, msg):
            calls.append(("CryptMsgClose", msg))
            return 1

    class _MockWinDLL:
        wintrust = _WinTrust()
        crypt32 = _Crypt32()

    return _MockWinDLL(), calls


class VerifyIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_mod()

    def test_ast_zero_powershell_and_zero_subprocess(self) -> None:
        src = _SCRIPT_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(_SCRIPT_PATH))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "subprocess")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "subprocess")
        self.assertNotIn("powershell", src.lower())
        self.assertNotIn("api." + "github.com", src.lower())

    def test_manifest_schema_and_mirror_order(self) -> None:
        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("status"), "RELEASED")
        self.assertEqual(self.mod.validate_manifest(manifest, require_hashes=False), [])
        # Finalized Stage-1 manifest ships real 64-hex SHA-256 digests for all published binaries
        self.assertEqual(self.mod.validate_manifest(manifest, require_hashes=True), [])
        # Missing/null hashes must still fail closed when require_hashes=True
        missing_hash_mf = copy.deepcopy(manifest)
        missing_hash_mf["platforms"]["linux"]["cuda_majors"]["13"]["host"]["sha256"] = None
        self.assertTrue(self.mod.validate_manifest(missing_hash_mf, require_hashes=True))

        asset = manifest["platforms"]["linux"]["cuda_majors"]["13"]["host"]
        win_asset = manifest["platforms"]["win32"]["cuda_majors"]["13"]["host"]
        global_urls = self.mod.build_download_urls(manifest, asset, mirror="global")
        cn_urls = self.mod.build_download_urls(manifest, asset, mirror="cn")
        self.assertEqual([s for s, _ in global_urls], ["r2"])
        self.assertEqual([s for s, _ in cn_urls], ["r2"])
        self.assertEqual(global_urls[0][1], "https://releases.quantfunc.com/engine/0.0.31/linux/libquantfunc.so")
        win_urls = self.mod.build_download_urls(manifest, win_asset, mirror="global")
        self.assertEqual(win_urls, [("r2", "https://releases.quantfunc.com/engine/0.0.31/windows/quantfunc.dll")])
        for _src, url in global_urls + win_urls:
            self.assertNotIn("api." + "github.com", url.lower())
            self.assertNotIn(".r2.dev", url.lower())
            self.assertTrue(url.startswith("https://"))

        # When cn_base is populated, mirror="cn" yields ["cn", "r2"] while mirror="global" yields ["r2"]
        cn_manifest = copy.deepcopy(manifest)
        cn_manifest["sources"]["cn_base"] = "https://cn-releases.quantfunc.com/engine"
        self.assertEqual(self.mod.validate_manifest(cn_manifest, require_hashes=False), [])
        self.assertEqual([s for s, _ in self.mod.build_download_urls(cn_manifest, asset, mirror="global")], ["r2"])
        self.assertEqual([s for s, _ in self.mod.build_download_urls(cn_manifest, asset, mirror="cn")], ["cn", "r2"])

        # Mutation / negative controls on tag, asset regex, rel_path, and 8+ Anti-SSRF / r2.dev URL classes
        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["release_tag"] = "../evil"
        self.assertTrue(self.mod.validate_manifest(bad_manifest))
        with self.assertRaises(ValueError):
            self.mod.build_download_urls(bad_manifest, asset)

        bad_asset = dict(asset, asset_name="bad/slash.dll")
        with self.assertRaises(ValueError):
            self.mod.build_download_urls(manifest, bad_asset)

        bad_rel_asset = dict(asset, rel_path="0.0.28/../evil.so")
        with self.assertRaises(ValueError):
            self.mod.build_download_urls(manifest, bad_rel_asset)

        bad_urls = (
            "http://releases.quantfunc.com/engine",
            "https://user:pass@releases.quantfunc.com/engine",
            "https://releases.quantfunc.com/engine?token=1",
            "https://releases.quantfunc.com/engine#frag",
            "https://pub-deadbeef1234.r2.dev/engine",
            "https://" + "api." + "github.com/repos/QuantFunc/ComfyUI-QuantFunc",
            "https://127.0.0.1/engine",
            "https://[::1]/engine",
            "https://169.254.169.254/latest/meta-data",
            "https://100.100.100.200/latest/meta-data",
            "https://[::ffff:169.254.169.254]/latest",
            "https://[::ffff:100.100.100.200]/latest",
            "https://[2002:a9fe:a9fe::1]/latest",
            "https://10.0.0.1/engine",
            "https://100.64.0.1/engine",
            "https://metadata.google.internal/engine",
            "https://localhost/engine",
            "https://2130706433/engine",
        )
        for bad_u in bad_urls:
            with self.subTest(bad_url=bad_u):
                with self.assertRaises(ValueError):
                    self.mod.validate_public_https_url(bad_u)
                for field in ("r2_base", "cn_base", "release_notes_url"):
                    m_bad = copy.deepcopy(manifest)
                    if field == "release_notes_url":
                        m_bad["release_notes_url"] = bad_u
                    else:
                        m_bad["sources"][field] = bad_u
                    errs = self.mod.validate_manifest(m_bad, require_hashes=False)
                    self.assertTrue(errs, f"validate_manifest must reject {field}={bad_u!r}")

    def test_sha256_and_sigstore_bundle_positive_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            art = tdir / "libquantfunc.so"
            payload = b"quantfunc-binary-payload-v028"
            art.write_bytes(payload)
            digest_bytes = hashlib.sha256(payload).digest()
            digest_hex = digest_bytes.hex()

            ok, _ = self.mod.verify_sha256(art, digest_hex)
            self.assertTrue(ok)

            # Reject fake "ZmFrZQ==" signature, missing tlogEntries, empty certificate, and empty DSSE signatures
            for bad_label, bad_doc in (
                (
                    "fake_ZmFrZQ",
                    {
                        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                        "verificationMaterial": {"certificate": {}},
                        "messageSignature": {
                            "messageDigest": {"algorithm": "SHA2_256", "digest": base64.b64encode(digest_bytes).decode("ascii")},
                            "signature": "ZmFrZQ==",
                        },
                    },
                ),
                (
                    "missing_tlogEntries",
                    {
                        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                        "verificationMaterial": {"certificate": {"rawBytes": base64.b64encode(b"\x30\x03").decode("ascii")}},
                        "messageSignature": {
                            "messageDigest": {"algorithm": "SHA2_256", "digest": base64.b64encode(digest_bytes).decode("ascii")},
                            "signature": base64.b64encode(b"A" * 64).decode("ascii"),
                        },
                    },
                ),
                (
                    "empty_dsse_signatures",
                    {
                        "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                        "verificationMaterial": {
                            "certificate": {"rawBytes": base64.b64encode(b"\x30\x03").decode("ascii")},
                            "tlogEntries": [{"logIndex": "1"}],
                        },
                        "dsseEnvelope": {
                            "payloadType": "application/vnd.in-toto+json",
                            "payload": base64.b64encode(
                                json.dumps({"subject": [{"name": "libquantfunc.so", "digest": {"sha256": digest_hex}}]}).encode("utf-8")
                            ).decode("ascii"),
                            "signatures": [],
                        },
                    },
                ),
            ):
                bad_bundle = tdir / f"{bad_label}.sigstore.json"
                bad_bundle.write_text(json.dumps(bad_doc), encoding="utf-8")
                b_ok, b_msg = self.mod.verify_sigstore_bundle(art, bad_bundle)
                self.assertFalse(b_ok, f"{bad_label} must fail closed: {b_msg}")

            # Structural valid bundle when crypto/sigstore verifier is absent must return UNVERIFIED (None), never True
            valid_tlog = [
                {
                    "logIndex": "42",
                    "inclusionPromise": {"signedEntryTimestamp": base64.b64encode(b"T" * 64).decode("ascii")},
                }
            ]
            valid_shape_doc = {
                "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                "verificationMaterial": {
                    "certificate": {"rawBytes": base64.b64encode(b"\x30\x03").decode("ascii")},
                    "tlogEntries": valid_tlog,
                },
                "messageSignature": {
                    "messageDigest": {"algorithm": "SHA2_256", "digest": base64.b64encode(digest_bytes).decode("ascii")},
                    "signature": base64.b64encode(b"S" * 70).decode("ascii"),
                },
            }
            shape_bundle = tdir / "shape.sigstore.json"
            shape_bundle.write_text(json.dumps(valid_shape_doc), encoding="utf-8")
            with mock.patch.object(self.mod, "_sigstore_crypto_available", return_value=False):
                with mock.patch.object(self.mod, "_verify_sigstore_with_library", return_value=None):
                    unv_ok, unv_msg = self.mod.verify_sigstore_bundle(art, shape_bundle)
                    self.assertIsNone(unv_ok)
                    self.assertIn("UNVERIFIED:", unv_msg)

            # SAN parser unit checks: reject evil substring hosts and prefix lookalikes
            self.assertFalse(
                self.mod._san_matches_expected_identity(
                    "https://evil.example/github.com/QuantFunc/ComfyUI-QuantFunc",
                    "github.com/QuantFunc/ComfyUI-QuantFunc",
                )
            )
            self.assertFalse(
                self.mod._san_matches_expected_identity(
                    "https://github.com/QuantFunc/ComfyUI-QuantFunc-fork/.github/workflows/r.yml",
                    "github.com/QuantFunc/ComfyUI-QuantFunc",
                )
            )
            for bad_uri in (
                "https://attacker@github.com/QuantFunc/ComfyUI-QuantFunc/.github/workflows/r.yml",
                "https://github.com/QuantFunc/ComfyUI-QuantFunc/.github/workflows/r.yml?evil=1",
                "https://github.com/QuantFunc/ComfyUI-QuantFunc/.github/workflows/r.yml#frag",
            ):
                self.assertFalse(
                    self.mod._san_matches_expected_identity(
                        bad_uri, "github.com/QuantFunc/ComfyUI-QuantFunc"
                    ),
                    f"URI userinfo/query/fragment must be rejected: {bad_uri}",
                )
            self.assertTrue(
                self.mod._san_matches_expected_identity(
                    "https://github.com/QuantFunc/ComfyUI-QuantFunc/.github/workflows/release.yml@refs/tags/v0.0.28",
                    "github.com/QuantFunc/ComfyUI-QuantFunc",
                )
            )

            # Real ECDSA + SAN + Fulcio OID + CA chain / self-signed rejection tests
            if self.mod._sigstore_crypto_available():
                import datetime as dt
                from cryptography import x509
                from cryptography.hazmat.primitives import hashes, serialization
                from cryptography.hazmat.primitives.asymmetric import ec, utils
                from cryptography.x509.oid import NameOID

                now = dt.datetime.now(dt.timezone.utc)
                issuer_bytes = b"https://token.actions.githubusercontent.com"
                fulcio_oid = x509.ObjectIdentifier("1.3.6.1.4.1.57264.1.1")
                valid_san = "https://github.com/QuantFunc/ComfyUI-QuantFunc/.github/workflows/release.yml@refs/tags/v0.0.28"

                def _make_bundle(cert_obj: Any, sig_raw: bytes, tlog_override: Any = None) -> Path:
                    bpath = tdir / f"b_{id(cert_obj)}_{len(sig_raw)}.sigstore.json"
                    bpath.write_text(
                        json.dumps(
                            {
                                "mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                                "verificationMaterial": {
                                    "certificate": {
                                        "rawBytes": base64.b64encode(
                                            cert_obj.public_bytes(serialization.Encoding.DER)
                                        ).decode("ascii")
                                    },
                                    "tlogEntries": tlog_override if tlog_override is not None else valid_tlog,
                                },
                                "messageSignature": {
                                    "messageDigest": {
                                        "algorithm": "SHA2_256",
                                        "digest": base64.b64encode(digest_bytes).decode("ascii"),
                                    },
                                    "signature": base64.b64encode(sig_raw).decode("ascii"),
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    return bpath

                # Attack 1: Self-signed cert + evil substring SAN + placeholder tlogEntries -> MUST return False
                evil_priv = ec.generate_private_key(ec.SECP256R1())
                evil_subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "evil")])
                evil_cert = (
                    x509.CertificateBuilder()
                    .subject_name(evil_subj)
                    .issuer_name(evil_subj)
                    .public_key(evil_priv.public_key())
                    .serial_number(2001)
                    .not_valid_before(now - dt.timedelta(minutes=5))
                    .not_valid_after(now + dt.timedelta(hours=1))
                    .add_extension(
                        x509.SubjectAlternativeName(
                            [x509.UniformResourceIdentifier("https://evil.example/github.com/QuantFunc/ComfyUI-QuantFunc")]
                        ),
                        critical=False,
                    )
                    .add_extension(x509.UnrecognizedExtension(fulcio_oid, issuer_bytes), critical=False)
                    .sign(evil_priv, hashes.SHA256())
                )
                evil_sig = evil_priv.sign(digest_bytes, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
                evil_bundle = _make_bundle(evil_cert, evil_sig, tlog_override=[{"logIndex": "77"}])
                evil_ok, evil_msg = self.mod.verify_sigstore_bundle(
                    art, evil_bundle, expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc"
                )
                self.assertIs(evil_ok, False, f"Placeholder tlog/evil SAN must fail: {evil_msg}")
                evil_bundle_tlog = _make_bundle(evil_cert, evil_sig)
                evil_ok2, evil_msg2 = self.mod.verify_sigstore_bundle(
                    art, evil_bundle_tlog, expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc"
                )
                self.assertIs(evil_ok2, False, f"Evil SAN must fail even with tlog structure: {evil_msg2}")

                # Attack 2: Self-signed valid SAN WITHOUT Fulcio OID 1.3.6.1.4.1.57264.1.1 -> MUST return False
                noid_priv = ec.generate_private_key(ec.SECP256R1())
                noid_subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "no-oid")])
                noid_cert = (
                    x509.CertificateBuilder()
                    .subject_name(noid_subj)
                    .issuer_name(noid_subj)
                    .public_key(noid_priv.public_key())
                    .serial_number(2002)
                    .not_valid_before(now - dt.timedelta(minutes=5))
                    .not_valid_after(now + dt.timedelta(hours=1))
                    .add_extension(
                        x509.SubjectAlternativeName([x509.UniformResourceIdentifier(valid_san)]),
                        critical=False,
                    )
                    .sign(noid_priv, hashes.SHA256())
                )
                noid_sig = noid_priv.sign(digest_bytes, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
                noid_ok, noid_msg = self.mod.verify_sigstore_bundle(
                    art, _make_bundle(noid_cert, noid_sig), expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc"
                )
                self.assertIs(noid_ok, False, f"Missing Fulcio OID must fail: {noid_msg}")

                # Attack 3: Self-signed valid SAN + Fulcio OID without sigstore/CA anchor -> UNVERIFIED (None), never True
                ss_priv = ec.generate_private_key(ec.SECP256R1())
                ss_subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "self-signed")])
                ss_cert = (
                    x509.CertificateBuilder()
                    .subject_name(ss_subj)
                    .issuer_name(ss_subj)
                    .public_key(ss_priv.public_key())
                    .serial_number(2003)
                    .not_valid_before(now - dt.timedelta(minutes=5))
                    .not_valid_after(now + dt.timedelta(hours=1))
                    .add_extension(
                        x509.SubjectAlternativeName([x509.UniformResourceIdentifier(valid_san)]),
                        critical=False,
                    )
                    .add_extension(x509.UnrecognizedExtension(fulcio_oid, issuer_bytes), critical=False)
                    .sign(ss_priv, hashes.SHA256())
                )
                ss_sig = ss_priv.sign(digest_bytes, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
                ss_bundle = _make_bundle(ss_cert, ss_sig)
                with mock.patch.object(self.mod, "_verify_sigstore_with_library", return_value=None):
                    ss_ok, ss_msg = self.mod.verify_sigstore_bundle(
                        art, ss_bundle, expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc"
                    )
                    self.assertIsNone(ss_ok, f"Self-signed without Fulcio CA must never return True: {ss_msg}")

                # CA-signed Fulcio-like chain verified against pinned CA -> MUST return True; self-signed rejected (False)
                ca_priv = ec.generate_private_key(ec.SECP256R1())
                ca_subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Fulcio Test Root CA")])
                ca_cert = (
                    x509.CertificateBuilder()
                    .subject_name(ca_subj)
                    .issuer_name(ca_subj)
                    .public_key(ca_priv.public_key())
                    .serial_number(9001)
                    .not_valid_before(now - dt.timedelta(days=1))
                    .not_valid_after(now + dt.timedelta(days=30))
                    .add_extension(x509.BasicConstraints(ca=True, path_length=1), critical=True)
                    .sign(ca_priv, hashes.SHA256())
                )
                ca_pem = ca_cert.public_bytes(serialization.Encoding.PEM)

                ss_against_ca_ok, _ = self.mod.verify_sigstore_bundle(
                    art,
                    ss_bundle,
                    expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc",
                    trusted_ca_cert_pem=ca_pem,
                )
                self.assertIs(ss_against_ca_ok, False)

                leaf_priv = ec.generate_private_key(ec.SECP256R1())
                leaf_subj = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "quantfunc-release")])
                leaf_cert = (
                    x509.CertificateBuilder()
                    .subject_name(leaf_subj)
                    .issuer_name(ca_subj)
                    .public_key(leaf_priv.public_key())
                    .serial_number(1001)
                    .not_valid_before(now - dt.timedelta(minutes=5))
                    .not_valid_after(now + dt.timedelta(hours=1))
                    .add_extension(
                        x509.SubjectAlternativeName([x509.UniformResourceIdentifier(valid_san)]),
                        critical=False,
                    )
                    .add_extension(x509.UnrecognizedExtension(fulcio_oid, issuer_bytes), critical=False)
                    .sign(ca_priv, hashes.SHA256())
                )
                real_sig = leaf_priv.sign(digest_bytes, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
                real_bundle = _make_bundle(leaf_cert, real_sig)
                sig_ok, sig_msg = self.mod.verify_sigstore_bundle(
                    art,
                    real_bundle,
                    expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc",
                    trusted_ca_cert_pem=ca_pem,
                )
                self.assertIs(sig_ok, True, sig_msg)

                # Mocked official sigstore-python verifier path
                with mock.patch.object(
                    self.mod,
                    "_verify_sigstore_with_library",
                    return_value=(True, "Sigstore bundle verified via official Fulcio+Rekor verifier"),
                ):
                    lib_ok, _ = self.mod.verify_sigstore_bundle(
                        art, real_bundle, expected_identity="github.com/QuantFunc/ComfyUI-QuantFunc"
                    )
                    self.assertIs(lib_ok, True)

                # Bad signature or 1-byte tamper must return False
                art.write_bytes(payload[:-1] + b"X")
                ok_tamper, _ = self.mod.verify_sha256(art, digest_hex)
                sig_tamper, _ = self.mod.verify_sigstore_bundle(art, real_bundle, trusted_ca_cert_pem=ca_pem)
                self.assertFalse(ok_tamper)
                self.assertIs(sig_tamper, False)
            else:
                art.write_bytes(payload[:-1] + b"X")
                ok_tamper, _ = self.mod.verify_sha256(art, digest_hex)
                self.assertFalse(ok_tamper)

    def test_elf_dt_needed_host_cuda_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            clean_elf = tdir / "clean_host.so"
            clean_elf.write_bytes(_build_minimal_elf64(["libc.so.6", "libdl.so.2", "libpthread.so.0"]))
            ok, libs, _ = self.mod.check_elf_host_no_cuda(clean_elf)
            self.assertTrue(ok)
            self.assertEqual(libs, ["libc.so.6", "libdl.so.2", "libpthread.so.0"])

            bad_elf = tdir / "bad_host.so"
            bad_elf.write_bytes(_build_minimal_elf64(["libc.so.6", "libcudart.so.13"]))
            bad_ok, forbidden, _ = self.mod.check_elf_host_no_cuda(bad_elf)
            self.assertFalse(bad_ok)
            self.assertEqual(forbidden, ["libcudart.so.13"])

    def test_windows_native_authenticode_single_quote_and_negative_controls(self) -> None:
        # Non-Windows host must honestly report UNVERIFIED
        unv_ok, unv_msg = self.mod.verify_windows_authenticode("quantfunc.dll", is_windows=False)
        self.assertIsNone(unv_ok)
        self.assertIn("UNVERIFIED: Windows Authenticode", unv_msg)

        # Native ctypes WinVerifyTrust + CryptQueryObject with single-quote & CJK path
        win_path = r"C:\ComfyUI O'Connor 张三\quantfunc.dll"
        mock_dll, calls = _make_mock_windll(trust_rc=0, org_name="MYNDEER LLC")
        ok, msg = self.mod.verify_windows_authenticode(win_path, windll=mock_dll, is_windows=True)
        self.assertTrue(ok, msg)
        self.assertIn("MYNDEER LLC", msg)
        self.assertIn(("WinVerifyTrust", self.mod._WTD_STATEACTION_VERIFY, win_path), calls)
        self.assertIn(("WinVerifyTrust", self.mod._WTD_STATEACTION_CLOSE, win_path), calls)
        self.assertIn(("CryptQueryObject", win_path), calls)

        # Untrusted HRESULT
        bad_trust, _ = _make_mock_windll(trust_rc=-2146762496, org_name="MYNDEER LLC")
        ok_bad, _ = self.mod.verify_windows_authenticode(win_path, windll=bad_trust, is_windows=True)
        self.assertFalse(ok_bad)

        # Wrong organization
        bad_org, _ = _make_mock_windll(trust_rc=0, org_name="Untrusted Org")
        ok_org, msg_org = self.mod.verify_windows_authenticode(win_path, windll=bad_org, is_windows=True)
        self.assertFalse(ok_org)
        self.assertIn("Untrusted Org", msg_org)

        # Missing timestamp
        no_ts, _ = _make_mock_windll(trust_rc=0, org_name="MYNDEER LLC", timestamp_oid=None)
        ok_ts, msg_ts = self.mod.verify_windows_authenticode(win_path, windll=no_ts, is_windows=True)
        self.assertFalse(ok_ts)
        self.assertIn("timestamp", msg_ts.lower())

        # Win64 high-bit pointer preservation via ctypes.CFUNCTYPE (must never truncate 0x00007FF812345678 to 32-bit int!)
        if ctypes.sizeof(ctypes.c_void_p) >= 8:
            high_ptr = 0x00007FF812345678
            seen_ctx: list[int] = []
            cb_find_t = ctypes.CFUNCTYPE(
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_void_p,
            )
            cb_get_name_t = ctypes.CFUNCTYPE(
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_uint32,
            )
            cb_free_t = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
            mock_64, _ = _make_mock_windll(trust_rc=0, org_name="MYNDEER LLC")
            mock_64.crypt32.CertFindCertificateInStore = cb_find_t(lambda *_a: high_ptr)
            mock_64.crypt32.CertGetNameStringW = cb_get_name_t(
                lambda ctx, *_a: (seen_ctx.append(int(ctx)), 1)[-1]
            )
            mock_64.crypt32.CertFreeCertificateContext = cb_free_t(
                lambda ctx: (seen_ctx.append(int(ctx)), 1)[-1]
            )
            self.mod._configure_win32_ctypes(mock_64.wintrust, mock_64.crypt32)
            self.assertEqual(mock_64.crypt32.CertFindCertificateInStore.restype, ctypes.c_void_p)
            got_ctx = mock_64.crypt32.CertFindCertificateInStore(0x2001, 0x10001, 0, 0xB0000, None, None)
            self.assertEqual(got_ctx, high_ptr)

        # Standalone qf_engine.verify_windows_authenticode fallback enforces org + timestamp when helper absent
        import qf_engine as qfe

        with mock.patch.object(qfe, "_load_verify_integrity_helper", return_value=None):
            ok_qfe, msg_qfe = qfe.verify_windows_authenticode(win_path, windll=mock_dll, is_windows=True)
            self.assertTrue(ok_qfe, msg_qfe)
            bad_org_qfe, bad_org_msg = qfe.verify_windows_authenticode(win_path, windll=bad_org, is_windows=True)
            self.assertFalse(bad_org_qfe)
            self.assertIn("Untrusted Org", bad_org_msg)
            no_ts_qfe, no_ts_msg = qfe.verify_windows_authenticode(win_path, windll=no_ts, is_windows=True)
            self.assertFalse(no_ts_qfe)
            self.assertIn("timestamp", no_ts_msg.lower())

    def test_manifest_windows_authenticode_policy_validation(self) -> None:
        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))

        # required=False and mixed-case CA subject_org pass validation
        mf_false = copy.deepcopy(manifest)
        mf_false["windows_authenticode"] = {
            "required": False,
            "subject_org": "MYNDEER LLC",
            "require_chain": True,
            "require_timestamp": True,
        }
        self.assertEqual(self.mod.validate_manifest(mf_false, require_hashes=False), [])

        mf_case = copy.deepcopy(manifest)
        mf_case["windows_authenticode"] = {
            "required": True,
            "subject_org": "myndeer LLC",
            "require_chain": True,
            "require_timestamp": True,
        }
        self.assertEqual(self.mod.validate_manifest(mf_case, require_hashes=False), [])

        mf_false_relax = copy.deepcopy(manifest)
        mf_false_relax["windows_authenticode"] = {
            "required": False,
            "subject_org": "myndeer LLC",
            "require_chain": False,
            "require_timestamp": False,
        }
        self.assertEqual(self.mod.validate_manifest(mf_false_relax, require_hashes=False), [])

        # Fail-closed rejections for malformed windows_authenticode fields
        bad_policies: list[Any] = [
            None,
            "skip",
            {"required": 0, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": True},
            {"required": "false", "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": "MYNDEER LLC", "require_chain": False, "require_timestamp": True},
            {"required": True, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": False},
            {"required": True, "subject_org": "MYNDEER LLC", "require_chain": 1, "require_timestamp": True},
            {"required": True, "subject_org": "MYNDEER LLC", "require_chain": True, "require_timestamp": "true"},
            {"required": True, "subject_org": "", "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": " MYNDEER LLC ", "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": "MYNDEER\nLLC", "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": "MYNDEER\x7fLLC", "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": "A" * 129, "require_chain": True, "require_timestamp": True},
            {"required": True, "subject_org": None, "require_chain": True, "require_timestamp": True},
        ]
        for bad_pol in bad_policies:
            with self.subTest(bad_policy=bad_pol):
                m_bad = copy.deepcopy(manifest)
                m_bad["windows_authenticode"] = bad_pol
                self.assertTrue(self.mod.validate_manifest(m_bad, require_hashes=False))

    def test_cli_check_authenticode_manifest_driven_policy(self) -> None:
        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            dll_p = tdir / "quantfunc.dll"
            dll_p.write_bytes(b"MZ-DUMMY-PE")

            # (1) Finalized on-disk manifest (required=False) -> SKIPPED without calling WinVerifyTrust
            self.assertIs((manifest.get("windows_authenticode") or {}).get("required"), False)
            mf_false = copy.deepcopy(manifest)
            mf_false["windows_authenticode"]["required"] = False
            mf_false_p = tdir / "mf_false.json"
            mf_false_p.write_text(json.dumps(mf_false), encoding="utf-8")
            buf = io.StringIO()
            with (
                mock.patch.object(
                    self.mod,
                    "verify_windows_authenticode",
                    side_effect=AssertionError("verify_windows_authenticode must be skipped when required=False"),
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = self.mod.main(["--manifest", str(mf_false_p), "--file", str(dll_p), "--check-authenticode", "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["ok"])
            wa_chk = next(c for c in out["checks"] if c["check"] == "windows_authenticode")
            self.assertTrue(wa_chk["ok"])
            self.assertEqual(wa_chk["status"], "SKIPPED")
            self.assertIn("Coming soon", wa_chk["detail"])

            # (2) Valid manifest with required=True + custom subject_org -> enforces fail-closed with manifest subject_org
            mf_true = copy.deepcopy(manifest)
            mf_true["windows_authenticode"] = {
                "required": True,
                "subject_org": "myndeer LLC",
                "require_chain": True,
                "require_timestamp": True,
            }
            mf_true_p = tdir / "mf_true.json"
            mf_true_p.write_text(json.dumps(mf_true), encoding="utf-8")

            seen_orgs: list[str] = []

            def _mock_fail(path, *, expected_org=self.mod.EXPECTED_WINDOWS_ORG):
                _ = path
                seen_orgs.append(expected_org)
                return False, "unsigned PE"

            buf_fail = io.StringIO()
            with (
                mock.patch.object(self.mod, "verify_windows_authenticode", side_effect=_mock_fail),
                contextlib.redirect_stdout(buf_fail),
            ):
                rc_fail = self.mod.main(["--manifest", str(mf_true_p), "--file", str(dll_p), "--check-authenticode", "--json"])
            self.assertEqual(rc_fail, 1)
            self.assertEqual(seen_orgs, ["myndeer LLC"])
            self.assertFalse(json.loads(buf_fail.getvalue())["ok"])

            seen_orgs.clear()

            def _mock_pass(path, *, expected_org=self.mod.EXPECTED_WINDOWS_ORG):
                _ = path
                seen_orgs.append(expected_org)
                return True, f"verified ({expected_org})"

            buf_pass = io.StringIO()
            with (
                mock.patch.object(self.mod, "verify_windows_authenticode", side_effect=_mock_pass),
                contextlib.redirect_stdout(buf_pass),
            ):
                rc_pass = self.mod.main(["--manifest", str(mf_true_p), "--file", str(dll_p), "--check-authenticode", "--json"])
            self.assertEqual(rc_pass, 0)
            self.assertEqual(seen_orgs, ["myndeer LLC"])
            self.assertTrue(json.loads(buf_pass.getvalue())["ok"])

            # (3) --manifest omitted -> enforces EXPECTED_WINDOWS_ORG fail-closed
            seen_orgs.clear()
            buf_nomf = io.StringIO()
            with (
                mock.patch.object(self.mod, "verify_windows_authenticode", side_effect=_mock_fail),
                contextlib.redirect_stdout(buf_nomf),
            ):
                rc_nomf = self.mod.main(["--file", str(dll_p), "--check-authenticode", "--json"])
            self.assertEqual(rc_nomf, 1)
            self.assertEqual(seen_orgs, [self.mod.EXPECTED_WINDOWS_ORG])

            # (4) Invalid manifest with required=False MUST NOT waive Authenticode
            mf_bad = copy.deepcopy(mf_false)
            mf_bad["release_tag"] = "../evil"
            mf_bad_p = tdir / "mf_bad.json"
            mf_bad_p.write_text(json.dumps(mf_bad), encoding="utf-8")
            seen_orgs.clear()
            buf_bad = io.StringIO()
            with (
                mock.patch.object(self.mod, "verify_windows_authenticode", side_effect=_mock_fail),
                contextlib.redirect_stdout(buf_bad),
            ):
                rc_bad = self.mod.main(["--manifest", str(mf_bad_p), "--file", str(dll_p), "--check-authenticode", "--json"])
            self.assertEqual(rc_bad, 1)
            self.assertEqual(seen_orgs, [self.mod.EXPECTED_WINDOWS_ORG])

    def test_mutation_m11_subproc_injection_detected(self) -> None:
        bad_src = "import subprocess\n\ndef f():\n    return subprocess.run(['pwsh'])\n"
        tree = ast.parse(bad_src)
        imported = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        self.assertIn("subprocess", imported)

    def test_mutation_m_c14_phase_a_manifest_and_url_builder(self) -> None:
        """M-C14: mutating build_download_urls or manifest engine_version breaks Phase-A 0.0.31 contract."""
        import types as _types  # noqa: PLC0415

        src = _SCRIPT_PATH.read_text(encoding="utf-8")
        target = 'ordered.append(("r2", validate_public_https_url(f"{r2_base}/{rel_path}")))'
        self.assertEqual(src.count(target), 1)
        mut_src = src.replace(
            target,
            'ordered.append(("r2", validate_public_https_url(f"{r2_base}/0.0.31/{rel_path}")))',
            1,
        )
        ns: dict[str, Any] = {"__file__": str(_SCRIPT_PATH)}
        exec(compile(mut_src, str(_SCRIPT_PATH), "exec"), ns)  # noqa: S102
        mut_mod = _types.SimpleNamespace(**ns)
        with mock.patch.object(self, "mod", mut_mod):
            with self.assertRaises(AssertionError):
                self.test_manifest_schema_and_mirror_order()

        manifest = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest.get("engine_version"), "0.0.31")
        self.assertEqual(manifest.get("status"), "RELEASED")
        self.assertEqual(self.mod.validate_manifest(manifest, require_hashes=True), [])

        # Feed mutated engine_version / release_tag / rel_path through REAL validate_manifest (must reject!)
        mut_ver = copy.deepcopy(manifest)
        mut_ver["engine_version"] = "0.0.30"
        errs_ver = self.mod.validate_manifest(mut_ver, require_hashes=False)
        self.assertTrue(errs_ver, "validate_manifest must reject engine_version/release_tag mismatch")
        self.assertTrue(any("mismatch" in e for e in errs_ver), errs_ver)

        mut_tag = copy.deepcopy(manifest)
        mut_tag["release_tag"] = "engine-0.0.30"
        errs_tag = self.mod.validate_manifest(mut_tag, require_hashes=False)
        self.assertTrue(errs_tag, "validate_manifest must reject release_tag/engine_version mismatch")

        mut_rel = copy.deepcopy(manifest)
        mut_rel["platforms"]["linux"]["cuda_majors"]["13"]["host"]["rel_path"] = "0.0.30/linux/libquantfunc.so"
        errs_rel = self.mod.validate_manifest(mut_rel, require_hashes=False)
        self.assertTrue(errs_rel, "validate_manifest must reject rel_path version mismatch")


if __name__ == "__main__":
    unittest.main(verbosity=2)
