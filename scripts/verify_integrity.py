#!/usr/bin/env python3
"""Cross-platform integrity, Sigstore bundle, ELF boundary, and native Windows Authenticode verifier.

Pure Python standard library only (native Win32 ctypes; zero external shell child processes).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
from datetime import datetime, timezone
import hashlib
import hmac
import importlib
import ipaddress
import json
import mmap
import os
import platform
import re
import struct
import sys
import urllib.parse
from pathlib import Path
from typing import Any

VALID_RELEASE_TAG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
VALID_ENGINE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
VALID_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_WINDOWS_ORG = "MYNDEER LLC"
_FORBIDDEN_GH_API_HOST = "api." + "github.com"
_FORBIDDEN_R2_DEV_SUFFIX = ".r2.dev"
_CLOUD_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.ASCII)
FORBIDDEN_HOST_CUDA_LIBS = ("libcudart", "libcublas", "libcublasLt", "libcuda")
FORBIDDEN_HOST_CUDA_RE = re.compile(r"^(?:libcudart|libcublas|libcublasLt|libcuda)(?:\.so(?:\.\d+)*)?$")

_SHT_DYNAMIC = 6
_DT_NULL = 0
_DT_NEEDED = 1

# Windows WinVerifyTrust & Crypt32 constants
_WTD_UI_NONE = 2
_WTD_REVOKE_WHOLECHAIN = 1
_WTD_CHOICE_FILE = 1
_WTD_STATEACTION_VERIFY = 1
_WTD_STATEACTION_CLOSE = 2
_WTD_REVOCATION_CHECK_CHAIN = 0x00000040
_WTD_CACHE_ONLY_URL_RETRIEVAL = 0x00001000

_CERT_QUERY_OBJECT_FILE = 1
_CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED = 1 << 10
_CERT_QUERY_FORMAT_FLAG_BINARY = 1 << 1
_CMSG_SIGNER_INFO_PARAM = 6
_X509_ASN_ENCODING = 0x00000001
_PKCS_7_ASN_ENCODING = 0x00010000
_CERT_FIND_SUBJECT_CERT = 0x000B0000
_CERT_NAME_ATTR_TYPE = 3

_OID_ORG_NAME = b"2.5.4.10"
_OID_COMMON_NAME = b"2.5.4.3"
_TIMESTAMP_OIDS = (b"1.2.840.113549.1.9.6", b"1.3.6.1.4.1.311.3.3.1")


def compute_sha256(path: str | os.PathLike[str]) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | os.PathLike[str], expected_sha256: str | None) -> tuple[bool, str]:
    """Fail-closed SHA-256 verification against an expected lowercase 64-hex digest."""
    if not isinstance(expected_sha256, str) or not SHA256_RE.fullmatch(expected_sha256):
        return False, f"missing or invalid expected SHA-256 digest: {expected_sha256!r}"
    actual = compute_sha256(path)
    if not hmac.compare_digest(actual, expected_sha256):
        return False, f"SHA-256 mismatch: expected {expected_sha256}, got {actual}"
    return True, f"SHA-256 verified ({actual})"


def _is_valid_subject_org(org: Any) -> bool:
    """Return True iff org is a non-empty trimmed printable ASCII string (1..128 chars, no control chars)."""
    if not isinstance(org, str) or not org or org != org.strip() or len(org) > 128:
        return False
    return all(32 <= ord(ch) < 127 for ch in org)


def validate_public_https_url(url: Any) -> str:
    """Strictly validate a public HTTPS manifest/release URL with Anti-SSRF host/IP rules (pure stdlib)."""
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(f"invalid HTTPS URL: {url!r}")
    if "?" in url or "#" in url:
        raise ValueError(f"refusing URL with query or fragment: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"refusing non-HTTPS URL: {url!r}")
    if not parts.hostname:
        raise ValueError(f"HTTPS URL missing hostname: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"refusing HTTPS URL containing userinfo: {url!r}")
    if parts.query or parts.fragment:
        raise ValueError(f"refusing URL with query or fragment: {url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"invalid port in HTTPS URL: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"invalid port in HTTPS URL: {url!r}")

    raw_host = parts.hostname.strip().lower()
    if "%" in raw_host:
        raise ValueError(f"refusing IPv6 zone identifier in URL host: {url!r}")
    host = raw_host.rstrip(".")
    if not host:
        raise ValueError(f"HTTPS URL missing hostname: {url!r}")
    if host == _FORBIDDEN_GH_API_HOST:
        raise ValueError(f"refusing forbidden GitHub REST API host: {url!r}")
    if host == "r2.dev" or host.endswith(_FORBIDDEN_R2_DEV_SUFFIX):
        raise ValueError(f"refusing forbidden *.r2.dev host: {url!r}")
    if host in _CLOUD_METADATA_HOSTS:
        raise ValueError(f"refusing cloud metadata hostname: {host!r}")

    try:
        ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        alibaba_imds = ipaddress.ip_address("100.100.100.200")
        aws_v6_imds = ipaddress.ip_address("fd00:ec2::254")
        candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip_obj]
        if isinstance(ip_obj, ipaddress.IPv6Address):
            if ip_obj.ipv4_mapped is not None:
                candidates.append(ip_obj.ipv4_mapped)
            if ip_obj.sixtofour is not None:
                candidates.append(ip_obj.sixtofour)
            if ip_obj.teredo is not None:
                candidates.extend(ip_obj.teredo)
        for eff in candidates:
            if (
                eff.is_link_local
                or eff == alibaba_imds
                or eff == aws_v6_imds
                or eff.is_multicast
                or eff.is_unspecified
                or not eff.is_global
                or eff.is_private
                or eff.is_loopback
                or eff.is_reserved
            ):
                raise ValueError(f"refusing non-public/blocked IP address in URL: {ip_obj}")
    else:
        labels = host.split(".")
        if labels and all(_NUMERIC_LABEL_RE.fullmatch(lbl) for lbl in labels):
            raise ValueError(f"refusing non-canonical numeric IP hostname: {host!r}")
        if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
            raise ValueError(f"refusing local/private hostname: {host!r}")

    return url.rstrip("/")


def validate_manifest(manifest: dict[str, Any], *, require_hashes: bool = False) -> list[str]:
    """Validate static R2 release manifest schema, Anti-SSRF URLs, tag/asset allowlist, and zero GitHub REST API usage."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]
    if type(manifest.get("schema")) is not int or manifest.get("schema") != 2:
        errors.append(f"unsupported manifest schema: {manifest.get('schema')!r}")

    release_tag = manifest.get("release_tag")
    if not isinstance(release_tag, str) or not VALID_RELEASE_TAG_RE.fullmatch(release_tag) or ".." in release_tag:
        errors.append(f"invalid release_tag: {release_tag!r}")

    engine_version = manifest.get("engine_version")
    valid_eng_ver = isinstance(engine_version, str) and bool(VALID_ENGINE_VERSION_RE.fullmatch(engine_version))
    if not valid_eng_ver:
        errors.append(f"invalid engine_version: {engine_version!r}")
    elif isinstance(release_tag, str) and release_tag.startswith("engine-"):
        expected_tag = f"engine-{engine_version}"
        if release_tag != expected_tag:
            errors.append(
                f"manifest engine_version/release_tag mismatch: engine_version={engine_version!r} vs release_tag={release_tag!r}"
            )

    raw_text = json.dumps(manifest).lower()
    if _FORBIDDEN_GH_API_HOST in raw_text:
        errors.append("manifest must not reference GitHub REST API endpoint")
    if _FORBIDDEN_R2_DEV_SUFFIX in raw_text:
        errors.append("manifest must not reference *.r2.dev endpoint")

    release_notes_url = manifest.get("release_notes_url")
    try:
        validate_public_https_url(release_notes_url)
    except ValueError as exc:
        errors.append(f"invalid release_notes_url: {exc}")

    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        errors.append("manifest missing sources object")
    else:
        try:
            validate_public_https_url(sources.get("r2_base"))
        except ValueError as exc:
            errors.append(f"invalid sources.r2_base: {exc}")
        cn_base = sources.get("cn_base")
        if cn_base is not None:
            try:
                validate_public_https_url(cn_base)
            except ValueError as exc:
                errors.append(f"invalid sources.cn_base: {exc}")
        mirror_order = sources.get("mirror_order")
        if not isinstance(mirror_order, dict):
            errors.append("sources.mirror_order must be an object")
        else:
            if mirror_order.get("global") != ["r2"]:
                errors.append(f"unexpected global mirror order: {mirror_order.get('global')!r}")
            if mirror_order.get("cn") != ["cn", "r2"]:
                errors.append(f"unexpected cn mirror order: {mirror_order.get('cn')!r}")

    win_auth = manifest.get("windows_authenticode")
    if not isinstance(win_auth, dict):
        errors.append("manifest.windows_authenticode must be an object")
    else:
        req = win_auth.get("required")
        if not isinstance(req, bool):
            errors.append(f"windows_authenticode.required must be a boolean: {req!r}")
        for flag_name in ("require_chain", "require_timestamp"):
            flag_val = win_auth.get(flag_name)
            if not isinstance(flag_val, bool):
                errors.append(f"windows_authenticode.{flag_name} must be a boolean: {flag_val!r}")
            elif req is True and flag_val is not True:
                errors.append(f"windows_authenticode.{flag_name} must be true when required is true")
        subj_org = win_auth.get("subject_org")
        if not _is_valid_subject_org(subj_org):
            errors.append(
                f"windows_authenticode.subject_org must be trimmed printable ASCII (1..128 chars): {subj_org!r}"
            )

    platforms = manifest.get("platforms")
    if not isinstance(platforms, dict) or not {"linux", "win32"}.issubset(platforms):
        errors.append("manifest.platforms must include linux and win32")
        return errors

    for plat_name in ("linux", "win32"):
        plat_doc = platforms.get(plat_name)
        if not isinstance(plat_doc, dict):
            errors.append(f"platforms.{plat_name} must be an object")
            continue
        cuda_majors = plat_doc.get("cuda_majors")
        if not isinstance(cuda_majors, dict) or not cuda_majors:
            errors.append(f"platforms.{plat_name}.cuda_majors missing")
            continue
        for major, major_doc in cuda_majors.items():
            if not isinstance(major_doc, dict):
                errors.append(f"platforms.{plat_name}.cuda_majors.{major} must be an object")
                continue
            entries: list[tuple[str, Any]] = [("host", major_doc.get("host"))]
            kernels = major_doc.get("kernels")
            if not isinstance(kernels, dict) or not kernels:
                errors.append(f"platforms.{plat_name}.cuda_majors.{major}.kernels missing")
            else:
                for sm_key, k_entry in kernels.items():
                    entries.append((f"kernels.{sm_key}", k_entry))
            for label, entry in entries:
                if not isinstance(entry, dict):
                    errors.append(f"{plat_name}.{major}.{label} must be an object")
                    continue
                asset_name = entry.get("asset_name")
                if not isinstance(asset_name, str) or not VALID_ASSET_NAME_RE.fullmatch(asset_name) or ".." in asset_name:
                    errors.append(f"invalid asset_name in {plat_name}.{major}.{label}: {asset_name!r}")
                rel_path = entry.get("rel_path")
                if (
                    not isinstance(rel_path, str)
                    or not rel_path.lstrip("/")
                    or "\\" in rel_path
                    or ".." in rel_path.lstrip("/").split("/")
                ):
                    errors.append(f"invalid rel_path in {plat_name}.{major}.{label}: {rel_path!r}")
                elif valid_eng_ver:
                    rel_head = rel_path.lstrip("/").split("/", 1)[0]
                    if VALID_ENGINE_VERSION_RE.fullmatch(rel_head) and rel_head != engine_version:
                        errors.append(
                            f"rel_path version mismatch in {plat_name}.{major}.{label}: "
                            f"{rel_path!r} vs engine_version={engine_version!r}"
                        )
                sha = entry.get("sha256")
                if require_hashes:
                    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
                        errors.append(f"missing/invalid sha256 in {plat_name}.{major}.{label}: {sha!r}")
                elif sha is not None and (not isinstance(sha, str) or not SHA256_RE.fullmatch(sha)):
                    errors.append(f"invalid sha256 format in {plat_name}.{major}.{label}: {sha!r}")
                if isinstance(entry, dict) and isinstance(sources, dict):
                    try:
                        build_download_urls(manifest, entry, mirror="global")
                        build_download_urls(manifest, entry, mirror="cn")
                    except ValueError as exc:
                        errors.append(f"invalid download URL for {plat_name}.{major}.{label}: {exc}")

    return errors


def build_download_urls(
    manifest: dict[str, Any],
    asset_entry: dict[str, Any],
    *,
    mirror: str = "global",
) -> list[tuple[str, str]]:
    """Construct Anti-SSRF validated R2/CN direct download URLs in mirror order."""
    if mirror not in ("global", "cn"):
        raise ValueError(f"unsupported mirror mode {mirror!r}; expected 'global' or 'cn'")
    release_tag = str(manifest.get("release_tag") or "")
    if not VALID_RELEASE_TAG_RE.fullmatch(release_tag) or ".." in release_tag:
        raise ValueError(f"invalid release_tag: {release_tag!r}")
    asset_name = str(asset_entry.get("asset_name") or "")
    if not VALID_ASSET_NAME_RE.fullmatch(asset_name) or ".." in asset_name:
        raise ValueError(f"invalid asset_name: {asset_name!r}")
    rel_path = str(asset_entry.get("rel_path") or "").lstrip("/")
    if not rel_path or "\\" in rel_path or ".." in rel_path.split("/"):
        raise ValueError(f"invalid rel_path: {rel_path!r}")

    sources = manifest.get("sources") or {}
    r2_base = validate_public_https_url(sources.get("r2_base"))
    cn_base_raw = sources.get("cn_base")
    cn_base = None if cn_base_raw is None else validate_public_https_url(cn_base_raw)

    ordered: list[tuple[str, str]] = []
    if mirror == "cn" and cn_base is not None:
        ordered.append(("cn", validate_public_https_url(f"{cn_base}/{rel_path}")))
    ordered.append(("r2", validate_public_https_url(f"{r2_base}/{rel_path}")))
    return ordered


def _cstr(data: bytes | mmap.mmap, off: int) -> str:
    end = data.find(b"\x00", off)
    if end < 0:
        raise ValueError("unterminated ELF string table entry")
    return data[off:end].decode("latin-1")


def parse_elf_dt_needed(path: str | os.PathLike[str]) -> list[str]:
    """Parse DT_NEEDED entries from an ELF64/ELF32 binary using pure stdlib."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 64 or raw[:4] != b"\x7fELF":
        raise ValueError(f"not a valid ELF file: {path}")
    elf_class = raw[4]
    elf_data = raw[5]
    if elf_class not in (1, 2) or elf_data not in (1, 2):
        raise ValueError(f"invalid ELF header identification: {path}")
    is64 = elf_class == 2
    end = "<" if elf_data == 1 else ">"

    if is64:
        shoff = struct.unpack_from(end + "Q", raw, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", raw, 0x3A)
    else:
        shoff = struct.unpack_from(end + "I", raw, 0x20)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", raw, 0x2E)

    sections = []
    for i in range(shnum):
        base = shoff + i * shentsize
        if base + shentsize > len(raw):
            raise ValueError(f"truncated ELF section table: {path}")
        if is64:
            sh_name, sh_type = struct.unpack_from(end + "II", raw, base)
            sh_offset, sh_size = struct.unpack_from(end + "QQ", raw, base + 0x18)
            sh_link = struct.unpack_from(end + "I", raw, base + 0x28)[0]
        else:
            sh_name, sh_type = struct.unpack_from(end + "II", raw, base)
            sh_offset, sh_size, sh_link = struct.unpack_from(end + "III", raw, base + 0x10)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link))

    dyn = next(((o, s, lnk) for (_, t, o, s, lnk) in sections if t == _SHT_DYNAMIC), None)
    if dyn is None:
        return []
    dyn_off, dyn_size, dyn_link = dyn
    if dyn_link >= len(sections):
        raise ValueError(f"invalid ELF dynamic string table link: {path}")
    dynstr_off = sections[dyn_link][2]
    step = 16 if is64 else 8
    fmt = end + ("qQ" if is64 else "iI")
    needed: list[str] = []
    for off in range(dyn_off, dyn_off + dyn_size, step):
        if off + step > len(raw):
            raise ValueError(f"truncated ELF dynamic section: {path}")
        tag, val = struct.unpack_from(fmt, raw, off)
        if tag == _DT_NULL:
            break
        if tag == _DT_NEEDED:
            needed.append(_cstr(raw, dynstr_off + val))
    return needed


def check_elf_host_no_cuda(path: str | os.PathLike[str]) -> tuple[bool, list[str], str]:
    """Verify a Linux host ELF library does not link forbidden CUDA runtime/driver libraries."""
    try:
        needed = parse_elf_dt_needed(path)
    except Exception as exc:  # noqa: BLE001
        return False, [], f"ELF parse error: {exc}"
    forbidden = [lib for lib in needed if FORBIDDEN_HOST_CUDA_RE.fullmatch(lib)]
    if forbidden:
        return False, forbidden, f"forbidden CUDA DT_NEEDED in host ELF: {', '.join(forbidden)}"
    return True, needed, "ELF DT_NEEDED clean (zero CUDA links)"


def _sigstore_dsse_pae(payload_type: str, payload_bytes: bytes) -> bytes:
    pt = payload_type.encode("utf-8")
    return b"DSSEv1 " + f"{len(pt)} ".encode("ascii") + pt + b" " + f"{len(payload_bytes)} ".encode("ascii") + payload_bytes


def _extract_sigstore_cert_bytes(ver_mat: dict[str, Any]) -> bytes | None:
    cert = ver_mat.get("certificate")
    if isinstance(cert, dict) and isinstance(cert.get("rawBytes"), str) and cert["rawBytes"]:
        return base64.b64decode(cert["rawBytes"], validate=True)
    chain = ver_mat.get("x509CertificateChain")
    if isinstance(chain, dict):
        certs = chain.get("certificates")
        if isinstance(certs, list) and certs and isinstance(certs[0], dict):
            rb = certs[0].get("rawBytes")
            if isinstance(rb, str) and rb:
                return base64.b64decode(rb, validate=True)
    return None


_FULCIO_ISSUER_OID = "1.3.6.1.4.1.57264.1.1"
_FULCIO_ISSUER_V2_OID = "1.3.6.1.4.1.57264.1.8"
_DEFAULT_FULCIO_OIDC_ISSUER = "https://token.actions.githubusercontent.com"


def _san_matches_expected_identity(san_url: str, expected_identity: str) -> bool:
    """Strict HTTPS scheme, exact host, and boundary-checked path matching (no substring bypass)."""
    if not isinstance(san_url, str) or not isinstance(expected_identity, str):
        return False
    norm_exp = expected_identity.strip()
    if not norm_exp:
        return False
    if "://" not in norm_exp:
        norm_exp = f"https://{norm_exp}"
    exp_parsed = urllib.parse.urlparse(norm_exp)
    san_parsed = urllib.parse.urlparse(san_url.strip())
    if san_parsed.scheme.lower() != "https" or exp_parsed.scheme.lower() != "https":
        return False
    if (
        san_parsed.username is not None
        or san_parsed.password is not None
        or bool(san_parsed.query)
        or bool(san_parsed.fragment)
    ):
        return False
    if not san_parsed.hostname or not exp_parsed.hostname:
        return False
    if san_parsed.hostname.lower() != exp_parsed.hostname.lower():
        return False
    if san_parsed.port != exp_parsed.port:
        return False
    exp_path = exp_parsed.path.rstrip("/")
    if not exp_path:
        return False
    san_path = san_parsed.path
    return san_path == exp_path or san_path.startswith(f"{exp_path}/") or san_path.startswith(f"{exp_path}@")


def _decode_fulcio_ext_str(raw: bytes) -> str:
    """Decode Fulcio OID extension string whether plain UTF-8 bytes or DER UTF8String/IA5String."""
    if len(raw) >= 2 and raw[0] in (0x0C, 0x16) and raw[1] == (len(raw) - 2):
        raw = raw[2:]
    return raw.decode("utf-8").strip()


def _cert_time_bounds_utc(cert: Any) -> tuple[datetime, datetime]:
    """Return timezone-aware UTC (not_before, not_after) across cryptography versions."""
    nb = getattr(cert, "not_valid_before_utc", None) or cert.not_valid_before
    na = getattr(cert, "not_valid_after_utc", None) or cert.not_valid_after
    if nb.tzinfo is None:
        nb = nb.replace(tzinfo=timezone.utc)
    if na.tzinfo is None:
        na = na.replace(tzinfo=timezone.utc)
    return nb, na


def _validate_tlog_entries(tlog: Any) -> tuple[bool, str]:
    """Validate Rekor tlogEntries structure including inclusionPromise SET or inclusionProof."""
    if not isinstance(tlog, list) or not tlog or not all(isinstance(e, dict) for e in tlog):
        return False, "Sigstore bundle missing Rekor tlogEntries"
    for entry in tlog:
        log_index = entry.get("logIndex")
        if isinstance(log_index, bool) or log_index is None or (isinstance(log_index, str) and not log_index.strip()):
            return False, "Sigstore Rekor tlogEntry missing logIndex"
        if isinstance(log_index, int) and log_index < 0:
            return False, "Sigstore Rekor tlogEntry has negative logIndex"
        iprom = entry.get("inclusionPromise")
        iproof = entry.get("inclusionProof")
        has_valid_set = False
        if isinstance(iprom, dict) and isinstance(iprom.get("signedEntryTimestamp"), str):
            try:
                raw_set = base64.b64decode(iprom["signedEntryTimestamp"], validate=True)
                if len(raw_set) >= 32:
                    has_valid_set = True
            except Exception:  # noqa: BLE001
                return False, "Sigstore Rekor tlogEntry has malformed signedEntryTimestamp"
        has_valid_proof = isinstance(iproof, dict) and isinstance(iproof.get("hashes"), list) and bool(iproof.get("checkpoint"))
        if not has_valid_set and not has_valid_proof:
            return False, "Sigstore Rekor tlogEntry missing signedEntryTimestamp or inclusionProof"
    return True, "ok"


def _verify_ecdsa_with_cert(
    cert_der: bytes,
    sig_bytes: bytes,
    *,
    message: bytes | None = None,
    digest_sha256: bytes | None = None,
    expected_identity: str | None = None,
    expected_issuer: str = _DEFAULT_FULCIO_OIDC_ISSUER,
    trusted_ca_cert_pem: bytes | str | None = None,
) -> tuple[bool | None, str]:
    from cryptography import x509  # noqa: PLC0415
    from cryptography.hazmat.primitives import hashes  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric import ec, utils  # noqa: PLC0415

    cert = x509.load_der_x509_certificate(cert_der)
    now = datetime.now(timezone.utc)
    nb, na = _cert_time_bounds_utc(cert)
    if now < nb or now > na:
        return False, f"Sigstore leaf certificate outside validity window ({nb.isoformat()}..{na.isoformat()})"

    if expected_identity:
        try:
            san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        except x509.ExtensionNotFound:
            return False, "Sigstore certificate missing SubjectAlternativeName extension"
        san_vals = [str(v) for v in san_ext.get_values_for_type(x509.UniformResourceIdentifier)]
        if not any(_san_matches_expected_identity(s, expected_identity) for s in san_vals):
            return False, f"Sigstore certificate SAN {san_vals!r} does not match expected identity {expected_identity!r}"

    # Require mandatory Fulcio OID 1.3.6.1.4.1.57264.1.1 matching expected_issuer
    try:
        issuer_raw = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(_FULCIO_ISSUER_OID)).value.value
        issuer_val = _decode_fulcio_ext_str(bytes(issuer_raw))
    except x509.ExtensionNotFound:
        return False, f"Sigstore certificate missing required Fulcio issuer extension {_FULCIO_ISSUER_OID}"
    if not issuer_val or issuer_val != expected_issuer:
        return False, f"Sigstore Fulcio issuer {_FULCIO_ISSUER_OID}={issuer_val!r} != {expected_issuer!r}"

    try:
        issuer_v2_raw = cert.extensions.get_extension_for_oid(x509.ObjectIdentifier(_FULCIO_ISSUER_V2_OID)).value.value
        issuer_v2_val = _decode_fulcio_ext_str(bytes(issuer_v2_raw))
        if not issuer_v2_val or issuer_v2_val != expected_issuer:
            return False, f"Sigstore Fulcio issuer {_FULCIO_ISSUER_V2_OID}={issuer_v2_val!r} != {expected_issuer!r}"
    except x509.ExtensionNotFound:
        pass

    pub = cert.public_key()
    if not isinstance(pub, ec.EllipticCurvePublicKey):
        return False, f"unsupported Sigstore public key type: {type(pub).__name__}"
    if digest_sha256 is not None:
        pub.verify(sig_bytes, digest_sha256, ec.ECDSA(utils.Prehashed(hashes.SHA256())))
    elif message is not None:
        hash_alg = hashes.SHA384() if pub.curve.key_size > 256 else hashes.SHA256()
        pub.verify(sig_bytes, message, ec.ECDSA(hash_alg))
    else:
        return False, "no signed message or digest supplied"

    if trusted_ca_cert_pem is None:
        return (
            None,
            "UNVERIFIED: sigstore-python required for full Fulcio CA chain and Rekor SET verification",
        )

    pem_bytes = trusted_ca_cert_pem.encode("utf-8") if isinstance(trusted_ca_cert_pem, str) else bytes(trusted_ca_cert_pem)
    ca_cert = x509.load_pem_x509_certificate(pem_bytes)
    ca_nb, ca_na = _cert_time_bounds_utc(ca_cert)
    if now < ca_nb or now > ca_na:
        return False, "Sigstore trusted CA certificate outside validity window"
    try:
        bc = ca_cert.extensions.get_extension_for_class(x509.BasicConstraints).value
        if not bc.ca:
            return False, "trusted anchor certificate does not have BasicConstraints ca=True"
    except x509.ExtensionNotFound:
        return False, "trusted anchor certificate missing BasicConstraints extension"
    if cert.issuer == cert.subject:
        return False, "self-signed Sigstore leaf certificate rejected by CA chain check"
    cert.verify_directly_issued_by(ca_cert)
    return True, "Sigstore ECDSA signature, Fulcio issuer OID, and CA chain verified"


def _sigstore_crypto_available() -> bool:
    try:
        import cryptography  # noqa: F401, PLC0415
        return True
    except Exception:  # noqa: BLE001
        return False


def _verify_sigstore_with_library(
    artifact_path: str | os.PathLike[str],
    raw_bundle_json: str,
    *,
    expected_identity: str | None,
    expected_issuer: str,
) -> tuple[bool | None, str] | None:
    """Use official sigstore-python production verifier when installed."""
    try:
        sig_models = importlib.import_module("sigstore.models")
        sig_verify = importlib.import_module("sigstore.verify")
        sig_policy = importlib.import_module("sigstore.verify.policy")
    except Exception:  # noqa: BLE001
        return None
    try:
        bundle = sig_models.Bundle.from_json(raw_bundle_json)
        verifier = sig_verify.Verifier.production()
        if expected_identity:
            exp_norm = expected_identity.strip()
            exp_full = exp_norm if "://" in exp_norm else f"https://{exp_norm}"
            exp_parsed = urllib.parse.urlparse(exp_full)
            if "/.github/workflows/" in exp_parsed.path:
                ver_policy = sig_policy.Identity(identity=exp_full, issuer=expected_issuer)
            elif hasattr(sig_policy, "GitHubWorkflowRepository") and exp_parsed.hostname == "github.com":
                repo_slug = exp_parsed.path.strip("/")
                ver_policy = sig_policy.AllOf([
                    sig_policy.GitHubWorkflowRepository(repo_slug),
                    sig_policy.OIDCIssuer(expected_issuer),
                ])
            else:
                ver_policy = sig_policy.Identity(identity=exp_full, issuer=expected_issuer)
        else:
            ver_policy = sig_policy.OIDCIssuer(expected_issuer) if hasattr(sig_policy, "OIDCIssuer") else sig_policy.UnsafeNoOp()
        art_bytes = Path(artifact_path).read_bytes()
        verify_fn = getattr(verifier, "verify_artifact", None) or getattr(verifier, "verify")
        verify_fn(art_bytes, bundle, ver_policy)
        return True, "Sigstore bundle verified via official Fulcio+Rekor verifier"
    except Exception as exc:  # noqa: BLE001
        return False, f"Sigstore official verifier rejected bundle: {exc}"


def verify_sigstore_bundle(
    artifact_path: str | os.PathLike[str],
    bundle_path: str | os.PathLike[str],
    *,
    expected_identity: str | None = None,
    expected_issuer: str = _DEFAULT_FULCIO_OIDC_ISSUER,
    trusted_ca_cert_pem: bytes | str | None = None,
) -> tuple[bool | None, str]:
    """Verify Sigstore bundle structure, Rekor tlogEntries, SHA-256 binding, Fulcio OID, and trust chain."""
    try:
        raw_bundle_json = Path(bundle_path).read_text(encoding="utf-8")
        doc = json.loads(raw_bundle_json)
    except Exception as exc:  # noqa: BLE001
        return False, f"unreadable Sigstore bundle: {exc}"
    if not isinstance(doc, dict):
        return False, "Sigstore bundle must be a JSON object"
    media_type = str(doc.get("mediaType") or "")
    if "sigstore.bundle" not in media_type:
        return False, f"unexpected Sigstore mediaType: {media_type!r}"
    ver_mat = doc.get("verificationMaterial")
    if not isinstance(ver_mat, dict):
        return False, "Sigstore bundle missing verificationMaterial"
    tlog_ok, tlog_msg = _validate_tlog_entries(ver_mat.get("tlogEntries"))
    if not tlog_ok:
        return False, tlog_msg
    try:
        cert_der = _extract_sigstore_cert_bytes(ver_mat)
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid Sigstore certificate base64: {exc}"
    if not cert_der:
        return False, "Sigstore bundle missing verificationMaterial certificate rawBytes"

    actual_bytes = bytes.fromhex(compute_sha256(artifact_path))
    msg_sig = doc.get("messageSignature")
    dsse = doc.get("dsseEnvelope")
    if isinstance(msg_sig, dict):
        md = msg_sig.get("messageDigest")
        if not isinstance(md, dict):
            return False, "Sigstore messageSignature missing messageDigest"
        alg = str(md.get("algorithm") or "")
        b64_digest = str(md.get("digest") or "")
        if alg != "SHA2_256" or not b64_digest:
            return False, f"unsupported Sigstore digest algorithm/payload: {alg!r}"
        try:
            expected_bytes = base64.b64decode(b64_digest, validate=True)
        except Exception as exc:  # noqa: BLE001
            return False, f"invalid Sigstore digest base64: {exc}"
        if not hmac.compare_digest(actual_bytes, expected_bytes):
            return False, "Sigstore bundle digest mismatch against artifact"
        sig_b64 = msg_sig.get("signature")
        if not isinstance(sig_b64, str) or not sig_b64:
            return False, "Sigstore messageSignature missing signature"
        try:
            sig_bytes = base64.b64decode(sig_b64, validate=True)
        except Exception as exc:  # noqa: BLE001
            return False, f"invalid Sigstore messageSignature base64: {exc}"
        if len(sig_bytes) < 64:
            return False, f"Sigstore messageSignature too short ({len(sig_bytes)} bytes)"
        if trusted_ca_cert_pem is None:
            lib_res = _verify_sigstore_with_library(
                artifact_path,
                raw_bundle_json,
                expected_identity=expected_identity,
                expected_issuer=expected_issuer,
            )
            if lib_res is not None:
                return lib_res
        if not _sigstore_crypto_available():
            return None, "UNVERIFIED: sigstore-python required for full Fulcio CA chain and Rekor SET verification"
        try:
            return _verify_ecdsa_with_cert(
                cert_der,
                sig_bytes,
                digest_sha256=actual_bytes,
                expected_identity=expected_identity,
                expected_issuer=expected_issuer,
                trusted_ca_cert_pem=trusted_ca_cert_pem,
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"Sigstore cryptographic verification failed: {exc}"

    if isinstance(dsse, dict):
        payload_type = dsse.get("payloadType")
        if not isinstance(payload_type, str) or not payload_type:
            return False, "Sigstore dsseEnvelope missing payloadType"
        payload_b64 = dsse.get("payload")
        if not isinstance(payload_b64, str) or not payload_b64:
            return False, "Sigstore dsseEnvelope missing payload"
        try:
            payload_raw = base64.b64decode(payload_b64, validate=True)
            payload_doc = json.loads(payload_raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            return False, f"invalid Sigstore DSSE payload: {exc}"
        subjects = payload_doc.get("subject") if isinstance(payload_doc, dict) else None
        if not isinstance(subjects, list) or not subjects:
            return False, "Sigstore DSSE in-toto statement missing subject"
        actual_hex = actual_bytes.hex()
        matched = any(
            isinstance(subj, dict)
            and isinstance(subj.get("digest"), dict)
            and hmac.compare_digest(str(subj["digest"].get("sha256") or ""), actual_hex)
            for subj in subjects
        )
        if not matched:
            return False, "Sigstore DSSE subject sha256 mismatch against artifact"
        sigs = dsse.get("signatures")
        if not isinstance(sigs, list) or not sigs:
            return False, "Sigstore dsseEnvelope missing signatures"
        decoded_sigs: list[bytes] = []
        for entry in sigs:
            sig_s = entry.get("sig") if isinstance(entry, dict) else None
            if not isinstance(sig_s, str) or not sig_s:
                return False, "Sigstore dsseEnvelope contains malformed signature entry"
            try:
                raw_s = base64.b64decode(sig_s, validate=True)
            except Exception as exc:  # noqa: BLE001
                return False, f"invalid Sigstore DSSE signature base64: {exc}"
            if len(raw_s) < 64:
                return False, f"Sigstore DSSE signature too short ({len(raw_s)} bytes)"
            decoded_sigs.append(raw_s)
        if trusted_ca_cert_pem is None:
            lib_res = _verify_sigstore_with_library(
                artifact_path,
                raw_bundle_json,
                expected_identity=expected_identity,
                expected_issuer=expected_issuer,
            )
            if lib_res is not None:
                return lib_res
        if not _sigstore_crypto_available():
            return None, "UNVERIFIED: sigstore-python required for full Fulcio CA chain and Rekor SET verification"
        pae_msg = _sigstore_dsse_pae(payload_type, payload_raw)
        last_err = "no valid DSSE signature"
        for sig_bytes in decoded_sigs:
            try:
                ok_ecdsa, msg_ecdsa = _verify_ecdsa_with_cert(
                    cert_der,
                    sig_bytes,
                    message=pae_msg,
                    expected_identity=expected_identity,
                    expected_issuer=expected_issuer,
                    trusted_ca_cert_pem=trusted_ca_cert_pem,
                )
                if ok_ecdsa is True or ok_ecdsa is None:
                    return ok_ecdsa, msg_ecdsa
                last_err = msg_ecdsa
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
        return False, f"Sigstore DSSE cryptographic verification failed: {last_err}"

    return False, "Sigstore bundle missing messageSignature and dsseEnvelope"


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _WINTRUST_FILE_INFO(ctypes.Structure):
    _fields_ = [
        ("cbStruct", ctypes.c_uint32),
        ("pcwszFilePath", ctypes.c_wchar_p),
        ("hFile", ctypes.c_void_p),
        ("pgKnownSubject", ctypes.c_void_p),
    ]


class _WINTRUST_DATA(ctypes.Structure):
    _fields_ = [
        ("cbStruct", ctypes.c_uint32),
        ("pPolicyCallbackData", ctypes.c_void_p),
        ("pSIPClientData", ctypes.c_void_p),
        ("dwUIChoice", ctypes.c_uint32),
        ("fdwRevocationChecks", ctypes.c_uint32),
        ("dwUnionChoice", ctypes.c_uint32),
        ("pFile", ctypes.POINTER(_WINTRUST_FILE_INFO)),
        ("dwStateAction", ctypes.c_uint32),
        ("hWVTStateData", ctypes.c_void_p),
        ("pwszURLReference", ctypes.c_wchar_p),
        ("dwProvFlags", ctypes.c_uint32),
        ("dwUIContext", ctypes.c_uint32),
    ]


class _CRYPTOAPI_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.c_void_p),
    ]


class _CRYPT_ALGORITHM_IDENTIFIER(ctypes.Structure):
    _fields_ = [
        ("pszObjId", ctypes.c_char_p),
        ("Parameters", _CRYPTOAPI_BLOB),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _CRYPT_BIT_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.c_void_p),
        ("cUnusedBits", ctypes.c_uint32),
    ]


class _CERT_PUBLIC_KEY_INFO(ctypes.Structure):
    _fields_ = [
        ("Algorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("PublicKey", _CRYPT_BIT_BLOB),
    ]


class _CERT_INFO(ctypes.Structure):
    _fields_ = [
        ("dwVersion", ctypes.c_uint32),
        ("SerialNumber", _CRYPTOAPI_BLOB),
        ("SignatureAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("Issuer", _CRYPTOAPI_BLOB),
        ("NotBefore", _FILETIME),
        ("NotAfter", _FILETIME),
        ("Subject", _CRYPTOAPI_BLOB),
        ("SubjectPublicKeyInfo", _CERT_PUBLIC_KEY_INFO),
        ("IssuerUniqueId", _CRYPT_BIT_BLOB),
        ("SubjectUniqueId", _CRYPT_BIT_BLOB),
        ("cExtension", ctypes.c_uint32),
        ("rgExtension", ctypes.c_void_p),
    ]


class _CRYPT_ATTRIBUTE(ctypes.Structure):
    _fields_ = [
        ("pszObjId", ctypes.c_char_p),
        ("cValue", ctypes.c_uint32),
        ("rgValue", ctypes.c_void_p),
    ]


class _CRYPT_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("cAttr", ctypes.c_uint32),
        ("rgAttr", ctypes.POINTER(_CRYPT_ATTRIBUTE)),
    ]


class _CMSG_SIGNER_INFO(ctypes.Structure):
    _fields_ = [
        ("dwVersion", ctypes.c_uint32),
        ("Issuer", _CRYPTOAPI_BLOB),
        ("SerialNumber", _CRYPTOAPI_BLOB),
        ("HashAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("HashEncryptionAlgorithm", _CRYPT_ALGORITHM_IDENTIFIER),
        ("EncryptedHash", _CRYPTOAPI_BLOB),
        ("AuthAttrs", _CRYPT_ATTRIBUTES),
        ("UnauthAttrs", _CRYPT_ATTRIBUTES),
    ]


def _configure_win32_ctypes(wintrust: Any, crypt32: Any) -> None:
    """Bind explicit Win64 argtypes/restype to prevent 32-bit pointer truncation on PCCERT_CONTEXT/HANDLE."""
    def _cfg(obj: Any, name: str, restype: Any, argtypes: list[Any]) -> None:
        fn = getattr(obj, name, None)
        if fn is None:
            return
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass

    _cfg(wintrust, "WinVerifyTrust", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    _cfg(
        crypt32,
        "CryptQueryObject",
        ctypes.c_int32,
        [
            ctypes.c_uint32,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ],
    )
    _cfg(
        crypt32,
        "CryptMsgGetParam",
        ctypes.c_int32,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)],
    )
    _cfg(
        crypt32,
        "CertFindCertificateInStore",
        ctypes.c_void_p,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
    )
    _cfg(
        crypt32,
        "CertGetNameStringW",
        ctypes.c_uint32,
        [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32],
    )
    _cfg(crypt32, "CertFreeCertificateContext", ctypes.c_int32, [ctypes.c_void_p])
    _cfg(crypt32, "CertCloseStore", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_uint32])
    _cfg(crypt32, "CryptMsgClose", ctypes.c_int32, [ctypes.c_void_p])


def _query_cert_name(crypt32: Any, cert_ctx: Any, oid: bytes) -> str:
    buf = ctypes.create_unicode_buffer(512)
    nchars = crypt32.CertGetNameStringW(
        cert_ctx,
        _CERT_NAME_ATTR_TYPE,
        0,
        ctypes.c_char_p(oid),
        buf,
        len(buf),
    )
    if not nchars or nchars <= 1:
        return ""
    return buf.value.strip()


def _signer_has_timestamp(signer_info: _CMSG_SIGNER_INFO) -> bool:
    count = int(signer_info.UnauthAttrs.cAttr)
    if count <= 0 or not signer_info.UnauthAttrs.rgAttr:
        return False
    for idx in range(count):
        attr = signer_info.UnauthAttrs.rgAttr[idx]
        if attr.pszObjId in _TIMESTAMP_OIDS:
            return True
    return False


def verify_windows_authenticode(
    path: str | os.PathLike[str],
    *,
    expected_org: str = EXPECTED_WINDOWS_ORG,
    windll: Any | None = None,
    is_windows: bool | None = None,
) -> tuple[bool | None, str]:
    """Verify Windows PE Authenticode signature, chain, timestamp, and signer org via native Win32 ctypes.

    Zero external shell subprocess calls. On non-Windows hosts (when unmocked), returns
    ``(None, "UNVERIFIED: Windows Authenticode check requires Windows host")``.
    """
    win_host = (platform.system() == "Windows") if is_windows is None else bool(is_windows)
    if not win_host:
        return None, "UNVERIFIED: Windows Authenticode check requires Windows host"

    dll_root = windll if windll is not None else getattr(ctypes, "windll", None)
    if dll_root is None:
        return False, "Windows ctypes.windll unavailable"

    wintrust = dll_root.wintrust
    crypt32 = dll_root.crypt32
    _configure_win32_ctypes(wintrust, crypt32)
    file_path = os.fspath(path)

    action_guid = _GUID(
        0x00AAC56B,
        0xCD44,
        0x11D0,
        (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE),
    )
    file_info = _WINTRUST_FILE_INFO(
        cbStruct=ctypes.sizeof(_WINTRUST_FILE_INFO),
        pcwszFilePath=file_path,
        hFile=None,
        pgKnownSubject=None,
    )
    wt_data = _WINTRUST_DATA(
        cbStruct=ctypes.sizeof(_WINTRUST_DATA),
        pPolicyCallbackData=None,
        pSIPClientData=None,
        dwUIChoice=_WTD_UI_NONE,
        fdwRevocationChecks=_WTD_REVOKE_WHOLECHAIN,
        dwUnionChoice=_WTD_CHOICE_FILE,
        pFile=ctypes.pointer(file_info),
        dwStateAction=_WTD_STATEACTION_VERIFY,
        hWVTStateData=None,
        pwszURLReference=None,
        dwProvFlags=_WTD_REVOCATION_CHECK_CHAIN | _WTD_CACHE_ONLY_URL_RETRIEVAL,
        dwUIContext=0,
    )

    try:
        trust_rc = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))
    finally:
        if wt_data.hWVTStateData:
            wt_data.dwStateAction = _WTD_STATEACTION_CLOSE
            wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))

    if trust_rc != 0:
        return False, f"WinVerifyTrust failed with HRESULT 0x{trust_rc & 0xFFFFFFFF:08x}"

    encoding = ctypes.c_uint32(0)
    content_type = ctypes.c_uint32(0)
    format_type = ctypes.c_uint32(0)
    h_store = ctypes.c_void_p()
    h_msg = ctypes.c_void_p()
    if not crypt32.CryptQueryObject(
        _CERT_QUERY_OBJECT_FILE,
        ctypes.c_wchar_p(file_path),
        _CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED,
        _CERT_QUERY_FORMAT_FLAG_BINARY,
        0,
        ctypes.byref(encoding),
        ctypes.byref(content_type),
        ctypes.byref(format_type),
        ctypes.byref(h_store),
        ctypes.byref(h_msg),
        None,
    ):
        return False, "CryptQueryObject failed to extract embedded Authenticode PKCS#7 signature"

    cert_ctx = None
    try:
        cb_signer = ctypes.c_uint32(0)
        if not crypt32.CryptMsgGetParam(h_msg, _CMSG_SIGNER_INFO_PARAM, 0, None, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam size query failed"
        if cb_signer.value < ctypes.sizeof(_CMSG_SIGNER_INFO):
            return False, f"signer info buffer too small ({cb_signer.value} bytes)"
        signer_buf = ctypes.create_string_buffer(cb_signer.value)
        if not crypt32.CryptMsgGetParam(h_msg, _CMSG_SIGNER_INFO_PARAM, 0, signer_buf, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam read failed"

        signer_info = ctypes.cast(signer_buf, ctypes.POINTER(_CMSG_SIGNER_INFO)).contents
        if not _signer_has_timestamp(signer_info):
            return False, "Authenticode signature is missing an RFC 3161 or PKCS#9 timestamp"

        cert_query = _CERT_INFO()
        cert_query.Issuer = signer_info.Issuer
        cert_query.SerialNumber = signer_info.SerialNumber
        cert_ctx = crypt32.CertFindCertificateInStore(
            h_store,
            _X509_ASN_ENCODING | _PKCS_7_ASN_ENCODING,
            0,
            _CERT_FIND_SUBJECT_CERT,
            ctypes.byref(cert_query),
            None,
        )
        if not cert_ctx:
            return False, "signer certificate not found in PKCS#7 store"

        org_name = _query_cert_name(crypt32, cert_ctx, _OID_ORG_NAME)
        common_name = _query_cert_name(crypt32, cert_ctx, _OID_COMMON_NAME)
        if org_name:
            if org_name != expected_org:
                return False, f"unexpected Authenticode organization {org_name!r}, expected {expected_org!r}"
        elif common_name != expected_org:
            return False, f"unexpected Authenticode CN {common_name!r}, expected {expected_org!r}"

        return True, f"Windows Authenticode verified ({expected_org}, timestamped)"
    finally:
        if cert_ctx:
            crypt32.CertFreeCertificateContext(cert_ctx)
        if h_store:
            crypt32.CertCloseStore(h_store, 0)
        if h_msg:
            crypt32.CryptMsgClose(h_msg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify QuantFunc release manifest and artifact integrity.")
    parser.add_argument("--manifest", help="Path to engine_manifest.json")
    parser.add_argument("--require-hashes", action="store_true", help="Fail if manifest sha256 entries are null")
    parser.add_argument("--file", help="Artifact file path to verify")
    parser.add_argument("--sha256", help="Expected lowercase 64-hex SHA-256 digest for --file")
    parser.add_argument("--sigstore-bundle", help="Path to Sigstore .sigstore.json bundle for --file")
    parser.add_argument("--check-elf-host", action="store_true", help="Verify Linux ELF host has zero CUDA DT_NEEDED")
    parser.add_argument(
        "--check-authenticode",
        action="store_true",
        help="Verify Windows PE Authenticode signer (MYNDEER LLC) via native ctypes WinVerifyTrust",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    checks: list[dict[str, Any]] = []
    ok = True

    valid_manifest_doc: dict[str, Any] | None = None
    if args.manifest:
        try:
            manifest_doc = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            checks.append({"check": "manifest", "ok": False, "detail": str(exc)})
            ok = False
        else:
            errs = validate_manifest(manifest_doc, require_hashes=bool(args.require_hashes))
            checks.append({"check": "manifest", "ok": not errs, "detail": errs or "valid"})
            if errs:
                ok = False
            else:
                valid_manifest_doc = manifest_doc

    if args.file:
        if args.sha256 is not None:
            sha_ok, sha_msg = verify_sha256(args.file, args.sha256)
            checks.append({"check": "sha256", "ok": sha_ok, "detail": sha_msg})
            ok = ok and sha_ok
        if args.sigstore_bundle:
            sig_ok, sig_msg = verify_sigstore_bundle(args.file, args.sigstore_bundle)
            checks.append(
                {
                    "check": "sigstore",
                    "ok": sig_ok,
                    "status": "PASS" if sig_ok is True else ("UNVERIFIED" if sig_ok is None else "FAIL"),
                    "detail": sig_msg,
                }
            )
            ok = ok and (sig_ok is True)
        if args.check_elf_host:
            elf_ok, _libs, elf_msg = check_elf_host_no_cuda(args.file)
            checks.append({"check": "elf_host", "ok": elf_ok, "detail": elf_msg})
            ok = ok and elf_ok
        if args.check_authenticode:
            wa_cfg = (
                valid_manifest_doc.get("windows_authenticode")
                if isinstance(valid_manifest_doc, dict)
                else None
            )
            if isinstance(wa_cfg, dict) and wa_cfg.get("required") is False:
                checks.append(
                    {
                        "check": "windows_authenticode",
                        "ok": True,
                        "status": "SKIPPED",
                        "detail": "Windows Authenticode not required by verified release manifest policy (Coming soon in next release)",
                    }
                )
            else:
                eff_org = (
                    wa_cfg["subject_org"]
                    if isinstance(wa_cfg, dict) and _is_valid_subject_org(wa_cfg.get("subject_org"))
                    else EXPECTED_WINDOWS_ORG
                )
                win_ok, win_msg = verify_windows_authenticode(args.file, expected_org=eff_org)
                checks.append(
                    {
                        "check": "windows_authenticode",
                        "ok": win_ok,
                        "status": "PASS" if win_ok is True else ("UNVERIFIED" if win_ok is None else "FAIL"),
                        "detail": win_msg,
                    }
                )
                if win_ok is False or (platform.system() == "Windows" and win_ok is not True):
                    ok = False

    if not checks:
        parser.error("specify at least one of --manifest or --file")

    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}, indent=2))
    else:
        for item in checks:
            print(f"[{item.get('status') or ('PASS' if item['ok'] else 'FAIL')}] {item['check']}: {item['detail']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
