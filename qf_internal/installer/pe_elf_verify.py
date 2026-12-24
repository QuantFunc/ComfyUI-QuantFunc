"""Seek-based PE/ELF binary verification and Windows DLL directory registration (L0).

Implements Sec.4.5.3:
  - Bounded <= 64 KiB header read + seek() `pe_pair_id` (zero 250 MB full-file read).
  - Unified `_WIN_KERNEL_DLL_RE` supporting both live `libquantfunc_kernels(?:-12)?.dll`
    (including `sm*/` subdirs) and `quantfunc_kernels_cuda_sm<N>(?:-12)?.dll`.
  - Windows `os.add_dll_directory` registration retaining handles in `runtime_state.STATE`.
"""
from __future__ import annotations

import os
import re
import struct
import sys
from typing import Any

from ..capi import runtime_state as _rs
from . import atomic_store as _qf_atomic_store

_PE_HEADER_READ_MAX_BYTES = 65536
_PE_SECTION_HEADER_BYTES = 40
_PE_PAIR_ID_MAX_SPAN = 256
_PE_PAIR_ID_READ_MAX = 64
_PE_MAGIC_PE32PLUS = 0x20B
_PE_OPT_DIRS_OFFSET_64 = 112
_PE_OPT_DIRS_OFFSET_32 = 96
_PE_IMPORT_DIR_INDEX = 1
_PE_DELAY_IMPORT_DIR_INDEX = 13
_PE_IMPORT_DESC_BYTES = 20
_PE_IMPORT_NAME_OFF = 12
_PE_DELAY_DESC_BYTES = 32
_PE_DELAY_NAME_OFF = 4
_PE_MAX_IMPORT_DLLS = 2048
_PE_CSTR_READ_MAX = 256

_PAIR_ID_HEX_RE = re.compile(r"^[0-9a-f]{12,64}$")
_WIN_KERNEL_DLL_RE = re.compile(
    r"^(?:lib)?quantfunc_kernels(?:_cuda_sm\d+)?(?:-12)?\.dll$",
    re.IGNORECASE,
)
_SM_SUBDIR_RE = re.compile(r"^sm\d+[a-z0-9_]*$", re.IGNORECASE)


def _is_valid_pe_header(path: str) -> bool:
    """Return True iff `path` begins with a complete DOS MZ header pointing to a valid PE\\0\\0 signature."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(_PE_HEADER_READ_MAX_BYTES)
        if len(hdr) < 64 or hdr[:2] != b"MZ":
            return False
        pe_off = struct.unpack_from("<I", hdr, 0x3C)[0]
        return pe_off + 24 <= len(hdr) and hdr[pe_off : pe_off + 4] == b"PE\x00\x00"
    except (OSError, struct.error):
        return False


def pe_pair_id(path: str) -> str | None:
    """Read embedded `.qfpid` pair-ID section from a Windows PE DLL using bounded seek() reads (< 65 KiB)."""
    try:
        file_size = os.path.getsize(path)
        with open(path, "rb") as fh:
            hdr = fh.read(_PE_HEADER_READ_MAX_BYTES)
            if len(hdr) < 64 or hdr[:2] != b"MZ":
                return None
            pe_off = struct.unpack_from("<I", hdr, 0x3C)[0]
            if pe_off + 24 > len(hdr) or hdr[pe_off : pe_off + 4] != b"PE\x00\x00":
                return None
            nsec = struct.unpack_from("<H", hdr, pe_off + 6)[0]
            opt_size = struct.unpack_from("<H", hdr, pe_off + 20)[0]
            sec_table_off = pe_off + 24 + opt_size
            sec_table_end = sec_table_off + nsec * _PE_SECTION_HEADER_BYTES
            if sec_table_end > len(hdr):
                return None
            for i in range(nsec):
                sb = sec_table_off + i * _PE_SECTION_HEADER_BYTES
                sec_name = hdr[sb : sb + 8].rstrip(b"\x00")
                if sec_name != b".qfpid":
                    continue
                vsize, _va, raw_size, raw_ptr = struct.unpack_from("<IIII", hdr, sb + 8)
                if raw_ptr <= 0 or raw_size <= 0:
                    return None
                span = vsize if (0 < vsize <= raw_size) else raw_size
                if span <= 0 or span > _PE_PAIR_ID_MAX_SPAN:
                    return None
                if raw_ptr + min(span, _PE_PAIR_ID_READ_MAX) > file_size:
                    return None
                fh.seek(raw_ptr)
                payload = fh.read(min(span, _PE_PAIR_ID_READ_MAX))
                pid = payload.split(b"\x00", 1)[0].decode("ascii", errors="strict").strip().lower()
                return pid if _PAIR_ID_HEX_RE.fullmatch(pid) else None
    except (OSError, struct.error, UnicodeDecodeError, ValueError):
        return None
    return None


def _rva_to_file_offset(secs: list[tuple[int, int, int, int]], rva: int) -> int | None:
    for vsize, va, raw_size, raw_ptr in secs:
        span = max(vsize, raw_size)
        if va <= rva < va + span:
            return raw_ptr + (rva - va)
    return None


def _read_cstr_at(fh: Any, offset: int) -> str:
    fh.seek(offset)
    buf = fh.read(_PE_CSTR_READ_MAX)
    end = buf.find(b"\x00")
    if end < 0:
        return ""
    return buf[:end].decode("latin-1", errors="ignore")


def pe_imports_seek(path: str) -> list[str]:
    """Read lowercased imported + delay-loaded DLL names from a PE image using bounded seek() I/O."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(_PE_HEADER_READ_MAX_BYTES)
            if len(hdr) < 64 or hdr[:2] != b"MZ":
                return []
            pe_off = struct.unpack_from("<I", hdr, 0x3C)[0]
            if pe_off + 24 > len(hdr) or hdr[pe_off : pe_off + 4] != b"PE\x00\x00":
                return []
            nsec = struct.unpack_from("<H", hdr, pe_off + 6)[0]
            opt_size = struct.unpack_from("<H", hdr, pe_off + 20)[0]
            opt_off = pe_off + 24
            if opt_off + 2 > len(hdr):
                return []
            magic = struct.unpack_from("<H", hdr, opt_off)[0]
            dirs_off = opt_off + (_PE_OPT_DIRS_OFFSET_64 if magic == _PE_MAGIC_PE32PLUS else _PE_OPT_DIRS_OFFSET_32)
            sec_table_off = opt_off + opt_size
            if sec_table_off + nsec * _PE_SECTION_HEADER_BYTES > len(hdr):
                return []
            secs = [
                struct.unpack_from("<IIII", hdr, sec_table_off + i * _PE_SECTION_HEADER_BYTES + 8)
                for i in range(nsec)
            ]
            names: list[str] = []
            for dir_idx, desc_size, name_off in (
                (_PE_IMPORT_DIR_INDEX, _PE_IMPORT_DESC_BYTES, _PE_IMPORT_NAME_OFF),
                (_PE_DELAY_IMPORT_DIR_INDEX, _PE_DELAY_DESC_BYTES, _PE_DELAY_NAME_OFF),
            ):
                entry_off = dirs_off + 8 * dir_idx
                if entry_off + 8 > len(hdr):
                    continue
                rva = struct.unpack_from("<I", hdr, entry_off)[0]
                if not rva:
                    continue
                file_off = _rva_to_file_offset(secs, rva)
                if file_off is None:
                    continue
                cur = file_off
                for _ in range(_PE_MAX_IMPORT_DLLS):
                    fh.seek(cur)
                    desc = fh.read(desc_size)
                    if len(desc) < desc_size:
                        break
                    name_rva = struct.unpack_from("<I", desc, name_off)[0]
                    if not name_rva:
                        break
                    name_file_off = _rva_to_file_offset(secs, name_rva)
                    if name_file_off is None:
                        break
                    dll_name = _read_cstr_at(fh, name_file_off).lower()
                    if dll_name:
                        names.append(dll_name)
                    cur += desc_size
            return names
    except (OSError, struct.error, ValueError):
        return []


def discover_windows_kernel_dlls(so_path: str, *, kernel_plugin_dir_env: str = "QF_KERNEL_PLUGIN_DIR") -> list[str]:
    """Discover sibling and `sm*/` Windows CUDA kernel plugin DLLs matching `_WIN_KERNEL_DLL_RE`."""
    env_dir = os.environ.get(kernel_plugin_dir_env, "").strip()
    search_root = env_dir if (env_dir and os.path.isdir(env_dir)) else os.path.dirname(os.path.realpath(so_path))
    found: list[str] = []
    if not search_root or _qf_atomic_store.is_link_or_reparse(search_root) or not os.path.isdir(search_root):
        return found
    try:
        entries = sorted(os.listdir(search_root))
    except OSError:
        return found
    for name in entries:
        full = os.path.join(search_root, name)
        if _qf_atomic_store.is_link_or_reparse(full):
            continue
        if _WIN_KERNEL_DLL_RE.fullmatch(name) and os.path.isfile(full):
            found.append(full)
        elif _SM_SUBDIR_RE.fullmatch(name) and os.path.isdir(full):
            try:
                sub_entries = sorted(os.listdir(full))
            except OSError:
                continue
            for sub_name in sub_entries:
                sub_full = os.path.join(full, sub_name)
                if (
                    _WIN_KERNEL_DLL_RE.fullmatch(sub_name)
                    and not _qf_atomic_store.is_link_or_reparse(sub_full)
                    and os.path.isfile(sub_full)
                ):
                    found.append(sub_full)
    return found


def register_windows_dll_dirs(
    so_path: str,
    *,
    kernel_plugin_dir_env: str = "QF_KERNEL_PLUGIN_DIR",
    add_dll_directory_fn: Any = None,
) -> list[str]:
    """Register canonical Windows DLL search directories via `os.add_dll_directory` and retain handles."""
    adder = add_dll_directory_fn if add_dll_directory_fn is not None else getattr(os, "add_dll_directory", None)
    if not callable(adder):
        return []
    candidates: list[str] = []
    so_dir = os.path.dirname(os.path.abspath(so_path))
    if so_dir:
        candidates.append(so_dir)
    env_kdir = os.environ.get(kernel_plugin_dir_env, "").strip()
    if env_kdir:
        candidates.append(env_kdir)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        torch_file = getattr(torch_mod, "__file__", None)
        if torch_file:
            candidates.append(os.path.join(os.path.dirname(os.path.abspath(torch_file)), "lib"))
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        candidates.append(os.path.join(cuda_path, "bin"))

    added: list[str] = []
    with _rs.STATE.lock:
        for raw_dir in candidates:
            if not raw_dir or not os.path.isdir(raw_dir):
                continue
            canon = os.path.realpath(raw_dir)
            if canon in _rs.STATE.dll_dir_paths:
                continue
            try:
                hdl = adder(canon)
            except OSError:
                continue
            _rs.STATE.dll_dir_handles.append(hdl)
            _rs.STATE.dll_dir_paths.add(canon)
            added.append(canon)
    return added

import ctypes
import hashlib
import mmap
import platform
import urllib.error
import urllib.parse
import urllib.request
from .. import _facade as _qf_fac
from ..capi import structs as _cs

_MANIFEST_SIGNING_DOMAIN = b"QF-ENGINE-MANIFEST-V2\n"
_MANIFEST_VERIFY_PUBKEYS = {
    "qf-manifest-ed25519-2026-v1": "2fe961c957bfbedb431f111b20c706d1156db7d95a0606e7b9cebafc4f7ea42b",
}
_ENVELOPE_KEY_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$", re.ASCII)
_ENVELOPE_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}$", re.ASCII)
_ENVELOPE_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", re.ASCII)
_WINDOWS_AUTH_ORG = "MYNDEER LLC"
_FORBIDDEN_GH_API_HOST = "api." + "github.com"
_FORBIDDEN_R2_DEV_SUFFIX = ".r2.dev"
_REMOTE_MANIFEST_MAX_BYTES = 262144
_REMOTE_MANIFEST_ENVELOPE_MAX_BYTES = 393216
_ENGINE_KERNEL_WIN_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.dll", re.IGNORECASE)
_ENGINE_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_ENGINE_PAIR_ID_RE = re.compile(r"[0-9a-f]{32}")


def _load_verify_integrity_helper():
    """Lazily load scripts/verify_integrity.py when present beside qf_engine.py."""
    script = os.path.join(_qf_fac.PLUGIN_ROOT, "scripts", "verify_integrity.py")
    if not os.path.isfile(script):
        return None
    import importlib.util as ilu  # noqa: PLC0415
    spec = ilu.spec_from_file_location("qf_native_verify_integrity", script)
    if spec is None or spec.loader is None:
        return None
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _configure_authenticode_ctypes(wintrust, crypt32=None):
    """Explicitly configure Win64 ctypes argtypes/restype (prevent 64-bit HANDLE/PCCERT_CONTEXT truncation)."""
    def _cfg(obj, name, restype, argtypes):
        fn = getattr(obj, name, None)
        if fn is None:
            return
        try:
            fn.restype = restype
            fn.argtypes = argtypes
        except (AttributeError, TypeError):
            pass

    _cfg(wintrust, "WinVerifyTrust", ctypes.c_int32, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p])
    if crypt32 is None:
        return
    _cfg(
        crypt32,
        "CryptQueryObject",
        ctypes.c_int32,
        [
            ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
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


def verify_windows_authenticode(path, *, expected_org=_WINDOWS_AUTH_ORG, windll=None, is_windows=None):
    """Verify Windows PE Authenticode signature, chain, timestamp, and signer org via native Win32 ctypes."""
    win_host = (platform.system() == "Windows") if is_windows is None else bool(is_windows)
    if not win_host:
        return None, "UNVERIFIED: Windows Authenticode check requires Windows host"
    helper = _load_verify_integrity_helper()
    if helper is not None and callable(getattr(helper, "verify_windows_authenticode", None)):
        return helper.verify_windows_authenticode(
            path, expected_org=expected_org, windll=windll, is_windows=win_host
        )
    dll_root = windll if windll is not None else getattr(ctypes, "windll", None)
    if dll_root is None:
        return False, "Windows ctypes.windll unavailable"

    # Self-contained native WinVerifyTrust + CryptQueryObject fallback (strict org + timestamp parity).
    class _Guid(ctypes.Structure):
        _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]

    class _FileInfo(ctypes.Structure):
        _fields_ = [("cbStruct", ctypes.c_uint32), ("pcwszFilePath", ctypes.c_wchar_p),
                    ("hFile", ctypes.c_void_p), ("pgKnownSubject", ctypes.c_void_p)]

    class _WinTrustData(ctypes.Structure):
        _fields_ = [
            ("cbStruct", ctypes.c_uint32), ("pPolicyCallbackData", ctypes.c_void_p),
            ("pSIPClientData", ctypes.c_void_p), ("dwUIChoice", ctypes.c_uint32),
            ("fdwRevocationChecks", ctypes.c_uint32), ("dwUnionChoice", ctypes.c_uint32),
            ("pFile", ctypes.POINTER(_FileInfo)), ("dwStateAction", ctypes.c_uint32),
            ("hWVTStateData", ctypes.c_void_p), ("pwszURLReference", ctypes.c_wchar_p),
            ("dwProvFlags", ctypes.c_uint32), ("dwUIContext", ctypes.c_uint32),
        ]

    class _CryptoApiBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p)]

    class _CryptAlgorithmIdentifier(ctypes.Structure):
        _fields_ = [("pszObjId", ctypes.c_char_p), ("Parameters", _CryptoApiBlob)]

    class _FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class _CryptBitBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.c_void_p), ("cUnusedBits", ctypes.c_uint32)]

    class _CertPublicKeyInfo(ctypes.Structure):
        _fields_ = [("Algorithm", _CryptAlgorithmIdentifier), ("PublicKey", _CryptBitBlob)]

    class _CryptAttribute(ctypes.Structure):
        _fields_ = [("pszObjId", ctypes.c_char_p), ("cValue", ctypes.c_uint32), ("rgValue", ctypes.c_void_p)]

    class _CryptAttributes(ctypes.Structure):
        _fields_ = [("cAttr", ctypes.c_uint32), ("rgAttr", ctypes.POINTER(_CryptAttribute))]

    class _SignerInfo(ctypes.Structure):
        _fields_ = [
            ("dwVersion", ctypes.c_uint32),
            ("Issuer", _CryptoApiBlob),
            ("SerialNumber", _CryptoApiBlob),
            ("HashAlgorithm", _CryptAlgorithmIdentifier),
            ("HashEncryptionAlgorithm", _CryptAlgorithmIdentifier),
            ("EncryptedHash", _CryptoApiBlob),
            ("AuthAttrs", _CryptAttributes),
            ("UnauthAttrs", _CryptAttributes),
        ]

    class _CertInfo(ctypes.Structure):
        _fields_ = [
            ("dwVersion", ctypes.c_uint32),
            ("SerialNumber", _CryptoApiBlob),
            ("SignatureAlgorithm", _CryptAlgorithmIdentifier),
            ("Issuer", _CryptoApiBlob),
            ("NotBefore", _FileTime),
            ("NotAfter", _FileTime),
            ("Subject", _CryptoApiBlob),
            ("SubjectPublicKeyInfo", _CertPublicKeyInfo),
            ("IssuerUniqueId", _CryptBitBlob),
            ("SubjectUniqueId", _CryptBitBlob),
            ("cExtension", ctypes.c_uint32),
            ("rgExtension", ctypes.c_void_p),
        ]

    wintrust = getattr(dll_root, "wintrust", None)
    crypt32 = getattr(dll_root, "crypt32", None)
    if wintrust is None or crypt32 is None:
        return False, "Windows wintrust/crypt32 ctypes providers unavailable"
    _configure_authenticode_ctypes(wintrust, crypt32)

    file_path = os.fspath(path)
    action_guid = _Guid(0x00AAC56B, 0xCD44, 0x11D0, (ctypes.c_ubyte * 8)(0x8C, 0xC2, 0x00, 0xC0, 0x4F, 0xC2, 0x95, 0xEE))
    file_info = _FileInfo(cbStruct=ctypes.sizeof(_FileInfo), pcwszFilePath=file_path)
    wt_data = _WinTrustData(
        cbStruct=ctypes.sizeof(_WinTrustData), dwUIChoice=2, fdwRevocationChecks=1,
        dwUnionChoice=1, pFile=ctypes.pointer(file_info), dwStateAction=1, dwProvFlags=0x00001040,
    )
    try:
        rc = int(wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data)))
    finally:
        if wt_data.hWVTStateData:
            wt_data.dwStateAction = 2
            wintrust.WinVerifyTrust(None, ctypes.byref(action_guid), ctypes.byref(wt_data))
    if rc != 0:
        return False, f"WinVerifyTrust failed with HRESULT 0x{rc & 0xFFFFFFFF:08x}"

    enc, ctype, ftype = ctypes.c_uint32(0), ctypes.c_uint32(0), ctypes.c_uint32(0)
    h_store, h_msg = ctypes.c_void_p(), ctypes.c_void_p()
    if not crypt32.CryptQueryObject(
        1, ctypes.c_wchar_p(file_path), 1 << 10, 1 << 1, 0,
        ctypes.byref(enc), ctypes.byref(ctype), ctypes.byref(ftype),
        ctypes.byref(h_store), ctypes.byref(h_msg), None,
    ):
        return False, "CryptQueryObject failed to extract embedded Authenticode PKCS#7 signature"

    cert_ctx = None
    try:
        cb_signer = ctypes.c_uint32(0)
        if not crypt32.CryptMsgGetParam(h_msg, 6, 0, None, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam size query failed"
        if cb_signer.value < ctypes.sizeof(_SignerInfo):
            return False, f"signer info buffer too small ({cb_signer.value} bytes)"
        signer_buf = ctypes.create_string_buffer(cb_signer.value)
        if not crypt32.CryptMsgGetParam(h_msg, 6, 0, signer_buf, ctypes.byref(cb_signer)):
            return False, "CryptMsgGetParam read failed"
        sinfo = ctypes.cast(signer_buf, ctypes.POINTER(_SignerInfo)).contents
        ts_oids = (b"1.2.840.113549.1.9.6", b"1.3.6.1.4.1.311.3.3.1")
        has_ts = (
            int(sinfo.UnauthAttrs.cAttr) > 0
            and bool(sinfo.UnauthAttrs.rgAttr)
            and any(sinfo.UnauthAttrs.rgAttr[i].pszObjId in ts_oids for i in range(int(sinfo.UnauthAttrs.cAttr)))
        )
        if not has_ts:
            return False, "Authenticode signature is missing an RFC 3161 or PKCS#9 timestamp"

        cert_query = _CertInfo()
        cert_query.Issuer = sinfo.Issuer
        cert_query.SerialNumber = sinfo.SerialNumber
        cert_ctx = crypt32.CertFindCertificateInStore(
            h_store.value or h_store, 0x00010001, 0, 0x000B0000, ctypes.byref(cert_query), None
        )
        if not cert_ctx:
            return False, "signer certificate not found in PKCS#7 store"

        def _qname(oid):
            buf = ctypes.create_unicode_buffer(512)
            nc = crypt32.CertGetNameStringW(cert_ctx, 3, 0, ctypes.c_char_p(oid), buf, len(buf))
            return buf.value.strip() if nc and nc > 1 else ""

        org_name = _qname(b"2.5.4.10")
        common_name = _qname(b"2.5.4.3")
        if org_name:
            if org_name != expected_org:
                return False, f"unexpected Authenticode organization {org_name!r}, expected {expected_org!r}"
        elif common_name != expected_org:
            return False, f"unexpected Authenticode CN {common_name!r}, expected {expected_org!r}"
        return True, f"Windows Authenticode verified ({expected_org}, timestamped)"
    finally:
        if cert_ctx:
            crypt32.CertFreeCertificateContext(cert_ctx)
        if h_store.value:
            crypt32.CertCloseStore(h_store, 0)
        if h_msg.value:
            crypt32.CryptMsgClose(h_msg)


def _assert_not_r2_dev_or_gh_api(url):
    """Refuse forbidden GitHub REST API and *.r2.dev development endpoints."""
    parts = urllib.parse.urlsplit(str(url))
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if host == _FORBIDDEN_GH_API_HOST:
        raise ValueError(f"refusing forbidden GitHub REST API host in URL: {url!r}")
    if host == "r2.dev" or host.endswith(_FORBIDDEN_R2_DEV_SUFFIX):
        raise ValueError(f"refusing forbidden *.r2.dev host in URL: {url!r}")


def _ed25519_decode_point(raw_bytes):
    """Decode a canonical 32-byte RFC 8032 compressed Edwards25519 point to extended coordinates."""
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) != 32:
        return None
    p = (1 << 255) - 19
    d = (-121665 * pow(121666, -1, p)) % p
    i_root = pow(2, (p - 1) // 4, p)
    val = int.from_bytes(raw_bytes, "little")
    sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    if y >= p:
        return None
    x2 = ((y * y - 1) * pow((d * y * y + 1) % p, -1, p)) % p
    if x2 == 0:
        if sign:
            return None
        return (0, y, 1, 0)
    x = pow(x2, (p + 3) // 8, p)
    if (x * x - x2) % p != 0:
        x = (x * i_root) % p
    if (x * x - x2) % p != 0:
        return None
    if (x & 1) != sign:
        x = p - x
    return (x, y, 1, (x * y) % p)


def _ed25519_verify(pubkey, msg, sig):
    """Pure-stdlib RFC 8032 Ed25519 signature verifier with strict anti-malleability and torsion guards."""
    if (
        not isinstance(pubkey, (bytes, bytearray))
        or not isinstance(msg, (bytes, bytearray))
        or not isinstance(sig, (bytes, bytearray))
    ):
        return False
    pub_b = bytes(pubkey)
    msg_b = bytes(msg)
    sig_b = bytes(sig)
    if len(pub_b) != 32 or len(sig_b) != 64:
        return False
    p = (1 << 255) - 19
    order_l = (1 << 252) + 27742317777372353535851937790883648493
    d = (-121665 * pow(121666, -1, p)) % p
    scalar_s = int.from_bytes(sig_b[32:], "little")
    if not (0 <= scalar_s < order_l):
        return False
    a_pt = _ed25519_decode_point(pub_b)
    r_pt = _ed25519_decode_point(sig_b[:32])
    if a_pt is None or r_pt is None:
        return False

    def _pt_add(p1, p2):
        x1, y1, z1, t1 = p1
        x2, y2, z2, t2 = p2
        a_v = ((y1 - x1) * (y2 - x2)) % p
        b_v = ((y1 + x1) * (y2 + x2)) % p
        c_v = (2 * d * t1 * t2) % p
        d_v = (2 * z1 * z2) % p
        e_v = (b_v - a_v) % p
        f_v = (d_v - c_v) % p
        g_v = (d_v + c_v) % p
        h_v = (b_v + a_v) % p
        return ((e_v * f_v) % p, (g_v * h_v) % p, (f_v * g_v) % p, (e_v * h_v) % p)

    def _pt_mul(pt, n):
        res = (0, 1, 1, 0)
        acc = pt
        while n > 0:
            if n & 1:
                res = _pt_add(res, acc)
            acc = _pt_add(acc, acc)
            n >>= 1
        return res

    def _pt_eq(p1, p2):
        return (
            (p1[0] * p2[2] - p2[0] * p1[2]) % p == 0
            and (p1[1] * p2[2] - p2[1] * p1[2]) % p == 0
        )

    ident = (0, 1, 1, 0)
    if _pt_eq(_pt_mul(a_pt, 8), ident) or _pt_eq(_pt_mul(r_pt, 8), ident):
        return False

    by = (4 * pow(5, -1, p)) % p
    b_pt = _ed25519_decode_point(by.to_bytes(32, "little"))
    if b_pt is None:
        return False
    k = int.from_bytes(hashlib.sha512(sig_b[:32] + pub_b + msg_b).digest(), "little") % order_l
    return _pt_eq(_pt_mul(b_pt, scalar_s), _pt_add(r_pt, _pt_mul(a_pt, k)))


def _active_manifest_verify_pubkeys(pubkeys=None):
    """Return active validated {key_id: 64-hex pubkey} mapping; skip empty placeholders, fail closed on malformed keys."""
    table = _MANIFEST_VERIFY_PUBKEYS if pubkeys is None else pubkeys
    if not isinstance(table, dict):
        return {}
    out = {}
    for k, v in table.items():
        if not isinstance(k, str) or not k:
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if not isinstance(v, str):
            raise ValueError(f"invalid release manifest verification public key for {k!r}")
        norm_v = v.strip().lower()
        if not _ENVELOPE_KEY_ID_RE.fullmatch(k) or not _ENGINE_SHA256_RE.fullmatch(norm_v):
            raise ValueError(f"invalid release manifest verification public key hex for {k!r}")
        out[k] = norm_v
    return out


def _validate_windows_authenticode_org(org):
    """Validate and return stripped printable ASCII (1..128 chars, no control chars) subject_org."""
    if not isinstance(org, str) or any(ord(ch) < 32 or ord(ch) >= 127 for ch in org):
        raise ValueError(f"invalid windows_authenticode.subject_org: {org!r}")
    clean = org.strip()
    if not clean or len(clean) > 128:
        raise ValueError(f"invalid windows_authenticode.subject_org: {org!r}")
    return clean


def _resolve_windows_authenticode_policy(policy):
    """Resolve (required, expected_org) fail-closed from a verified manifest windows_authenticode dict."""
    if not isinstance(policy, dict):
        return True, _WINDOWS_AUTH_ORG
    eff_org = _WINDOWS_AUTH_ORG
    if "subject_org" in policy:
        try:
            eff_org = _validate_windows_authenticode_org(policy["subject_org"])
        except ValueError:
            eff_org = _WINDOWS_AUTH_ORG
    if policy.get("required") is False:
        return False, eff_org
    return True, eff_org


# ── Pure-stdlib ELF / PE readers & zero-CUDA-host toolchain guard ────────────

def _elf_sections(data):
    if data[:4] != b"\x7fELF":
        return []
    is64 = data[4] == 2
    end = "<" if data[5] == 1 else ">"
    if is64:
        shoff = struct.unpack_from(end + "Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x3a)
    else:
        shoff = struct.unpack_from(end + "I", data, 0x20)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x2e)
    raw = []
    for i in range(shnum):
        b = shoff + i * shentsize
        if is64:
            raw.append(struct.unpack_from(end + "II", data, b)
                       + struct.unpack_from(end + "QQ", data, b + 0x18)
                       + struct.unpack_from(end + "I", data, b + 0x28))
        else:
            raw.append(struct.unpack_from(end + "II", data, b)
                       + struct.unpack_from(end + "III", data, b + 0x10))
    names = raw[shstrndx][2] if shstrndx < len(raw) else None
    return [("" if names is None else _cstr(data, names + n), t, o, s, sh_link) for (n, t, o, s, sh_link) in raw]


def _cstr(data, off):
    z = data.find(b"\x00", off)
    if z < 0:
        raise ValueError("unterminated ELF string")
    return data[off:z].decode("latin-1")


def _elf_map(path, read):
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return read(data)
    except Exception:  # noqa: BLE001
        return None


def _elf_needed(path):
    """DT_NEEDED sonames of an ELF binary (pure stdlib; [] on parse error)."""
    def read(data):
        secs = _elf_sections(data)
        dyn = next(((o, s, sh_link) for (_, t, o, s, sh_link) in secs if t == _cs._SHT_DYNAMIC), None)
        if not dyn or dyn[2] >= len(secs):
            return []
        dyn_off, dyn_sz, dyn_link = dyn
        dynstr_off = secs[dyn_link][2]
        is64 = data[4] == 2
        end = "<" if data[5] == 1 else ">"
        needed = []
        for off in range(dyn_off, dyn_off + dyn_sz, 16 if is64 else 8):
            tag, val = struct.unpack_from(end + ("qQ" if is64 else "iI"), data, off)
            if tag == _cs._DT_NULL:
                break
            if tag == _cs._DT_NEEDED:
                needed.append(_cstr(data, dynstr_off + val))
        return needed
    return _elf_map(path, read) or []


def _elf_pair_id(path):
    def read(data):
        sec = next(((o, s) for (n, _, o, s, _) in _elf_sections(data) if n == ".qf_pair_id"), None)
        pid = data[sec[0]:sec[0] + sec[1]].split(b"\x00")[0].decode("ascii") if sec else ""
        return pid if _ENGINE_PAIR_ID_RE.fullmatch(pid) else None
    return _elf_map(path, read)


def _is_elf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except Exception:  # noqa: BLE001
        return False


def _is_pe(path):
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"MZ"
    except Exception:  # noqa: BLE001
        return False


_HOST_FORBIDDEN_CUDA_RE = re.compile(r"lib(?:cudart|cublas|cublasLt)\.so\.\d+")
_HOST_FORBIDDEN_CUDA_PE_RE = re.compile(r"(?:cudart|cublas(?:lt)?)64_\d+\.dll", re.IGNORECASE)
_CUDA_LIB_RE = re.compile(
    r"lib(?:cudart|cublas|cublasLt|cusolver|cusolverMg|cusparse|cufft|cufftw|curand|nvrtc|nvJitLink|cudnn\w*)\.so\.\d+")
_RTLD_DI_LINKMAP = 2


def _host_forbidden_cuda(so_path):
    """Return any forbidden CUDA runtime imports on the Linux host library."""
    return [n for n in _elf_needed(so_path) if _HOST_FORBIDDEN_CUDA_RE.fullmatch(n)]


def _host_forbidden_cuda_pe(dll_path):
    """Return any forbidden CUDA runtime imports on the Windows host library."""
    return [n for n in _pe_imports(dll_path) if _HOST_FORBIDDEN_CUDA_PE_RE.fullmatch(n)]


def _host_cuda_major(so_path, is_pe=None):
    use_win = _is_pe(so_path) if is_pe is None else bool(is_pe)
    stem = os.path.splitext(os.path.basename(so_path))[0]
    return 12 if (stem.lower() if use_win else stem).endswith("-12") else 13


def _so_cuda_major(bin_path):
    """CUDA major dynamically linked by an ELF kernel plugin or Windows PE DLL, or None."""
    def pick(names, pats):
        for pat in pats:
            majors = {int(m.group(1)) for m in (re.match(pat, n) for n in names) if m}
            if majors:
                return majors.pop() if len(majors) == 1 else None
        return None

    needed = _elf_needed(bin_path)
    if needed:
        return pick(needed, (r"libcudart\.so\.(\d+)", r"libcublas(?:Lt)?\.so\.(\d+)"))
    return pick(_pe_imports(bin_path), (r"cudart64_(\d+)\.dll\Z", r"cublas(?:lt)?64_(\d+)\.dll\Z"))


def _pe_imports(path):
    return pe_imports_seek(path)

def _discover_windows_kernel_dlls(so_path):
    return discover_windows_kernel_dlls(so_path)

def _register_windows_dll_dirs(so_path):
    return register_windows_dll_dirs(so_path)
