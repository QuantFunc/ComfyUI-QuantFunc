"""L0 signed engine manifest verification, HTTPS fetcher, and installer."""
import base64
from collections import OrderedDict
import contextlib
from contextvars import ContextVar
import ctypes
import errno
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .. import _facade as _qf_fac
from ..capi import runtime_state as _rs
from ..capi import structs as _cs
from ..capi import bindings as _cb
from . import atomic_store as _qf_atomic_store
from . import pe_elf_verify as _qf_pe_verify

# ── Engine installer & resolver (consumer 4-SM single-arch plugins) ──────────

_ENGINE_R2_BASE = "https://releases.quantfunc.com/engine"
_ENGINE_SOURCES = {
    "r2": _ENGINE_R2_BASE,
}
_ENGINE_BASE_URL = _ENGINE_SOURCES["r2"]
_VALID_ENGINE_SOURCES = ("auto", "r2", "cn")
_RETIRED_ENGINE_SOURCES = ("github", "modelscope")
_VALID_ENGINE_MIRRORS = ("auto", "global", "cn")
_ENGINE_LATEST_MANIFEST_NAME = "latest_manifest.json"
_ENGINE_VERSIONED_MANIFEST_NAME = "signed_manifest.json"
_VALID_MANIFEST_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ENGINE_DOWNLOAD_MAX_ATTEMPTS = 4
_ENGINE_KERNEL_RE = re.compile(r"libquantfunc_kernels(?:-12)?\.so")
_WIN_KERNEL_DLL_RE = _qf_pe_verify._WIN_KERNEL_DLL_RE
_ENGINE_ADDON_RE = re.compile(r"[A-Za-z0-9][-A-Za-z0-9_.]{0,63}\.(?:so|dll|dylib)")
_CUDA_ARG_RE = re.compile(r"^(?:cu(12|13)\d{0,2}|(12|13)(?:\.\d+){0,2})$", re.ASCII)
_NUMERIC_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.ASCII)
_CLOUD_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_PRIVATE_HOST_SUFFIXES = (".localhost", ".local", ".internal")
_TRUTHY_ENV = frozenset({"1", "true", "yes"})
_ENGINE_SET_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")
_ENGINE_SETS_SCHEMA = 2
_ENGINE_MARKER_RE = re.compile(r"\.engine-([a-z][a-z0-9_]{0,31})-cu(\d+)\.json")
_ENGINE_STALE_RE = re.compile(r"\..+\.stale-\d+-[0-9a-f]+")
_ENGINE_LOCAL_BUILD_LOCK = ".dev_lib_lock"
_ENGINE_INSTALL_LOCKFILE = _qf_atomic_store.INSTALL_LOCK_NAME
_ENGINE_RELEASE_DIR_RE = re.compile(
    r"([0-9]+\.[0-9]+\.[0-9]+(?:\+[A-Za-z0-9._-]+)?)-([a-z][a-z0-9_]{0,31})-cu(12|13)-[0-9a-f]{12}"
)
_ENGINE_VERIFY_SCHEMA_MAX = 1
_ENGINE_HTTP_TIMEOUT_S = 120
_ALLOW_PRIVATE_MIRROR_CTX = ContextVar("qf_allow_private_mirror", default=False)


@contextlib.contextmanager
def _private_mirror_scope(allow):
    token = _ALLOW_PRIVATE_MIRROR_CTX.set(bool(allow))
    try:
        yield
    finally:
        _ALLOW_PRIVATE_MIRROR_CTX.reset(token)


def _normalize_cuda_major(raw):
    """Normalize supported CUDA major strings (12/13, cu12*, cu13*, 12.*, 13.*) to 12 or 13."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported CUDA version: {raw!r}; expected 12 or 13")
    text = str(raw).strip().lower()
    m = _CUDA_ARG_RE.fullmatch(text)
    if m is None:
        raise ValueError(f"Unsupported CUDA version {raw!r}; supported CUDA major versions: 12, 13")
    return int(m.group(1) or m.group(2))


def _normalize_sm(raw):
    """Normalize consumer GPU SM targets (75, 86, 89, 120) and reject all other values."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Unsupported GPU SM: {raw!r}")
    text = str(raw).strip().lower()
    dotted = {"7.5": 75, "8.6": 86, "8.9": 89, "12.0": 120}
    if text in dotted:
        return dotted[text]
    if text.startswith("sm_"):
        text = text[3:]
    elif text.startswith("sm"):
        text = text[2:]
    digits = {"75": 75, "86": 86, "89": 89, "120": 120, "120a": 120}
    if text in digits:
        return digits[text]
    raise ValueError(f"Unsupported GPU architecture {raw!r}; supported consumer SM targets: 75, 86, 89, 120")


def _engine_status(state, detail=""):
    with _cs._ENGINE_STATUS_LOCK:
        _cs._ENGINE_STATUS.update(state=state, detail=detail)


def engine_install_status():
    """(state, detail): idle | checking | downloading | installed | offline | offline_corrupt | offline_missing | unavailable | failed | local."""
    with _cs._ENGINE_STATUS_LOCK:
        return _cs._ENGINE_STATUS["state"], _cs._ENGINE_STATUS["detail"]


def _engine_bin_dir():
    return os.path.join(_qf_fac.PLUGIN_ROOT, "bin", _cs._BIN_SUBDIR)


def _engine_platform():
    return _cs._ENGINE_PLATFORMS.get(_cs._BIN_SUBDIR)


def _torch_cuda_major():
    try:
        import torch
        return int(str(torch.version.cuda).split(".")[0]) if torch.version.cuda else None
    except Exception:  # noqa: BLE001
        return None


def _driver_cuda_major():
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if _cs._BIN_SUBDIR == "windows" else "libcuda.so.1")
        v = ctypes.c_int(0)
        if cuda.cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
        return v.value // 1000
    except Exception:  # noqa: BLE001
        return None


def _gpu_sm(device_idx=0):
    try:
        import torch
        major, minor = torch.cuda.get_device_capability(int(device_idx))
        return major * 10 + minor
    except Exception:  # noqa: BLE001
        return None


_TUN_FAKE_IP_V4 = ipaddress.IPv4Network("198.18.0.0/15")


def _assert_allowed_ip(ip, *, allow_private_mirror=False, allow_tun_fake_ip=False):
    """Enforce IP-level Anti-SSRF with mapped/tunnelled IPv4 unpacking and unconditional IMDS block."""
    if allow_tun_fake_ip and isinstance(ip, ipaddress.IPv4Address) and ip in _TUN_FAKE_IP_V4:
        return
    alibaba_imds = ipaddress.ip_address("100.100.100.200")
    aws_v6_imds = ipaddress.ip_address("fd00:ec2::254")
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)

    for eff in candidates:
        if (
            eff.is_link_local
            or eff == alibaba_imds
            or eff == aws_v6_imds
            or eff.is_multicast
            or eff.is_unspecified
        ):
            raise ValueError(f"refusing blocked metadata/link-local/unspecified IP address: {ip}")
        if not allow_private_mirror:
            if not eff.is_global or eff.is_private or eff.is_loopback or eff.is_reserved:
                raise ValueError(
                    f"refusing non-global IP address {ip}; pass allow_private_mirror=True with "
                    f"an explicit HTTPS mirror base_url"
                )
        elif not (eff.is_global or eff.is_private or eff.is_loopback):
            raise ValueError(f"refusing non-routable IP address for private mirror: {ip}")


def _validate_host_for_ssrf(raw_host, *, allow_private_mirror=False):
    """Validate hostname or IP literal against Anti-SSRF policy; returns (host, ip_obj_or_None)."""
    if not isinstance(raw_host, str) or not raw_host:
        raise ValueError(f"missing hostname: {raw_host!r}")
    hl = raw_host.strip().lower()
    if "%" in hl:
        raise ValueError(f"refusing IPv6 zone identifier in host: {raw_host!r}")
    host = hl.rstrip(".")
    if not host:
        raise ValueError(f"missing hostname: {raw_host!r}")
    if host in _CLOUD_METADATA_HOSTS:
        raise ValueError(f"refusing cloud metadata hostname: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        _assert_allowed_ip(ip_obj, allow_private_mirror=allow_private_mirror)
        return host, ip_obj
    labels = host.split(".")
    if labels and all(_NUMERIC_LABEL_RE.fullmatch(lbl) for lbl in labels):
        raise ValueError(f"refusing non-canonical numeric IP hostname: {host!r}")
    if not allow_private_mirror:
        if host == "localhost" or host.endswith(_PRIVATE_HOST_SUFFIXES):
            raise ValueError(
                f"refusing local/private hostname {host!r}; pass allow_private_mirror=True with "
                f"an explicit HTTPS mirror base_url"
            )
    return host, None


def validate_https_url(url, *, allow_private_mirror=False, allow_private=None, _allow_query=False):
    """Validate an HTTPS engine URL with Anti-SSRF host/IP rules."""
    eff_allow_private = bool(allow_private_mirror if allow_private is None else allow_private)
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)
    ):
        raise ValueError(f"invalid engine URL: {url!r}")
    if "#" in url or (not _allow_query and "?" in url):
        raise ValueError(f"refusing engine URL with forbidden query or fragment: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme.lower() != "https":
        raise ValueError(f"refusing a non-HTTPS engine URL: {url}")
    if not parts.hostname:
        raise ValueError(f"HTTPS engine URL missing hostname: {url!r}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError(f"refusing HTTPS engine URL containing userinfo: {url!r}")
    if parts.fragment or (not _allow_query and parts.query):
        raise ValueError(f"refusing engine URL with forbidden query or fragment: {url!r}")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError(f"invalid port in HTTPS engine URL: {url!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"invalid port in HTTPS engine URL: {url!r}")
    _validate_host_for_ssrf(parts.hostname, allow_private_mirror=eff_allow_private)
    return url if _allow_query else url.rstrip("/")


def _validate_redirect_url(url, *, allow_private_mirror=False):
    """Validate a request or redirect target URL (allows signed CDN query strings, forbids #/HTTP/SSRF)."""
    try:
        return validate_https_url(url, allow_private_mirror=allow_private_mirror, _allow_query=True)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc


def _resolve_and_validate_host_ips(host, port, *, allow_private_mirror=False):
    """Resolve host via getaddrinfo and validate ALL returned IPs before any TCP connect."""
    clean_host, ip_obj = _validate_host_for_ssrf(host, allow_private_mirror=allow_private_mirror)
    try:
        infos = socket.getaddrinfo(clean_host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise
    if not infos:
        raise OSError(f"getaddrinfo returned no addresses for {clean_host!r}")
    for _fam, _stype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
            _assert_allowed_ip(
                addr,
                allow_private_mirror=allow_private_mirror,
                allow_tun_fake_ip=(ip_obj is None),
            )
        except ValueError as exc:
            raise RuntimeError(f"DNS resolved {clean_host!r} to blocked IP {raw_ip}: {exc}") from exc
    return infos


class _SafeHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinning DNS-validated IPs with dual-stack fallback and HTTPS_PROXY tunnel checks."""

    def __init__(self, host, port=None, *args, allow_private_mirror=None, **kwargs):
        self._allow_private_mirror = (
            _ALLOW_PRIVATE_MIRROR_CTX.get()
            if allow_private_mirror is None
            else bool(allow_private_mirror)
        )
        super().__init__(host, port=port, *args, **kwargs)

    def connect(self):
        if self._tunnel_host:
            try:
                tunnel_host, ip_obj = _validate_host_for_ssrf(
                    self._tunnel_host, allow_private_mirror=self._allow_private_mirror
                )
            except ValueError as exc:
                raise RuntimeError(f"refusing HTTPS_PROXY tunnel target {self._tunnel_host!r}: {exc}") from exc
            if ip_obj is None:
                try:
                    _resolve_and_validate_host_ips(
                        tunnel_host,
                        self._tunnel_port or 443,
                        allow_private_mirror=self._allow_private_mirror,
                    )
                except socket.gaierror:
                    # Enterprise proxy environments may isolate local DNS; allow proxy to resolve valid public host.
                    pass
            http.client.HTTPConnection.connect(self)
            self.sock = self._context.wrap_socket(self.sock, server_hostname=self._tunnel_host)
            return

        infos = _resolve_and_validate_host_ips(
            self.host, self.port, allow_private_mirror=self._allow_private_mirror
        )
        last_err = None
        sock = None
        for family, socktype, proto, _canon, sockaddr in infos:
            cand = None
            try:
                cand = socket.socket(family, socktype, proto)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    cand.settimeout(self.timeout)
                if self.source_address:
                    cand.bind(self.source_address)
                cand.connect(sockaddr)
                sock = cand
                break
            except OSError as exc:
                last_err = exc
                if cand is not None:
                    try:
                        cand.close()
                    except OSError:
                        pass
        if sock is None:
            if last_err is not None:
                raise last_err
            raise OSError(f"unable to connect to {self.host}:{self.port}")
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            try:
                sock.close()
            except OSError:
                pass
            raise


class _SafeHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPSHandler building _SafeHTTPSConnection instances with pinned Anti-SSRF validation."""

    def __init__(self, *, allow_private_mirror=None, context=None, check_hostname=None):
        self._allow_private_mirror = allow_private_mirror
        if context is None:
            context = ssl.create_default_context()
        if check_hostname is not None:
            context.check_hostname = bool(check_hostname)
        super().__init__(context=context)

    def https_open(self, req):
        allow_pm = (
            _ALLOW_PRIVATE_MIRROR_CTX.get()
            if self._allow_private_mirror is None
            else bool(self._allow_private_mirror)
        )
        return self.do_open(
            lambda host, **kw: _SafeHTTPSConnection(host, allow_private_mirror=allow_pm, **kw),
            req,
            context=self._context,
        )


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every non-HTTPS or Anti-SSRF-violating redirect hop before any request is sent."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_redirect_url(resolved, allow_private_mirror=_ALLOW_PRIVATE_MIRROR_CTX.get())
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_ENGINE_HTTP_USER_AGENT = f"QuantFunc-ComfyUI/{_cs._TARGET_ENGINE_VERSION}"


def _engine_http_open(url, headers=None):
    allow_private = bool(_ALLOW_PRIVATE_MIRROR_CTX.get())
    _validate_redirect_url(url, allow_private_mirror=allow_private)
    handlers = []
    if allow_private:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(_HttpsOnlyRedirectHandler)
    handlers.append(_SafeHTTPSHandler(allow_private_mirror=allow_private))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", _ENGINE_HTTP_USER_AGENT)]
    req = urllib.request.Request(url, headers=dict(headers)) if headers else url
    resp = opener.open(req, timeout=_ENGINE_HTTP_TIMEOUT_S)
    try:
        _validate_redirect_url(resp.geturl(), allow_private_mirror=allow_private)
    except BaseException:
        resp.close()
        raise
    return resp


def _engine_http_get(url):
    with _engine_http_open(url) as resp:
        return resp.read()


def _engine_http_get_limited(url, max_bytes):
    """Fetch HTTPS payload with strict streaming byte cap to prevent OOM/DoS."""
    with _engine_http_open(url) as resp:
        hdrs = getattr(resp, "headers", None)
        cl = _parse_nonneg_int_header(hdrs.get("Content-Length") if hdrs is not None and hasattr(hdrs, "get") else None)
        if cl is not None and cl > max_bytes:
            raise RuntimeError(f"remote response Content-Length ({cl}) exceeds limit ({max_bytes} bytes)")
        chunks = []
        total = 0
        while True:
            step = min(65536, max_bytes - total + 1)
            chunk = resp.read(step)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(f"remote response exceeded maximum allowed size ({max_bytes} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)


def _is_strong_etag(etag):
    """Return True iff etag is a non-empty strong HTTP ETag (rejects weak W/ ETags)."""
    if not isinstance(etag, str):
        return False
    s = etag.strip()
    return bool(s) and not s.lower().startswith("w/")


def _parse_nonneg_int_header(raw):
    """Safely parse a non-negative ASCII decimal integer header value, returning None if malformed."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or not s.isascii() or not s.isdigit():
        return None
    return int(s)


def _harden_posix_mode(path, mode=0o755):
    """Harden a non-symlink POSIX file or directory without an islink->chmod TOCTOU window."""
    if os.name != "posix":
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return
    try:
        os.fchmod(fd, mode)
    except OSError:
        pass
    finally:
        os.close(fd)


def _refuse_symlink_dir(path, label):
    if _qf_atomic_store.is_link_or_reparse(path):
        raise RuntimeError(f"qf_native: refusing symlinked {label} directory (symlink or reparse point): {path}")


def _refuse_symlink_bin_tree(bin_dir):
    parent = os.path.dirname(os.path.abspath(bin_dir))
    _refuse_symlink_dir(parent, "engine bin parent")
    _refuse_symlink_dir(bin_dir, "engine bin")


def _atomic_open_flags():
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    return flags


def _atomic_rw_open_flags():
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    return flags


def _make_part_path(directory, name):
    sname = str(name)
    if not sname or "/" in sname or "\\" in sname or ".." in sname:
        raise RuntimeError(f"qf_native: refusing unsafe engine part name: {name!r}")
    part_path = os.path.join(directory, f".{sname}.part-{os.getpid()}-{secrets.token_hex(8)}")
    _assert_contained(directory, part_path)
    return part_path


def _assert_contained(parent_dir, target_path):
    if _qf_atomic_store.is_link_or_reparse(target_path):
        raise RuntimeError(f"qf_native: refusing symlinked engine target (symlink or reparse point): {target_path}")
    real_parent = os.path.realpath(parent_dir)
    abs_target = os.path.abspath(target_path)
    real_target_dir = os.path.realpath(os.path.dirname(abs_target))
    real_target = os.path.join(real_target_dir, os.path.basename(abs_target))
    try:
        common = os.path.commonpath([real_parent, real_target])
    except ValueError as exc:
        raise RuntimeError(f"qf_native: engine target escapes directory {parent_dir}: {target_path}") from exc
    if common != real_parent or real_target == real_parent:
        raise RuntimeError(f"qf_native: engine target escapes directory {parent_dir}: {target_path}")


def _engine_fetch_to(url, dest, label, *, expected_size=None, _sleep=None):
    """Download an engine file atomically with strong-ETag HTTP 206 resume and exponential backoff."""
    if expected_size is not None:
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
            raise ValueError(f"invalid expected_size: {expected_size!r}")
    sleep_fn = time.sleep if _sleep is None else _sleep
    backoff_schedule = (1.0, 2.0, 4.0)
    retryable_http_codes = {408, 429, 500, 502, 503, 504}
    range_206_re = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$", re.ASCII)
    range_416_re = re.compile(r"^bytes \*/(\d+)$", re.ASCII)

    fd = os.open(dest, _atomic_rw_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "w+b") as f:
            fd = None
            completed = False
            offset = 0
            pinned_etag = None
            expected_total = None

            for attempt in range(1, _ENGINE_DOWNLOAD_MAX_ATTEMPTS + 1):
                has_more = attempt < _ENGINE_DOWNLOAD_MAX_ATTEMPTS
                if offset > 0 and _is_strong_etag(pinned_etag):
                    req_headers = {"Range": f"bytes={offset}-"}
                else:
                    if offset > 0:
                        f.seek(0)
                        f.truncate(0)
                        offset = 0
                        pinned_etag = None
                        expected_total = None
                    req_headers = None

                def _reset_part():
                    nonlocal offset, pinned_etag, expected_total
                    f.seek(0)
                    f.truncate(0)
                    offset = 0
                    pinned_etag = None
                    expected_total = None

                def _sleep_if_more():
                    if has_more:
                        sleep_fn(backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)])

                try:
                    cm = _engine_http_open(url, headers=req_headers) if req_headers else _engine_http_open(url)
                    with cm as resp:
                        status_code = getattr(resp, "status", None)
                        if status_code is None:
                            getcode = getattr(resp, "getcode", None)
                            status_code = getcode() if callable(getcode) else 200
                        hdrs = getattr(resp, "headers", None) or {}
                        resp_etag_raw = hdrs.get("ETag") if hasattr(hdrs, "get") else None
                        resp_etag = resp_etag_raw.strip() if isinstance(resp_etag_raw, str) else None
                        cl = _parse_nonneg_int_header(hdrs.get("Content-Length") if hasattr(hdrs, "get") else None)
                        cr_raw = hdrs.get("Content-Range") if hasattr(hdrs, "get") else None

                        if status_code == 206:
                            m206 = range_206_re.fullmatch(cr_raw.strip()) if isinstance(cr_raw, str) else None
                            valid_206 = False
                            if req_headers is not None and m206 is not None:
                                r_start = int(m206.group(1))
                                r_end = int(m206.group(2))
                                r_total = int(m206.group(3))
                                valid_206 = (
                                    r_start == offset
                                    and r_end >= r_start
                                    and r_total > r_end
                                    and (expected_total is None or r_total == expected_total)
                                    and (expected_size is None or r_total == expected_size)
                                    and _is_strong_etag(resp_etag)
                                    and resp_etag == pinned_etag
                                    and (cl is None or cl == (r_end - r_start + 1))
                                )
                            if not valid_206:
                                _reset_part()
                                _sleep_if_more()
                                continue
                            expected_total = r_total
                            f.seek(offset)
                            f.truncate(offset)
                        elif status_code == 200:
                            _reset_part()
                            if expected_size is not None and cl is not None and cl > expected_size:
                                raise RuntimeError(
                                    f"download Content-Length ({cl}) exceeds expected size ({expected_size})"
                                )
                            pinned_etag = resp_etag if _is_strong_etag(resp_etag) else None
                            expected_total = cl
                        elif status_code in retryable_http_codes:
                            raise urllib.error.HTTPError(url, status_code, f"HTTP {status_code}", hdrs, None)
                        else:
                            raise RuntimeError(f"unexpected HTTP status {status_code} downloading {label}")

                        hard_limit = expected_size if expected_size is not None else expected_total
                        disp_total = hard_limit or 0
                        for chunk in iter(lambda: resp.read(1 << 20), b""):
                            if hard_limit is not None and offset + len(chunk) > hard_limit:
                                raise RuntimeError(
                                    f"download exceeded expected size ({offset + len(chunk)} > {hard_limit})"
                                )
                            f.write(chunk)
                            offset += len(chunk)
                            _engine_status(
                                "downloading",
                                f"{label}: {offset >> 20} of {disp_total >> 20 if disp_total else '?'} MB",
                            )

                        want_len = expected_size if expected_size is not None else expected_total
                        if want_len is not None and offset > want_len:
                            raise RuntimeError(f"download exceeded expected size ({offset} > {want_len})")
                        if want_len is None or offset == want_len:
                            completed = True
                            break
                        if not _is_strong_etag(pinned_etag):
                            _reset_part()
                        _sleep_if_more()
                        continue
                except urllib.error.HTTPError as exc:
                    if exc.code == 416:
                        cr416 = (
                            exc.headers.get("Content-Range")
                            if exc.headers is not None and hasattr(exc.headers, "get")
                            else None
                        )
                        m416 = range_416_re.fullmatch(cr416.strip()) if isinstance(cr416, str) else None
                        total_416 = int(m416.group(1)) if m416 is not None else None
                        if (
                            total_416 is not None
                            and offset > 0
                            and total_416 == offset
                            and (expected_total is None or total_416 == expected_total)
                            and (expected_size is None or total_416 == expected_size)
                        ):
                            completed = True
                            break
                        _reset_part()
                        _sleep_if_more()
                        continue
                    if exc.code in retryable_http_codes:
                        if not has_more:
                            raise
                        if not _is_strong_etag(pinned_etag):
                            _reset_part()
                        _sleep_if_more()
                        continue
                    raise
                except (ValueError, RuntimeError, PermissionError):
                    raise
                except (TimeoutError, http.client.IncompleteRead, http.client.HTTPException, urllib.error.URLError, OSError):
                    if not has_more:
                        raise
                    if not _is_strong_etag(pinned_etag):
                        _reset_part()
                    _sleep_if_more()
                    continue

            if not completed:
                want_len = expected_size if expected_size is not None else expected_total
                missing = max(0, (want_len or 0) - offset)
                raise http.client.IncompleteRead(b"", missing)

            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            if os.name == "posix":
                try:
                    os.fchmod(f.fileno(), 0o755)
                except OSError:
                    pass
            return h.hexdigest()
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(dest)
        except OSError:
            pass
        raise


_FILE_DIGEST_CACHE_MAX_ENTRIES = 64
_BUNDLE_SYNCED_DIRS_MAX_ENTRIES = 64
_CONFIG_JSON_CACHE_MAX_ENTRIES = 32
_MAX_CONFIG_JSON_CACHE_BYTES = 1024 * 1024
_AUTH_SYNC_CACHE_MAX_ENTRIES = 32
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_NVSMI_WAIT_TIMEOUT_S = 6.0
_RACY_MTIME_GUARD_NS = 2_000_000_000

_FILE_DIGEST_CACHE = OrderedDict()
_FILE_DIGEST_CACHE_LOCK = threading.Lock()
_HOST_BASENAMES = frozenset(
    {n.lower() for p in _cs._ENGINE_PLATFORMS.values() for n in p["hosts"].values()} | {_cs._LIB_BASENAME.lower()}
)


def _canon_cache_path(path):
    try:
        return os.path.normcase(os.path.realpath(path))
    except OSError:
        return os.path.normcase(os.path.abspath(path))


def _stat4(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _digest_cache_age_ok(read_start_ns, st):
    """Git-style racy-mtime/ctime guard rejecting active-tick and future timestamps (no abs())."""
    return (read_start_ns - max(int(st.st_mtime_ns), int(st.st_ctime_ns))) >= _RACY_MTIME_GUARD_NS


def _is_reparse_point(st_res):
    return bool(getattr(st_res, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


def _open_regular_ro_nonblock(path):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", path)
        fh = os.fdopen(fd, "rb")
        fd = -1
        return fh, fst
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def clear_file_digest_cache():
    """Clear the bounded in-process engine binary digest cache."""
    with _FILE_DIGEST_CACHE_LOCK:
        _FILE_DIGEST_CACHE.clear()


def _store_file_digest_cache(key, sha_hex, md5_hex):
    with _FILE_DIGEST_CACHE_LOCK:
        existing = _FILE_DIGEST_CACHE.get(key)
        if existing is not None:
            keep_md5 = md5_hex if md5_hex is not None else existing[1]
            _FILE_DIGEST_CACHE[key] = (sha_hex, keep_md5)
            _FILE_DIGEST_CACHE.move_to_end(key)
            return
        while len(_FILE_DIGEST_CACHE) >= _FILE_DIGEST_CACHE_MAX_ENTRIES:
            _FILE_DIGEST_CACHE.popitem(last=False)
        _FILE_DIGEST_CACHE[key] = (sha_hex, md5_hex)


def _file_digests(path, *, need_md5=False):
    read_start_ns = time.time_ns()
    st_pre = None
    try:
        st_pre = os.stat(path)
    except OSError:
        st_pre = None
    if (
        st_pre is not None
        and stat.S_ISREG(st_pre.st_mode)
        and st_pre.st_ino != 0
        and _digest_cache_age_ok(read_start_ns, st_pre)
    ):
        canon_path = _canon_cache_path(path)
        key = (canon_path, *_stat4(st_pre))
        with _FILE_DIGEST_CACHE_LOCK:
            cached = _FILE_DIGEST_CACHE.get(key)
            if cached is not None and (not need_md5 or cached[1] is not None):
                _FILE_DIGEST_CACHE.move_to_end(key)
                return cached
    fh, fst_pre = _open_regular_ro_nonblock(path)
    compute_md5 = bool(
        need_md5
        or (
            os.path.basename(os.fspath(path)).lower() in _HOST_BASENAMES
            and (_rs._LOG_LEVEL is None or _rs._LOG_LEVEL <= _cb._LOG_INFO)
        )
    )
    sha_h = hashlib.sha256()
    md5_h = hashlib.md5() if compute_md5 else None
    total_read = 0
    with fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            total_read += len(chunk)
            sha_h.update(chunk)
            if md5_h is not None:
                md5_h.update(chunk)
        fst_post = os.fstat(fh.fileno())
    sha_hex = sha_h.hexdigest()
    md5_hex = md5_h.hexdigest() if md5_h is not None else None
    if (
        fst_pre.st_ino != 0
        and st_pre is not None
        and _stat4(st_pre) == _stat4(fst_pre)
        and _stat4(fst_pre) == _stat4(fst_post)
        and _digest_cache_age_ok(read_start_ns, fst_post)
        and total_read == fst_pre.st_size
    ):
        _store_file_digest_cache((_canon_cache_path(path), *_stat4(fst_pre)), sha_hex, md5_hex)
    return sha_hex, md5_hex


def _sha256_of(path):
    return _file_digests(path, need_md5=False)[0]


def _managed_marker_version(so_path):
    """Best-effort (major, minor, patch) engine version from managed marker or versioned dir."""
    if not so_path:
        return None
    _, marker = _marker_of(so_path)
    if isinstance(marker, dict):
        ver = marker.get("version")
        if isinstance(ver, str) and _cs._ENGINE_VERSION_RE.fullmatch(ver):
            return _cs._version_key(ver)
    parent = os.path.realpath(os.path.dirname(so_path))
    parent_base = os.path.basename(parent)
    pm = _cs._ENGINE_PAIR_RE.fullmatch(parent_base)
    if pm is not None:
        return _cs._version_key(pm.group(1))
    rm = _ENGINE_RELEASE_DIR_RE.fullmatch(parent_base)
    if rm is not None:
        return _cs._version_key(rm.group(1))
    vpath = os.path.join(parent, _cs._ENGINE_PLUGIN_VERSION_FILE)
    if os.path.isfile(vpath):
        try:
            with open(vpath, encoding="utf-8") as f:
                doc = json.load(f)
            eng_v = (doc.get("engine") or doc.get("version")) if isinstance(doc, dict) else None
            if isinstance(eng_v, str) and _cs._ENGINE_VERSION_RE.fullmatch(eng_v):
                return _cs._version_key(eng_v)
        except (OSError, ValueError, TypeError):
            pass
    return None


def engine_choice(device_idx=0, *, cuda_major=None, sm=None):
    """(cuda_major, sm) for this machine (or explicit overrides); raises EngineNotInstallable if unsupported."""
    plat = _engine_platform()
    if plat is None:
        raise _cs.EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_cs._BIN_SUBDIR}/")
    hosts = plat["hosts"]
    if cuda_major is not None:
        major = _normalize_cuda_major(cuda_major)
        if major not in hosts:
            raise _cs.EngineNotInstallable(
                f"no QuantFunc engine is published for CUDA {major}; published: CUDA {sorted(hosts)}")
    else:
        torch_major, driver_major = _torch_cuda_major(), _driver_cuda_major()
        if torch_major is None:
            raise _cs.EngineNotInstallable(
                "PyTorch reports no CUDA version (a CPU-only PyTorch?); the QuantFunc engine needs a "
                "CUDA build of PyTorch; no engine was installed")
        if torch_major not in hosts:
            raise _cs.EngineNotInstallable(
                f"no QuantFunc engine is published for CUDA {torch_major} "
                f"(torch CUDA {torch_major}, driver CUDA {driver_major}); published: CUDA {sorted(hosts)}")
        if driver_major is not None and driver_major < torch_major:
            raise _cs.EngineNotInstallable(
                f"your NVIDIA driver runs up to CUDA {driver_major}, but torch uses CUDA {torch_major}: "
                f"update the driver; no engine was installed")
        major = torch_major

    if sm is not None:
        chosen_sm = _normalize_sm(sm)
    else:
        chosen_sm = _gpu_sm(device_idx)
        if chosen_sm is None:
            raise _cs.EngineNotInstallable("no CUDA GPU is visible to torch; no engine was installed")
    if chosen_sm not in _cs._CONSUMER_SMS:
        supported = ", ".join(f"{s // 10}.{s % 10}" for s in _cs._CONSUMER_SMS)
        raise _cs.EngineNotInstallable(
            f"no QuantFunc PC Engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"supported consumer GPUs: SM {supported}; no engine was installed")
    return major, chosen_sm


def _engine_pick_version(versions, plugin_version, major):
    suffix = "-12" if major == 12 else ""
    best = best_lib = None
    for key, info_entry in (versions or {}).items():
        if not (isinstance(key, str) and _cs._ENGINE_VERSION_RE.fullmatch(key)
                and isinstance(info_entry, dict) and info_entry.get("kernel_so")):
            continue
        req = info_entry.get("comfy" + suffix, info_entry.get("comfy"))
        lib = info_entry.get("lib" + suffix, info_entry.get("lib", key))
        if not all(isinstance(x, str) and _cs._ENGINE_VERSION_RE.fullmatch(x) for x in (req, lib)):
            continue
        if _cs._version_key(req) <= _cs._version_key(plugin_version) and (
                best is None or _cs._version_key(lib) > _cs._version_key(best_lib)):
            best, best_lib = key, lib
    return best


def _normalize_mirror(mirror=None):
    """Normalize official engine mirror mode ('global' or 'cn') from arg or QF_ENGINE_MIRROR."""
    arg = "" if mirror is None else str(mirror).strip().lower()
    if arg and arg not in _VALID_ENGINE_MIRRORS:
        raise ValueError(f"unsupported engine mirror {mirror!r}; expected one of {_VALID_ENGINE_MIRRORS}")
    if arg in ("global", "cn"):
        return arg
    env_val = os.environ.get(_cs._ENV_ENGINE_MIRROR, "").strip().lower()
    if not env_val or env_val == "auto":
        return "global"
    if env_val in ("global", "cn"):
        return env_val
    raise ValueError(f"unsupported {_cs._ENV_ENGINE_MIRROR} {env_val!r}; expected one of {_VALID_ENGINE_MIRRORS}")


def _validate_engine_source(source):
    """Validate --source against active R2/CN set and emit a migration error for retired sources."""
    if not isinstance(source, str):
        raise ValueError(f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}")
    norm = source.strip().lower()
    if norm in _RETIRED_ENGINE_SOURCES:
        raise ValueError(
            f"Engine source {source!r} was retired in Engine 0.0.28; official engine binaries are now hosted on "
            f"Cloudflare R2 ({_ENGINE_R2_BASE}). Use '--source auto' (default) or '--source r2', "
            f"or pass '--base-url <https://...>' for a custom mirror."
        )
    if norm not in _VALID_ENGINE_SOURCES:
        raise ValueError(f"Unsupported engine source {source!r}; expected one of {_VALID_ENGINE_SOURCES}")
    return norm


def _resolve_engine_sources(*, source="auto", mirror=None, base_url=None, allow_private_mirror=False):
    """Validate and resolve ordered [(source_name, base_url, use_private)] bootstrap/download sources."""
    norm_source = _validate_engine_source(source)
    _normalize_mirror(mirror)
    env_allow = os.environ.get(_cs._ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_allow_private = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is not None:
        clean = validate_https_url(raw_base, allow_private_mirror=eff_allow_private)
        return [("custom", clean, eff_allow_private)]
    if _ENGINE_BASE_URL != _ENGINE_SOURCES["r2"] and norm_source in ("auto", "r2"):
        clean = validate_https_url(_ENGINE_BASE_URL, allow_private_mirror=eff_allow_private)
        return [("custom", clean, eff_allow_private)]
    # Always return a non-empty HTTPS URL; deferred '--source cn' is validated once a signed manifest is decoded.
    return [("r2", _ENGINE_SOURCES["r2"], False)]


def _validate_install_args(*, device_idx=None, cuda_major=None, sm=None, version=None,
                           source="auto", mirror=None, base_url=None, allow_private_mirror=False):
    """Zero-side-effect preflight validation of all installer/checker arguments before any FS/lock/network call."""
    if device_idx is not None:
        if isinstance(device_idx, bool) or not isinstance(device_idx, int):
            raise ValueError(f"device_idx must be a non-negative integer, got {device_idx!r}")
        if device_idx < 0:
            raise ValueError(f"device_idx must be >= 0, got {device_idx!r}")
    norm_cuda = _normalize_cuda_major(cuda_major) if cuda_major is not None else None
    norm_sm = _normalize_sm(sm) if sm is not None else None
    norm_ver = None
    if version is not None:
        if not isinstance(version, str) or not _cs._ENGINE_VERSION_RE.fullmatch(version.strip()):
            raise ValueError(f"invalid engine version {version!r}; expected X.Y.Z")
        norm_ver = version.strip()
    sources = _resolve_engine_sources(
        source=source, mirror=mirror, base_url=base_url, allow_private_mirror=allow_private_mirror
    )
    return norm_cuda, norm_sm, norm_ver, sources


def verify_signed_manifest_envelope(raw_envelope_bytes, *, pubkeys=None):
    """Verify a self-contained atomic signed manifest envelope through all 7 fail-closed gates."""
    if (
        not isinstance(raw_envelope_bytes, (bytes, bytearray))
        or len(raw_envelope_bytes) == 0
        or len(raw_envelope_bytes) > _qf_pe_verify._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES
    ):
        raise RuntimeError(
            f"signed manifest envelope size out of bounds ({len(raw_envelope_bytes) if isinstance(raw_envelope_bytes, (bytes, bytearray)) else -1} bytes)"
        )
    try:
        env = json.loads(bytes(raw_envelope_bytes).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"malformed signed manifest envelope JSON: {exc}") from exc
    if not isinstance(env, dict):
        raise RuntimeError("signed manifest envelope must be a JSON object")
    allowed_fields = {
        "schema",
        "alg",
        "domain",
        "key_id",
        "signed_at_utc",
        "manifest_sha256",
        "sig_hex",
        "manifest_b64",
    }
    extra_fields = set(env.keys()) - allowed_fields
    if extra_fields:
        raise RuntimeError(f"signed manifest envelope contains unexpected field(s): {sorted(extra_fields)}")
    if type(env.get("schema")) is not int or env["schema"] != 1:
        raise RuntimeError(f"unsupported signed manifest envelope schema: {env.get('schema')!r}")
    if env.get("alg") != "ed25519":
        raise RuntimeError(f"unsupported signed manifest envelope algorithm: {env.get('alg')!r}")
    if env.get("domain") != "QF-ENGINE-MANIFEST-V2":
        raise RuntimeError(f"invalid signed manifest envelope domain: {env.get('domain')!r}")
    signed_at = env.get("signed_at_utc")
    if not isinstance(signed_at, str) or not _qf_pe_verify._ENVELOPE_UTC_RE.fullmatch(signed_at):
        raise RuntimeError(f"invalid signed_at_utc timestamp in envelope: {signed_at!r}")
    key_id = env.get("key_id")
    if not isinstance(key_id, str) or not _qf_pe_verify._ENVELOPE_KEY_ID_RE.fullmatch(key_id):
        raise RuntimeError(f"invalid key_id in envelope: {key_id!r}")
    manifest_sha = env.get("manifest_sha256")
    if not isinstance(manifest_sha, str) or not _qf_pe_verify._ENGINE_SHA256_RE.fullmatch(manifest_sha):
        raise RuntimeError(f"invalid manifest_sha256 in envelope: {manifest_sha!r}")
    sig_hex = env.get("sig_hex")
    if not isinstance(sig_hex, str) or not _qf_pe_verify._ENVELOPE_SIG_HEX_RE.fullmatch(sig_hex):
        raise RuntimeError("invalid sig_hex in signed manifest envelope")
    manifest_b64 = env.get("manifest_b64")
    if not isinstance(manifest_b64, str) or not manifest_b64.strip():
        raise RuntimeError("missing manifest_b64 in signed manifest envelope")

    try:
        active_keys = _qf_pe_verify._active_manifest_verify_pubkeys(pubkeys)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if not active_keys:
        raise RuntimeError("no active release manifest verification public keys configured")
    pk_hex = active_keys.get(key_id)
    if not isinstance(pk_hex, str) or not _qf_pe_verify._ENGINE_SHA256_RE.fullmatch(pk_hex):
        raise RuntimeError(f"unknown or invalid manifest signing key_id: {key_id!r}")
    pubkey_bytes = bytes.fromhex(pk_hex)

    try:
        raw_manifest_bytes = base64.b64decode(manifest_b64.encode("ascii"), validate=True)
    except (UnicodeEncodeError, ValueError) as exc:
        raise RuntimeError(f"invalid manifest_b64 payload in envelope: {exc}") from exc
    if not raw_manifest_bytes or len(raw_manifest_bytes) > _qf_pe_verify._REMOTE_MANIFEST_MAX_BYTES:
        raise RuntimeError(f"decoded manifest size out of bounds ({len(raw_manifest_bytes)} bytes)")

    actual_sha = hashlib.sha256(raw_manifest_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, manifest_sha):
        raise RuntimeError("signed manifest envelope SHA-256 mismatch against decoded payload")

    sig_bytes = bytes.fromhex(sig_hex)
    if not _qf_pe_verify._ed25519_verify(pubkey_bytes, _qf_pe_verify._MANIFEST_SIGNING_DOMAIN + raw_manifest_bytes, sig_bytes):
        raise RuntimeError("signed manifest envelope cryptographic verification failed")

    try:
        doc = json.loads(raw_manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"decoded signed manifest is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError("decoded signed manifest must be a JSON object")
    if str(doc.get("status") or "").strip() == "PENDING_STAGE1_RELEASE":
        raise RuntimeError("remote signed manifest cannot carry PENDING_STAGE1_RELEASE status")
    try:
        validate_engine_manifest(doc, require_hashes=True)
    except ValueError as exc:
        raise RuntimeError(f"remote signed manifest failed schema validation: {exc}") from exc
    return doc


def load_engine_manifest(path=None):
    """Read static configs/engine_manifest.json from disk without network calls."""
    target = path or os.path.join(_qf_fac.PLUGIN_ROOT, _cs._ENGINE_MANIFEST_REL_PATH)
    with open(target, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict):
        raise ValueError("engine_manifest.json must be a JSON object")
    return doc


def validate_engine_manifest(manifest, *, require_hashes=False):
    """Strictly validate schema v2 R2 engine manifest (zero api.github.com, zero *.r2.dev, strict regexes)."""
    if not isinstance(manifest, dict):
        raise ValueError("engine_manifest must be a dict")
    raw_lower = json.dumps(manifest).lower()
    if _qf_pe_verify._FORBIDDEN_GH_API_HOST in raw_lower:
        raise ValueError("engine_manifest must never reference the GitHub REST API host")
    if _qf_pe_verify._FORBIDDEN_R2_DEV_SUFFIX in raw_lower:
        raise ValueError("engine_manifest must never reference *.r2.dev URLs")
    if type(manifest.get("schema")) is not int or manifest.get("schema") != _ENGINE_SETS_SCHEMA:
        raise ValueError(f"unsupported engine_manifest schema: {manifest.get('schema')!r}")
    tag = str(manifest.get("release_tag") or "")
    if not _VALID_MANIFEST_NAME_RE.fullmatch(tag) or ".." in tag:
        raise ValueError(f"invalid release_tag in engine_manifest: {tag!r}")
    ver = str(manifest.get("engine_version") or "")
    if not _cs._ENGINE_VERSION_RE.fullmatch(ver):
        raise ValueError(f"invalid engine_version in engine_manifest: {ver!r}")
    rel_notes = manifest.get("release_notes_url")
    if not isinstance(rel_notes, str) or not rel_notes:
        raise ValueError(f"invalid release_notes_url in engine_manifest: {rel_notes!r}")
    validate_https_url(rel_notes, allow_private_mirror=False)
    _qf_pe_verify._assert_not_r2_dev_or_gh_api(rel_notes)
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("engine_manifest missing sources")
    r2_base = sources.get("r2_base")
    if not isinstance(r2_base, str) or not r2_base:
        raise ValueError(f"engine_manifest missing valid sources.r2_base: {r2_base!r}")
    validate_https_url(r2_base, allow_private_mirror=False)
    _qf_pe_verify._assert_not_r2_dev_or_gh_api(r2_base)
    cn_base = sources.get("cn_base")
    if cn_base is not None:
        if not isinstance(cn_base, str) or not cn_base:
            raise ValueError(f"invalid sources.cn_base in engine_manifest: {cn_base!r}")
        validate_https_url(cn_base, allow_private_mirror=False)
        _qf_pe_verify._assert_not_r2_dev_or_gh_api(cn_base)
    mirror_order = sources.get("mirror_order")
    if mirror_order is not None:
        if not isinstance(mirror_order, dict):
            raise ValueError("engine_manifest sources.mirror_order must be an object")
        for m_key in ("global", "cn"):
            m_val = mirror_order.get(m_key)
            if not isinstance(m_val, list) or not m_val or not all(x in ("r2", "cn") for x in m_val):
                raise ValueError(f"invalid sources.mirror_order.{m_key} in engine_manifest: {m_val!r}")
    win_auth = manifest.get("windows_authenticode")
    if win_auth is not None:
        if not isinstance(win_auth, dict):
            raise ValueError("engine_manifest windows_authenticode must be an object")
        req = win_auth.get("required", True)
        if "required" in win_auth and not isinstance(win_auth["required"], bool):
            raise ValueError(f"invalid windows_authenticode.required in engine_manifest: {win_auth['required']!r}")
        for flag_name in ("require_chain", "require_timestamp"):
            if flag_name in win_auth:
                flag_val = win_auth[flag_name]
                if not isinstance(flag_val, bool):
                    raise ValueError(f"invalid windows_authenticode.{flag_name} in engine_manifest: {flag_val!r}")
                if req is True and flag_val is False:
                    raise ValueError(
                        f"windows_authenticode.{flag_name} cannot be false when required is true"
                    )
        if "subject_org" in win_auth:
            raw_org = win_auth["subject_org"]
            clean_org = _qf_pe_verify._validate_windows_authenticode_org(raw_org)
            if raw_org != clean_org:
                raise ValueError(
                    f"windows_authenticode.subject_org must not have leading/trailing whitespace: {raw_org!r}"
                )
    plats = manifest.get("platforms")
    if not isinstance(plats, dict) or not {"linux", "win32"}.issubset(plats):
        raise ValueError("engine_manifest.platforms must include linux and win32")
    for plat_key in ("linux", "win32"):
        majors = (plats.get(plat_key) or {}).get("cuda_majors")
        if not isinstance(majors, dict) or not majors:
            raise ValueError(f"engine_manifest missing cuda_majors for {plat_key}")
        for maj, mdoc in majors.items():
            entries = [("host", mdoc.get("host"))] + [
                (f"kernels.{sk}", kv) for sk, kv in (mdoc.get("kernels") or {}).items()
            ]
            for label, entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"engine_manifest {plat_key}.{maj}.{label} must be an object")
                aname = str(entry.get("asset_name") or "")
                if not _VALID_MANIFEST_NAME_RE.fullmatch(aname) or ".." in aname:
                    raise ValueError(f"invalid asset_name in {plat_key}.{maj}.{label}: {aname!r}")
                fname = str(entry.get("filename") or "")
                if not _VALID_MANIFEST_NAME_RE.fullmatch(fname) or ".." in fname:
                    raise ValueError(f"invalid filename in {plat_key}.{maj}.{label}: {fname!r}")
                rpath = str(entry.get("rel_path") or "").lstrip("/")
                if not rpath or "\\" in rpath or ".." in rpath.split("/"):
                    raise ValueError(f"invalid rel_path in {plat_key}.{maj}.{label}: {rpath!r}")
                sha = entry.get("sha256")
                if require_hashes:
                    if not isinstance(sha, str) or not _qf_pe_verify._ENGINE_SHA256_RE.fullmatch(sha):
                        raise ValueError(f"missing/invalid sha256 in {plat_key}.{maj}.{label}: {sha!r}")
                elif sha is not None and (not isinstance(sha, str) or not _qf_pe_verify._ENGINE_SHA256_RE.fullmatch(sha)):
                    raise ValueError(f"invalid sha256 in {plat_key}.{maj}.{label}: {sha!r}")
                sb = entry.get("size_bytes")
                if sb is not None and (isinstance(sb, bool) or not isinstance(sb, int) or sb <= 0):
                    raise ValueError(f"invalid size_bytes in {plat_key}.{maj}.{label}: {sb!r}")
    return manifest


def resolve_manifest_download_plan(
    manifest,
    *,
    plat_key,
    major,
    gpu_set,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
):
    """Build ordered HTTPS download URLs, expected sizes & SHA-256 digests directly from manifest."""
    validate_engine_manifest(manifest, require_hashes=True)
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    plat_doc = (manifest.get("platforms") or {}).get(plat_key) or {}
    major_doc = (plat_doc.get("cuda_majors") or {}).get(str(int(major)))
    if not isinstance(major_doc, dict):
        raise _cs.EngineNotInstallable(f"engine_manifest has no CUDA {major} entries for {plat_key}")
    host_entry = major_doc.get("host")
    kernel_entry = (major_doc.get("kernels") or {}).get(gpu_set)
    if not isinstance(host_entry, dict) or not isinstance(kernel_entry, dict):
        raise _cs.EngineNotInstallable(f"engine_manifest has no {gpu_set} entry for {plat_key} CUDA {major}")
    release_tag = str(manifest["release_tag"])
    sources_cfg = manifest["sources"]
    r2_base = str(sources_cfg["r2_base"]).rstrip("/")
    cn_base_raw = sources_cfg.get("cn_base")
    cn_base = str(cn_base_raw).rstrip("/") if isinstance(cn_base_raw, str) and cn_base_raw.strip() else None
    env_allow = os.environ.get(_cs._ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_priv = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is not None:
        clean_base = validate_https_url(raw_base, allow_private_mirror=eff_priv).rstrip("/")
        src_order = [("custom", clean_base, eff_priv)]
    elif norm_source == "cn":
        if cn_base is None:
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
        src_order = [("cn", cn_base, False)]
    elif norm_source == "r2":
        src_order = [("r2", r2_base, False)]
    else:
        if norm_mirror == "cn" and cn_base is not None:
            src_order = [("cn", cn_base, False), ("r2", r2_base, False)]
        else:
            src_order = [("r2", r2_base, False)]

    def _entry_urls(entry):
        rpath = str(entry["rel_path"]).lstrip("/")
        if not rpath or "\\" in rpath or ".." in rpath.split("/"):
            raise ValueError(f"invalid rel_path in engine_manifest: {rpath!r}")
        urls = []
        for sname, sbase, priv in src_order:
            u = validate_https_url(f"{sbase}/{rpath}", allow_private_mirror=priv)
            if sname != "custom":
                _qf_pe_verify._assert_not_r2_dev_or_gh_api(u)
            urls.append((sname, u, priv))
        return urls

    return {
        "version": str(manifest["engine_version"]),
        "release_tag": release_tag,
        "release_notes_url": manifest.get("release_notes_url"),
        "sets": {k: list(v) for k, v in (manifest.get("sets") or {}).items()},
        "host": {
            "filename": str(host_entry["filename"]),
            "sha256": str(host_entry["sha256"]),
            "size_bytes": host_entry.get("size_bytes"),
            "urls": _entry_urls(host_entry),
        },
        "kernel": {
            "filename": str(kernel_entry["filename"]),
            "sha256": str(kernel_entry["sha256"]),
            "size_bytes": kernel_entry.get("size_bytes"),
            "urls": _entry_urls(kernel_entry),
        },
        "windows_authenticode": dict(manifest.get("windows_authenticode") or {}),
    }


def _engine_local_choice():
    if os.environ.get(_cs._ENV_SO_OVERRIDE, "").strip():
        return f"{_cs._ENV_SO_OVERRIDE} names the engine library"
    if os.path.exists(os.path.join(_engine_bin_dir(), _ENGINE_LOCAL_BUILD_LOCK)):
        return f"bin/{_cs._BIN_SUBDIR}/{_ENGINE_LOCAL_BUILD_LOCK} keeps the local build bin/{_cs._BIN_SUBDIR}/{_cs._LIB_BASENAME}"
    return None


def _pair_dir(m):
    return f"{m['version']}-{m['set']}-cu{m['cuda']}"


def _kernel_regex(is_pe=None):
    use_win = (_cs._BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    return _qf_pe_verify._ENGINE_KERNEL_WIN_RE if use_win else _ENGINE_KERNEL_RE


def _kernel_filename(major=13, is_pe=None):
    use_win = (_cs._BIN_SUBDIR == "windows") if is_pe is None else bool(is_pe)
    suffix = "-12" if major == 12 else ""
    ext = "dll" if use_win else "so"
    return f"libquantfunc_kernels{suffix}.{ext}"


def _read_marker(path):
    name = _ENGINE_MARKER_RE.fullmatch(os.path.basename(path))
    plat = _engine_platform()
    try:
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        files = [m["host"], m["kernel"]] if plat["kernel"] else [m["host"]]
        ok = (name is not None and m["set"] == name.group(1) and type(m["cuda"]) is int
              and m["cuda"] == int(name.group(2))
              and _cs._ENGINE_VERSION_RE.fullmatch(m["version"]) is not None
              and m["host"] == plat["hosts"].get(m["cuda"])
              and (_kernel_regex().fullmatch(m["kernel"]) is not None
                   and m["kernel"].lower() == _kernel_filename(m["cuda"]).lower()
                   if plat["kernel"] else m["kernel"] is None)
              and all(type(s) is int and s in _cs._CONSUMER_SMS for s in m["sms"])
              and sorted(m["sha256"]) == sorted(files)
              and all(_qf_pe_verify._ENGINE_SHA256_RE.fullmatch(h) for h in m["sha256"].values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return m if ok else None


def _markers():
    d = _engine_bin_dir()
    try:
        names = sorted(n for n in os.listdir(d) if _ENGINE_MARKER_RE.fullmatch(n))
    except OSError:
        return []
    return [(os.path.join(d, n), m) for n in names for m in (_read_marker(os.path.join(d, n)),) if m]


def _installed_pair(device_id=None, *, cuda_major=None, sm=None):
    dev = _rs._ENGINE_DEVICE if device_id is None else int(device_id)
    major = _normalize_cuda_major(cuda_major) if cuda_major is not None else _torch_cuda_major()
    chosen_sm = _normalize_sm(sm) if sm is not None else _gpu_sm(dev)
    mine = [(p, m) for p, m in _markers() if m["cuda"] == major and chosen_sm in m["sms"]]
    return max(mine, key=lambda pm: _cs._version_key(pm[1]["version"])) if mine else (None, None)


def _claim(bin_dir, marker, sms, chosen=None):
    major = int(_ENGINE_MARKER_RE.fullmatch(os.path.basename(marker)).group(2))
    want = sorted(set(sms))
    for p, m in _markers():
        if m["cuda"] != major or p == marker:
            continue
        left = [s for s in m["sms"] if s not in sms]
        if left == m["sms"]:
            continue
        if left:
            _engine_write_file(p, json.dumps(dict(m, sms=left)).encode("utf-8"))
        else:
            os.remove(p)
            shutil.rmtree(os.path.join(bin_dir, _pair_dir(m)), ignore_errors=True)
    if chosen is None:
        chosen = _read_marker(marker)
        if chosen is None or sorted(chosen["sms"]) == want:
            return
        chosen = dict(chosen, sms=want)
    _engine_write_file(marker, json.dumps(chosen).encode("utf-8"))


def _immutable_release_dir_for_marker(bin_dir, m):
    """Return validated immutable release dir from active.json if it matches marker m, else None."""
    if not isinstance(m, dict):
        return None
    host_name = m.get("host")
    host_names = (host_name,) if isinstance(host_name, str) and host_name else ()
    read_pid = _qf_pe_verify.pe_pair_id if _cs._BIN_SUBDIR == "windows" else _qf_pe_verify._elf_pair_id
    try:
        active_res = _qf_atomic_store.validate_active_json_release(
            bin_dir,
            host_filenames=host_names,
            read_pair_id_fn=read_pid,
        )
    except RuntimeError:
        return None
    if active_res is None:
        return None
    rel_dir_path, active_doc = active_res
    if (
        str(active_doc.get("version") or "") == str(m.get("version") or "")
        and str(active_doc.get("gpu_set") or "") == str(m.get("set") or "")
        and active_doc.get("cuda_major") == m.get("cuda")
    ):
        return str(rel_dir_path)
    return None


def _installed_pair_dir_for_marker(bin_dir, m):
    imm_dir = _immutable_release_dir_for_marker(bin_dir, m)
    if imm_dir is not None:
        return imm_dir
    return os.path.join(bin_dir, _pair_dir(m))


def _marker_of(so_path):
    here = os.path.realpath(os.path.dirname(so_path))
    bin_dir = _engine_bin_dir()
    for p, m in _markers():
        if os.path.realpath(os.path.join(bin_dir, _pair_dir(m))) == here:
            return (p, m)
        imm_dir = _immutable_release_dir_for_marker(bin_dir, m)
        if imm_dir is not None and os.path.realpath(imm_dir) == here:
            return (p, m)
    return (None, None)


def _pair_intact(m):
    bin_dir = _engine_bin_dir()
    if (
        _qf_atomic_store.is_link_or_reparse(os.path.dirname(os.path.abspath(bin_dir)))
        or _qf_atomic_store.is_link_or_reparse(bin_dir)
    ):
        return False
    pair = _installed_pair_dir_for_marker(bin_dir, m)
    if _qf_atomic_store.is_link_or_reparse(pair):
        return False
    try:
        for n, h in m["sha256"].items():
            fp = os.path.join(pair, n)
            if _qf_atomic_store.is_link_or_reparse(fp):
                return False
            if _sha256_of(fp) != h:
                return False
        return True
    except OSError:
        return False


def _manifest_key(gpu_set, name, major=None, hashes=None):
    plat = _engine_platform()
    if plat["kernel"] and name in plat["hosts"].values():
        return name
    return f"{gpu_set}/{name}"


def _resolve_kernel_for_set(version, gpu_set, sm, major, hashes):
    """Select the exact consumer per-SM kernel plugin from verify.json without reading host imports."""
    cand = _kernel_filename(major)
    if _cs._BIN_SUBDIR == "windows":
        prefix = f"{gpu_set}/"
        found = [k[len(prefix):] for k in hashes
                 if k.startswith(prefix) and k[len(prefix):].lower() == cand.lower()]
        if len(found) == 1:
            return found[0]
    elif _manifest_key(gpu_set, cand) in hashes:
        return cand
    raise RuntimeError(
        f"the {version} manifest has no per-SM CUDA kernel plugin for {gpu_set} (SM {sm}, CUDA {major})")


def _engine_sets(version, hashes, *, base_url=None):
    if "sets.json" not in hashes:
        raise RuntimeError(f"the {version} release publishes no sets.json, so its GPU classes are unknown; no engine "
                           f"was installed")
    eff_base = base_url or _ENGINE_BASE_URL
    raw = _engine_http_get(f"{eff_base}/{version}/{_cs._BIN_SUBDIR}/sets.json")
    import hashlib
    if hashlib.sha256(raw).hexdigest() != hashes["sets.json"]:
        raise RuntimeError(f"the {version} sets.json does not match its published SHA-256")
    doc = json.loads(raw)
    schema = doc.get("schema") if isinstance(doc, dict) else None
    if not (type(schema) is int and schema == _ENGINE_SETS_SCHEMA):
        raise RuntimeError(f"the {version} sets.json has schema {schema!r}, and this plugin reads schema "
                           f"{_ENGINE_SETS_SCHEMA} (one kernel plugin per consumer SM); no engine was installed")
    sets = doc.get("sets")
    if not (isinstance(sets, dict) and sets and all(
            isinstance(k, str) and _ENGINE_SET_RE.fullmatch(k) and isinstance(v, list) and v
            and all(type(s) is int for s in v) for k, v in sets.items())):
        raise RuntimeError(f"the {version} sets.json is not a GPU-class map this plugin understands")
    consumer = {k: [s for s in v if s in _cs._CONSUMER_SMS] for k, v in sets.items()}
    consumer = {k: v for k, v in consumer.items() if v}
    if not consumer:
        raise RuntimeError(f"the {version} sets.json publishes no consumer GPU architectures")
    return consumer


def _install_addons(pair, version, info_entry, gpu_set, major, hashes, *, base_url=None):
    eff_base = base_url or _ENGINE_BASE_URL
    names = info_entry.get("addons-12" if major == 12 else "addons")
    plat = _engine_platform()
    reserved = set(plat["hosts"].values()) if plat else set()
    kpat = _kernel_regex()
    for name in names if isinstance(names, list) else ():
        if not (isinstance(name, str) and _ENGINE_ADDON_RE.fullmatch(name)) or name in reserved or kpat.fullmatch(name):
            continue
        key = _manifest_key(gpu_set, name)
        want = hashes.get(key)
        dest = os.path.join(pair, name)
        if want is None:
            continue
        part = _make_part_path(pair, name)
        try:
            _assert_contained(pair, dest)
            if not os.path.islink(dest) and os.path.isfile(dest) and _sha256_of(dest) == want:
                _harden_posix_mode(dest, 0o755)
                continue
            if _engine_fetch_to(f"{eff_base}/{version}/{_cs._BIN_SUBDIR}/{key}", part,
                                f"engine {version}: {name}") != want:
                raise RuntimeError(f"{key} does not match its published SHA-256")
            _harden_posix_mode(part, 0o755)
            os.replace(part, dest)
        except Exception as e:  # noqa: BLE001
            for leftover in (part, dest):
                try:
                    os.remove(leftover)
                except OSError:
                    pass
            _cb.say(f"[qf_native] engine add-on {name} was not installed ({type(e).__name__}: {e})", flush=True)


def _engine_write_file(path, data):
    parent = os.path.dirname(os.path.abspath(path))
    _assert_contained(parent, path)
    tmp = _make_part_path(parent, os.path.basename(path))
    fd = os.open(tmp, _atomic_open_flags(), 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = None
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if os.name == "posix":
                try:
                    os.fchmod(f.fileno(), 0o644)
                except OSError:
                    pass
        _qf_atomic_store.atomic_replace_with_retry(tmp, path, replace_fn=os.replace)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _read_plugin_version(bin_dir):
    try:
        with open(os.path.join(bin_dir, _cs._ENGINE_PLUGIN_VERSION_FILE), encoding="utf-8") as f:
            plugin_version = str(json.load(f)["comfy"])
    except (OSError, ValueError, KeyError) as e:
        raise RuntimeError(f"cannot read this plugin's version from bin/{_cs._BIN_SUBDIR}/{_cs._ENGINE_PLUGIN_VERSION_FILE}: {e}")
    if not _cs._ENGINE_VERSION_RE.fullmatch(plugin_version):
        raise RuntimeError(f"malformed plugin version {plugin_version!r}")
    return plugin_version


def _select_release_version(versions, plugin_version, major, requested_version=None):
    if requested_version is not None:
        if not isinstance(versions, dict):
            raise _cs.EngineNotInstallable(f"release index is missing version {requested_version!r}")
        entry = versions.get(requested_version)
        if not (isinstance(entry, dict) and entry.get("kernel_so")):
            raise _cs.EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version!r} is not published for this platform"
            )
        suffix = "-12" if major == 12 else ""
        req = entry.get("comfy" + suffix, entry.get("comfy"))
        if not (isinstance(req, str) and _cs._ENGINE_VERSION_RE.fullmatch(req)):
            raise _cs.EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version!r} has malformed plugin requirement"
            )
        if _cs._version_key(req) > _cs._version_key(plugin_version):
            raise _cs.EngineNotInstallable(
                f"requested QuantFunc engine version {requested_version} requires plugin >= {req} "
                f"(installed plugin: {plugin_version})"
            )
        return requested_version
    version = _engine_pick_version(versions, plugin_version, major)
    if version is None:
        raise _cs.EngineNotInstallable(
            f"no published engine with the per-architecture layout is compatible with this plugin "
            f"({plugin_version}, CUDA {major})")
    return version


def _is_transport_error(exc):
    return isinstance(
        exc,
        (OSError, TimeoutError, http.client.HTTPException, urllib.error.URLError, urllib.error.HTTPError),
    )


def _load_bundled_manifest_info():
    """Load bundled configs/engine_manifest.json returning (doc_or_None, is_finalized, bundled_ver_or_None)."""
    mpath = os.path.join(_qf_fac.PLUGIN_ROOT, _cs._ENGINE_MANIFEST_REL_PATH)
    if not os.path.isfile(mpath):
        return None, False, None
    try:
        doc = load_engine_manifest(mpath)
    except Exception:  # noqa: BLE001
        return None, False, None
    ver_raw = doc.get("engine_version")
    bundled_ver = ver_raw if isinstance(ver_raw, str) and _cs._ENGINE_VERSION_RE.fullmatch(ver_raw) else None
    status = str(doc.get("status") or "").strip()
    is_finalized = status in ("RELEASED", "ACTIVE")
    if is_finalized:
        try:
            validate_engine_manifest(doc, require_hashes=True)
        except ValueError:
            is_finalized = False
    return doc, is_finalized, bundled_ver


def _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version):
    """Refuse implicit downgrade from an intact newer installed engine to an older bundled manifest."""
    if (
        requested_version is None
        and bundled_ver is not None
        and installed_ver is not None
        and _cs._version_key(bundled_ver) < _cs._version_key(installed_ver)
    ):
        raise RuntimeError(
            f"refusing engine downgrade: bundled manifest {bundled_ver} is older than installed engine "
            f"{installed_ver} (--force does not exempt downgrade protection); "
            f"pass '--version {bundled_ver}' explicitly to roll back"
        )


def _resolve_effective_manifest(
    *,
    manifest=None,
    requested_version=None,
    installed_ver=None,
    source="auto",
    mirror="global",
    base_url=None,
    allow_private_mirror=False,
):
    """Unified 4-state release manifest resolver (explicit / air-gap offline / remote signed / bundled / legacy)."""
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    env_allow = os.environ.get(_cs._ENV_ALLOW_PRIVATE_MIRROR, "").strip().lower() in _TRUTHY_ENV
    eff_priv = bool(allow_private_mirror or env_allow)
    raw_base = base_url if base_url is not None else os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip() or None
    custom_base = validate_https_url(raw_base, allow_private_mirror=eff_priv).rstrip("/") if raw_base is not None else None
    offline_mode = os.environ.get(_cs._ENV_OFFLINE_MANIFEST, "").strip().lower() in _TRUTHY_ENV

    # Bypass #2: explicit manifest argument (zero remote envelope requests).
    if manifest is not None:
        doc = load_engine_manifest(manifest) if isinstance(manifest, (str, os.PathLike)) else manifest
        validate_engine_manifest(doc, require_hashes=True)
        return doc, "explicit", custom_base

    bundled_doc, bundled_finalized, bundled_ver = _load_bundled_manifest_info()

    # Bypass #4: QF_ENGINE_OFFLINE_MANIFEST=1 -> strict zero-network air-gap (never falls back to version.json).
    if offline_mode:
        if not bundled_finalized or bundled_doc is None:
            raise RuntimeError(
                f"{_cs._ENV_OFFLINE_MANIFEST} is enabled, but no finalized local engine_manifest.json is available "
                "(zero network access permitted)"
            )
        if requested_version is not None and bundled_ver != requested_version:
            raise RuntimeError(
                f"{_cs._ENV_OFFLINE_MANIFEST} is enabled, but bundled manifest version {bundled_ver!r} does not match "
                f"requested --version {requested_version!r} (zero network access permitted)"
            )
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
        return bundled_doc, "bundled", custom_base

    # Explicit --version matching finalized local bundled manifest (official R2 path, zero remote envelope fetch).
    if custom_base is None and requested_version is not None and bundled_finalized and bundled_ver == requested_version:
        return bundled_doc, "bundled", None

    # Bypass #3: test global base URL hook (_ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]).
    if custom_base is None and _ENGINE_BASE_URL != _ENGINE_SOURCES["r2"]:
        if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
            return bundled_doc, "bundled", None
        if norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' requires an active release manifest with sources.cn_base enabled; "
                "use '--source auto' or '--source r2'."
            )
        return None, "legacy_fallback", None

    # Bypass #5: pinned verification pubkeys not yet populated (pre-Stage-1).
    active_pubkeys = _qf_pe_verify._active_manifest_verify_pubkeys()
    if not active_pubkeys:
        if custom_base is not None:
            return None, "legacy_fallback", custom_base
        if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
            _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
            return bundled_doc, "bundled", None
        if norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
                "use '--source auto' or '--source r2'."
            )
        return None, "legacy_fallback", None

    # State 3 / State 4a: fetch and verify single-file signed manifest envelope.
    probe_base = custom_base if custom_base is not None else _ENGINE_SOURCES["r2"].rstrip("/")
    probe_priv = eff_priv if custom_base is not None else False
    env_name = (
        f"{requested_version}/{_ENGINE_VERSIONED_MANIFEST_NAME}"
        if requested_version is not None
        else _ENGINE_LATEST_MANIFEST_NAME
    )
    env_url = f"{probe_base}/{env_name}"
    raw_env = None
    fetch_is_404 = False
    try:
        with _private_mirror_scope(probe_priv):
            raw_env = _engine_http_get_limited(env_url, _qf_pe_verify._REMOTE_MANIFEST_ENVELOPE_MAX_BYTES)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            fetch_is_404 = True
    except Exception as exc:  # noqa: BLE001
        if _is_transport_error(exc):
            if "404" in str(exc):
                fetch_is_404 = True
        else:
            raise

    if raw_env is not None:
        doc = verify_signed_manifest_envelope(raw_env, pubkeys=active_pubkeys)
        remote_ver = str(doc["engine_version"])
        if requested_version is not None:
            if remote_ver != requested_version:
                raise RuntimeError(
                    f"signed manifest version mismatch (substitution rejected): requested {requested_version!r}, "
                    f"but envelope contains {remote_ver!r}"
                )
        else:
            if bundled_ver is not None and _cs._version_key(remote_ver) < _cs._version_key(bundled_ver):
                raise RuntimeError(
                    f"refusing engine downgrade: remote signed manifest {remote_ver} is older than bundled floor "
                    f"{bundled_ver}; pass '--version {remote_ver}' explicitly to install an older release"
                )
            if installed_ver is not None and _cs._version_key(remote_ver) < _cs._version_key(installed_ver):
                raise RuntimeError(
                    f"refusing engine downgrade: remote signed manifest {remote_ver} is older than installed engine "
                    f"{installed_ver} (--force does not exempt downgrade protection); "
                    f"pass '--version {remote_ver}' explicitly to roll back"
                )
        if custom_base is not None:
            msrc = "remote:custom"
        else:
            cn_raw = (doc.get("sources") or {}).get("cn_base")
            cn_enabled = isinstance(cn_raw, str) and bool(cn_raw.strip())
            if (norm_source == "cn" and cn_enabled) or (norm_source == "auto" and norm_mirror == "cn" and cn_enabled):
                msrc = "remote:cn"
            else:
                msrc = "remote:r2"
        return doc, msrc, custom_base

    # Remote envelope unreachable or 404 -> State 2 (bundled) / State 1 (legacy) / EngineNotInstallable.
    if requested_version is not None and fetch_is_404:
        if custom_base is not None:
            return None, "legacy_fallback", custom_base
        if not bundled_finalized:
            if norm_source == "cn":
                raise ValueError(
                    "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
                    "use '--source auto' or '--source r2'."
                )
            return None, "legacy_fallback", None
        raise _cs.EngineNotInstallable(
            f"requested QuantFunc engine version {requested_version!r} was not found at {_ENGINE_R2_BASE} (404)"
        )

    if custom_base is not None:
        return None, "legacy_fallback", custom_base

    if bundled_finalized and (requested_version is None or bundled_ver == requested_version):
        _assert_no_bundled_downgrade(bundled_ver, installed_ver, requested_version)
        return bundled_doc, "bundled", None

    if norm_source == "cn":
        raise ValueError(
            "Engine source 'cn' requires an active signed release manifest with sources.cn_base enabled; "
            "use '--source auto' or '--source r2'."
        )
    return None, "legacy_fallback", None


def _check_manifest_update_dict(
    eff_manifest,
    *,
    manifest_source,
    plat,
    major,
    chosen_sm,
    plugin_version,
    installed_marker,
    installed_ver,
    installed_intact,
    source,
    norm_mirror,
    base_url,
    allow_private_mirror,
):
    """Build structured check_engine_update() dict from a validated manifest (handles State 2, 3, 4b)."""
    validate_engine_manifest(eff_manifest, require_hashes=True)
    target_ver = str(eff_manifest["engine_version"])
    rel_notes = eff_manifest.get("release_notes_url")
    sets = {k: [s for s in v if s in _cs._CONSUMER_SMS] for k, v in (eff_manifest.get("sets") or {}).items()}
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)

    # Validate --source cn before returning even on incompatible versions when no custom base_url overrides source.
    norm_source = _validate_engine_source(source)
    raw_base = base_url if base_url is not None else os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is None and norm_source == "cn":
        cn_raw = (eff_manifest.get("sources") or {}).get("cn_base")
        if not isinstance(cn_raw, str) or not cn_raw.strip():
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )

    min_comfy = str(eff_manifest.get("min_comfy_version") or "").strip()
    if _cs._ENGINE_VERSION_RE.fullmatch(min_comfy) and _cs._version_key(plugin_version) < _cs._version_key(min_comfy):
        src_label = "custom" if raw_base is not None else (
            "cn" if (norm_source == "cn" or (norm_source == "auto" and norm_mirror == "cn" and bool((eff_manifest.get("sources") or {}).get("cn_base")))) else "r2"
        )
        return {
            "status": "plugin_update_required",
            "installed_version": installed_ver,
            "latest_version": target_ver,
            "update_available": False,
            "required_plugin_version": min_comfy,
            "release_notes_url": rel_notes,
            "manifest_source": manifest_source,
            "gpu_set": gpu_set,
            "cuda_major": major,
            "sm": chosen_sm,
            "source": src_label,
            "mirror": norm_mirror,
            "plugin_version": plugin_version,
            "detail": (
                f"Engine {target_ver} requires ComfyUI-QuantFunc >= {min_comfy} "
                f"(installed {plugin_version}); run 'python update.py' to upgrade the plugin first."
            ),
        }

    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise _cs.EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"the {target_ver} release has kernels for SM {published}"
        )
    plan = resolve_manifest_download_plan(
        eff_manifest,
        plat_key=plat["key"],
        major=major,
        gpu_set=gpu_set,
        source=norm_source,
        mirror=norm_mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    src_name = plan["host"]["urls"][0][0] if plan["host"]["urls"] else norm_source
    want_hashes = {plan["host"]["filename"]: plan["host"]["sha256"], plan["kernel"]["filename"]: plan["kernel"]["sha256"]}
    hash_drift = bool(isinstance(installed_marker, dict) and installed_marker.get("sha256") != want_hashes)
    if installed_ver is None or not installed_intact:
        update_avail, status = True, "update_available"
        detail = (
            f"Engine {target_ver} available for {gpu_set} (CUDA {major}); "
            f"{'installed build is corrupted' if installed_ver else 'no engine currently installed'}; "
            f"run 'python update.py --engine-only'"
        )
    elif _cs._version_key(installed_ver) != _cs._version_key(target_ver) or hash_drift:
        update_avail, status = True, "update_available"
        detail = (
            f"Update available: {installed_ver} -> {target_ver} ({gpu_set}, CUDA {major}); "
            f"run 'python update.py --engine-only'"
        )
    else:
        update_avail, status = False, "up_to_date"
        detail = f"Engine {installed_ver} is up to date ({gpu_set}, CUDA {major})"
    return {
        "status": status,
        "installed_version": installed_ver,
        "latest_version": target_ver,
        "update_available": update_avail,
        "release_notes_url": rel_notes,
        "manifest_source": manifest_source,
        "gpu_set": gpu_set,
        "cuda_major": major,
        "sm": chosen_sm,
        "source": src_name,
        "mirror": norm_mirror,
        "plugin_version": plugin_version,
        "detail": detail,
    }


def check_engine_update(
    device_idx=None,
    *,
    version=None,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
    manifest=None,
):
    """Read-only check comparing installed engine version against published metadata (zero disk writes)."""
    norm_cuda, norm_sm, norm_ver, sources = _validate_install_args(
        device_idx=device_idx,
        cuda_major=cuda_major,
        sm=sm,
        version=version,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    why = _engine_local_choice()
    if why:
        return {
            "status": "local",
            "installed_version": None,
            "latest_version": None,
            "update_available": False,
            "gpu_set": None,
            "cuda_major": norm_cuda,
            "detail": why,
        }
    plat = _engine_platform()
    if plat is None:
        raise _cs.EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_cs._BIN_SUBDIR}/")
    if platform.machine() not in plat["arches"]:
        raise _cs.EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, and this "
            f"machine is {platform.machine() or 'unknown'}")
    bin_dir = _engine_bin_dir()
    _refuse_symlink_bin_tree(bin_dir)
    dev = _rs._ENGINE_DEVICE if device_idx is None else int(device_idx)
    major, chosen_sm = engine_choice(dev, cuda_major=norm_cuda, sm=norm_sm)
    plugin_version = _read_plugin_version(bin_dir)
    _, installed_marker = _installed_pair(dev, cuda_major=major, sm=chosen_sm)
    if isinstance(installed_marker, dict):
        _refuse_symlink_dir(os.path.join(bin_dir, _pair_dir(installed_marker)), "engine pair")
        _refuse_symlink_dir(_installed_pair_dir_for_marker(bin_dir, installed_marker), "engine pair")
    installed_ver = installed_marker["version"] if isinstance(installed_marker, dict) else None
    installed_intact = bool(installed_marker and _pair_intact(installed_marker))

    eff_manifest, manifest_source, eff_custom_base = _resolve_effective_manifest(
        manifest=manifest,
        requested_version=norm_ver,
        installed_ver=installed_ver if installed_intact else None,
        source=norm_source,
        mirror=norm_mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    if eff_manifest is not None:
        return _check_manifest_update_dict(
            eff_manifest,
            manifest_source=manifest_source,
            plat=plat,
            major=major,
            chosen_sm=chosen_sm,
            plugin_version=plugin_version,
            installed_marker=installed_marker,
            installed_ver=installed_ver,
            installed_intact=installed_intact,
            source=norm_source,
            norm_mirror=norm_mirror,
            base_url=eff_custom_base,
            allow_private_mirror=allow_private_mirror,
        )

    if eff_custom_base is None and norm_source == "cn":
        raise ValueError(
            "Engine source 'cn' is not enabled without an active release manifest providing sources.cn_base; "
            "use '--source auto' or '--source r2'."
        )

    last_transport = None
    for idx, (src_name, src_url, use_private) in enumerate(sources):
        try:
            with _private_mirror_scope(use_private):
                versions = json.loads(_engine_http_get(f"{src_url}/version.json")).get(plat["key"])
                target_ver = _select_release_version(versions, plugin_version, major, requested_version=norm_ver)
                ver_manifest = json.loads(_engine_http_get(f"{src_url}/{target_ver}/verify.json"))
                if not (isinstance(ver_manifest, dict) and isinstance(ver_manifest.get("schema"), int)
                        and 1 <= ver_manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX
                        and isinstance(ver_manifest.get(plat["key"]), dict)):
                    raise RuntimeError(f"the {target_ver} verify.json is not a manifest this plugin understands")
                hashes = ver_manifest[plat["key"]]
                sets = _engine_sets(target_ver, hashes, base_url=src_url)
        except Exception as exc:  # noqa: BLE001
            if eff_custom_base is not None and _is_transport_error(exc):
                is_404 = (isinstance(exc, urllib.error.HTTPError) and exc.code == 404) or ("404" in str(exc))
                if is_404:
                    b_doc, b_fin, b_ver = _load_bundled_manifest_info()
                    if b_fin and b_doc is not None and (norm_ver is None or b_ver == norm_ver):
                        _assert_no_bundled_downgrade(
                            b_ver, installed_ver if installed_intact else None, norm_ver
                        )
                        return _check_manifest_update_dict(
                            b_doc,
                            manifest_source="bundled",
                            plat=plat,
                            major=major,
                            chosen_sm=chosen_sm,
                            plugin_version=plugin_version,
                            installed_marker=installed_marker,
                            installed_ver=installed_ver,
                            installed_intact=installed_intact,
                            source=norm_source,
                            norm_mirror=norm_mirror,
                            base_url=eff_custom_base,
                            allow_private_mirror=allow_private_mirror,
                        )
            if _is_transport_error(exc) and idx + 1 < len(sources):
                last_transport = exc
                continue
            raise
        gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
        if gpu_set is None:
            published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
            raise _cs.EngineNotInstallable(
                f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
                f"the {target_ver} release has kernels for SM {published}")
        if installed_ver is None or not installed_intact:
            update_avail = True
            status = "update_available"
            detail = (
                f"Engine {target_ver} available for {gpu_set} (CUDA {major}); "
                f"{'installed build is corrupted' if installed_ver else 'no engine currently installed'}"
            )
        elif _cs._version_key(installed_ver) != _cs._version_key(target_ver):
            update_avail = True
            status = "update_available"
            detail = f"Update available: {installed_ver} -> {target_ver} ({gpu_set}, CUDA {major})"
        else:
            update_avail = False
            status = "up_to_date"
            detail = f"Engine {installed_ver} is up to date ({gpu_set}, CUDA {major})"
        return {
            "status": status,
            "installed_version": installed_ver,
            "latest_version": target_ver,
            "update_available": update_avail,
            "manifest_source": "legacy_fallback",
            "gpu_set": gpu_set,
            "cuda_major": major,
            "sm": chosen_sm,
            "source": src_name,
            "mirror": norm_mirror,
            "plugin_version": plugin_version,
            "detail": detail,
        }
    if last_transport is not None:
        raise last_transport
    raise RuntimeError("no engine sources configured")


def _active_static_manifest(manifest, *, requested_version=None, base_url=None):
    """Return a static manifest dict when explicitly provided or finalized on disk."""
    if manifest is not None:
        return load_engine_manifest(manifest) if isinstance(manifest, (str, os.PathLike)) else manifest
    if base_url is not None or os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip():
        return None
    mpath = os.path.join(_qf_fac.PLUGIN_ROOT, _cs._ENGINE_MANIFEST_REL_PATH)
    if not os.path.isfile(mpath):
        return None
    try:
        doc = load_engine_manifest(mpath)
    except Exception:  # noqa: BLE001
        return None
    if str(doc.get("status") or "").strip() == "PENDING_STAGE1_RELEASE":
        return None
    if requested_version is not None and requested_version != doc.get("engine_version"):
        return None
    return doc


def _enforce_windows_authenticode(parts, names, *, force_windows=None, authenticode_policy=None):
    """Verify native Windows Authenticode before atomic replacement (no PowerShell)."""
    required, expected_org = _qf_pe_verify._resolve_windows_authenticode_policy(authenticode_policy)
    if not required:
        return
    is_win = (platform.system() == "Windows") if force_windows is None else bool(force_windows)
    for part_path, name in zip(parts, names):
        auth_ok, auth_msg = _qf_pe_verify.verify_windows_authenticode(part_path, expected_org=expected_org)
        if auth_ok is False or (is_win and auth_ok is not True):
            raise RuntimeError(
                f"QuantFunc refused untrusted Windows binary {name}: {auth_msg}"
            )


def _harden_pair_files(pair_dir, marker, names):
    _harden_posix_mode(pair_dir, 0o755)
    for n in names:
        _harden_posix_mode(os.path.join(pair_dir, n), 0o755)
    _harden_posix_mode(marker, 0o644)


def _verify_downloaded_pair(parts, names, version, has_kernel, *, authenticode_policy=None):
    if has_kernel:
        if _cs._BIN_SUBDIR == "windows":
            host_cuda = _qf_pe_verify._host_forbidden_cuda_pe(parts[0])
            if host_cuda:
                raise RuntimeError(
                    f"the {version} host library unexpectedly imports CUDA ({', '.join(host_cuda)}); "
                    f"PC Engine host must have zero CUDA PE imports"
                )
            _enforce_windows_authenticode(parts, names, authenticode_policy=authenticode_policy)
            wids = [_qf_pe_verify.pe_pair_id(p) for p in parts[:2]]
            if wids[0] is None or wids[0] != wids[1]:
                raise RuntimeError(
                    f"the {version} Windows host and kernel libraries are not one build "
                    f"(pair ids {wids[0]} / {wids[1]}); nothing was installed"
                )
        else:
            host_cuda = _qf_pe_verify._host_forbidden_cuda(parts[0])
            if host_cuda:
                raise RuntimeError(
                    f"the {version} host library unexpectedly links CUDA ({', '.join(host_cuda)}); "
                    f"PC Engine host must have zero CUDA DT_NEEDED imports"
                )
            ids = [_qf_pe_verify._elf_pair_id(p) for p in parts]
            if ids[0] is None or ids[0] != ids[1]:
                raise RuntimeError(
                    f"the {version} host and kernel libraries are not one build (pair ids {ids[0]} / "
                    f"{ids[1]}); nothing was installed"
                )
    elif _cs._BIN_SUBDIR == "windows":
        _enforce_windows_authenticode(parts, names, authenticode_policy=authenticode_policy)


def _commit_installed_pair(
    bin_dir,
    pair,
    marker,
    version,
    gpu_set,
    major,
    sms,
    chosen_meta,
    order,
    part_map,
    parts,
    *,
    have=None,
    known_bad=None,
    after_swap=None,
):
    host_name = chosen_meta.get("host") if isinstance(chosen_meta, dict) else None
    win_imm_pid = (
        _qf_pe_verify.pe_pair_id(part_map[host_name])
        if (
            _cs._BIN_SUBDIR == "windows"
            and host_name
            and host_name in part_map
            and _qf_pe_verify._is_valid_pe_header(part_map[host_name])
        )
        else None
    )
    if win_imm_pid:
        try:
            imm_files = {n: part_map[n] for n in order if n in part_map}
            target_dir, _rel_dir = _qf_atomic_store.stage_and_commit_immutable_release(
                bin_dir,
                version=version,
                gpu_set=gpu_set,
                cuda_major=major,
                pair_id=win_imm_pid,
                file_map=imm_files,
                sha256_map=chosen_meta.get("sha256") if isinstance(chosen_meta, dict) else None,
                replace_fn=os.replace,
            )
            if after_swap is not None:
                try:
                    after_swap(str(target_dir))
                except TypeError:
                    after_swap()
            _claim(bin_dir, marker, sms, chosen=chosen_meta)
            _harden_posix_mode(marker, 0o644)
        finally:
            for p in parts:
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                if os.path.isdir(pair) and not _qf_atomic_store.is_link_or_reparse(pair) and not os.listdir(pair):
                    os.rmdir(pair)
            except OSError:
                pass
        return
    backups, stales, replaced = {}, {}, []
    rollback_failed = False
    try:
        for n in order:
            dst = os.path.join(pair, n)
            _assert_contained(pair, dst)
            if os.path.exists(dst):
                bak = os.path.join(pair, f".{n}.bak-{os.getpid()}-{secrets.token_hex(8)}")
                shutil.copy2(dst, bak)
                _harden_posix_mode(bak, 0o755)
                backups[n] = bak
        for n in order:
            part_path = part_map[n]
            dst = os.path.join(pair, n)
            _assert_contained(pair, dst)
            _harden_posix_mode(part_path, 0o755)
            try:
                os.replace(part_path, dst)
                replaced.append(n)
            except PermissionError:
                if _cs._BIN_SUBDIR != "windows" or not os.path.exists(dst):
                    raise
                stale = os.path.join(pair, f".{n}.stale-{os.getpid()}-{secrets.token_hex(4)}")
                os.rename(dst, stale)
                stales[n] = stale
                replaced.append(n)
                os.replace(part_path, dst)
        if after_swap is not None:
            after_swap()
        _claim(bin_dir, marker, sms, chosen=chosen_meta)
        _harden_posix_mode(marker, 0o644)
        host_committed = os.path.join(pair, host_name) if host_name else None
        if (
            _cs._BIN_SUBDIR != "windows"
            and host_committed
            and os.path.isfile(host_committed)
            and os.path.isfile(os.path.join(bin_dir, _qf_atomic_store.ACTIVE_JSON_NAME))
        ):
            imm_pid = _qf_pe_verify._elf_pair_id(host_committed)
            if imm_pid:
                imm_files = {
                    n: os.path.join(pair, n)
                    for n in order
                    if os.path.isfile(os.path.join(pair, n))
                }
                _qf_atomic_store.stage_and_commit_immutable_release(
                    bin_dir,
                    version=version,
                    gpu_set=gpu_set,
                    cuda_major=major,
                    pair_id=imm_pid,
                    file_map=imm_files,
                    sha256_map=chosen_meta.get("sha256") if isinstance(chosen_meta, dict) else None,
                    replace_fn=os.replace,
                )
    except Exception as e:
        for n in reversed(replaced):
            dst = os.path.join(pair, n)
            bak = backups.get(n)
            stale = stales.get(n)
            try:
                if stale is not None and os.path.exists(stale):
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.rename(stale, dst)
                    stales.pop(n, None)
                elif bak is not None and os.path.exists(bak):
                    os.replace(bak, dst)
                    _harden_posix_mode(dst, 0o755)
                elif os.path.exists(dst):
                    os.remove(dst)
            except OSError:
                rollback_failed = True
        if rollback_failed:
            try:
                os.remove(marker)
            except OSError:
                pass
            raise RuntimeError(
                f"the installed engine {version} update failed ({type(e).__name__}: {e}) and "
                f"rollback failed; stale marker removed so mismatched libraries will not load"
            ) from e
        if isinstance(e, PermissionError):
            raise PermissionError(
                f"engine files are locked by another process ({e}); "
                f"Close ComfyUI completely and re-run: python update.py --engine-only"
            ) from e
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    finally:
        for p in parts + list(backups.values()) + list(stales.values()):
            try:
                os.remove(p)
            except OSError:
                pass
    keep = {_pair_dir(chosen_meta), have and _pair_dir(have)}
    for d in os.listdir(bin_dir):
        p = _cs._ENGINE_PAIR_RE.fullmatch(d)
        if p and p.group(2) == gpu_set and int(p.group(3)) == major and d not in keep:
            shutil.rmtree(os.path.join(bin_dir, d), ignore_errors=True)


def _install_pair_from_manifest(
    bin_dir,
    device_idx,
    manifest,
    *,
    force=False,
    source="auto",
    mirror="global",
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
):
    """Install the per-SM host + kernel pair from a validated static engine_manifest.json."""
    _engine_status("checking")
    plat = _engine_platform()
    major, chosen_sm = engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    plugin_version = _read_plugin_version(bin_dir)
    validate_engine_manifest(manifest, require_hashes=True)
    norm_source = _validate_engine_source(source)
    raw_base = base_url if base_url is not None else os.environ.get(_cs._ENV_ENGINE_BASE_URL, "").strip() or None
    if raw_base is None and norm_source == "cn":
        cn_raw = (manifest.get("sources") or {}).get("cn_base")
        if not isinstance(cn_raw, str) or not cn_raw.strip():
            raise ValueError(
                "Engine source 'cn' is not currently enabled in this release manifest (sources.cn_base is null); "
                "use '--source auto' or '--source r2'."
            )
    min_comfy = str(manifest.get("min_comfy_version") or "").strip()
    if _cs._ENGINE_VERSION_RE.fullmatch(min_comfy) and _cs._version_key(plugin_version) < _cs._version_key(min_comfy):
        rel_notes = manifest.get("release_notes_url")
        notes_hint = f" Release notes: {rel_notes}" if isinstance(rel_notes, str) and rel_notes else ""
        raise _cs.EngineNotInstallable(
            f"QuantFunc engine {manifest['engine_version']} requires plugin >= {min_comfy} "
            f"(installed {plugin_version}); run 'python update.py' to upgrade the plugin first.{notes_hint}"
        )
    sets = {k: [s for s in v if s in _cs._CONSUMER_SMS] for k, v in (manifest.get("sets") or {}).items()}
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise _cs.EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"manifest has kernels for SM {published}; no engine was installed"
        )
    plan = resolve_manifest_download_plan(
        manifest,
        plat_key=plat["key"],
        major=major,
        gpu_set=gpu_set,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    version = plan["version"]
    host = plan["host"]["filename"]
    kernel = plan["kernel"]["filename"]
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    known_bad = None
    want_hashes = {host: plan["host"]["sha256"], kernel: plan["kernel"]["sha256"]}
    if have and have["version"] == version and not force:
        if have.get("sha256") == want_hashes:
            pair_have = _installed_pair_dir_for_marker(bin_dir, have)
            _refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have):
                _harden_pair_files(pair_have, marker, have["sha256"])
                _claim(bin_dir, marker, sets[gpu_set])
                _cleanup_stale(pair_have)
                _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
                return have
        known_bad, have = version, None

    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    order = [kernel, host]
    spec_map = {host: plan["host"], kernel: plan["kernel"]}
    got, parts, part_map = {}, [], {}
    m = {"version": version, "set": gpu_set, "cuda": major, "sms": sets[gpu_set],
         "host": host, "kernel": kernel, "sha256": got}
    try:
        for name in (host, kernel):
            entry = spec_map[name]
            part_path = _make_part_path(pair, name)
            parts.append(part_path)
            part_map[name] = part_path
            urls = entry["urls"]
            digest = None
            last_exc = None
            for idx, (_sname, url, use_priv) in enumerate(urls):
                try:
                    with _private_mirror_scope(use_priv):
                        digest = _engine_fetch_to(
                            url,
                            part_path,
                            f"engine {version}: {name}",
                            expected_size=entry.get("size_bytes"),
                        )
                    if digest != entry["sha256"]:
                        try:
                            os.remove(part_path)
                        except OSError:
                            pass
                        raise RuntimeError(f"{name} does not match its manifest SHA-256 (download corrupt or tampered)")
                    break
                except Exception as exc:  # noqa: BLE001
                    if _is_transport_error(exc) and not isinstance(exc, PermissionError) and idx + 1 < len(urls):
                        last_exc = exc
                        continue
                    raise
            if digest is None and last_exc is not None:
                raise last_exc
            got[name] = digest
            _harden_posix_mode(part_path, 0o755)
        _verify_downloaded_pair(
            parts,
            [host, kernel],
            version,
            True,
            authenticode_policy=plan.get("windows_authenticode"),
        )
    except Exception as e:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    _commit_installed_pair(
        bin_dir, pair, marker, version, gpu_set, major, sets[gpu_set], m, order, part_map, parts,
        have=have, known_bad=known_bad,
    )
    _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    return m


def install_engine(
    device_idx=None,
    *,
    force=False,
    version=None,
    source="auto",
    mirror=None,
    base_url=None,
    allow_private_mirror=False,
    cuda_major=None,
    sm=None,
    manifest=None,
):
    """Fetch, SHA-256 verify, and atomically install the consumer per-SM engine pair."""
    norm_cuda, norm_sm, norm_ver, sources = _validate_install_args(
        device_idx=device_idx,
        cuda_major=cuda_major,
        sm=sm,
        version=version,
        source=source,
        mirror=mirror,
        base_url=base_url,
        allow_private_mirror=allow_private_mirror,
    )
    norm_source = _validate_engine_source(source)
    norm_mirror = _normalize_mirror(mirror)
    why = _engine_local_choice()
    if why:
        _engine_status("local", why)
        _cb.say(f"[qf_native] QuantFunc engine install skipped: {why}", flush=True)
        return None
    plat = _engine_platform()
    if plat is None:
        if any(os.path.isfile(os.path.join(d, _cs._LIB_BASENAME))
               for d in (_engine_bin_dir(), _qf_fac.PLUGIN_ROOT)):
            _engine_status("local", f"bin/{_cs._BIN_SUBDIR}/{_cs._LIB_BASENAME}")
            return None
        raise _cs.EngineNotInstallable(
            f"QuantFunc engines are published for Linux and Windows only; put the engine library "
            f"in bin/{_cs._BIN_SUBDIR}/")
    if platform.machine() not in plat["arches"]:
        raise _cs.EngineNotInstallable(
            f"QuantFunc engines are published for {'/'.join(plat['arches'])} only, and this "
            f"machine is {platform.machine() or 'unknown'}; no engine was installed")
    bin_dir = _engine_bin_dir()
    _refuse_symlink_bin_tree(bin_dir)
    os.makedirs(bin_dir, exist_ok=True)
    _harden_posix_mode(bin_dir, 0o755)
    dev = _rs._ENGINE_DEVICE if device_idx is None else int(device_idx)
    with _install_lock(os.path.join(bin_dir, _ENGINE_INSTALL_LOCKFILE)):
        major, chosen_sm = engine_choice(dev, cuda_major=norm_cuda, sm=norm_sm)
        _, installed_marker = _installed_pair(dev, cuda_major=major, sm=chosen_sm)
        if isinstance(installed_marker, dict):
            _refuse_symlink_dir(os.path.join(bin_dir, _pair_dir(installed_marker)), "engine pair")
            _refuse_symlink_dir(_installed_pair_dir_for_marker(bin_dir, installed_marker), "engine pair")
        installed_ver = (
            installed_marker["version"]
            if isinstance(installed_marker, dict) and _pair_intact(installed_marker)
            else None
        )
        eff_manifest, _msrc, eff_custom_base = _resolve_effective_manifest(
            manifest=manifest,
            requested_version=norm_ver,
            installed_ver=installed_ver,
            source=norm_source,
            mirror=norm_mirror,
            base_url=base_url,
            allow_private_mirror=allow_private_mirror,
        )
        if eff_manifest is not None:
            return _install_pair_from_manifest(
                bin_dir,
                dev,
                eff_manifest,
                force=bool(force),
                source=norm_source,
                mirror=norm_mirror,
                base_url=eff_custom_base,
                allow_private_mirror=allow_private_mirror,
                cuda_major=norm_cuda,
                sm=norm_sm,
            )
        if eff_custom_base is None and norm_source == "cn":
            raise ValueError(
                "Engine source 'cn' is not enabled without an active release manifest providing sources.cn_base; "
                "use '--source auto' or '--source r2'."
            )
        _engine_status("fallback", "using legacy version.json fallback")
        last_transport = None
        for idx, (_src_name, src_url, use_private) in enumerate(sources):
            try:
                with _private_mirror_scope(use_private):
                    return _install_pair(
                        bin_dir,
                        dev,
                        force=bool(force),
                        requested_version=norm_ver,
                        base_url=src_url,
                        cuda_major=norm_cuda,
                        sm=norm_sm,
                    )
            except Exception as exc:  # noqa: BLE001
                if eff_custom_base is not None and _is_transport_error(exc) and not isinstance(exc, PermissionError):
                    is_404 = (isinstance(exc, urllib.error.HTTPError) and exc.code == 404) or ("404" in str(exc))
                    if is_404:
                        b_doc, b_fin, b_ver = _load_bundled_manifest_info()
                        if b_fin and b_doc is not None and (norm_ver is None or b_ver == norm_ver):
                            _assert_no_bundled_downgrade(b_ver, installed_ver, norm_ver)
                            return _install_pair_from_manifest(
                                bin_dir,
                                dev,
                                b_doc,
                                force=bool(force),
                                source=norm_source,
                                mirror=norm_mirror,
                                base_url=eff_custom_base,
                                allow_private_mirror=allow_private_mirror,
                                cuda_major=norm_cuda,
                                sm=norm_sm,
                            )
                if _is_transport_error(exc) and not isinstance(exc, PermissionError) and idx + 1 < len(sources):
                    last_transport = exc
                    continue
                raise
        if last_transport is not None:
            raise last_transport
        return None


@contextlib.contextmanager
def _install_lock(path, *, nonblocking=False):
    with _qf_atomic_store.install_lock(path, nonblocking=nonblocking, is_windows=(_cs._BIN_SUBDIR == "windows")) as acquired:
        yield acquired


def _install_pair(
    bin_dir,
    device_idx,
    *,
    force=False,
    requested_version=None,
    base_url=None,
    cuda_major=None,
    sm=None,
):
    _engine_status("checking")
    eff_base = base_url or _ENGINE_BASE_URL
    major, chosen_sm = engine_choice(device_idx, cuda_major=cuda_major, sm=sm)
    plugin_version = _read_plugin_version(bin_dir)
    plat = _engine_platform()
    versions = json.loads(_engine_http_get(f"{eff_base}/version.json")).get(plat["key"])
    version = _select_release_version(versions, plugin_version, major, requested_version=requested_version)
    manifest = json.loads(_engine_http_get(f"{eff_base}/{version}/verify.json"))
    if not (isinstance(manifest, dict) and isinstance(manifest.get("schema"), int)
            and 1 <= manifest["schema"] <= _ENGINE_VERIFY_SCHEMA_MAX and isinstance(manifest.get(plat["key"]), dict)):
        raise RuntimeError(f"the {version} verify.json is not a manifest this plugin understands")
    hashes = manifest[plat["key"]]
    sets = _engine_sets(version, hashes, base_url=eff_base)
    gpu_set = next((k for k, sms in sets.items() if chosen_sm in sms), None)
    if gpu_set is None:
        published = ", ".join(f"{s // 10}.{s % 10}" for s in sorted({s for v in sets.values() for s in v}))
        raise _cs.EngineNotInstallable(
            f"no QuantFunc engine is published for this GPU's architecture (SM {chosen_sm // 10}.{chosen_sm % 10}); "
            f"the {version} release has kernels for SM {published}; no engine was installed")
    host = plat["hosts"][major]
    marker = os.path.join(bin_dir, f".engine-{gpu_set}-cu{major}.json")
    have = _read_marker(marker)
    known_bad = None
    if have and have["version"] == version and not force:
        if all(hashes.get(_manifest_key(gpu_set, n, major, hashes)) == h for n, h in have["sha256"].items()):
            pair_have = _installed_pair_dir_for_marker(bin_dir, have)
            _refuse_symlink_dir(pair_have, "engine pair")
            if _pair_intact(have):
                _harden_pair_files(pair_have, marker, have["sha256"])
                _claim(bin_dir, marker, sets[gpu_set])
                _install_addons(pair_have, version, versions[version], gpu_set, major, hashes, base_url=eff_base)
                _cleanup_stale(pair_have)
                _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
                return have
        known_bad, have = version, None
    kernel = _resolve_kernel_for_set(version, gpu_set, chosen_sm, major, hashes) if plat["kernel"] else None
    pair = os.path.join(bin_dir, f"{version}-{gpu_set}-cu{major}")
    _refuse_symlink_dir(pair, "engine pair")
    os.makedirs(pair, exist_ok=True)
    _harden_posix_mode(pair, 0o755)
    _cleanup_stale(pair)
    order = ([kernel] if kernel else []) + [host]
    names = (host, kernel) if kernel else (host,)
    got, parts, part_map = {}, [], {}
    m = {"version": version, "set": gpu_set, "cuda": major, "sms": sets[gpu_set], "host": host, "kernel": kernel,
         "sha256": got}
    try:
        for name in names:
            key = _manifest_key(gpu_set, name, major, hashes)
            if not _qf_pe_verify._ENGINE_SHA256_RE.fullmatch(str(hashes.get(key, ""))):
                raise RuntimeError(f"the {version} manifest has no SHA-256 for {key}")
            part_path = _make_part_path(pair, name)
            parts.append(part_path)
            part_map[name] = part_path
            got[name] = _engine_fetch_to(
                f"{eff_base}/{version}/{_cs._BIN_SUBDIR}/{key}", part_path, f"engine {version}: {name}")
            if got[name] != hashes[key]:
                raise RuntimeError(f"{key} does not match its published SHA-256 (download corrupt or tampered)")
            _harden_posix_mode(part_path, 0o755)
        _verify_downloaded_pair(parts, names, version, bool(kernel), authenticode_policy=None)
    except Exception as e:
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass
        if isinstance(e, PermissionError):
            raise PermissionError(
                f"engine files are locked by another process ({e}); "
                f"Close ComfyUI completely and re-run: python update.py --engine-only"
            ) from e
        if known_bad:
            raise RuntimeError(
                f"the installed engine {known_bad} no longer matches its published SHA-256 and the "
                f"re-download failed ({type(e).__name__}: {e}); existing installation was preserved"
            ) from e
        raise
    _commit_installed_pair(
        bin_dir, pair, marker, version, gpu_set, major, sets[gpu_set], m, order, part_map, parts,
        have=have, known_bad=known_bad,
        after_swap=lambda dst_dir=pair: _install_addons(dst_dir, version, versions[version], gpu_set, major, hashes, base_url=eff_base),
    )
    _engine_status("installed", f"engine {version} ({gpu_set}, CUDA {major})")
    _cb.say(f"[qf_native] installed QuantFunc engine {version} for {gpu_set} GPUs, CUDA {major}", flush=True)
    return m


def _cleanup_stale(pair_dir):
    for stale_fn in os.listdir(pair_dir):
        if _ENGINE_STALE_RE.fullmatch(stale_fn):
            stale_p = os.path.join(pair_dir, stale_fn)
            if os.path.islink(stale_p) or not os.path.isfile(stale_p):
                continue
            try:
                os.remove(stale_p)
            except OSError:
                pass


def _engine_load_failed(so_path, err):
    detail = str(err)[:400]
    _mpath, m = _marker_of(so_path)
    if not m:
        return f"the engine library failed to load: {detail}"
    _engine_status("failed", f"engine {m['version']} failed to load")
    return (
        f"the engine library {m['version']} failed to load: {detail}. "
        f"Check the NVIDIA driver and GPU, or run 'python update.py --engine-only --force' to reinstall the engine."
    )


def _engine_load_ok(so_path):
    """Compatibility no-op retained for load_lib() callers after removing automatic reinstall."""
    _ = so_path


def _local_host_names(plat):
    names = []
    if plat is not None:
        preferred = plat["hosts"].get(_torch_cuda_major())
        if preferred:
            names.append(preferred)
    if _cs._LIB_BASENAME not in names:
        names.append(_cs._LIB_BASENAME)
    return names


def has_ready_so(device_id=None):
    """Read-only probe mirroring resolve_so_path() priority without deleting markers or downloading."""
    if _rs._LIB is not None:
        return True
    try:
        override = os.environ.get(_cs._ENV_SO_OVERRIDE, "").strip()
        if override:
            return os.path.isfile(override)
        bin_dir = _engine_bin_dir()
        pkg = _qf_fac.PLUGIN_ROOT
        plat = _engine_platform()
        local = os.path.exists(os.path.join(bin_dir, _ENGINE_LOCAL_BUILD_LOCK))
        if local or plat is None:
            names = _local_host_names(plat)
            return any(os.path.isfile(os.path.join(d, name)) for name in names for d in (bin_dir, pkg))
        if (
            _qf_atomic_store.is_link_or_reparse(os.path.dirname(os.path.abspath(bin_dir)))
            or _qf_atomic_store.is_link_or_reparse(bin_dir)
        ):
            return False
        active_host_names = tuple(_local_host_names(plat))
        try:
            active_res = _qf_atomic_store.validate_active_json_release(
                bin_dir,
                host_filenames=active_host_names,
                read_pair_id_fn=_qf_pe_verify.pe_pair_id if _cs._BIN_SUBDIR == "windows" else _qf_pe_verify._elf_pair_id,
            )
        except RuntimeError:
            return False
        if active_res is not None:
            rel_dir_path, active_doc = active_res
            sha_map = active_doc.get("sha256") if isinstance(active_doc, dict) else None
            if isinstance(sha_map, dict) and sha_map:
                for fn, want_sha in sha_map.items():
                    fp = os.path.join(str(rel_dir_path), fn)
                    if not os.path.isfile(fp) or _qf_atomic_store.is_link_or_reparse(fp):
                        return False
                    if _sha256_of(fp) != want_sha:
                        return False
                return True
            return any(
                not _qf_atomic_store.is_link_or_reparse(os.path.join(str(rel_dir_path), name))
                and os.path.isfile(os.path.join(str(rel_dir_path), name))
                for name in active_host_names
            )
        _, m = _installed_pair(device_id=device_id)
        if not m:
            return False
        pair = os.path.join(bin_dir, _pair_dir(m))
        if _qf_atomic_store.is_link_or_reparse(pair):
            return False
        return _pair_intact(m)
    except OSError:
        return False


def _find_kernel_in_dir(d, want, pat, is_pe):
    try:
        entries = sorted(n for n in os.listdir(d) if pat.fullmatch(n)
                         and os.path.isfile(os.path.join(d, n)))
    except OSError:
        return None
    for n in entries:
        if (n.lower() == want.lower()) if is_pe else (n == want):
            return os.path.join(d, n)
    return None


def _select_kernel_plugin(so_path):
    """Locate the paired CUDA kernel plugin (QF_KERNEL_PLUGIN_DIR -> marker -> beside host)."""
    is_pe = _qf_pe_verify._is_pe(so_path)
    want = _kernel_filename(_qf_pe_verify._host_cuda_major(so_path, is_pe), is_pe)
    pat = _kernel_regex(is_pe)
    so_dir = os.path.dirname(os.path.realpath(so_path))
    env_dir = os.environ.get(_cs._ENV_KERNEL_PLUGIN_DIR, "").strip()
    if env_dir:
        found = _find_kernel_in_dir(env_dir, want, pat, is_pe)
        if found is not None:
            return found
    _, marker = _marker_of(so_path)
    if marker and marker.get("kernel") and (
            marker["kernel"].lower() == want.lower() if is_pe else marker["kernel"] == want):
        p = os.path.join(so_dir, marker["kernel"])
        if os.path.isfile(p):
            return p
    direct = _find_kernel_in_dir(so_dir, want, pat, is_pe)
    if direct is not None:
        return direct
    if is_pe:
        win_cands = _qf_pe_verify._discover_windows_kernel_dlls(so_path)
        for cand in win_cands:
            if os.path.basename(cand).lower() == want.lower():
                return cand
    return None
